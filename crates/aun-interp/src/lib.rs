//! Host IR interpreter (`aun-interp`) for `aun test`.
//!
//! Executes [`IrProgram`] directly according to the program's target [`DataLayout`],
//! endianness, and address width (16-bit, 32-bit, or 64-bit) over a paged sparse memory.

mod memory;

use aun_ir::*;
use memory::{FnTable, SparseMemory, TargetMemConfig, Val, alloc_low};
use std::collections::HashMap;

/// Outcome of executing a single `#[test]` function in `aun-interp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestOutcome {
    Passed,
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trap {
    pub code: PanicCode,
    pub site_id: u16,
    pub message: String,
}

struct ExecEnv<'a> {
    program: &'a IrProgram,
    mem: &'a mut SparseMemory,
    global_addrs: &'a [u64],
    extern_targets: &'a [Option<u32>],
    fn_table: &'a FnTable,
}

/// Host execution engine for `aun-ir`.
#[derive(Debug, Default)]
pub struct Interpreter {
    pub port_out_log: Vec<(u8, u8)>,
    pub port_in_values: HashMap<u8, u8>,
    pub transition_log: Vec<String>,
    pub check_overflow: bool,
    pub check_bounds: bool,
    pub check_transitions: bool,
    pub strict_externs: bool,
    /// Observed peak concurrent recursion depth per recursive function across executed tests
    /// (diagnostic profile only, not a static proof) (#130).
    pub observed_max_recursion_depth: std::collections::BTreeMap<String, usize>,
    active_call_depth: HashMap<u32, usize>,
    caller_site_stack: Vec<Option<u16>>,
    frame_cursor: u64,
    fixed_ranges: Vec<(u64, u64)>,
}

impl Interpreter {
    pub fn new() -> Self {
        Self {
            port_out_log: Vec::new(),
            port_in_values: HashMap::new(),
            transition_log: Vec::new(),
            check_overflow: true,
            check_bounds: true,
            check_transitions: true,
            strict_externs: false,
            observed_max_recursion_depth: std::collections::BTreeMap::new(),
            active_call_depth: HashMap::new(),
            caller_site_stack: Vec::new(),
            frame_cursor: 0,
            fixed_ranges: Vec::new(),
        }
    }

    /// Runs all `#[test]` functions in `program` and returns `(name, outcome)` pairs.
    pub fn run_tests(&mut self, program: &IrProgram) -> Vec<(String, TestOutcome)> {
        let mut results = Vec::new();
        for func in &program.functions {
            if !func.is_test {
                continue;
            }
            let res = self.exec_function(program, func.id, &[]);
            let outcome = match (res, func.expected_panic) {
                (Ok(_), None) => TestOutcome::Passed,
                (Ok(_), Some(expected)) => TestOutcome::Failed(format!(
                    "expected panic `{expected:?}`, but test completed normally"
                )),
                (Err(trap), Some(expected)) if trap.code == expected => TestOutcome::Passed,
                (Err(trap), Some(expected)) => TestOutcome::Failed(format!(
                    "expected panic `{expected:?}`, got `{:?}` at site {}: {}",
                    trap.code, trap.site_id, trap.message
                )),
                (Err(trap), None) => TestOutcome::Failed(format!(
                    "panicked with `{:?}` at site {}: {}",
                    trap.code, trap.site_id, trap.message
                )),
            };
            results.push((func.name.clone(), outcome));
        }
        results
    }

    pub fn exec_function(
        &mut self,
        program: &IrProgram,
        func_id: u32,
        args: &[i64],
    ) -> Result<Option<i64>, Trap> {
        let cfg = TargetMemConfig::from_program(program);
        let mut mem = SparseMemory::new(cfg);
        let mut global_addrs = vec![0u64; program.globals.len()];
        let mut fixed_ranges: Vec<(u64, u64)> = Vec::new();

        // 1. Place fixed_addr globals first and record their occupied ranges so low-RAM
        //    allocations skip over them instead of colliding or allocating gap pages (#157).
        for (gid, g) in program.globals.iter().enumerate() {
            let sz = program.type_size_u32(&g.ty) as usize;
            if let Some(fa) = g.fixed_addr {
                let start = fa as u64;
                let span = (sz as u64).max(1);
                mem.check_range(start, span as usize, 0)?;
                if g.init.len() == sz && g.init.iter().any(|&b| b != 0) {
                    let encoded =
                        aun_ir::backend::encode_target_init_bytes(program, &g.ty, &g.init);
                    mem.write_bytes(start, &encoded, 0)?;
                }
                global_addrs[gid] = start;
                fixed_ranges.push((start, start.saturating_add(span)));
            }
        }

        // 1b. Reserve a dedicated non-colliding function handle table before placing RAM globals.
        let fn_table = FnTable::build(program, cfg, &mut fixed_ranges)?;

        // Low allocation cursor (start at 0x0010 to avoid null-like 0x0000).
        let mut alloc_cursor: u64 = 0x0010;

        // 2. Overlay mutually exclusive sibling state_buffers per machine so multi-stage
        //    state buffers don't exhaust address space (#157).
        for (mid, mdef) in program.machines.iter().enumerate() {
            let mut by_state: HashMap<u8, Vec<usize>> = HashMap::new();
            let mut max_align = 1u64;
            for (gid, g) in program.globals.iter().enumerate() {
                if g.fixed_addr.is_none()
                    && let Some((owner_mid, sid)) = g.owner_state
                    && owner_mid == mid as u32
                {
                    by_state.entry(sid).or_default().push(gid);
                    max_align = max_align.max(g.align.max(1) as u64);
                }
            }
            if by_state.is_empty() {
                continue;
            }
            let mut rel_offs: HashMap<usize, u64> = HashMap::new();
            fn layout_state_tree(
                program: &IrProgram,
                mdef: &MachineDef,
                sid: u8,
                base_off: u64,
                by_state: &HashMap<u8, Vec<usize>>,
                rel_offs: &mut HashMap<usize, u64>,
            ) -> u64 {
                let mut cur = base_off;
                if let Some(gids) = by_state.get(&sid) {
                    for &gid in gids {
                        let g = &program.globals[gid];
                        let align = g.align.max(1) as u64;
                        cur = cur.div_ceil(align) * align;
                        rel_offs.insert(gid, cur);
                        cur += (program.type_size_u32(&g.ty) as u64).max(1);
                    }
                }
                let mut max_end = cur;
                for st in &mdef.states {
                    if st.parent == Some(sid) {
                        let child_end =
                            layout_state_tree(program, mdef, st.id, cur, by_state, rel_offs);
                        max_end = max_end.max(child_end);
                    }
                }
                max_end
            }
            let mut total_size = 0u64;
            for st in &mdef.states {
                if st.parent.is_none() {
                    let branch_end =
                        layout_state_tree(program, mdef, st.id, 0, &by_state, &mut rel_offs);
                    total_size = total_size.max(branch_end);
                }
            }
            if total_size > 0 {
                let base =
                    alloc_low(&mut alloc_cursor, &fixed_ranges, total_size, max_align, cfg.max_addr)
                        .ok_or_else(|| Trap {
                            code: PanicCode::Bounds,
                            site_id: 0,
                            message: format!(
                                "interpreter address space exhausted placing {total_size}-byte state buffers"
                            ),
                        })?;
                for (gid, rel) in rel_offs {
                    global_addrs[gid] = base + rel;
                }
            }
        }

        // 3. Place remaining non-fixed globals in low RAM skipping fixed_addr ranges.
        for (gid, g) in program.globals.iter().enumerate() {
            if g.fixed_addr.is_some() || g.owner_state.is_some() {
                continue;
            }
            let sz = program.type_size_u32(&g.ty) as usize;
            let align = g.align.max(1) as u64;
            let addr = alloc_low(
                &mut alloc_cursor,
                &fixed_ranges,
                (sz as u64).max(1),
                align,
                cfg.max_addr,
            )
            .ok_or_else(|| Trap {
                code: PanicCode::Bounds,
                site_id: 0,
                message: format!(
                    "interpreter address space exhausted placing global `{}` ({sz} bytes)",
                    g.name
                ),
            })?;
            if g.init.len() == sz && g.init.iter().any(|&b| b != 0) {
                let encoded = aun_ir::backend::encode_target_init_bytes(program, &g.ty, &g.init);
                mem.write_bytes(addr, &encoded, 0)?;
            }
            global_addrs[gid] = addr;
        }

        for (g_idx, g) in program.globals.iter().enumerate() {
            if g.is_extern
                && let Some(def_idx) = resolve_extern_global(program, g)
            {
                global_addrs[g_idx] = global_addrs[def_idx];
            }
        }
        let extern_targets: Vec<Option<u32>> = program
            .externs
            .iter()
            .map(|ef| resolve_extern_fn(program, ef))
            .collect();
        self.frame_cursor = alloc_cursor;
        self.fixed_ranges = fixed_ranges;
        let val_args: Vec<Val> = args.iter().copied().map(Val::Int).collect();
        let mut env = ExecEnv {
            program,
            mem: &mut mem,
            global_addrs: &global_addrs,
            extern_targets: &extern_targets,
            fn_table: &fn_table,
        };
        let res = self.exec_frame(&mut env, func_id, &val_args)?;
        Ok(res.map(Val::as_i64))
    }

    fn exec_frame(
        &mut self,
        env: &mut ExecEnv<'_>,
        func_id: u32,
        args: &[Val],
    ) -> Result<Option<Val>, Trap> {
        let depth_entry = self.active_call_depth.entry(func_id).or_insert(0);
        *depth_entry += 1;
        let cur_depth = *depth_entry;
        if cur_depth >= 2 {
            let name = &env.program.functions[func_id as usize].name;
            let peak = self
                .observed_max_recursion_depth
                .entry(name.clone())
                .or_insert(0);
            if cur_depth > *peak {
                *peak = cur_depth;
            }
        }
        let saved_cursor = self.frame_cursor;
        let res = self.exec_frame_inner(env, func_id, args);
        self.frame_cursor = saved_cursor;
        if let Some(d) = self.active_call_depth.get_mut(&func_id) {
            *d = d.saturating_sub(1);
        }
        res
    }

    fn exec_frame_inner(
        &mut self,
        env: &mut ExecEnv<'_>,
        func_id: u32,
        args: &[Val],
    ) -> Result<Option<Val>, Trap> {
        let program = env.program;
        let cfg = env.mem.config();
        let func = &program.functions[func_id as usize];
        let mut slot_addrs = Vec::with_capacity(func.locals.len());
        for slot in &func.locals {
            let sz = (program.type_size_u32(&slot.ty) as u64).max(1);
            let addr = alloc_low(
                &mut self.frame_cursor,
                &self.fixed_ranges,
                sz,
                1,
                cfg.max_addr,
            )
            .ok_or_else(|| Trap {
                code: PanicCode::Bounds,
                site_id: 0,
                message: format!(
                    "interpreter address space exhausted placing local `{}` in `{}` ({sz} bytes)",
                    slot.name, func.name
                ),
            })?;
            env.mem.fill_zero(addr, sz as usize, 0)?;
            slot_addrs.push(addr);
        }

        // Write arguments into parameter slots
        for (i, &arg_val) in args.iter().enumerate() {
            if let Some(slot) = func.locals.get(i) {
                env.mem.write_val(slot_addrs[i], &slot.ty, arg_val, 0)?;
            }
        }

        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut vals: Vec<Val> = vec![Val::default(); func.next_val as usize];
        let mut cur_bb: BlockId = 0;
        let mut prev_bb: Option<BlockId> = None;

        loop {
            let bb = &func.blocks[bb_map[&cur_bb]];

            // Evaluate all leading Phi nodes simultaneously using values from
            // before block entry.
            let mut phi_updates: Vec<(ValueId, Val)> = Vec::new();
            let mut inst_start = 0usize;
            for inst in &bb.insts {
                match inst {
                    IrInst::Phi { dst, incoming, .. } => {
                        let pred = prev_bb.ok_or_else(|| Trap {
                            code: PanicCode::AssertionFailed,
                            site_id: 0,
                            message: "phi executed in entry block without predecessor".into(),
                        })?;
                        let src_val = incoming
                            .iter()
                            .find(|&&(p, _)| p == pred)
                            .map(|&(_, v)| vals[v as usize])
                            .ok_or_else(|| Trap {
                                code: PanicCode::AssertionFailed,
                                site_id: 0,
                                message: format!("phi missing incoming value from bb{pred}"),
                            })?;
                        phi_updates.push((*dst, src_val));
                        inst_start += 1;
                    }
                    _ => break,
                }
            }
            for (dst, val) in phi_updates {
                vals[dst as usize] = val;
            }

            for inst in &bb.insts[inst_start..] {
                match inst {
                    IrInst::BcdCompare {
                        dst,
                        lhs,
                        rhs,
                        digits,
                        op,
                    } => {
                        let n = usize::from(*digits).div_ceil(2);
                        let l = cfg.addr_from_val(vals[*lhs as usize], 0)?;
                        let r = cfg.addr_from_val(vals[*rhs as usize], 0)?;
                        let lb = env.mem.read_bytes(l, n, 0)?;
                        let rb = env.mem.read_bytes(r, n, 0)?;
                        let ord = lb.iter().rev().cmp(rb.iter().rev());
                        vals[*dst as usize] = Val::Int(i64::from(match op {
                            IrBinOp::Eq => ord.is_eq(),
                            IrBinOp::Ne => !ord.is_eq(),
                            IrBinOp::Lt => ord.is_lt(),
                            IrBinOp::Le => !ord.is_gt(),
                            IrBinOp::Gt => ord.is_gt(),
                            _ => !ord.is_lt(),
                        }));
                    }
                    IrInst::BcdRight {
                        out,
                        val,
                        digits,
                        amount,
                    } => {
                        let src = cfg.addr_from_val(vals[*val as usize], 0)?;
                        let dst = cfg.addr_from_val(vals[*out as usize], 0)?;
                        let n = usize::from(*digits).div_ceil(2);
                        let bytes = env.mem.read_bytes(src, n, 0)?;
                        let mut out_bytes = vec![0u8; n];
                        for (i, slot) in out_bytes.iter_mut().enumerate() {
                            let offset = i + usize::from(*amount) / 2;
                            *slot = if *amount >= *digits {
                                0
                            } else if amount % 2 == 0 {
                                bytes.get(offset).copied().unwrap_or(0)
                            } else {
                                (bytes.get(offset).copied().unwrap_or(0) >> 4)
                                    | (bytes.get(offset + 1).copied().unwrap_or(0) << 4)
                            };
                        }
                        env.mem.write_bytes(dst, &out_bytes, 0)?;
                    }
                    IrInst::BcdFromInt {
                        out,
                        val,
                        int,
                        digits,
                    } => {
                        let v = vals[*val as usize].as_i64();
                        let v = match int {
                            IntType::I8 => v as i8 as i64,
                            IntType::U8 => v as u8 as i64,
                            IntType::I16 => v as i16 as i64,
                            IntType::U16 => v as u16 as i64,
                            IntType::I32 => v as i32 as i64,
                            IntType::U32 => v as u32 as i64,
                        };
                        let bytes = aun_ir::bcd::pack(v, *digits);
                        let addr = cfg.addr_from_val(vals[*out as usize], 0)?;
                        env.mem.write_bytes(addr, &bytes, 0)?;
                    }
                    IrInst::BcdChain {
                        dst,
                        out,
                        lhs,
                        rhs,
                        digits,
                        subtract,
                    } => {
                        let o = cfg.addr_from_val(vals[*out as usize], 0)?;
                        let l = cfg.addr_from_val(vals[*lhs as usize], 0)?;
                        let r = cfg.addr_from_val(vals[*rhs as usize], 0)?;
                        let mut carry = 0u8;
                        for i in 0..usize::from(*digits).div_ceil(2) {
                            let lb = env.mem.read_byte(l + i as u64, 0)?;
                            let rb = env.mem.read_byte(r + i as u64, 0)?;
                            let value = aun_ir::bcd::byte_arithmetic(lb, rb, carry, *subtract)
                                .ok_or_else(|| Trap {
                                    code: PanicCode::InvalidBcd,
                                    site_id: 0,
                                    message: "invalid decimal byte in chain".into(),
                                })?;
                            let byte = value as u8;
                            carry = (value >> 8) as u8;
                            let written = if *digits % 2 == 1 && i == usize::from(*digits) / 2 {
                                carry = u8::from(carry != 0 || byte & 0xf0 != 0);
                                byte & 15
                            } else {
                                byte
                            };
                            env.mem.write_byte(o + i as u64, written, 0)?;
                        }
                        vals[*dst as usize] = Val::Int(i64::from(carry));
                    }
                    IrInst::BcdChainConst {
                        dst,
                        out,
                        lhs,
                        imm0,
                        digits,
                        subtract,
                        ..
                    } => {
                        let o = cfg.addr_from_val(vals[*out as usize], 0)?;
                        let l = cfg.addr_from_val(vals[*lhs as usize], 0)?;
                        let mut carry = 0u8;
                        for i in 0..usize::from(*digits).div_ceil(2) {
                            let lb = env.mem.read_byte(l + i as u64, 0)?;
                            let r_byte = if i == 0 { *imm0 } else { 0 };
                            let value = aun_ir::bcd::byte_arithmetic(lb, r_byte, carry, *subtract)
                                .ok_or_else(|| Trap {
                                    code: PanicCode::InvalidBcd,
                                    site_id: 0,
                                    message: "invalid decimal byte in constant chain".into(),
                                })?;
                            let byte = value as u8;
                            carry = (value >> 8) as u8;
                            let written = if *digits % 2 == 1 && i == usize::from(*digits) / 2 {
                                carry = u8::from(carry != 0 || byte & 0xf0 != 0);
                                byte & 15
                            } else {
                                byte
                            };
                            env.mem.write_byte(o + i as u64, written, 0)?;
                        }
                        if let Some(d) = dst {
                            vals[*d as usize] = Val::Int(i64::from(carry));
                        }
                    }
                    IrInst::BcdByte {
                        dst,
                        lhs,
                        rhs,
                        carry,
                        subtract,
                    } => {
                        vals[*dst as usize] = Val::Int(
                            aun_ir::bcd::byte_arithmetic(
                                vals[*lhs as usize].as_i64() as u8,
                                vals[*rhs as usize].as_i64() as u8,
                                vals[*carry as usize].as_i64() as u8,
                                *subtract,
                            )
                            .ok_or_else(|| Trap {
                                code: PanicCode::InvalidBcd,
                                site_id: 0,
                                message: "invalid decimal byte".into(),
                            })? as i64,
                        );
                    }
                    IrInst::AddCarry {
                        dst,
                        part,
                        ty,
                        lhs,
                        rhs,
                        carry,
                        subtract,
                    } => {
                        let res = aun_ir::add_carry::eval(
                            *part,
                            *ty,
                            vals[*lhs as usize].as_i64(),
                            vals[*rhs as usize].as_i64(),
                            vals[*carry as usize].as_i64() != 0,
                            *subtract,
                        );
                        vals[*dst as usize] = match part {
                            CarryPart::Sum => Val::Int(res),
                            CarryPart::Carry => Val::Int(res),
                        };
                    }
                    IrInst::BcdShiftByte {
                        dst,
                        addr,
                        carry,
                        left,
                    } => {
                        let a = cfg.addr_from_val(vals[*addr as usize], 0)?;
                        let c = vals[*carry as usize].as_i64() as u8 & 15;
                        let byte = env.mem.read_byte(a, 0)?;
                        vals[*dst as usize] = Val::Int(if *left {
                            i64::from(byte >> 4)
                        } else {
                            i64::from(byte & 15)
                        });
                        let next = if *left {
                            (byte << 4) | c
                        } else {
                            (c << 4) | (byte >> 4)
                        };
                        env.mem.write_byte(a, next, 0)?;
                    }
                    IrInst::Check {
                        cond,
                        site,
                        code,
                        kind,
                    } => {
                        let enabled = match kind {
                            Some(CheckKind::Overflow) => self.check_overflow,
                            Some(CheckKind::Bounds) => self.check_bounds,
                            Some(CheckKind::Transition) => self.check_transitions,
                            None | Some(CheckKind::Bank) => true,
                        };
                        if enabled && vals[*cond as usize].as_i64() == 0 {
                            return Err(Trap {
                                code: *code,
                                site_id: vals[*site as usize].as_i64() as u16,
                                message: format!("runtime check failed: {code:?}"),
                            });
                        }
                    }
                    IrInst::ConstInt { dst, val, .. } => vals[*dst as usize] = Val::Int(*val),
                    IrInst::ConstBool { dst, val } => {
                        vals[*dst as usize] = Val::Int(i64::from(*val));
                    }
                    IrInst::BinOp {
                        dst,
                        op,
                        mode,
                        ty,
                        lhs,
                        rhs,
                        site_id,
                    } => {
                        let a = vals[*lhs as usize];
                        let b = vals[*rhs as usize];
                        let res = match (op, a, b) {
                            (
                                IrBinOp::Eq,
                                Val::Slice { ptr: p1, len: l1 },
                                Val::Slice { ptr: p2, len: l2 },
                            ) => i64::from(p1 == p2 && l1 == l2),
                            (
                                IrBinOp::Ne,
                                Val::Slice { ptr: p1, len: l1 },
                                Val::Slice { ptr: p2, len: l2 },
                            ) => i64::from(p1 != p2 || l1 != l2),
                            _ => {
                                self.eval_binop(*op, *mode, ty, a.as_i64(), b.as_i64(), *site_id)?
                            }
                        };
                        vals[*dst as usize] = Val::Int(res);
                    }
                    IrInst::UnOp {
                        dst,
                        op,
                        mode,
                        ty,
                        val,
                        site_id,
                    } => {
                        let v = vals[*val as usize].as_i64();
                        let res = match op {
                            IrUnOp::Not => match ty {
                                IrType::Bool => i64::from(v == 0),
                                IrType::Int(it) => truncate_int(!v, *it),
                                _ => !v,
                            },
                            IrUnOp::Neg => {
                                let it = match ty {
                                    IrType::Int(it) | IrType::Fixed { base: it, .. } => *it,
                                    _ => IntType::I16,
                                };
                                self.apply_arith_range(-v, it, *mode, *site_id)?
                            }
                        };
                        vals[*dst as usize] = Val::Int(res);
                    }
                    IrInst::BitCount {
                        dst,
                        op,
                        src_ty,
                        val,
                        ..
                    } => {
                        let v = vals[*val as usize].as_i64();
                        vals[*dst as usize] =
                            Val::Int(i64::from(aun_ir::bitcount::eval_bitcount(*op, *src_ty, v)));
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        let v = vals[*val as usize].as_i64();
                        vals[*dst as usize] = Val::Int(eval_cast(v, from_ty, to_ty, cfg));
                    }
                    IrInst::FixedInt {
                        dst,
                        val,
                        base,
                        frac_bits,
                    } => {
                        let v = vals[*val as usize].as_i64();
                        vals[*dst as usize] = Val::Int(truncate_int(v >> *frac_bits, *base));
                    }
                    IrInst::LoadLocal { dst, slot, ty } => {
                        vals[*dst as usize] =
                            env.mem.read_val(slot_addrs[*slot as usize], ty, 0)?;
                    }
                    IrInst::StoreLocal { slot, val, ty } => {
                        env.mem.write_val(
                            slot_addrs[*slot as usize],
                            ty,
                            vals[*val as usize],
                            0,
                        )?;
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        vals[*dst as usize] = Val::Int(slot_addrs[*slot as usize] as i64);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        vals[*dst as usize] = Val::Int(env.global_addrs[*global as usize] as i64);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        let base_addr = cfg.addr_from_val(vals[*base as usize], 0)?;
                        let addr =
                            base_addr
                                .checked_add(*byte_offset as u64)
                                .ok_or_else(|| Trap {
                                    code: PanicCode::Bounds,
                                    site_id: 0,
                                    message: format!(
                                        "field address overflow at 0x{base_addr:X} + 0x{:X}",
                                        byte_offset
                                    ),
                                })?;
                        vals[*dst as usize] = Val::Int(addr as i64);
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        len,
                        site_id,
                    } => {
                        let idx = vals[*index as usize].as_i64();
                        if self.check_bounds && *len > 0 && (idx < 0 || idx >= *len as i64) {
                            return Err(Trap {
                                code: PanicCode::Bounds,
                                site_id: *site_id,
                                message: format!("index {idx} out of bounds for length {len}"),
                            });
                        }
                        let base_addr = cfg.addr_from_val(vals[*base as usize], *site_id)?;
                        let new_addr = (base_addr as i128) + (idx as i128) * (*elem_size as i128);
                        if new_addr < 0 || new_addr > (u64::MAX as i128) {
                            return Err(Trap {
                                code: PanicCode::Bounds,
                                site_id: *site_id,
                                message: format!(
                                    "indexed address overflow from 0x{base_addr:X} with index {idx}"
                                ),
                            });
                        }
                        vals[*dst as usize] = Val::Int((new_addr as u64) as i64);
                    }
                    IrInst::LoadPtr { dst, addr, ty, .. } => {
                        let a = cfg.addr_from_val(vals[*addr as usize], 0)?;
                        vals[*dst as usize] = env.mem.read_val(a, ty, 0)?;
                    }
                    IrInst::StorePtr { addr, val, ty, .. } => {
                        let a = cfg.addr_from_val(vals[*addr as usize], 0)?;
                        env.mem.write_val(a, ty, vals[*val as usize], 0)?;
                    }
                    IrInst::MemSet { dst_addr, val, len } => {
                        let dst = cfg.addr_from_val(vals[*dst_addr as usize], 0)?;
                        let byte = (vals[*val as usize].as_i64() & 0xFF) as u8;
                        env.mem.fill_byte(dst, byte, *len as usize, 0)?;
                    }
                    IrInst::MemCopy {
                        dst_addr,
                        src_addr,
                        len,
                    } => {
                        let dst = cfg.addr_from_val(vals[*dst_addr as usize], 0)?;
                        let src = cfg.addr_from_val(vals[*src_addr as usize], 0)?;
                        env.mem.copy_ascending(dst, src, *len as usize, 0)?;
                    }
                    IrInst::MemFill {
                        dst_addr,
                        elem_size,
                        count,
                    } => {
                        let dst = cfg.addr_from_val(vals[*dst_addr as usize], 0)?;
                        let es = *elem_size as usize;
                        let n = *count as usize;
                        if n > 1 && es > 0 {
                            let first = env.mem.read_bytes(dst, es, 0)?;
                            for i in 1..n {
                                let off = dst.checked_add((i * es) as u64).ok_or_else(|| Trap {
                                    code: PanicCode::Bounds,
                                    site_id: 0,
                                    message: "MemFill address overflow".into(),
                                })?;
                                env.mem.write_bytes(off, &first, 0)?;
                            }
                        }
                    }
                    IrInst::Select {
                        dst,
                        cond,
                        true_val,
                        false_val,
                        ..
                    } => {
                        vals[*dst as usize] = if vals[*cond as usize].as_i64() != 0 {
                            vals[*true_val as usize]
                        } else {
                            vals[*false_val as usize]
                        };
                    }
                    IrInst::MakeSlice { dst, ptr, len, .. } => {
                        let p = cfg.mask_ptr(vals[*ptr as usize].as_i64() as u64);
                        let l = cfg.mask_ptr(vals[*len as usize].as_i64() as u64);
                        vals[*dst as usize] = Val::Slice { ptr: p, len: l };
                    }
                    IrInst::SlicePtr { dst, slice, .. } => {
                        let (p, _) = vals[*slice as usize].as_slice();
                        vals[*dst as usize] = Val::Int(cfg.mask_ptr(p) as i64);
                    }
                    IrInst::SliceLen { dst, slice } => {
                        let (_, l) = vals[*slice as usize].as_slice();
                        vals[*dst as usize] = Val::Int(cfg.mask_ptr(l) as i64);
                    }
                    IrInst::AddrFn { dst, target } => {
                        let addr = env.fn_table.addr_of(*target).ok_or_else(|| Trap {
                            code: PanicCode::InvalidHandle,
                            site_id: 0,
                            message: format!("unresolved function address target {target:?}"),
                        })?;
                        vals[*dst as usize] = Val::Int(addr as i64);
                    }
                    IrInst::StateTransition {
                        machine_addr,
                        machine_id,
                        from_state,
                        to_state,
                        field_vals,
                        site_id,
                    } => {
                        let maddr = cfg.addr_from_val(vals[*machine_addr as usize], *site_id)?;
                        let mdef = &program.machines[*machine_id as usize];
                        let tag_addr = maddr + mdef.tag_offset as u64;
                        let cur_state = env.mem.read_byte(tag_addr, *site_id)?;

                        // Dynamic transition verification when `from_state` is unknown
                        if from_state.is_none()
                            && self.check_transitions
                            && !mdef.is_transition_allowed(cur_state, *to_state)
                        {
                            let cur_name = mdef
                                .states
                                .get(cur_state as usize)
                                .map(|s| s.name.as_str())
                                .unwrap_or("?");
                            let to_name = &mdef.states[*to_state as usize].name;
                            return Err(Trap {
                                code: PanicCode::InvalidTransition,
                                site_id: *site_id,
                                message: format!(
                                    "illegal state transition `{}: {cur_name} -> {to_name}`",
                                    mdef.name
                                ),
                            });
                        }

                        // Snapshot pre-evaluated payload field values before on_exit
                        enum StagedField {
                            Scalar { rel_off: u16, ty: IrType, val: Val },
                            Bytes { rel_off: u16, bytes: Vec<u8> },
                        }
                        let mut staged = Vec::with_capacity(field_vals.len());
                        for (off, vid, ty) in field_vals {
                            if ty.is_scalar() {
                                staged.push(StagedField::Scalar {
                                    rel_off: *off,
                                    ty: ty.clone(),
                                    val: vals[*vid as usize],
                                });
                            } else {
                                let fsz = program.type_size_u32(ty) as usize;
                                let src = cfg.addr_from_val(vals[*vid as usize], *site_id)?;
                                let bytes = env.mem.read_bytes(src, fsz, *site_id)?;
                                staged.push(StagedField::Bytes {
                                    rel_off: *off,
                                    bytes,
                                });
                            }
                        }

                        // 1. Run the on_exit hooks of the states that are left, bottom-up
                        for sid in mdef.left_states(cur_state, *to_state) {
                            if let Some(exit_fn) =
                                mdef.states.get(sid as usize).and_then(|s| s.on_exit)
                            {
                                self.exec_frame(env, exit_fn, &[Val::Int(maddr as i64)])?;
                            }
                        }

                        // 2. Write target state fields into overlaid payload region
                        let payload_base = maddr + mdef.payload_offset as u64;
                        for field in staged {
                            match field {
                                StagedField::Scalar { rel_off, ty, val } => {
                                    env.mem.write_val(
                                        payload_base + rel_off as u64,
                                        &ty,
                                        val,
                                        *site_id,
                                    )?;
                                }
                                StagedField::Bytes { rel_off, bytes } => {
                                    env.mem.write_bytes(
                                        payload_base + rel_off as u64,
                                        &bytes,
                                        *site_id,
                                    )?;
                                }
                            }
                        }

                        // 3. Update state tag
                        env.mem.write_byte(tag_addr, *to_state, *site_id)?;
                        env.mem.write_byte(tag_addr + 1, 0, *site_id)?;

                        let cur_name = mdef
                            .states
                            .get(cur_state as usize)
                            .map(|s| s.name.as_str())
                            .unwrap_or("?");
                        let to_name = &mdef.states[*to_state as usize].name;
                        self.transition_log
                            .push(format!("{}: {cur_name} -> {to_name}", mdef.name));

                        // 4. Run the on_enter hooks of the entered states, top-down
                        for sid in mdef.entered_states(cur_state, *to_state) {
                            let enter_gid_addrs: Vec<(u64, usize, usize)> = program
                                .globals
                                .iter()
                                .enumerate()
                                .filter_map(|(gid, g)| {
                                    if g.owner_state == Some((*machine_id, sid))
                                        && g.zero_on_enter
                                        && !g.in_rom
                                        && !g.is_extern
                                    {
                                        env.global_addrs.get(gid).map(|&a| {
                                            (a, program.type_size_u32(&g.ty) as usize, gid)
                                        })
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            for (gaddr, gsize, gid) in enter_gid_addrs {
                                env.mem.fill_zero(gaddr, gsize, *site_id)?;
                                let g = &program.globals[gid];
                                if g.init.len() == gsize && g.init.iter().any(|&b| b != 0) {
                                    let encoded = aun_ir::backend::encode_target_init_bytes(
                                        program, &g.ty, &g.init,
                                    );
                                    env.mem.write_bytes(gaddr, &encoded, *site_id)?;
                                }
                            }
                            if let Some(enter_fn) =
                                mdef.states.get(sid as usize).and_then(|s| s.on_enter)
                            {
                                self.exec_frame(env, enter_fn, &[Val::Int(maddr as i64)])?;
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        dst,
                        machine_addr,
                        machine_id,
                        method,
                        args,
                    } => {
                        let maddr = cfg.addr_from_val(vals[*machine_addr as usize], 0)?;
                        let mdef = &program.machines[*machine_id as usize];
                        let cur_state = env.mem.read_byte(maddr + mdef.tag_offset as u64, 0)?;
                        let state_def =
                            mdef.states.get(cur_state as usize).ok_or_else(|| Trap {
                                code: PanicCode::InvalidTransition,
                                site_id: 0,
                                message: format!(
                                    "invalid state tag {cur_state} in machine `{}`",
                                    mdef.name
                                ),
                            })?;
                        if let Some(&handler_id) = state_def.methods.get(method) {
                            let mut call_args = Vec::with_capacity(args.len() + 1);
                            call_args.push(Val::Int(maddr as i64));
                            for a in args {
                                call_args.push(vals[*a as usize]);
                            }
                            let ret = self.exec_frame(env, handler_id, &call_args)?;
                            if let (Some(d), Some(rv)) = (dst, ret) {
                                vals[*d as usize] = rv;
                            }
                        }
                    }
                    IrInst::StateTag {
                        dst,
                        machine_addr,
                        machine_id,
                    } => {
                        let maddr = cfg.addr_from_val(vals[*machine_addr as usize], 0)?;
                        let mdef = &program.machines[*machine_id as usize];
                        vals[*dst as usize] =
                            Val::Int(env.mem.read_byte(maddr + mdef.tag_offset as u64, 0)? as i64);
                    }
                    IrInst::PoolAlloc {
                        dst,
                        pool_addr,
                        init_addr,
                        elem_size,
                        capacity,
                    } => {
                        let paddr = cfg.addr_from_val(vals[*pool_addr as usize], 0)?;
                        let iaddr = cfg.addr_from_val(vals[*init_addr as usize], 0)?;
                        let esz = *elem_size as usize;
                        let cap = *capacity as usize;
                        let bitmap_base = paddr + (esz * cap) as u64;
                        let mut found = 0xFFu8;
                        for idx in 0..cap {
                            let byte_addr = bitmap_base + (idx / 8) as u64;
                            let bit = 1u8 << (idx % 8);
                            let bm = env.mem.read_byte(byte_addr, 0)?;
                            if (bm & bit) == 0 {
                                env.mem.write_byte(byte_addr, bm | bit, 0)?;
                                let dst_elem = paddr + (idx * esz) as u64;
                                env.mem.copy_ascending(dst_elem, iaddr, esz, 0)?;
                                found = idx as u8;
                                break;
                            }
                        }
                        vals[*dst as usize] = Val::Int(found as i64);
                    }
                    IrInst::PoolFree {
                        pool_addr,
                        handle,
                        elem_size,
                        capacity,
                        site_id,
                    } => {
                        let paddr = cfg.addr_from_val(vals[*pool_addr as usize], *site_id)?;
                        let h = vals[*handle as usize].as_i64();
                        let cap = *capacity as i64;
                        let bitmap_base =
                            paddr + ((*elem_size as usize) * (*capacity as usize)) as u64;
                        if h < 0 || h >= cap {
                            if self.check_bounds {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: *site_id,
                                    message: format!("invalid pool handle {h} on free"),
                                });
                            }
                        } else {
                            let idx = h as usize;
                            let byte_addr = bitmap_base + (idx / 8) as u64;
                            let bit = 1u8 << (idx % 8);
                            let bm = env.mem.read_byte(byte_addr, *site_id)?;
                            if self.check_bounds && (bm & bit) == 0 {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: *site_id,
                                    message: format!("double-free of pool handle {h}"),
                                });
                            }
                            env.mem.write_byte(byte_addr, bm & !bit, *site_id)?;
                        }
                    }
                    IrInst::PoolElemAddr {
                        dst,
                        pool_addr,
                        handle,
                        elem_size,
                        capacity,
                        site_id,
                    } => {
                        let paddr = cfg.addr_from_val(vals[*pool_addr as usize], *site_id)?;
                        let h = vals[*handle as usize].as_i64();
                        let cap = *capacity as i64;
                        let bitmap_base =
                            paddr + ((*elem_size as usize) * (*capacity as usize)) as u64;
                        if h < 0 || h >= cap {
                            if self.check_bounds {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: *site_id,
                                    message: format!("pool handle {h} out of range 0..{cap}"),
                                });
                            }
                        } else {
                            let idx = h as usize;
                            let byte_addr = bitmap_base + (idx / 8) as u64;
                            let bit = 1u8 << (idx % 8);
                            let bm = env.mem.read_byte(byte_addr, *site_id)?;
                            if self.check_bounds && (bm & bit) == 0 {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: *site_id,
                                    message: format!("use-after-free on pool handle {h}"),
                                });
                            }
                            vals[*dst as usize] =
                                Val::Int((paddr + (idx * (*elem_size as usize)) as u64) as i64);
                        }
                    }
                    IrInst::Call {
                        dst,
                        func: callee,
                        args,
                        site_id,
                    } => {
                        let arg_vals: Vec<Val> = args.iter().map(|v| vals[*v as usize]).collect();
                        let override_site = if program.func(*callee).is_some_and(|f| f.track_caller)
                        {
                            self.caller_site_stack
                                .last()
                                .copied()
                                .flatten()
                                .or(*site_id)
                        } else {
                            None
                        };
                        self.caller_site_stack.push(override_site);
                        let res = self.exec_frame(env, *callee, &arg_vals);
                        self.caller_site_stack.pop();
                        let ret = res?;
                        if let (Some(d), Some(rv)) = (dst, ret) {
                            vals[*d as usize] = rv;
                        }
                    }
                    IrInst::CallIndirect {
                        dst,
                        addr,
                        args,
                        sig: _,
                    } => {
                        let target_addr = cfg.addr_from_val(vals[*addr as usize], 0)?;
                        match env.fn_table.resolve(target_addr) {
                            Some(IrFnTarget::Fn(fid)) => {
                                let arg_vals: Vec<Val> =
                                    args.iter().map(|&(v, _)| vals[v as usize]).collect();
                                let ret = self.exec_frame(env, fid, &arg_vals)?;
                                if let (Some(d), Some(rv)) = (dst, ret) {
                                    vals[*d as usize] = rv;
                                }
                            }
                            Some(IrFnTarget::Extern(eid)) => {
                                if let Some(fid) =
                                    env.extern_targets.get(eid as usize).copied().flatten()
                                {
                                    let arg_vals: Vec<Val> =
                                        args.iter().map(|&(v, _)| vals[v as usize]).collect();
                                    let ret = self.exec_frame(env, fid, &arg_vals)?;
                                    if let (Some(d), Some(rv)) = (dst, ret) {
                                        vals[*d as usize] = rv;
                                    }
                                } else if self.strict_externs {
                                    let name = program
                                        .externs
                                        .get(eid as usize)
                                        .map(|ef| ef.name.as_str())
                                        .unwrap_or("?");
                                    return Err(Trap {
                                        code: PanicCode::AssertionFailed,
                                        site_id: 0,
                                        message: format!("unmocked extern `{name}`"),
                                    });
                                } else if let Some(d) = dst {
                                    vals[*d as usize] = Val::Int(0);
                                }
                            }
                            None => {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: 0,
                                    message: format!(
                                        "invalid indirect call target 0x{target_addr:X}"
                                    ),
                                });
                            }
                        }
                    }
                    IrInst::ExternCall {
                        dst,
                        extern_fn,
                        args,
                    } => {
                        if let Some(fid) = env
                            .extern_targets
                            .get(*extern_fn as usize)
                            .copied()
                            .flatten()
                        {
                            let arg_vals: Vec<Val> =
                                args.iter().map(|v| vals[*v as usize]).collect();
                            let ret = self.exec_frame(env, fid, &arg_vals)?;
                            if let (Some(d), Some(rv)) = (dst, ret) {
                                vals[*d as usize] = rv;
                            }
                        } else if self.strict_externs {
                            let name = program
                                .externs
                                .get(*extern_fn as usize)
                                .map(|ef| ef.name.as_str())
                                .unwrap_or("?");
                            return Err(Trap {
                                code: PanicCode::AssertionFailed,
                                site_id: 0,
                                message: format!("unmocked extern `{name}`"),
                            });
                        } else if let Some(d) = dst {
                            vals[*d as usize] = Val::Int(0);
                        }
                    }
                    IrInst::PortOut { port, val } => {
                        let p = (vals[*port as usize].as_i64() & 0xFF) as u8;
                        let v = (vals[*val as usize].as_i64() & 0xFF) as u8;
                        self.port_out_log.push((p, v));
                    }
                    IrInst::PortIn { dst, port } => {
                        let p = (vals[*port as usize].as_i64() & 0xFF) as u8;
                        vals[*dst as usize] =
                            Val::Int(*self.port_in_values.get(&p).unwrap_or(&0) as i64);
                    }
                    IrInst::PortBitOut { port, bit, val } => {
                        let p = (vals[*port as usize].as_i64() & 0xFF) as u8;
                        let b = (vals[*bit as usize].as_i64() & 0x07) as u8;
                        let cur = *self.port_in_values.get(&p).unwrap_or(&0);
                        let next = if vals[*val as usize].as_i64() != 0 {
                            cur | (1u8 << b)
                        } else {
                            cur & !(1u8 << b)
                        };
                        self.port_in_values.insert(p, next);
                        self.port_out_log.push((p, next));
                    }
                    IrInst::PortBitIn { dst, port, bit } => {
                        let p = (vals[*port as usize].as_i64() & 0xFF) as u8;
                        let b = (vals[*bit as usize].as_i64() & 0x07) as u8;
                        let cur = *self.port_in_values.get(&p).unwrap_or(&0);
                        vals[*dst as usize] = Val::Int(((cur >> b) & 1) as i64);
                    }
                    IrInst::Assert { cond, site_id, .. } => {
                        if vals[*cond as usize].as_i64() == 0 {
                            let effective = self
                                .caller_site_stack
                                .last()
                                .copied()
                                .flatten()
                                .unwrap_or(*site_id);
                            return Err(Trap {
                                code: PanicCode::AssertionFailed,
                                site_id: effective,
                                message: "assertion failed".into(),
                            });
                        }
                    }
                    IrInst::InlineAsm(_)
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. }
                    | IrInst::CriticalEnter
                    | IrInst::CriticalExit
                    | IrInst::DelayCycles { .. } => {}
                    IrInst::QueuePush {
                        dst,
                        queue_addr,
                        val,
                        elem_ty,
                        capacity,
                    } => {
                        let qaddr = cfg.addr_from_val(vals[*queue_addr as usize], 0)?;
                        let esz = program.type_size_u32(elem_ty) as usize;
                        let cap = *capacity as usize;
                        let mask = (cap - 1) as u8;
                        let head_off = qaddr + (esz * cap) as u64;
                        let tail_off = head_off + 1;
                        let head = env.mem.read_byte(head_off, 0)?;
                        let tail = env.mem.read_byte(tail_off, 0)?;
                        let next_tail = tail.wrapping_add(1) & mask;
                        if next_tail == head {
                            vals[*dst as usize] = Val::Int(0);
                        } else {
                            let slot_addr = qaddr + ((tail as usize) * esz) as u64;
                            if elem_ty.is_scalar() {
                                env.mem
                                    .write_val(slot_addr, elem_ty, vals[*val as usize], 0)?;
                            } else {
                                let src_addr = cfg.addr_from_val(vals[*val as usize], 0)?;
                                env.mem.copy_ascending(slot_addr, src_addr, esz, 0)?;
                            }
                            env.mem.write_byte(tail_off, next_tail, 0)?;
                            vals[*dst as usize] = Val::Int(1);
                        }
                    }
                    IrInst::QueuePop {
                        dst,
                        queue_addr,
                        out_addr,
                        elem_size,
                        capacity,
                    } => {
                        let qaddr = cfg.addr_from_val(vals[*queue_addr as usize], 0)?;
                        let oaddr = cfg.addr_from_val(vals[*out_addr as usize], 0)?;
                        let esz = *elem_size as usize;
                        let cap = *capacity as usize;
                        let mask = (cap - 1) as u8;
                        let head_off = qaddr + (esz * cap) as u64;
                        let tail_off = head_off + 1;
                        let head = env.mem.read_byte(head_off, 0)?;
                        let tail = env.mem.read_byte(tail_off, 0)?;
                        if head == tail {
                            vals[*dst as usize] = Val::Int(0);
                        } else {
                            let slot_addr = qaddr + ((head as usize) * esz) as u64;
                            env.mem.copy_ascending(oaddr, slot_addr, esz, 0)?;
                            env.mem
                                .write_byte(head_off, head.wrapping_add(1) & mask, 0)?;
                            vals[*dst as usize] = Val::Int(1);
                        }
                    }
                    IrInst::QueueIsEmpty {
                        dst,
                        queue_addr,
                        elem_size,
                        capacity,
                    } => {
                        let qaddr = cfg.addr_from_val(vals[*queue_addr as usize], 0)?;
                        let head_off =
                            qaddr + ((*elem_size as usize) * (*capacity as usize)) as u64;
                        let head = env.mem.read_byte(head_off, 0)?;
                        let tail = env.mem.read_byte(head_off + 1, 0)?;
                        vals[*dst as usize] = Val::Int(i64::from(head == tail));
                    }
                    IrInst::QueueLen {
                        dst,
                        queue_addr,
                        elem_size,
                        capacity,
                    } => {
                        let qaddr = cfg.addr_from_val(vals[*queue_addr as usize], 0)?;
                        let cap = *capacity as usize;
                        let head_off = qaddr + ((*elem_size as usize) * cap) as u64;
                        let head = env.mem.read_byte(head_off, 0)?;
                        let tail = env.mem.read_byte(head_off + 1, 0)?;
                        vals[*dst as usize] =
                            Val::Int((tail.wrapping_sub(head) & ((cap - 1) as u8)) as i64);
                    }
                    IrInst::Panic { code, site_id } => {
                        let effective = self
                            .caller_site_stack
                            .last()
                            .copied()
                            .flatten()
                            .unwrap_or(*site_id);
                        return Err(Trap {
                            code: *code,
                            site_id: effective,
                            message: format!("explicit panic `{code:?}`"),
                        });
                    }
                    IrInst::Phi { .. } => {
                        return Err(Trap {
                            code: PanicCode::AssertionFailed,
                            site_id: 0,
                            message: "non-leading phi instruction in basic block".into(),
                        });
                    }
                }
            }

            match &bb.term {
                Terminator::Return(v) => break Ok(v.map(|id| vals[id as usize])),
                Terminator::Goto(next) => {
                    prev_bb = Some(cur_bb);
                    cur_bb = *next;
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    prev_bb = Some(cur_bb);
                    cur_bb = if vals[*cond as usize].as_i64() != 0 {
                        *then_bb
                    } else {
                        *else_bb
                    };
                }
                Terminator::Switch(sw) => {
                    let discr = vals[sw.discr as usize].as_i64();
                    let next = sw
                        .cases
                        .iter()
                        .find_map(|&(c, tgt)| (c == discr).then_some(tgt))
                        .unwrap_or(sw.default_bb);
                    prev_bb = Some(cur_bb);
                    cur_bb = next;
                }
                Terminator::Unreachable => break Ok(None),
            }
        }
    }

    fn eval_binop(
        &self,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        a: i64,
        b: i64,
        site_id: u16,
    ) -> Result<i64, Trap> {
        // Comparisons
        match op {
            IrBinOp::Eq => return Ok(i64::from(a == b)),
            IrBinOp::Ne => return Ok(i64::from(a != b)),
            IrBinOp::Lt => return Ok(i64::from(a < b)),
            IrBinOp::Le => return Ok(i64::from(a <= b)),
            IrBinOp::Gt => return Ok(i64::from(a > b)),
            IrBinOp::Ge => return Ok(i64::from(a >= b)),
            _ => {}
        }

        let (it, frac_bits) = match ty {
            IrType::Int(it) => (*it, 0u8),
            IrType::Enum { repr, .. } => (*repr, 0u8),
            IrType::Fixed { base, frac_bits } => (*base, *frac_bits),
            IrType::Bool => (IntType::U8, 0),
            _ => (IntType::I16, 0),
        };

        let raw: i128 = match op {
            IrBinOp::Add => (a as i128) + (b as i128),
            IrBinOp::Sub => (a as i128) - (b as i128),
            IrBinOp::Mul => ((a as i128) * (b as i128)) >> frac_bits,
            IrBinOp::MulFixedTrunc => {
                let p = (a as i128) * (b as i128);
                if p < 0 {
                    -((-p) >> frac_bits)
                } else {
                    p >> frac_bits
                }
            }
            IrBinOp::Div => {
                if b == 0 {
                    return Err(Trap {
                        code: PanicCode::DivByZero,
                        site_id,
                        message: "division by zero".into(),
                    });
                }
                ((a as i128) << frac_bits) / (b as i128)
            }
            IrBinOp::Rem => {
                if b == 0 {
                    return Err(Trap {
                        code: PanicCode::DivByZero,
                        site_id,
                        message: "remainder by zero".into(),
                    });
                }
                (a as i128) % (b as i128)
            }
            IrBinOp::BitAnd => return Ok(truncate_int(a & b, it)),
            IrBinOp::BitOr => return Ok(truncate_int(a | b, it)),
            IrBinOp::BitXor => return Ok(truncate_int(a ^ b, it)),
            IrBinOp::Shl => {
                if self.check_overflow && (b < 0 || b >= it.bit_width() as i64) {
                    return Err(Trap {
                        code: PanicCode::Overflow,
                        site_id,
                        message: format!("shift left by {b} overflows `{it}`"),
                    });
                }
                return Ok(truncate_int(a << (b & 31), it));
            }
            IrBinOp::Shr => {
                if self.check_overflow && (b < 0 || b >= it.bit_width() as i64) {
                    return Err(Trap {
                        code: PanicCode::Overflow,
                        site_id,
                        message: format!("shift right by {b} overflows `{it}`"),
                    });
                }
                return Ok(truncate_int(a >> (b & 31), it));
            }
            IrBinOp::RotL => {
                return Ok(truncate_int(aun_ir::rotate::eval_rotl(it, a, b), it));
            }
            _ => unreachable!(),
        };

        self.apply_arith_range_i128(raw, it, mode, site_id)
    }

    fn apply_arith_range(
        &self,
        val: i64,
        it: IntType,
        mode: ArithMode,
        site_id: u16,
    ) -> Result<i64, Trap> {
        self.apply_arith_range_i128(val as i128, it, mode, site_id)
    }

    fn apply_arith_range_i128(
        &self,
        val: i128,
        it: IntType,
        mode: ArithMode,
        site_id: u16,
    ) -> Result<i64, Trap> {
        let min = it.min_i64() as i128;
        let max = it.max_i64() as i128;
        match mode {
            ArithMode::Saturating => Ok(val.clamp(min, max) as i64),
            ArithMode::Wrapping => Ok(truncate_int(val as i64, it)),
            ArithMode::Checked => {
                if self.check_overflow && (val < min || val > max) {
                    return Err(Trap {
                        code: PanicCode::Overflow,
                        site_id,
                        message: format!("arithmetic overflow: {val} out of range for `{it}`"),
                    });
                }
                Ok(truncate_int(val as i64, it))
            }
        }
    }
}

fn matches_sym_suffix(candidate: &str, sym: &str) -> bool {
    candidate == sym
        || candidate.ends_with(&format!("::{sym}"))
        || candidate.ends_with(&format!("__{sym}"))
}

fn resolve_extern_fn(program: &IrProgram, ef: &IrExternFn) -> Option<u32> {
    if let Some(f) = program
        .functions
        .iter()
        .find(|f| f.mock_target.as_deref() == Some(ef.name.as_str()))
    {
        return Some(f.id);
    }
    if let Some(f) = program.functions.iter().find(|f| f.name == ef.name) {
        return Some(f.id);
    }
    if let Some(f) = program
        .functions
        .iter()
        .find(|f| matches_sym_suffix(&f.name, &ef.name))
    {
        return Some(f.id);
    }
    if let Some(stripped) = ef.name.strip_prefix('_') {
        if let Some(f) = program
            .functions
            .iter()
            .find(|f| f.is_pub && f.name == stripped)
        {
            return Some(f.id);
        }
        if let Some(f) = program
            .functions
            .iter()
            .find(|f| f.is_pub && matches_sym_suffix(&f.name, stripped))
        {
            return Some(f.id);
        }
    }
    None
}

fn resolve_extern_global(program: &IrProgram, g: &IrGlobal) -> Option<usize> {
    if let Some(idx) = program
        .globals
        .iter()
        .position(|def| !def.is_extern && def.name == g.name)
    {
        return Some(idx);
    }
    if let Some(idx) = program
        .globals
        .iter()
        .position(|def| !def.is_extern && matches_sym_suffix(&def.name, &g.name))
    {
        return Some(idx);
    }
    if let Some(stripped) = g.name.strip_prefix('_') {
        if let Some(idx) = program
            .globals
            .iter()
            .position(|def| !def.is_extern && def.name == stripped)
        {
            return Some(idx);
        }
        if let Some(idx) = program
            .globals
            .iter()
            .position(|def| !def.is_extern && matches_sym_suffix(&def.name, stripped))
        {
            return Some(idx);
        }
    }
    None
}

fn truncate_int(val: i64, it: IntType) -> i64 {
    match it {
        IntType::U8 => (val as u8) as i64,
        IntType::I8 => (val as i8) as i64,
        IntType::U16 => (val as u16) as i64,
        IntType::I16 => (val as i16) as i64,
        IntType::U32 => (val as u32) as i64,
        IntType::I32 => (val as i32) as i64,
    }
}

fn eval_cast(val: i64, from_ty: &IrType, to_ty: &IrType, cfg: TargetMemConfig) -> i64 {
    match (from_ty, to_ty) {
        (IrType::Int(_), IrType::Fixed { base, frac_bits }) => {
            truncate_int(val << *frac_bits, *base)
        }
        (IrType::Fixed { frac_bits, .. }, IrType::Int(to_int)) => {
            truncate_int(val >> *frac_bits, *to_int)
        }
        (
            IrType::Fixed { frac_bits: f1, .. },
            IrType::Fixed {
                base: b2,
                frac_bits: f2,
            },
        ) => {
            let shifted = if f2 >= f1 {
                val << (f2 - f1)
            } else {
                val >> (f1 - f2)
            };
            truncate_int(shifted, *b2)
        }
        (_, IrType::Int(to_int)) | (_, IrType::Enum { repr: to_int, .. }) => {
            truncate_int(val, *to_int)
        }
        (_, IrType::Bool) => i64::from(val != 0),
        (_, IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_)) => {
            cfg.mask_ptr(val as u64) as i64
        }
        _ => val,
    }
}

#[cfg(test)]
mod tests;
