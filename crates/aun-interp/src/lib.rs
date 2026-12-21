//! Host IR interpreter (`aun-interp`) for `aun test`.

use aun_ir::*;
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

fn alloc_low(
    cursor: &mut usize,
    fixed_ranges: &[(usize, usize)],
    size: usize,
    align: usize,
) -> usize {
    let align = align.max(1);
    let sz = size.max(1);
    let mut cand = (*cursor).div_ceil(align) * align;
    loop {
        let end = cand + sz;
        if let Some(&(_, fend)) = fixed_ranges.iter().find(|&&(fs, fe)| cand < fe && end > fs) {
            cand = fend.div_ceil(align) * align;
        } else {
            *cursor = end;
            return cand;
        }
    }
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
    frame_cursor: usize,
    fixed_ranges: Vec<(usize, usize)>,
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
        let mut mem = Vec::new();
        let mut global_addrs = vec![0u32; program.globals.len()];
        let mut fixed_ranges: Vec<(usize, usize)> = Vec::new();

        // 1. Place fixed_addr globals first and record their occupied ranges so low-RAM
        //    allocations skip over them instead of being pushed past 0xFFFF (#157).
        for (gid, g) in program.globals.iter().enumerate() {
            let sz = program.type_size(&g.ty) as usize;
            if let Some(fa) = g.fixed_addr {
                let start = fa as usize;
                let end = start + sz.max(1);
                if mem.len() < end {
                    mem.resize(end, 0);
                }
                if g.init.len() == sz {
                    mem[start..start + sz].copy_from_slice(&g.init);
                }
                global_addrs[gid] = fa;
                fixed_ranges.push((start, end));
            }
        }

        // Low allocation cursor (start at 0x0010 to avoid null-like 0x0000).
        let mut alloc_cursor: usize = 0x0010;

        // 2. Overlay mutually exclusive sibling state_buffers per machine so multi-stage
        //    state buffers don't exhaust the 64 KB address space (#157).
        for (mid, mdef) in program.machines.iter().enumerate() {
            let mut by_state: HashMap<u8, Vec<usize>> = HashMap::new();
            let mut max_align = 1usize;
            for (gid, g) in program.globals.iter().enumerate() {
                if g.fixed_addr.is_none()
                    && g.owner_state == Some((mid as u32, g.owner_state.map_or(0, |x| x.1)))
                {
                    let (_, sid) = g.owner_state.unwrap();
                    by_state.entry(sid).or_default().push(gid);
                    max_align = max_align.max(g.align.max(1) as usize);
                }
            }
            if by_state.is_empty() {
                continue;
            }
            let mut rel_offs: HashMap<usize, usize> = HashMap::new();
            fn layout_state_tree(
                program: &IrProgram,
                mdef: &MachineDef,
                sid: u8,
                base_off: usize,
                by_state: &HashMap<u8, Vec<usize>>,
                rel_offs: &mut HashMap<usize, usize>,
            ) -> usize {
                let mut cur = base_off;
                if let Some(gids) = by_state.get(&sid) {
                    for &gid in gids {
                        let g = &program.globals[gid];
                        let align = g.align.max(1) as usize;
                        cur = cur.div_ceil(align) * align;
                        rel_offs.insert(gid, cur);
                        cur += (program.type_size(&g.ty) as usize).max(1);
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
            let mut total_size = 0usize;
            for st in &mdef.states {
                if st.parent.is_none() {
                    let branch_end =
                        layout_state_tree(program, mdef, st.id, 0, &by_state, &mut rel_offs);
                    total_size = total_size.max(branch_end);
                }
            }
            if total_size > 0 {
                let base = alloc_low(&mut alloc_cursor, &fixed_ranges, total_size, max_align);
                let end = base + total_size;
                if end > 0x1_0000 {
                    return Err(Trap {
                        code: PanicCode::Bounds,
                        site_id: 0,
                        message: format!(
                            "interpreter address space exhausted placing state buffers at 0x{base:X}..0x{end:X}"
                        ),
                    });
                }
                if mem.len() < end {
                    mem.resize(end, 0);
                }
                for (gid, rel) in rel_offs {
                    global_addrs[gid] = (base + rel) as u32;
                }
            }
        }

        // 3. Place remaining non-fixed globals in low RAM skipping fixed_addr ranges.
        for (gid, g) in program.globals.iter().enumerate() {
            if g.fixed_addr.is_some() || g.owner_state.is_some() {
                continue;
            }
            let sz = program.type_size(&g.ty) as usize;
            let align = g.align.max(1) as usize;
            let addr = alloc_low(&mut alloc_cursor, &fixed_ranges, sz.max(1), align);
            let end = addr + sz.max(1);
            if end > 0x1_0000 {
                return Err(Trap {
                    code: PanicCode::Bounds,
                    site_id: 0,
                    message: format!(
                        "interpreter address space exhausted placing global `{}` at 0x{addr:X}..0x{end:X}",
                        g.name
                    ),
                });
            }
            if mem.len() < end {
                mem.resize(end, 0);
            }
            if g.init.len() == sz {
                mem[addr..addr + sz].copy_from_slice(&g.init);
            }
            global_addrs[gid] = addr as u32;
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
        self.exec_frame(
            program,
            &mut mem,
            &global_addrs,
            &extern_targets,
            func_id,
            args,
        )
    }

    fn exec_frame(
        &mut self,
        program: &IrProgram,
        mem: &mut Vec<u8>,
        global_addrs: &[u32],
        extern_targets: &[Option<u32>],
        func_id: u32,
        args: &[i64],
    ) -> Result<Option<i64>, Trap> {
        let depth_entry = self.active_call_depth.entry(func_id).or_insert(0);
        *depth_entry += 1;
        let cur_depth = *depth_entry;
        if cur_depth >= 2 {
            let name = &program.functions[func_id as usize].name;
            let peak = self
                .observed_max_recursion_depth
                .entry(name.clone())
                .or_insert(0);
            if cur_depth > *peak {
                *peak = cur_depth;
            }
        }
        let saved_cursor = self.frame_cursor;
        let res = self.exec_frame_inner(program, mem, global_addrs, extern_targets, func_id, args);
        self.frame_cursor = saved_cursor;
        if let Some(d) = self.active_call_depth.get_mut(&func_id) {
            *d = d.saturating_sub(1);
        }
        res
    }

    fn exec_frame_inner(
        &mut self,
        program: &IrProgram,
        mem: &mut Vec<u8>,
        global_addrs: &[u32],
        extern_targets: &[Option<u32>],
        func_id: u32,
        args: &[i64],
    ) -> Result<Option<i64>, Trap> {
        let func = &program.functions[func_id as usize];
        let mut slot_addrs = Vec::with_capacity(func.locals.len());
        for slot in &func.locals {
            let sz = (program.type_size(&slot.ty) as usize).max(1);
            let addr = alloc_low(&mut self.frame_cursor, &self.fixed_ranges, sz, 1);
            let end = addr + sz;
            if end > 0x1_0000 {
                return Err(Trap {
                    code: PanicCode::Bounds,
                    site_id: 0,
                    message: format!(
                        "interpreter address space exhausted placing local `{}` in `{}` at 0x{addr:X}..0x{end:X}",
                        slot.name, func.name
                    ),
                });
            }
            if mem.len() < end {
                mem.resize(end, 0);
            } else {
                mem[addr..end].fill(0);
            }
            slot_addrs.push(addr as u32);
        }

        // Write arguments into parameter slots
        for (i, &arg_val) in args.iter().enumerate() {
            if let Some(slot) = func.locals.get(i) {
                write_scalar(mem, slot_addrs[i], &slot.ty, arg_val);
            }
        }

        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut vals: Vec<i64> = vec![0; func.next_val as usize];
        let mut cur_bb: BlockId = 0;
        let mut prev_bb: Option<BlockId> = None;

        loop {
            let bb = &func.blocks[bb_map[&cur_bb]];

            // Evaluate all leading Phi nodes simultaneously using values from
            // before block entry.
            let mut phi_updates: Vec<(ValueId, i64)> = Vec::new();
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

            for (inst_off, inst) in bb.insts[inst_start..].iter().enumerate() {
                let inst_idx = inst_start + inst_off;
                match inst {
                    IrInst::BcdCompare {
                        dst,
                        lhs,
                        rhs,
                        digits,
                        op,
                    } => {
                        let n = usize::from(*digits).div_ceil(2);
                        let l = vals[*lhs as usize] as usize;
                        let r = vals[*rhs as usize] as usize;
                        let ord = mem[l..l + n].iter().rev().cmp(mem[r..r + n].iter().rev());
                        vals[*dst as usize] = i64::from(match op {
                            IrBinOp::Eq => ord.is_eq(),
                            IrBinOp::Ne => !ord.is_eq(),
                            IrBinOp::Lt => ord.is_lt(),
                            IrBinOp::Le => !ord.is_gt(),
                            IrBinOp::Gt => ord.is_gt(),
                            _ => !ord.is_lt(),
                        });
                    }
                    IrInst::BcdRight {
                        out,
                        val,
                        digits,
                        amount,
                    } => {
                        let src = vals[*val as usize] as usize;
                        let dst = vals[*out as usize] as usize;
                        let n = usize::from(*digits).div_ceil(2);
                        let bytes = mem[src..src + n].to_vec();
                        for i in 0..n {
                            let offset = i + usize::from(*amount) / 2;
                            mem[dst + i] = if *amount >= *digits {
                                0
                            } else if amount % 2 == 0 {
                                bytes.get(offset).copied().unwrap_or(0)
                            } else {
                                (bytes.get(offset).copied().unwrap_or(0) >> 4)
                                    | (bytes.get(offset + 1).copied().unwrap_or(0) << 4)
                            };
                        }
                    }
                    IrInst::BcdFromInt {
                        out,
                        val,
                        int,
                        digits,
                    } => {
                        let v = vals[*val as usize];
                        let v = match int {
                            IntType::I8 => v as i8 as i64,
                            IntType::U8 => v as u8 as i64,
                            IntType::I16 => v as i16 as i64,
                            IntType::U16 => v as u16 as i64,
                            IntType::I32 => v as i32 as i64,
                            IntType::U32 => v as u32 as i64,
                        };
                        let bytes = aun_ir::bcd::pack(v, *digits);
                        let addr = vals[*out as usize] as usize;
                        mem[addr..addr + bytes.len()].copy_from_slice(&bytes);
                    }
                    IrInst::BcdChain {
                        dst,
                        out,
                        lhs,
                        rhs,
                        digits,
                        subtract,
                    } => {
                        let (o, l, r) = (
                            vals[*out as usize] as usize,
                            vals[*lhs as usize] as usize,
                            vals[*rhs as usize] as usize,
                        );
                        let mut carry = 0u8;
                        for i in 0..usize::from(*digits).div_ceil(2) {
                            let value = aun_ir::bcd::byte_arithmetic(
                                mem[l + i],
                                mem[r + i],
                                carry,
                                *subtract,
                            )
                            .ok_or_else(|| Trap {
                                code: PanicCode::InvalidBcd,
                                site_id: 0,
                                message: "invalid decimal byte in chain".into(),
                            })?;
                            let byte = value as u8;
                            carry = (value >> 8) as u8;
                            if *digits % 2 == 1 && i == usize::from(*digits) / 2 {
                                carry = u8::from(carry != 0 || byte & 0xf0 != 0);
                                mem[o + i] = byte & 15;
                            } else {
                                mem[o + i] = byte;
                            }
                        }
                        vals[*dst as usize] = i64::from(carry);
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
                        let (o, l) = (vals[*out as usize] as usize, vals[*lhs as usize] as usize);
                        let mut carry = 0u8;
                        for i in 0..usize::from(*digits).div_ceil(2) {
                            let r_byte = if i == 0 { *imm0 } else { 0 };
                            let value =
                                aun_ir::bcd::byte_arithmetic(mem[l + i], r_byte, carry, *subtract)
                                    .ok_or_else(|| Trap {
                                        code: PanicCode::InvalidBcd,
                                        site_id: 0,
                                        message: "invalid decimal byte in constant chain".into(),
                                    })?;
                            let byte = value as u8;
                            carry = (value >> 8) as u8;
                            if *digits % 2 == 1 && i == usize::from(*digits) / 2 {
                                carry = u8::from(carry != 0 || byte & 0xf0 != 0);
                                mem[o + i] = byte & 15;
                            } else {
                                mem[o + i] = byte;
                            }
                        }
                        if let Some(d) = dst {
                            vals[*d as usize] = i64::from(carry);
                        }
                    }
                    IrInst::BcdByte {
                        dst,
                        lhs,
                        rhs,
                        carry,
                        subtract,
                    } => {
                        vals[*dst as usize] = aun_ir::bcd::byte_arithmetic(
                            vals[*lhs as usize] as u8,
                            vals[*rhs as usize] as u8,
                            vals[*carry as usize] as u8,
                            *subtract,
                        )
                        .ok_or_else(|| Trap {
                            code: PanicCode::InvalidBcd,
                            site_id: 0,
                            message: "invalid decimal byte".into(),
                        })? as i64;
                    }
                    IrInst::BcdShiftByte {
                        dst,
                        addr,
                        carry,
                        left,
                    } => {
                        let a = vals[*addr as usize] as usize;
                        let c = vals[*carry as usize] as u8 & 15;
                        let byte = mem[a];
                        vals[*dst as usize] = if *left {
                            i64::from(byte >> 4)
                        } else {
                            i64::from(byte & 15)
                        };
                        mem[a] = if *left {
                            (byte << 4) | c
                        } else {
                            (c << 4) | (byte >> 4)
                        };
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
                        if enabled && vals[*cond as usize] == 0 {
                            return Err(Trap {
                                code: *code,
                                site_id: vals[*site as usize] as u16,
                                message: format!("runtime check failed: {code:?}"),
                            });
                        }
                    }
                    IrInst::ConstInt { dst, val, .. } => vals[*dst as usize] = *val,
                    IrInst::ConstBool { dst, val } => {
                        vals[*dst as usize] = if *val { 1 } else { 0 };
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
                        let res = self.eval_binop(*op, *mode, ty, a, b, *site_id)?;
                        vals[*dst as usize] = res;
                    }
                    IrInst::UnOp {
                        dst,
                        op,
                        mode,
                        ty,
                        val,
                        site_id,
                    } => {
                        let v = vals[*val as usize];
                        let res = match op {
                            IrUnOp::Not => match ty {
                                IrType::Bool => {
                                    if v == 0 {
                                        1
                                    } else {
                                        0
                                    }
                                }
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
                        vals[*dst as usize] = res;
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        let v = vals[*val as usize];
                        vals[*dst as usize] = eval_cast(v, from_ty, to_ty);
                    }
                    IrInst::FixedInt {
                        dst,
                        val,
                        base,
                        frac_bits,
                    } => {
                        let v = vals[*val as usize];
                        vals[*dst as usize] = truncate_int(v >> *frac_bits, *base);
                    }
                    IrInst::LoadLocal { dst, slot, ty } => {
                        vals[*dst as usize] = read_scalar(mem, slot_addrs[*slot as usize], ty);
                    }
                    IrInst::StoreLocal { slot, val, ty } => {
                        write_scalar(mem, slot_addrs[*slot as usize], ty, vals[*val as usize]);
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        vals[*dst as usize] = slot_addrs[*slot as usize] as i64;
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        vals[*dst as usize] = global_addrs[*global as usize] as i64;
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        vals[*dst as usize] = vals[*base as usize] + (*byte_offset as i64);
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        len,
                        site_id,
                    } => {
                        let idx = vals[*index as usize];
                        if self.check_bounds && *len > 0 && (idx < 0 || idx >= *len as i64) {
                            return Err(Trap {
                                code: PanicCode::Bounds,
                                site_id: *site_id,
                                message: format!("index {idx} out of bounds for length {len}"),
                            });
                        }
                        vals[*dst as usize] = vals[*base as usize] + idx * (*elem_size as i64);
                    }
                    IrInst::LoadPtr { dst, addr, ty, .. } => {
                        vals[*dst as usize] = read_scalar(mem, vals[*addr as usize] as u32, ty);
                    }
                    IrInst::StorePtr { addr, val, ty, .. } => {
                        write_scalar(mem, vals[*addr as usize] as u32, ty, vals[*val as usize]);
                    }
                    IrInst::MemSet { dst_addr, val, len } => {
                        let dst = vals[*dst_addr as usize] as usize;
                        let byte = (vals[*val as usize] & 0xFF) as u8;
                        for i in 0..(*len as usize) {
                            mem[dst + i] = byte;
                        }
                    }
                    IrInst::MemCopy {
                        dst_addr,
                        src_addr,
                        len,
                    } => {
                        let dst = vals[*dst_addr as usize] as usize;
                        let src = vals[*src_addr as usize] as usize;
                        // Ascending byte-by-byte copy matches Z80 `ldir` (including overlapping fill).
                        for i in 0..(*len as usize) {
                            mem[dst + i] = mem[src + i];
                        }
                    }
                    IrInst::MemFill {
                        dst_addr,
                        elem_size,
                        count,
                    } => {
                        let dst = vals[*dst_addr as usize] as usize;
                        let es = *elem_size as usize;
                        let n = *count as usize;
                        for i in 1..n {
                            let off = dst + i * es;
                            for b in 0..es {
                                mem[off + b] = mem[dst + b];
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
                        vals[*dst as usize] = if vals[*cond as usize] != 0 {
                            vals[*true_val as usize]
                        } else {
                            vals[*false_val as usize]
                        };
                    }
                    IrInst::MakeSlice { dst, ptr, len, .. } => {
                        let p = (vals[*ptr as usize] as u64) & 0xFFFF;
                        let l = (vals[*len as usize] as u64) & 0xFFFF;
                        vals[*dst as usize] = (p | (l << 16)) as i64;
                    }
                    IrInst::SlicePtr { dst, slice, .. } => {
                        vals[*dst as usize] = ((vals[*slice as usize] as u64) & 0xFFFF) as i64;
                    }
                    IrInst::SliceLen { dst, slice } => {
                        vals[*dst as usize] =
                            (((vals[*slice as usize] as u64) >> 16) & 0xFFFF) as i64;
                    }
                    IrInst::AddrFn { dst, target } => {
                        let ptr = match target {
                            IrFnTarget::Fn(fid) => {
                                0x1000u16.wrapping_add((*fid as u16).wrapping_mul(4))
                            }
                            IrFnTarget::Extern(eid) => {
                                0x9000u16.wrapping_add((*eid as u16).wrapping_mul(4))
                            }
                        };
                        vals[*dst as usize] = ptr as i64;
                    }
                    IrInst::StateTransition {
                        machine_addr,
                        machine_id,
                        from_state,
                        to_state,
                        field_vals,
                        site_id,
                    } => {
                        let maddr = vals[*machine_addr as usize] as u32;
                        let mdef = &program.machines[*machine_id as usize];
                        let tag_addr = maddr + mdef.tag_offset as u32;
                        let cur_state = mem[tag_addr as usize];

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
                            Scalar { rel_off: u16, ty: IrType, val: i64 },
                            Bytes { rel_off: u16, bytes: Vec<u8> },
                        }
                        let staged: Vec<StagedField> = field_vals
                            .iter()
                            .map(|(off, vid, ty)| {
                                if ty.is_scalar() {
                                    StagedField::Scalar {
                                        rel_off: *off,
                                        ty: ty.clone(),
                                        val: vals[*vid as usize],
                                    }
                                } else {
                                    let fsz = program.type_size(ty) as usize;
                                    let src = vals[*vid as usize] as usize;
                                    let end = src + fsz;
                                    let bytes = if end <= mem.len() {
                                        mem[src..end].to_vec()
                                    } else {
                                        vec![0u8; fsz]
                                    };
                                    StagedField::Bytes {
                                        rel_off: *off,
                                        bytes,
                                    }
                                }
                            })
                            .collect();

                        // 1. Compute LCA and run on_exit hooks bottom-up (from current leaf up to LCA)
                        let lca = mdef.lca(cur_state, *to_state);
                        let exit_chain: Vec<u8> = mdef
                            .ancestors(cur_state)
                            .into_iter()
                            .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                            .rev()
                            .collect();
                        for sid in exit_chain {
                            if let Some(exit_fn) =
                                mdef.states.get(sid as usize).and_then(|s| s.on_exit)
                            {
                                self.exec_frame(
                                    program,
                                    mem,
                                    global_addrs,
                                    extern_targets,
                                    exit_fn,
                                    &[maddr as i64],
                                )?;
                            }
                        }

                        // 2. Write target state fields into overlaid payload region
                        let payload_base = maddr + mdef.payload_offset as u32;
                        for field in staged {
                            match field {
                                StagedField::Scalar { rel_off, ty, val } => {
                                    write_scalar(mem, payload_base + rel_off as u32, &ty, val);
                                }
                                StagedField::Bytes { rel_off, bytes } => {
                                    let dst = (payload_base + rel_off as u32) as usize;
                                    if mem.len() < dst + bytes.len() {
                                        mem.resize(dst + bytes.len(), 0);
                                    }
                                    mem[dst..dst + bytes.len()].copy_from_slice(&bytes);
                                }
                            }
                        }

                        // 3. Update state tag
                        mem[tag_addr as usize] = *to_state;
                        mem[tag_addr as usize + 1] = 0;

                        let cur_name = mdef
                            .states
                            .get(cur_state as usize)
                            .map(|s| s.name.as_str())
                            .unwrap_or("?");
                        let to_name = &mdef.states[*to_state as usize].name;
                        self.transition_log
                            .push(format!("{}: {cur_name} -> {to_name}", mdef.name));

                        // 4. Run on_enter hooks top-down (from below LCA down to target leaf)
                        let enter_chain: Vec<u8> = mdef
                            .ancestors(*to_state)
                            .into_iter()
                            .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                            .collect();
                        for sid in enter_chain {
                            let enter_gid_addrs: Vec<(u32, usize, usize)> = program
                                .globals
                                .iter()
                                .enumerate()
                                .filter_map(|(gid, g)| {
                                    if g.owner_state == Some((*machine_id, sid))
                                        && g.zero_on_enter
                                        && !g.in_rom
                                        && !g.is_extern
                                    {
                                        global_addrs
                                            .get(gid)
                                            .map(|&a| (a, program.type_size(&g.ty) as usize, gid))
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            for (gaddr, gsize, gid) in enter_gid_addrs {
                                let start = gaddr as usize;
                                let end = start.saturating_add(gsize).min(mem.len());
                                if start < end {
                                    mem[start..end].fill(0);
                                    let init = &program.globals[gid].init;
                                    if init.len() == gsize && init.iter().any(|&b| b != 0) {
                                        let len = (end - start).min(init.len());
                                        mem[start..start + len].copy_from_slice(&init[..len]);
                                    }
                                }
                            }
                            if let Some(enter_fn) =
                                mdef.states.get(sid as usize).and_then(|s| s.on_enter)
                            {
                                self.exec_frame(
                                    program,
                                    mem,
                                    global_addrs,
                                    extern_targets,
                                    enter_fn,
                                    &[maddr as i64],
                                )?;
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
                        let maddr = vals[*machine_addr as usize] as u32;
                        let mdef = &program.machines[*machine_id as usize];
                        let cur_state = mem[(maddr + mdef.tag_offset as u32) as usize];
                        if let Some(&handler_id) =
                            mdef.states[cur_state as usize].methods.get(method)
                        {
                            let mut call_args = Vec::with_capacity(args.len() + 1);
                            call_args.push(maddr as i64);
                            for a in args {
                                call_args.push(vals[*a as usize]);
                            }
                            let ret = self.exec_frame(
                                program,
                                mem,
                                global_addrs,
                                extern_targets,
                                handler_id,
                                &call_args,
                            )?;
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
                        let maddr = vals[*machine_addr as usize] as u32;
                        let mdef = &program.machines[*machine_id as usize];
                        vals[*dst as usize] = mem[(maddr + mdef.tag_offset as u32) as usize] as i64;
                    }
                    IrInst::PoolAlloc {
                        dst,
                        pool_addr,
                        init_addr,
                        elem_size,
                        capacity,
                    } => {
                        let paddr = vals[*pool_addr as usize] as usize;
                        let iaddr = vals[*init_addr as usize] as usize;
                        let esz = *elem_size as usize;
                        let cap = *capacity as usize;
                        let bitmap_base = paddr + esz * cap;
                        let mut found = 0xFFu8;
                        for idx in 0..cap {
                            let byte_i = bitmap_base + (idx / 8);
                            let bit = 1u8 << (idx % 8);
                            if (mem[byte_i] & bit) == 0 {
                                mem[byte_i] |= bit;
                                let dst_elem = paddr + idx * esz;
                                for b in 0..esz {
                                    mem[dst_elem + b] = mem[iaddr + b];
                                }
                                found = idx as u8;
                                break;
                            }
                        }
                        vals[*dst as usize] = found as i64;
                    }
                    IrInst::PoolFree {
                        pool_addr,
                        handle,
                        elem_size,
                        capacity,
                        site_id,
                    } => {
                        let paddr = vals[*pool_addr as usize] as usize;
                        let h = vals[*handle as usize];
                        let cap = *capacity as i64;
                        let bitmap_base = paddr + (*elem_size as usize) * (*capacity as usize);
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
                            let byte_i = bitmap_base + (idx / 8);
                            let bit = 1u8 << (idx % 8);
                            if self.check_bounds && (mem[byte_i] & bit) == 0 {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: *site_id,
                                    message: format!("double-free of pool handle {h}"),
                                });
                            }
                            mem[byte_i] &= !bit;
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
                        let paddr = vals[*pool_addr as usize] as usize;
                        let h = vals[*handle as usize];
                        let cap = *capacity as i64;
                        let bitmap_base = paddr + (*elem_size as usize) * (*capacity as usize);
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
                            let byte_i = bitmap_base + (idx / 8);
                            let bit = 1u8 << (idx % 8);
                            if self.check_bounds && (mem[byte_i] & bit) == 0 {
                                return Err(Trap {
                                    code: PanicCode::InvalidHandle,
                                    site_id: *site_id,
                                    message: format!("use-after-free on pool handle {h}"),
                                });
                            }
                            vals[*dst as usize] = (paddr + idx * (*elem_size as usize)) as i64;
                        }
                    }
                    IrInst::Call {
                        dst,
                        func: callee,
                        args,
                    } => {
                        let arg_vals: Vec<i64> = args.iter().map(|v| vals[*v as usize]).collect();
                        let override_site = if program.track_caller_fns.contains(callee) {
                            self.caller_site_stack
                                .last()
                                .copied()
                                .flatten()
                                .or_else(|| {
                                    program
                                        .call_site_ids
                                        .get(&(func.id, cur_bb, inst_idx))
                                        .copied()
                                })
                        } else {
                            None
                        };
                        self.caller_site_stack.push(override_site);
                        let res = self.exec_frame(
                            program,
                            mem,
                            global_addrs,
                            extern_targets,
                            *callee,
                            &arg_vals,
                        );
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
                        let target_u16 = (vals[*addr as usize] & 0xFFFF) as u16;
                        let resolved_fid = (0..program.functions.len())
                            .find(|&f| {
                                0x1000u16.wrapping_add((f as u16).wrapping_mul(4)) == target_u16
                            })
                            .map(|f| f as u32)
                            .or_else(|| {
                                (0..program.externs.len())
                                    .find(|&e| {
                                        0x9000u16.wrapping_add((e as u16).wrapping_mul(4))
                                            == target_u16
                                    })
                                    .and_then(|e| extern_targets.get(e).copied().flatten())
                            });
                        if let Some(fid) = resolved_fid {
                            let arg_vals: Vec<i64> =
                                args.iter().map(|&(v, _)| vals[v as usize]).collect();
                            let ret = self.exec_frame(
                                program,
                                mem,
                                global_addrs,
                                extern_targets,
                                fid,
                                &arg_vals,
                            )?;
                            if let (Some(d), Some(rv)) = (dst, ret) {
                                vals[*d as usize] = rv;
                            }
                        }
                    }
                    IrInst::ExternCall {
                        dst,
                        extern_fn,
                        args,
                    } => {
                        if let Some(fid) =
                            extern_targets.get(*extern_fn as usize).copied().flatten()
                        {
                            let arg_vals: Vec<i64> =
                                args.iter().map(|v| vals[*v as usize]).collect();
                            let ret = self.exec_frame(
                                program,
                                mem,
                                global_addrs,
                                extern_targets,
                                fid,
                                &arg_vals,
                            )?;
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
                            vals[*d as usize] = 0;
                        }
                    }
                    IrInst::PortOut { port, val } => {
                        let p = (vals[*port as usize] & 0xFF) as u8;
                        let v = (vals[*val as usize] & 0xFF) as u8;
                        self.port_out_log.push((p, v));
                    }
                    IrInst::PortIn { dst, port } => {
                        let p = (vals[*port as usize] & 0xFF) as u8;
                        vals[*dst as usize] = *self.port_in_values.get(&p).unwrap_or(&0) as i64;
                    }
                    IrInst::PortBitOut { port, bit, val } => {
                        let p = (vals[*port as usize] & 0xFF) as u8;
                        let b = (vals[*bit as usize] & 0x07) as u8;
                        let cur = *self.port_in_values.get(&p).unwrap_or(&0);
                        let next = if vals[*val as usize] != 0 {
                            cur | (1u8 << b)
                        } else {
                            cur & !(1u8 << b)
                        };
                        self.port_in_values.insert(p, next);
                        self.port_out_log.push((p, next));
                    }
                    IrInst::PortBitIn { dst, port, bit } => {
                        let p = (vals[*port as usize] & 0xFF) as u8;
                        let b = (vals[*bit as usize] & 0x07) as u8;
                        let cur = *self.port_in_values.get(&p).unwrap_or(&0);
                        vals[*dst as usize] = ((cur >> b) & 1) as i64;
                    }
                    IrInst::Assert { cond, site_id, .. } => {
                        if vals[*cond as usize] == 0 {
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
                    IrInst::InlineAsm { .. }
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
                        let qaddr = vals[*queue_addr as usize] as usize;
                        let esz = program.type_size(elem_ty) as usize;
                        let cap = *capacity as usize;
                        let mask = (cap - 1) as u8;
                        let head_off = qaddr + esz * cap;
                        let tail_off = head_off + 1;
                        let head = mem[head_off];
                        let tail = mem[tail_off];
                        let next_tail = tail.wrapping_add(1) & mask;
                        if next_tail == head {
                            vals[*dst as usize] = 0;
                        } else {
                            let slot_addr = (qaddr + (tail as usize) * esz) as u32;
                            if elem_ty.is_scalar() {
                                write_scalar(mem, slot_addr, elem_ty, vals[*val as usize]);
                            } else {
                                let src_addr = vals[*val as usize] as usize;
                                for b in 0..esz {
                                    mem[slot_addr as usize + b] = mem[src_addr + b];
                                }
                            }
                            mem[tail_off] = next_tail;
                            vals[*dst as usize] = 1;
                        }
                    }
                    IrInst::QueuePop {
                        dst,
                        queue_addr,
                        out_addr,
                        elem_size,
                        capacity,
                    } => {
                        let qaddr = vals[*queue_addr as usize] as usize;
                        let oaddr = vals[*out_addr as usize] as usize;
                        let esz = *elem_size as usize;
                        let cap = *capacity as usize;
                        let mask = (cap - 1) as u8;
                        let head_off = qaddr + esz * cap;
                        let tail_off = head_off + 1;
                        let head = mem[head_off];
                        let tail = mem[tail_off];
                        if head == tail {
                            vals[*dst as usize] = 0;
                        } else {
                            let slot_addr = qaddr + (head as usize) * esz;
                            for b in 0..esz {
                                mem[oaddr + b] = mem[slot_addr + b];
                            }
                            mem[head_off] = head.wrapping_add(1) & mask;
                            vals[*dst as usize] = 1;
                        }
                    }
                    IrInst::QueueIsEmpty {
                        dst,
                        queue_addr,
                        elem_size,
                        capacity,
                    } => {
                        let qaddr = vals[*queue_addr as usize] as usize;
                        let head_off = qaddr + (*elem_size as usize) * (*capacity as usize);
                        vals[*dst as usize] = if mem[head_off] == mem[head_off + 1] {
                            1
                        } else {
                            0
                        };
                    }
                    IrInst::QueueLen {
                        dst,
                        queue_addr,
                        elem_size,
                        capacity,
                    } => {
                        let qaddr = vals[*queue_addr as usize] as usize;
                        let cap = *capacity as usize;
                        let head_off = qaddr + (*elem_size as usize) * cap;
                        let head = mem[head_off];
                        let tail = mem[head_off + 1];
                        vals[*dst as usize] = (tail.wrapping_sub(head) & ((cap - 1) as u8)) as i64;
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

            match bb.term {
                Terminator::Return(v) => break Ok(v.map(|id| vals[id as usize])),
                Terminator::Goto(next) => {
                    prev_bb = Some(cur_bb);
                    cur_bb = next;
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    prev_bb = Some(cur_bb);
                    cur_bb = if vals[cond as usize] != 0 {
                        then_bb
                    } else {
                        else_bb
                    };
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
            IrBinOp::Eq => return Ok(if a == b { 1 } else { 0 }),
            IrBinOp::Ne => return Ok(if a != b { 1 } else { 0 }),
            IrBinOp::Lt => return Ok(if a < b { 1 } else { 0 }),
            IrBinOp::Le => return Ok(if a <= b { 1 } else { 0 }),
            IrBinOp::Gt => return Ok(if a > b { 1 } else { 0 }),
            IrBinOp::Ge => return Ok(if a >= b { 1 } else { 0 }),
            _ => {}
        }

        let (it, frac_bits) = match ty {
            IrType::Int(it) => (*it, 0u8),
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

fn eval_cast(val: i64, from_ty: &IrType, to_ty: &IrType) -> i64 {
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
        (_, IrType::Int(to_int)) => truncate_int(val, *to_int),
        (_, IrType::Bool) => {
            if val != 0 {
                1
            } else {
                0
            }
        }
        _ => val,
    }
}

fn read_scalar(mem: &[u8], addr: u32, ty: &IrType) -> i64 {
    let a = addr as usize;
    let byte = |off: usize| mem.get(a + off).copied().unwrap_or(0);
    match ty {
        IrType::Bool => byte(0) as i64,
        IrType::Int(IntType::U8) | IrType::Handle(_) => byte(0) as i64,
        IrType::Int(IntType::I8) => (byte(0) as i8) as i64,
        IrType::Int(IntType::U16)
        | IrType::Ref { .. }
        | IrType::VolatileRef { .. }
        | IrType::FnPtr(_) => u16::from_le_bytes([byte(0), byte(1)]) as i64,
        IrType::Int(IntType::I16) => i16::from_le_bytes([byte(0), byte(1)]) as i64,
        IrType::Int(IntType::U32) | IrType::Slice { .. } | IrType::ConstSlice(_) => {
            u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]) as i64
        }
        IrType::Int(IntType::I32) => {
            i32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]) as i64
        }
        IrType::Fixed { base, .. } => read_scalar(mem, addr, &IrType::Int(*base)),
        _ => 0,
    }
}

fn write_scalar(mem: &mut Vec<u8>, addr: u32, ty: &IrType, val: i64) {
    let a = addr as usize;
    let ensure_len = |mem: &mut Vec<u8>, needed: usize| {
        if mem.len() < a + needed {
            mem.resize(a + needed, 0);
        }
    };
    match ty {
        IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) | IrType::Handle(_) => {
            ensure_len(mem, 1);
            mem[a] = (val & 0xFF) as u8;
        }
        IrType::Int(IntType::U16 | IntType::I16)
        | IrType::Ref { .. }
        | IrType::VolatileRef { .. }
        | IrType::FnPtr(_) => {
            ensure_len(mem, 2);
            let b = (val as u16).to_le_bytes();
            mem[a] = b[0];
            mem[a + 1] = b[1];
        }
        IrType::Int(IntType::U32 | IntType::I32) | IrType::Slice { .. } | IrType::ConstSlice(_) => {
            ensure_len(mem, 4);
            let b = (val as u32).to_le_bytes();
            mem[a..a + 4].copy_from_slice(&b);
        }
        IrType::Fixed { base, .. } => write_scalar(mem, addr, &IrType::Int(*base), val),
        IrType::Enum { repr, .. } => write_scalar(mem, addr, &IrType::Int(*repr), val),
        _ => {}
    }
}

#[cfg(test)]
mod tests;
