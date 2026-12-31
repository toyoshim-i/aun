//! Automatic pure-function LUT tabulation (B5 / #99, `OptGoal::Speed` only).
//!
//! Detects pure single-parameter `u8 -> u8/i8/u16/i16/bool` functions with
//! non-trivial bodies (loops, mul/div/rem, or multi-block logic), evaluates
//! them across their exact domain (narrowed when the input is immediately
//! masked by `2^k - 1`), emits a read-only ROM `IrGlobal` lookup table, and
//! replaces the function body with a single `IndexAddr` + `LoadPtr`.

use crate::cfg::Cfg;
use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrGlobal, IrInst, IrProgram,
    IrType, IrUnOp, OptGoal, SlotId, Terminator, ValueId,
};
use std::collections::HashMap;

const MAX_TABLE_BYTES: usize = 256;
const MAX_TOTAL_LUT_BYTES: usize = 1024;
const MAX_EVAL_STEPS: usize = 4096;

fn ret_elem_size(ty: &IrType) -> Option<u16> {
    match ty {
        IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => Some(1),
        IrType::Int(IntType::U16 | IntType::I16) => Some(2),
        _ => None,
    }
}

fn is_pure_and_profitable(func: &IrFunction, compact_domain: bool) -> bool {
    let mut inst_count = 0usize;
    let mut has_expensive = false;
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst_count += 1;
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::LoadLocal { .. }
                | IrInst::StoreLocal { .. }
                | IrInst::UnOp { .. }
                | IrInst::Cast { .. }
                | IrInst::Phi { .. } => {}
                IrInst::BinOp { op, .. } => {
                    if matches!(op, IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem) {
                        has_expensive = true;
                    }
                }
                _ => return false,
            }
        }
        if matches!(bb.term, Terminator::Unreachable) {
            return false;
        }
    }
    let has_loop = !Cfg::build(func).natural_loops().is_empty();
    has_loop || has_expensive || (compact_domain && (inst_count >= 10 || func.blocks.len() >= 3))
}

/// If every use of parameter slot 0 is immediately masked by `param & mask`
/// where `mask = 2^k - 1 < 255`, returns `Some(mask + 1)` as the compact domain size.
fn detect_masked_domain(func: &IrFunction) -> Option<u16> {
    let mut const_u8: HashMap<ValueId, u8> = HashMap::new();
    let mut param_loads: Vec<ValueId> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } if (0..=255).contains(val) => {
                    const_u8.insert(*dst, *val as u8);
                }
                IrInst::LoadLocal { dst, slot: 0, .. } => {
                    param_loads.push(*dst);
                }
                IrInst::StoreLocal { slot: 0, .. } | IrInst::AddrLocal { slot: 0, .. } => {
                    return None;
                }
                _ => {}
            }
        }
    }
    if param_loads.is_empty() {
        return None;
    }
    let mut common_mask: Option<u8> = None;
    for &pv in &param_loads {
        let mut saw_use = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                let mut used = false;
                inst.for_each_use(|v| {
                    if v == pv {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                saw_use = true;
                let IrInst::BinOp {
                    op: IrBinOp::BitAnd,
                    lhs,
                    rhs,
                    ..
                } = inst
                else {
                    return None;
                };
                let mask = if *lhs == pv {
                    const_u8.get(rhs).copied()?
                } else if *rhs == pv {
                    const_u8.get(lhs).copied()?
                } else {
                    return None;
                };
                if mask == 0 || mask == 255 || !((mask as u16) + 1).is_power_of_two() {
                    return None;
                }
                match common_mask {
                    None => common_mask = Some(mask),
                    Some(m) if m == mask => {}
                    Some(_) => return None,
                }
            }
            if bb.term.uses_val(pv) {
                return None;
            }
        }
        if !saw_use {
            return None;
        }
    }
    common_mask.map(|m| m as u16 + 1)
}

fn eval_binop(op: IrBinOp, mode: ArithMode, ty: &IrType, l: i64, r: i64) -> Option<i64> {
    let (bits, signed) = match ty {
        IrType::Bool => (1u32, false),
        IrType::Int(it) => (it.bit_width() as u32, it.is_signed()),
        _ => return None,
    };
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let norm = |v: i64| -> i64 {
        let u = (v as u64) & mask;
        if signed && bits < 64 && (u & (1u64 << (bits - 1))) != 0 {
            (u | !mask) as i64
        } else {
            u as i64
        }
    };
    let (min_v, max_v) = if signed {
        (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
    } else {
        (0i64, mask as i64)
    };
    let l = norm(l);
    let r = norm(r);

    match op {
        IrBinOp::RotL => match ty {
            IrType::Int(it) => Some(norm(crate::rotate::eval_rotl(*it, l, r))),
            _ => None,
        },
        IrBinOp::Add => {
            let sum = l.checked_add(r)?;
            match mode {
                ArithMode::Wrapping => Some(norm(sum)),
                ArithMode::Saturating => Some(sum.clamp(min_v, max_v)),
                ArithMode::Checked => (sum >= min_v && sum <= max_v).then_some(sum),
            }
        }
        IrBinOp::Sub => {
            let diff = l.checked_sub(r)?;
            match mode {
                ArithMode::Wrapping => Some(norm(diff)),
                ArithMode::Saturating => Some(diff.clamp(min_v, max_v)),
                ArithMode::Checked => (diff >= min_v && diff <= max_v).then_some(diff),
            }
        }
        IrBinOp::Mul => {
            let prod = l.checked_mul(r)?;
            match mode {
                ArithMode::Wrapping => Some(norm(prod)),
                ArithMode::Saturating => Some(prod.clamp(min_v, max_v)),
                ArithMode::Checked => (prod >= min_v && prod <= max_v).then_some(prod),
            }
        }
        IrBinOp::Div => {
            if r == 0 || (signed && l == min_v && r == -1) {
                return None;
            }
            Some(norm(l / r))
        }
        IrBinOp::Rem => {
            if r == 0 || (signed && l == min_v && r == -1) {
                return None;
            }
            Some(norm(l % r))
        }
        IrBinOp::BitAnd => Some(norm(l & r)),
        IrBinOp::BitOr => Some(norm(l | r)),
        IrBinOp::BitXor => Some(norm(l ^ r)),
        IrBinOp::Shl => {
            let sh = r as u32;
            if sh >= bits {
                Some(0)
            } else {
                Some(norm(((l as u64) << sh) as i64))
            }
        }
        IrBinOp::Shr => {
            let sh = r as u32;
            if sh >= bits {
                Some(if signed && l < 0 { -1 } else { 0 })
            } else if signed {
                Some(norm(l >> sh))
            } else {
                Some(norm(((l as u64 & mask) >> sh) as i64))
            }
        }
        IrBinOp::Eq => Some(i64::from(l == r)),
        IrBinOp::Ne => Some(i64::from(l != r)),
        IrBinOp::Lt => Some(i64::from(l < r)),
        IrBinOp::Le => Some(i64::from(l <= r)),
        IrBinOp::Gt => Some(i64::from(l > r)),
        IrBinOp::Ge => Some(i64::from(l >= r)),
        IrBinOp::MulFixedTrunc => None,
    }
}

fn eval_pure_fn(func: &IrFunction, input_u8: u8) -> Option<i64> {
    let bb_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut locals: HashMap<SlotId, i64> = HashMap::new();
    locals.insert(0, i64::from(input_u8));
    let mut vals: HashMap<ValueId, i64> = HashMap::new();

    let mut cur_bb: BlockId = func.blocks[0].id;
    let mut prev_bb: Option<BlockId> = None;
    let mut steps = 0usize;

    loop {
        let &bi = bb_map.get(&cur_bb)?;
        let bb = &func.blocks[bi];

        // Evaluate leading Phis simultaneously using `prev_bb`.
        let mut phi_updates = Vec::new();
        let mut inst_start = 0usize;
        while inst_start < bb.insts.len() {
            if let IrInst::Phi { dst, incoming, .. } = &bb.insts[inst_start] {
                let p = prev_bb?;
                let &(_, v) = incoming.iter().find(|&&(bid, _)| bid == p)?;
                phi_updates.push((*dst, *vals.get(&v)?));
                inst_start += 1;
            } else {
                break;
            }
        }
        for (d, v) in phi_updates {
            vals.insert(d, v);
        }

        for inst in &bb.insts[inst_start..] {
            steps += 1;
            if steps > MAX_EVAL_STEPS {
                return None;
            }
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    vals.insert(*dst, *val);
                }
                IrInst::ConstBool { dst, val } => {
                    vals.insert(*dst, i64::from(*val));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    vals.insert(*dst, *locals.get(slot).unwrap_or(&0));
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    locals.insert(*slot, *vals.get(val)?);
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    let res = eval_binop(*op, *mode, ty, *vals.get(lhs)?, *vals.get(rhs)?)?;
                    vals.insert(*dst, res);
                }
                IrInst::UnOp {
                    dst, op, ty, val, ..
                } => {
                    let v = *vals.get(val)?;
                    let res = match op {
                        IrUnOp::Not => {
                            if *ty == IrType::Bool {
                                i64::from(v == 0)
                            } else {
                                eval_binop(IrBinOp::BitXor, ArithMode::Wrapping, ty, v, -1)?
                            }
                        }
                        IrUnOp::Neg => eval_binop(IrBinOp::Sub, ArithMode::Wrapping, ty, 0, v)?,
                    };
                    vals.insert(*dst, res);
                }
                IrInst::Cast {
                    dst, val, to_ty, ..
                } => {
                    let v = *vals.get(val)?;
                    let res = match to_ty {
                        IrType::Bool => i64::from(v != 0),
                        IrType::Int(_) => {
                            eval_binop(IrBinOp::BitOr, ArithMode::Wrapping, to_ty, v, 0)?
                        }
                        _ => return None,
                    };
                    vals.insert(*dst, res);
                }
                _ => return None,
            }
        }

        match &bb.term {
            Terminator::Return(Some(v)) => return vals.get(v).copied(),
            Terminator::Return(None) | Terminator::Unreachable => return None,
            Terminator::Goto(t) => {
                prev_bb = Some(cur_bb);
                cur_bb = *t;
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let c = *vals.get(cond)?;
                prev_bb = Some(cur_bb);
                cur_bb = if c != 0 { *then_bb } else { *else_bb };
            }
            Terminator::Switch(sw) => {
                let c = *vals.get(&sw.discr)?;
                prev_bb = Some(cur_bb);
                cur_bb = sw
                    .cases
                    .iter()
                    .find_map(|&(cv, tgt)| (cv == c).then_some(tgt))
                    .unwrap_or(sw.default_bb);
            }
        }
    }
}

/// Automatically tabulates eligible pure `OptGoal::Speed` functions into ROM lookup tables.
/// Returns the number of functions tabulated.
pub fn tabulate_pure_functions(program: &mut IrProgram) -> usize {
    let mut tabulated = 0usize;
    let mut total_lut_bytes = 0usize;
    let orig_fn_count = program.functions.len();

    for fid in 0..orig_fn_count {
        let f = &program.functions[fid];
        if f.blocks.is_empty()
            || f.is_test
            || f.is_reentrant
            || f.inline_hint == crate::InlineHint::Never
            || f.mock_target.is_some()
            || f.interrupt_source.is_some()
            || program.is_isr_root(f)
            || f.owner_state.is_some()
            || f.overlay_state.is_some()
            || f.param_count != 1
            || program.fn_opt_goal(f.id) != OptGoal::Speed
        {
            continue;
        }
        if f.locals.first().map(|l| &l.ty) != Some(&IrType::Int(IntType::U8)) {
            continue;
        }
        let Some(elem_size) = ret_elem_size(&f.ret_ty) else {
            continue;
        };
        let masked_len = detect_masked_domain(f);
        let domain_len: u16 = masked_len.unwrap_or(256);
        if !is_pure_and_profitable(f, domain_len <= 32) {
            continue;
        }
        let table_bytes = (domain_len as usize) * (elem_size as usize);
        if table_bytes > MAX_TABLE_BYTES || total_lut_bytes + table_bytes > MAX_TOTAL_LUT_BYTES {
            continue;
        }

        // Evaluate across every input in `0..domain_len`.
        let mut init = Vec::with_capacity(table_bytes);
        let mut all_ok = true;
        for x in 0..domain_len {
            let Some(val) = eval_pure_fn(f, x as u8) else {
                all_ok = false;
                break;
            };
            if elem_size == 1 {
                init.push((val & 0xFF) as u8);
            } else {
                let w = (val as i16) as u16;
                init.push((w & 0xFF) as u8);
                init.push((w >> 8) as u8);
            }
        }
        if !all_ok {
            continue;
        }
        // Skip degenerate constant-valued tables where every entry is identical.
        let elem_w = elem_size as usize;
        if init.len() >= elem_w * 2 && init.chunks_exact(elem_w).all(|c| c == &init[..elem_w]) {
            continue;
        }

        let ret_ty = f.ret_ty.clone();
        let lut_name = format!("__aun_lut_{}", f.name);
        let lut_gid = program.globals.len() as u32;
        program.globals.push(IrGlobal {
            name: lut_name,
            ty: IrType::Array {
                elem: Box::new(ret_ty.clone()),
                len: u32::from(domain_len),
            },
            is_pub: false,
            mutable: false,
            in_rom: true,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init,
        });

        let func = &mut program.functions[fid];
        let u8t = IrType::Int(IntType::U8);
        let mut insts = Vec::new();
        insts.push(IrInst::LoadLocal {
            dst: 0,
            slot: 0,
            ty: u8t.clone(),
        });
        let idx_val = if let Some(mlen) = masked_len {
            insts.push(IrInst::ConstInt {
                dst: 1,
                ty: u8t.clone(),
                val: i64::from(mlen - 1),
            });
            insts.push(IrInst::BinOp {
                dst: 2,
                op: IrBinOp::BitAnd,
                mode: ArithMode::Wrapping,
                ty: u8t,
                lhs: 0,
                rhs: 1,
                site_id: 0,
            });
            2
        } else {
            0
        };
        let base_val = idx_val + 1;
        let elem_val = base_val + 1;
        let res_val = elem_val + 1;
        insts.push(IrInst::AddrGlobal {
            dst: base_val,
            global: lut_gid,
        });
        insts.push(IrInst::IndexAddr {
            dst: elem_val,
            base: base_val,
            index: idx_val,
            elem_size,
            len: u32::from(domain_len),
            site_id: 0,
        });
        insts.push(IrInst::LoadPtr {
            dst: res_val,
            addr: elem_val,
            ty: ret_ty,
            volatile: false,
        });

        func.locals.truncate(1);
        func.blocks = vec![BasicBlock {
            id: 0,
            insts,
            term: Terminator::Return(Some(res_val)),
        }];
        func.next_val = res_val + 1;

        total_lut_bytes += table_bytes;
        tabulated += 1;
    }

    tabulated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;
    use crate::{InlineHint, LocalSlot};

    fn make_pure_masked_fn() -> IrFunction {
        let u8t = IrType::Int(IntType::U8);
        // fn sq_mod16(x: u8) -> u8 { let k = x & 15; (k * k) +% (k * 3) }
        IrFunction {
            id: 0,
            name: "sq_mod16".into(),
            is_pub: true,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 15,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 1,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 2,
                        site_id: 2,
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 3,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 4,
                        site_id: 3,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 3,
                        rhs: 5,
                        site_id: 4,
                    },
                ],
                term: Terminator::Return(Some(6)),
            }],
            next_val: 7,
            ..Default::default()
        }
    }

    #[test]
    fn tabulates_pure_masked_fn_in_speed_mode_and_skips_size_mode() {
        let mut speed_prog = IrProgram {
            functions: vec![make_pure_masked_fn()],
            opt_goal: OptGoal::Speed,
            ..Default::default()
        };
        let n = tabulate_pure_functions(&mut speed_prog);
        assert_eq!(n, 1, "expected 1 tabulated function");
        assert_eq!(speed_prog.globals.len(), 1);
        assert_eq!(speed_prog.globals[0].name, "__aun_lut_sq_mod16");
        assert_eq!(speed_prog.globals[0].init.len(), 16);
        for k in 0u8..16 {
            let expected = k.wrapping_mul(k).wrapping_add(k.wrapping_mul(3));
            assert_eq!(speed_prog.globals[0].init[k as usize], expected);
        }
        verify_program(&speed_prog).expect("tabulated program must verify");

        let mut size_prog = IrProgram {
            functions: vec![make_pure_masked_fn()],
            opt_goal: OptGoal::Size,
            ..Default::default()
        };
        assert_eq!(tabulate_pure_functions(&mut size_prog), 0);
        assert!(size_prog.globals.is_empty());
    }
}
