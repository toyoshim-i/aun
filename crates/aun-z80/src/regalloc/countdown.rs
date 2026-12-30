use crate::analysis::count_val_uses;
use aun_ir::*;
use std::collections::HashMap;
pub(crate) fn detect_countdown_latch(
    program: &IrProgram,
    func: &IrFunction,
    bb: &BasicBlock,
    fn_consts: &HashMap<ValueId, i64>,
) -> Option<(usize, SlotId, BlockId, BlockId)> {
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = bb.term
    else {
        return None;
    };

    // Walk backwards from end of `bb.insts`, ignoring ConstInt definitions,
    // expecting either:
    //   [LoadLocal(slot) -> v_cur, BinOp(Sub, u8/u16, v_cur, 1) -> v_dec,
    //    StoreLocal(slot, v_dec), BinOp(Ne|unsigned Gt, v_dec, 0) -> cond]
    // or with an intervening `LoadLocal(slot) -> v_reload` before the compare (#416).
    let mut non_const: Vec<usize> = Vec::with_capacity(5);
    for idx in (0..bb.insts.len()).rev() {
        if !matches!(bb.insts[idx], IrInst::ConstInt { .. }) {
            non_const.push(idx);
            if non_const.len() == 5 {
                break;
            }
        }
    }
    if non_const.len() < 4 {
        return None;
    }
    let idx_ne = non_const[0];
    let (reload_dst_opt, idx_store, idx_sub, idx_load) = if let IrInst::LoadLocal {
        dst: r_dst,
        slot: r_slot,
        ..
    } = &bb.insts[non_const[1]]
        && non_const.len() == 5
        && matches!(&bb.insts[non_const[2]], IrInst::StoreLocal { slot, .. } if slot == r_slot)
    {
        (Some(*r_dst), non_const[2], non_const[3], non_const[4])
    } else {
        (None, non_const[1], non_const[2], non_const[3])
    };

    let IrInst::BinOp {
        dst: ne_dst,
        op: ne_op,
        ty: ne_ty,
        lhs: ne_lhs,
        rhs: ne_rhs,
        ..
    } = &bb.insts[idx_ne]
    else {
        return None;
    };
    let is_unsigned_gt =
        *ne_op == IrBinOp::Gt && matches!(ne_ty, IrType::Int(IntType::U8 | IntType::U16));
    if *ne_op != IrBinOp::Ne && !is_unsigned_gt {
        return None;
    }
    let ne_sz = program.type_size(ne_ty);
    if *ne_dst != cond || !matches!(ne_sz, 1 | 2) || *ne_ty == IrType::Bool {
        return None;
    }
    let IrInst::StoreLocal {
        slot,
        val: store_val,
        ..
    } = &bb.insts[idx_store]
    else {
        return None;
    };
    let IrInst::BinOp {
        dst: sub_dst,
        op: IrBinOp::Sub,
        ty: sub_ty,
        lhs: sub_lhs,
        rhs: sub_rhs,
        ..
    } = &bb.insts[idx_sub]
    else {
        return None;
    };
    if program.type_size(sub_ty) != ne_sz || *sub_ty == IrType::Bool || *store_val != *sub_dst {
        return None;
    }
    let IrInst::LoadLocal {
        dst: load_dst,
        slot: load_slot,
        ..
    } = &bb.insts[idx_load]
    else {
        return None;
    };
    if *load_slot != *slot || *sub_lhs != *load_dst || fn_consts.get(sub_rhs) != Some(&1) {
        return None;
    }
    let cmp_val = reload_dst_opt.unwrap_or(*sub_dst);
    let ne_ok = if is_unsigned_gt {
        *ne_lhs == cmp_val && fn_consts.get(ne_rhs) == Some(&0)
    } else {
        (*ne_lhs == cmp_val && fn_consts.get(ne_rhs) == Some(&0))
            || (*ne_rhs == cmp_val && fn_consts.get(ne_lhs) == Some(&0))
    };
    if !ne_ok {
        return None;
    }
    let expected_sub_uses = if reload_dst_opt.is_some() { 1 } else { 2 };
    if count_val_uses(func, *load_dst) != 1
        || count_val_uses(func, *sub_dst) != expected_sub_uses
        || count_val_uses(func, *ne_dst) != 1
        || reload_dst_opt.is_some_and(|r| count_val_uses(func, r) != 1)
    {
        return None;
    }
    // Skip any trailing ConstInts immediately before `idx_load` that were only used by this latch.
    let mut skip_from = idx_load;
    for ii in idx_load..bb.insts.len() {
        if let IrInst::ConstInt { dst, .. } = bb.insts[ii]
            && count_val_uses(func, dst) > 1
        {
            return None;
        }
    }
    while skip_from > 0 {
        if let IrInst::ConstInt { dst, .. } = bb.insts[skip_from - 1]
            && count_val_uses(func, dst) == 1
            && (dst == *sub_rhs || dst == *ne_rhs)
        {
            skip_from -= 1;
        } else {
            break;
        }
    }
    Some((skip_from, *slot, then_bb, else_bb))
}
