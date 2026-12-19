use super::*;
use crate::*;
use std::collections::{HashMap, HashSet, VecDeque};

/// B2c (#97): threads `Bool` `Phi` nodes whose sole use is a conditional branch at the end
/// of the same block directly back into each predecessor's terminator, allowing Z80 codegen
/// to fuse comparisons into direct conditional branches without materializing 0/1 bytes.
pub(super) fn thread_phi_branches(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    loop {
        if !thread_phi_branches_once(func) {
            break;
        }
        any_changed = true;
    }
    any_changed
}

pub(super) fn thread_phi_branches_once(func: &mut IrFunction) -> bool {
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut bb_idx_map: HashMap<BlockId, usize> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb_idx_map.insert(bb.id, bi);
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
            inst.for_each_use(|v| *use_counts.entry(v).or_insert(0) += 1);
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_counts.entry(v).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    let mut changed = false;
    let num_blocks = func.blocks.len();
    for join_idx in 1..num_blocks {
        let join_id = func.blocks[join_idx].id;
        let (phi_dst, incoming, then_bb, else_bb) = {
            let bb = &func.blocks[join_idx];
            if bb.insts.len() != 1 {
                continue;
            }
            let IrInst::Phi {
                dst,
                ty: IrType::Bool,
                incoming,
            } = &bb.insts[0]
            else {
                continue;
            };
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                continue;
            };
            if cond != *dst
                || then_bb == join_id
                || else_bb == join_id
                || use_counts.get(dst).copied().unwrap_or(0) != 1
            {
                continue;
            }
            (*dst, incoming.clone(), then_bb, else_bb)
        };

        // Do not redirect edges into a target that has `Phi` nodes referencing `join_id`.
        let target_has_phi_from_join = |tid: BlockId| {
            bb_idx_map.get(&tid).is_some_and(|&ti| {
                func.blocks[ti].insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::Phi { incoming, .. }
                            if incoming.iter().any(|(pred, _)| *pred == join_id)
                    )
                })
            })
        };
        if target_has_phi_from_join(then_bb) || target_has_phi_from_join(else_bb) {
            continue;
        }

        let mut remaining: Vec<(BlockId, ValueId)> = Vec::with_capacity(incoming.len());
        let mut local_changed = false;
        for (pred_id, val_in) in incoming {
            let Some(&pred_idx) = bb_idx_map.get(&pred_id) else {
                remaining.push((pred_id, val_in));
                continue;
            };
            if pred_id == join_id || val_in == phi_dst {
                remaining.push((pred_id, val_in));
                continue;
            }
            if let Some(&b) = const_bools.get(&val_in) {
                let target = if b { then_bb } else { else_bb };
                match &mut func.blocks[pred_idx].term {
                    Terminator::Goto(t) if *t == join_id => {
                        *t = target;
                        local_changed = true;
                        continue;
                    }
                    Terminator::Branch {
                        then_bb: pt,
                        else_bb: pe,
                        ..
                    } if *pt == join_id || *pe == join_id => {
                        if *pt == join_id {
                            *pt = target;
                        }
                        if *pe == join_id {
                            *pe = target;
                        }
                        local_changed = true;
                        continue;
                    }
                    _ => {}
                }
            } else if matches!(func.blocks[pred_idx].term, Terminator::Goto(t) if t == join_id) {
                func.blocks[pred_idx].term = Terminator::Branch {
                    cond: val_in,
                    then_bb,
                    else_bb,
                };
                local_changed = true;
                continue;
            } else if let Terminator::Branch {
                cond: pcond,
                then_bb: pt,
                else_bb: pe,
            } = &mut func.blocks[pred_idx].term
                && *pcond == val_in
                && (*pt == join_id || *pe == join_id)
            {
                if *pt == join_id {
                    *pt = then_bb;
                }
                if *pe == join_id {
                    *pe = else_bb;
                }
                local_changed = true;
                continue;
            }
            remaining.push((pred_id, val_in));
        }

        if local_changed {
            changed = true;
            if remaining.is_empty() {
                func.blocks[join_idx].insts.clear();
                func.blocks[join_idx].term = Terminator::Unreachable;
            } else if remaining.len() == 1 {
                let sole_val = remaining[0].1;
                func.blocks[join_idx].insts.clear();
                func.blocks[join_idx].term = Terminator::Branch {
                    cond: sole_val,
                    then_bb,
                    else_bb,
                };
            } else if let IrInst::Phi { incoming, .. } = &mut func.blocks[join_idx].insts[0] {
                *incoming = remaining;
            }
        }
    }
    changed
}

pub(crate) fn apply_val_remap(func: &mut IrFunction, remap: &HashMap<ValueId, ValueId>) {
    if remap.is_empty() {
        return;
    }
    let resolve = |mut v: ValueId| -> ValueId {
        let mut hops = 0;
        while let Some(&next) = remap.get(&v) {
            if next == v || hops > 16 {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.for_each_use_mut(|v| *v = resolve(*v));
        }
        match &mut bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *v = resolve(*v);
            }
            _ => {}
        }
    }
}

pub(crate) fn truncate_int(val: i64, it: IntType) -> i64 {
    match it {
        IntType::U8 => (val as u8) as i64,
        IntType::I8 => (val as i8) as i64,
        IntType::U16 => (val as u16) as i64,
        IntType::I16 => (val as i16) as i64,
        IntType::U32 => (val as u32) as i64,
        IntType::I32 => (val as i32) as i64,
    }
}

pub(super) fn fold_constants(func: &mut IrFunction, cfg: &OptConfig) -> bool {
    let mut const_ints: HashMap<ValueId, (IntType, i64)> = HashMap::new();
    let mut const_fixed: HashMap<ValueId, (IntType, u8, i64)> = HashMap::new();
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(it),
                    val,
                } => {
                    const_ints.insert(*dst, (*it, truncate_int(*val, *it)));
                }
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Fixed { base, frac_bits },
                    val,
                } => {
                    const_fixed.insert(*dst, (*base, *frac_bits, truncate_int(*val, *base)));
                }
                IrInst::ConstBool { dst, val } => {
                    const_bools.insert(*dst, *val);
                }
                _ => {}
            }
        }
    }

    // Track `dst = base +% c` (wrapping integer add with const RHS) for reassociation (#459).
    let mut wrapping_add_const: HashMap<ValueId, (IntType, ValueId, i64)> = HashMap::new();
    // `dst = lhs +% rhs` for the #509 carry-test rewrite.
    let mut wrapping_adds: HashMap<ValueId, (IntType, ValueId, ValueId)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = inst
            {
                wrapping_adds.insert(*dst, (*it, *lhs, *rhs));
            }
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = inst
                && let Some(&(_, c)) = const_ints.get(rhs)
                && !const_ints.contains_key(lhs)
            {
                wrapping_add_const.insert(*dst, (*it, *lhs, c));
            }
        }
    }

    let mut changed = false;
    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        let mut new_insts: Option<Vec<IrInst>> = None;
        let mut bb_const_divs: HashMap<(IntType, ValueId, i64), ValueId> = HashMap::new();
        let mut bb_shr: HashMap<ValueId, (ValueId, ValueId, IntType, u32)> = HashMap::new();
        let mut bb_shl: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
        let mut same_width_cast: HashMap<ValueId, ValueId> = HashMap::new();
        let orig_len = bb.insts.len();
        for idx in 0..orig_len {
            let mut pre_insert: Option<IrInst> = None;
            let mut pre_insert2: Option<IrInst> = None;
            {
                let inst = &mut bb.insts[idx];
                let replacement = match inst {
                    IrInst::BcdByte {
                        dst,
                        lhs,
                        rhs,
                        carry,
                        subtract,
                    } => {
                        match (
                            const_ints.get(lhs),
                            const_ints.get(rhs),
                            const_ints.get(carry),
                        ) {
                            (Some((_, l)), Some((_, r)), Some((_, c))) => {
                                crate::bcd::byte_arithmetic(*l as u8, *r as u8, *c as u8, *subtract)
                                    .map(|v| IrInst::ConstInt {
                                        dst: *dst,
                                        ty: IrType::Int(IntType::U16),
                                        val: i64::from(v),
                                    })
                            }
                            _ => None,
                        }
                    }
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Not,
                        ty: IrType::Bool,
                        val,
                        ..
                    } => const_bools
                        .get(val)
                        .map(|&b| IrInst::ConstBool { dst: *dst, val: !b }),
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Not,
                        ty: IrType::Int(it),
                        val,
                        ..
                    } => const_ints.get(val).map(|&(_, v)| IrInst::ConstInt {
                        dst: *dst,
                        ty: IrType::Int(*it),
                        val: truncate_int(!v, *it),
                    }),
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Neg,
                        mode,
                        ty: IrType::Int(it),
                        val,
                        ..
                    } => const_ints.get(val).and_then(|&(_, v)| {
                        let raw = -(v as i128);
                        let min = it.min_i64() as i128;
                        let max = it.max_i64() as i128;
                        let folded = match *mode {
                            ArithMode::Wrapping => Some(truncate_int(raw as i64, *it)),
                            ArithMode::Saturating => {
                                Some(truncate_int(raw.clamp(min, max) as i64, *it))
                            }
                            ArithMode::Checked => {
                                (raw >= min && raw <= max).then(|| truncate_int(raw as i64, *it))
                            }
                        };
                        folded.map(|fv| IrInst::ConstInt {
                            dst: *dst,
                            ty: IrType::Int(*it),
                            val: fv,
                        })
                    }),
                    IrInst::UnOp {
                        dst,
                        op: IrUnOp::Neg,
                        mode,
                        ty: IrType::Fixed { base, frac_bits },
                        val,
                        ..
                    } => const_fixed.get(val).and_then(|&(_, _, v)| {
                        let raw = -(v as i128);
                        let min = base.min_i64() as i128;
                        let max = base.max_i64() as i128;
                        let folded = match *mode {
                            ArithMode::Wrapping => Some(truncate_int(raw as i64, *base)),
                            ArithMode::Saturating => {
                                Some(truncate_int(raw.clamp(min, max) as i64, *base))
                            }
                            ArithMode::Checked => {
                                (raw >= min && raw <= max).then(|| truncate_int(raw as i64, *base))
                            }
                        };
                        folded.map(|fv| IrInst::ConstInt {
                            dst: *dst,
                            ty: IrType::Fixed {
                                base: *base,
                                frac_bits: *frac_bits,
                            },
                            val: fv,
                        })
                    }),
                    IrInst::Cast {
                        dst,
                        from_ty,
                        to_ty: IrType::Int(to_it),
                        val,
                    } if !matches!(from_ty, IrType::Fixed { .. }) => {
                        if let Some(&(_, v)) = const_ints.get(val) {
                            Some(IrInst::ConstInt {
                                dst: *dst,
                                ty: IrType::Int(*to_it),
                                val: truncate_int(v, *to_it),
                            })
                        } else if *from_ty == IrType::Bool
                            && let Some(&b) = const_bools.get(val)
                        {
                            Some(IrInst::ConstInt {
                                dst: *dst,
                                ty: IrType::Int(*to_it),
                                val: if b { 1 } else { 0 },
                            })
                        } else {
                            None
                        }
                    }
                    IrInst::Cast {
                        dst,
                        to_ty: IrType::Bool,
                        val,
                        ..
                    } => {
                        if let Some(&b) = const_bools.get(val) {
                            Some(IrInst::ConstBool { dst: *dst, val: b })
                        } else {
                            const_ints.get(val).map(|&(_, v)| IrInst::ConstBool {
                                dst: *dst,
                                val: v != 0,
                            })
                        }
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
                        let l_cv = const_ints
                            .get(lhs)
                            .map(|&(it, v)| crate::sccp::ConstVal::Int(it, v))
                            .or_else(|| {
                                const_bools
                                    .get(lhs)
                                    .map(|&b| crate::sccp::ConstVal::Bool(b))
                            });
                        let r_cv = const_ints
                            .get(rhs)
                            .map(|&(it, v)| crate::sccp::ConstVal::Int(it, v))
                            .or_else(|| {
                                const_bools
                                    .get(rhs)
                                    .map(|&b| crate::sccp::ConstVal::Bool(b))
                            });
                        if let (Some(lc), Some(rc)) = (l_cv, r_cv) {
                            crate::sccp::eval_binop(*op, *mode, ty, lc, rc).map(|cv| match cv {
                                crate::sccp::ConstVal::Int(it, val) => IrInst::ConstInt {
                                    dst: *dst,
                                    ty: IrType::Int(it),
                                    val,
                                },
                                crate::sccp::ConstVal::Bool(val) => {
                                    IrInst::ConstBool { dst: *dst, val }
                                }
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                if let Some(new_inst) = replacement {
                    match &new_inst {
                        IrInst::ConstInt {
                            dst,
                            ty: IrType::Int(it),
                            val,
                        } => {
                            const_ints.insert(*dst, (*it, *val));
                        }
                        IrInst::ConstBool { dst, val } => {
                            const_bools.insert(*dst, *val);
                        }
                        _ => {}
                    }
                    *inst = new_inst;
                    changed = true;
                } else if let IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty,
                    val,
                } = inst
                {
                    if let (&IrType::Int(from_it), &IrType::Int(to_it)) = (&*from_ty, &*to_ty) {
                        if from_it.bit_width() == to_it.bit_width() {
                            let root = same_width_cast.get(val).copied().unwrap_or(*val);
                            same_width_cast.insert(*dst, root);
                        } else if to_it.bit_width() < from_it.bit_width()
                            && let Some(&(_, v2_lhs, _, k2)) = bb_shr.get(val)
                        {
                            // #761: Combine mixed signed/unsigned constant right shifts when
                            // narrowing truncation discards all fill bits (`k1 + k2 + W_out <= W`):
                            // `(((y >> k1) as T2) >> k2) as T_out` -> `(y >> (k1 + k2)) as T_out`.
                            let v1 = same_width_cast.get(&v2_lhs).copied().unwrap_or(v2_lhs);
                            if let Some(&(_, y, y_it, k1)) = bb_shr.get(&v1)
                                && y_it.bit_width() == from_it.bit_width()
                                && k1 + k2 + u32::from(to_it.bit_width())
                                    <= u32::from(from_it.bit_width())
                            {
                                let k_sum = i64::from(k1 + k2);
                                let k_val = next_val;
                                next_val += 1;
                                let fused_val = next_val;
                                next_val += 1;
                                const_ints.insert(k_val, (y_it, k_sum));
                                pre_insert = Some(IrInst::ConstInt {
                                    dst: k_val,
                                    ty: IrType::Int(y_it),
                                    val: k_sum,
                                });
                                pre_insert2 = Some(IrInst::BinOp {
                                    dst: fused_val,
                                    op: IrBinOp::Shr,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Int(y_it),
                                    lhs: y,
                                    rhs: k_val,
                                    site_id: 0,
                                });
                                *from_ty = IrType::Int(y_it);
                                *val = fused_val;
                                changed = true;
                            }
                        }
                    }
                } else if let IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } = inst
                {
                    if const_ints.contains_key(lhs) && !const_ints.contains_key(rhs) {
                        match op {
                            IrBinOp::Add
                            | IrBinOp::Mul
                            | IrBinOp::MulFixedTrunc
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor
                            | IrBinOp::Eq
                            | IrBinOp::Ne => {
                                std::mem::swap(lhs, rhs);
                                changed = true;
                            }
                            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                                std::mem::swap(lhs, rhs);
                                *op = match *op {
                                    IrBinOp::Lt => IrBinOp::Gt,
                                    IrBinOp::Le => IrBinOp::Ge,
                                    IrBinOp::Gt => IrBinOp::Lt,
                                    IrBinOp::Ge => IrBinOp::Le,
                                    _ => unreachable!(),
                                };
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                    // Reassociate wrapping `(x +% c1) +% c2` -> `x +% (c1 + c2)` (#459).
                    if *op == IrBinOp::Add
                        && *mode == ArithMode::Wrapping
                        && let Some(&(_, c2)) = const_ints.get(rhs)
                        && let Some(&(it1, base_x, c1)) = wrapping_add_const.get(lhs)
                        && it1 == *it
                    {
                        let combined = truncate_int(c1.wrapping_add(c2), *it);
                        let k_val = next_val;
                        next_val += 1;
                        const_ints.insert(k_val, (*it, combined));
                        pre_insert = Some(IrInst::ConstInt {
                            dst: k_val,
                            ty: IrType::Int(*it),
                            val: combined,
                        });
                        *lhs = base_x;
                        *rhs = k_val;
                        wrapping_add_const.insert(*dst, (*it, base_x, combined));
                        changed = true;
                    }
                    // #509: the unsigned carry test `(a +% b) < a` equals `(a +% b) < b`.
                    // Comparing against `b` leaves the sum as `a`'s last use, so a
                    // loop-carried `a` can be updated in place.
                    if !it.is_signed() && matches!(*op, IrBinOp::Lt | IrBinOp::Gt) {
                        let (sum, other) = if *op == IrBinOp::Lt {
                            (*lhs, &mut *rhs)
                        } else {
                            (*rhs, &mut *lhs)
                        };
                        if let Some(&(it2, a, b)) = wrapping_adds.get(&sum)
                            && it2 == *it
                            && *other == a
                            && a != b
                        {
                            *other = b;
                            changed = true;
                        }
                    }
                    // #759: Fold `u -% ((u >> k) << k)` -> `u & ((1 << k) - 1)` for any signed
                    // or unsigned integer width (`1 <= k < bits(T)`). Bit-exact for all `u`
                    // (including negative signed values) and lowers to 16-bit `uxth` for `k == 16`.
                    if matches!(*op, IrBinOp::Shr | IrBinOp::Shl)
                        && let Some(&(_, k)) = const_ints.get(rhs)
                        && k > 0
                        && k < i64::from(it.bit_width())
                    {
                        let base = same_width_cast.get(lhs).copied().unwrap_or(*lhs);
                        if *op == IrBinOp::Shr {
                            bb_shr.insert(*dst, (base, *lhs, *it, k as u32));
                        } else {
                            bb_shl.insert(*dst, (base, k as u32));
                        }
                    }
                    if *op == IrBinOp::Sub
                        && *mode == ArithMode::Wrapping
                        && let Some(&(q_base, k_shl)) = bb_shl.get(rhs)
                        && let Some(&(u_base, _, _, k_shr)) = bb_shr.get(&q_base)
                        && k_shl == k_shr
                        && k_shl < u32::from(it.bit_width())
                        && same_width_cast.get(lhs).copied().unwrap_or(*lhs) == u_base
                    {
                        let mask = (1i64 << k_shl) - 1;
                        let k_val = next_val;
                        next_val += 1;
                        const_ints.insert(k_val, (*it, mask));
                        pre_insert = Some(IrInst::ConstInt {
                            dst: k_val,
                            ty: IrType::Int(*it),
                            val: mask,
                        });
                        *op = IrBinOp::BitAnd;
                        *rhs = k_val;
                        changed = true;
                    }
                    // #538: On 32-bit+ targets with fast multiply, rewrite `x % C` into
                    // `x -% (q *% C)` when `q = x / C` was already computed in the same block.
                    if cfg.data_layout.pointer_bytes >= 4
                        && let Some(&(_, c)) = const_ints.get(rhs)
                        && c != 0
                        && !(!it.is_signed() && c > 0 && (c as u64).is_power_of_two())
                    {
                        if *op == IrBinOp::Div {
                            bb_const_divs.entry((*it, *lhs, c)).or_insert(*dst);
                        } else if *op == IrBinOp::Rem
                            && let Some(&q_val) = bb_const_divs.get(&(*it, *lhs, c))
                        {
                            let prod_val = next_val;
                            next_val += 1;
                            pre_insert = Some(IrInst::BinOp {
                                dst: prod_val,
                                op: IrBinOp::Mul,
                                mode: ArithMode::Wrapping,
                                ty: IrType::Int(*it),
                                lhs: q_val,
                                rhs: *rhs,
                                site_id: 0,
                            });
                            *op = IrBinOp::Sub;
                            *mode = ArithMode::Wrapping;
                            *rhs = prod_val;
                            changed = true;
                        }
                    }
                    // Unsigned power-of-two strength reduction: x *% 2^k -> x <<% k,
                    // x / 2^k -> x >> k, x % 2^k -> x & (2^k - 1).
                    if !it.is_signed()
                        && let Some(&(_, c)) = const_ints.get(rhs)
                        && c > 0
                        && (c as u64).is_power_of_two()
                    {
                        let shift = (c as u64).trailing_zeros() as i64;
                        if shift > 0 && shift < it.bit_width() as i64 {
                            match *op {
                                IrBinOp::Mul
                                    if *mode == ArithMode::Wrapping
                                        && (cfg.reduce_u8_pow2_mul_div || *it != IntType::U8) =>
                                {
                                    let k_val = next_val;
                                    next_val += 1;
                                    const_ints.insert(k_val, (*it, shift));
                                    pre_insert = Some(IrInst::ConstInt {
                                        dst: k_val,
                                        ty: IrType::Int(*it),
                                        val: shift,
                                    });
                                    *op = IrBinOp::Shl;
                                    *rhs = k_val;
                                    changed = true;
                                }
                                IrBinOp::Div
                                    if cfg.reduce_u8_pow2_mul_div || *it != IntType::U8 =>
                                {
                                    let k_val = next_val;
                                    next_val += 1;
                                    const_ints.insert(k_val, (*it, shift));
                                    pre_insert = Some(IrInst::ConstInt {
                                        dst: k_val,
                                        ty: IrType::Int(*it),
                                        val: shift,
                                    });
                                    *op = IrBinOp::Shr;
                                    *mode = ArithMode::Wrapping;
                                    *rhs = k_val;
                                    changed = true;
                                }
                                IrBinOp::Rem => {
                                    let mask = c - 1;
                                    let k_val = next_val;
                                    next_val += 1;
                                    const_ints.insert(k_val, (*it, mask));
                                    pre_insert = Some(IrInst::ConstInt {
                                        dst: k_val,
                                        ty: IrType::Int(*it),
                                        val: mask,
                                    });
                                    *op = IrBinOp::BitAnd;
                                    *mode = ArithMode::Wrapping;
                                    *rhs = k_val;
                                    changed = true;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            if let Some(pre) = pre_insert {
                let vec = new_insts.get_or_insert_with(|| bb.insts[..idx].to_vec());
                vec.push(pre);
                if let Some(pre2) = pre_insert2 {
                    vec.push(pre2);
                }
                vec.push(bb.insts[idx].clone());
            } else if let Some(ref mut vec) = new_insts {
                vec.push(bb.insts[idx].clone());
            }
        }
        if let Some(vec) = new_insts {
            bb.insts = vec;
        }
    }
    for bb in &mut func.blocks {
        let before = bb.insts.len();
        bb.insts
            .retain(|i| !matches!(i,IrInst::Check{cond,..} if const_bools.get(cond)==Some(&true)));
        changed |= before != bb.insts.len();
    }
    func.next_val = next_val;
    changed
}

pub(super) fn invert_cmp_op(op: IrBinOp) -> Option<IrBinOp> {
    match op {
        IrBinOp::Eq => Some(IrBinOp::Ne),
        IrBinOp::Ne => Some(IrBinOp::Eq),
        IrBinOp::Lt => Some(IrBinOp::Ge),
        IrBinOp::Ge => Some(IrBinOp::Lt),
        IrBinOp::Le => Some(IrBinOp::Gt),
        IrBinOp::Gt => Some(IrBinOp::Le),
        _ => None,
    }
}

pub(super) fn simplify_insts_and_branches(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = crate::cfg::Cfg::build(func);
    let mut field_addrs: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut slices: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut not_vals: HashMap<ValueId, ValueId> = HashMap::new();
    let mut neg_wrapping_vals: HashMap<ValueId, ValueId> = HashMap::new();
    let mut cmp_defs: HashMap<ValueId, (IrBinOp, ArithMode, IrType, ValueId, ValueId, u16)> =
        HashMap::new();
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut u8_zext_vals: HashMap<ValueId, ValueId> = HashMap::new();

    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    u8_zext_vals.insert(*dst, *val);
                }
                IrInst::ConstBool { dst, val } => {
                    const_bools.insert(*dst, *val);
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::MakeSlice { dst, ptr, len, .. } => {
                    slices.insert(*dst, (*ptr, *len));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(root, off1)) = field_addrs.get(base)
                        && let Some(sum) = off1.checked_add(*byte_offset)
                    {
                        field_addrs.insert(*dst, (root, sum));
                    } else {
                        field_addrs.insert(*dst, (*base, *byte_offset));
                    }
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Not,
                    ty: IrType::Bool,
                    val,
                    ..
                } => {
                    not_vals.insert(*dst, *val);
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    val,
                    ..
                } => {
                    neg_wrapping_vals.insert(*dst, *val);
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    site_id,
                } if invert_cmp_op(*op).is_some() => {
                    cmp_defs.insert(*dst, (*op, *mode, ty.clone(), *lhs, *rhs, *site_id));
                }
                _ => {}
            }
        }
    }

    let mut changed = false;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut drop = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter_mut().enumerate() {
            match inst {
                IrInst::FieldAddr {
                    base, byte_offset, ..
                } => {
                    if let Some(&(root, sum)) = field_addrs.get(base)
                        && let Some(total) = sum.checked_add(*byte_offset)
                    {
                        *base = root;
                        *byte_offset = total;
                        changed = true;
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    if let Some(&u8_v) = u8_zext_vals.get(index) {
                        *index = u8_v;
                        changed = true;
                    }
                    if let Some(&c_idx) = const_ints.get(index)
                        && c_idx >= 0
                        && (*len == 0 || (c_idx as u64) < (*len as u64))
                        && let Some(off) = (c_idx as u64)
                            .checked_mul(*elem_size as u64)
                            .and_then(|o| u16::try_from(o).ok())
                    {
                        let (new_base, new_off) = if let Some(&(root, off1)) = field_addrs.get(base)
                            && let Some(sum) = off1.checked_add(off)
                        {
                            (root, sum)
                        } else {
                            (*base, off)
                        };
                        *inst = IrInst::FieldAddr {
                            dst: *dst,
                            base: new_base,
                            byte_offset: new_off,
                        };
                        changed = true;
                    }
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Not,
                    ty: IrType::Bool,
                    val,
                    ..
                } => {
                    if let Some(&orig) = not_vals.get(val) {
                        remap.insert(*dst, orig);
                        drop[ii] = true;
                        changed = true;
                    } else if let Some(&(cop, cmode, ref cty, clhs, crhs, csite)) =
                        cmp_defs.get(val)
                        && let Some(inv_op) = invert_cmp_op(cop)
                    {
                        *inst = IrInst::BinOp {
                            dst: *dst,
                            op: inv_op,
                            mode: cmode,
                            ty: cty.clone(),
                            lhs: clhs,
                            rhs: crhs,
                            site_id: csite,
                        };
                        changed = true;
                    }
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    val,
                    ..
                } => {
                    if let Some(&orig) = neg_wrapping_vals.get(val) {
                        remap.insert(*dst, orig);
                        drop[ii] = true;
                        changed = true;
                    }
                }
                IrInst::SlicePtr { dst, slice, .. } => {
                    if let Some(&(ptr, _)) = slices.get(slice) {
                        remap.insert(*dst, ptr);
                        drop[ii] = true;
                        changed = true;
                    }
                }
                IrInst::SliceLen { dst, slice } => {
                    if let Some(&(_, len)) = slices.get(slice) {
                        remap.insert(*dst, len);
                        drop[ii] = true;
                        changed = true;
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty,
                    val,
                } if from_ty == to_ty => {
                    remap.insert(*dst, *val);
                    drop[ii] = true;
                    changed = true;
                }
                IrInst::BinOp {
                    dst,
                    op,
                    ty: IrType::Bool,
                    lhs,
                    rhs,
                    ..
                } => {
                    let cb_l = const_bools.get(lhs).copied();
                    let cb_r = const_bools.get(rhs).copied();
                    let var_const = match (cb_l, cb_r) {
                        (None, Some(c)) => Some((*lhs, c)),
                        (Some(c), None) => Some((*rhs, c)),
                        _ => None,
                    };
                    if let Some((v, c)) = var_const {
                        match (*op, c) {
                            (IrBinOp::Eq, true)
                            | (IrBinOp::Ne, false)
                            | (IrBinOp::BitAnd, true)
                            | (IrBinOp::BitOr, false)
                            | (IrBinOp::BitXor, false) => {
                                remap.insert(*dst, v);
                                drop[ii] = true;
                                changed = true;
                            }
                            (IrBinOp::Eq, false)
                            | (IrBinOp::Ne, true)
                            | (IrBinOp::BitXor, true) => {
                                *inst = IrInst::UnOp {
                                    dst: *dst,
                                    op: IrUnOp::Not,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Bool,
                                    val: v,
                                    site_id: 0,
                                };
                                changed = true;
                            }
                            (IrBinOp::BitAnd, false) => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: false,
                                };
                                changed = true;
                            }
                            (IrBinOp::BitOr, true) => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: true,
                                };
                                changed = true;
                            }
                            _ => {}
                        }
                    } else if lhs == rhs {
                        match op {
                            IrBinOp::Eq => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: true,
                                };
                                changed = true;
                            }
                            IrBinOp::Ne | IrBinOp::BitXor => {
                                *inst = IrInst::ConstBool {
                                    dst: *dst,
                                    val: false,
                                };
                                changed = true;
                            }
                            IrBinOp::BitAnd | IrBinOp::BitOr => {
                                remap.insert(*dst, *lhs);
                                drop[ii] = true;
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
        if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = &mut bb.term
            && let Some(&inner) = not_vals.get(cond)
        {
            *cond = inner;
            std::mem::swap(then_bb, else_bb);
            if let Some(h) = func.branch_hints.get_mut(&bb.id) {
                *h = h.inverted();
            }
            changed = true;
        }
    }
    if !remap.is_empty() {
        apply_val_remap(func, &remap);
    }
    changed
}

pub(crate) fn simplify_cfg(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut changed = false;

    // 1. Fold constant branches & identical-target branches
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
        }
    }
    for bb in &mut func.blocks {
        if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        {
            if then_bb == else_bb {
                bb.term = Terminator::Goto(then_bb);
                changed = true;
            } else if let Some(&b) = const_bools.get(&cond) {
                bb.term = Terminator::Goto(if b { then_bb } else { else_bb });
                changed = true;
            }
        }
    }

    // 2. Thread empty `Goto` trampoline blocks (never redirect away from entry block 0)
    let entry_id = func.blocks[0].id;
    let mut empty_goto: HashMap<BlockId, BlockId> = HashMap::new();
    for bb in &func.blocks {
        if bb.id != entry_id
            && bb.insts.is_empty()
            && let Terminator::Goto(t) = bb.term
            && t != bb.id
        {
            empty_goto.insert(bb.id, t);
        }
    }
    if !empty_goto.is_empty() {
        let resolve = |mut b: BlockId| -> BlockId {
            let mut seen = HashSet::new();
            while let Some(&next) = empty_goto.get(&b) {
                if !seen.insert(b) {
                    break;
                }
                b = next;
            }
            b
        };
        for bb in &mut func.blocks {
            match &mut bb.term {
                Terminator::Goto(t) => {
                    let nt = resolve(*t);
                    if nt != *t {
                        *t = nt;
                        changed = true;
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    let nt = resolve(*then_bb);
                    let ne = resolve(*else_bb);
                    if nt != *then_bb {
                        *then_bb = nt;
                        changed = true;
                    }
                    if ne != *else_bb {
                        *else_bb = ne;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        let updated_bounds: Vec<(BlockId, u32)> = empty_goto
            .keys()
            .filter_map(|&b| func.loop_bounds.remove(&b).map(|bound| (resolve(b), bound)))
            .collect();
        for (target, bound) in updated_bounds {
            func.loop_bounds.entry(target).or_insert(bound);
        }
        let updated_unroll: Vec<(BlockId, u8)> = empty_goto
            .keys()
            .filter_map(|&b| func.unroll_hints.remove(&b).map(|pct| (resolve(b), pct)))
            .collect();
        for (target, pct) in updated_unroll {
            func.unroll_hints.entry(target).or_insert(pct);
        }
    }

    // 3. Remove unreachable blocks (BFS from entry)
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut reachable: HashSet<BlockId> = HashSet::new();
    let mut q = VecDeque::new();
    reachable.insert(entry_id);
    q.push_back(entry_id);
    while let Some(bid) = q.pop_front() {
        let Some(&idx) = id_to_idx.get(&bid) else {
            continue;
        };
        match func.blocks[idx].term {
            Terminator::Goto(t) => {
                if reachable.insert(t) {
                    q.push_back(t);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if reachable.insert(then_bb) {
                    q.push_back(then_bb);
                }
                if reachable.insert(else_bb) {
                    q.push_back(else_bb);
                }
            }
            _ => {}
        }
    }
    if reachable.len() < func.blocks.len() {
        func.blocks.retain(|b| reachable.contains(&b.id));
        changed = true;
    }

    // 4. Merge single-predecessor `Goto` chains (`A -> B` where `in_deg(B) == 1 && B != entry`)
    let mut in_deg: HashMap<BlockId, usize> = HashMap::new();
    for bb in &func.blocks {
        match bb.term {
            Terminator::Goto(t) => *in_deg.entry(t).or_default() += 1,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                *in_deg.entry(then_bb).or_default() += 1;
                *in_deg.entry(else_bb).or_default() += 1;
            }
            _ => {}
        }
    }
    let mut merged = true;
    while merged {
        merged = false;
        for i in 0..func.blocks.len() {
            if let Terminator::Goto(target) = func.blocks[i].term
                && target != entry_id
                && target != func.blocks[i].id
                && in_deg.get(&target).copied() == Some(1)
                && let Some(tidx) = func.blocks.iter().position(|b| b.id == target)
            {
                let mut target_bb = func.blocks.remove(tidx);
                let src_idx = if tidx < i { i - 1 } else { i };
                let src_id = func.blocks[src_idx].id;
                func.blocks[src_idx].insts.append(&mut target_bb.insts);
                func.blocks[src_idx].term = target_bb.term;
                if let Some(bound) = func.loop_bounds.remove(&target) {
                    func.loop_bounds.entry(src_id).or_insert(bound);
                }
                if let Some(pct) = func.unroll_hints.remove(&target) {
                    func.unroll_hints.entry(src_id).or_insert(pct);
                }
                if let Some(hint) = func.branch_hints.remove(&target) {
                    func.branch_hints.insert(src_id, hint);
                } else {
                    func.branch_hints.remove(&src_id);
                }
                in_deg.remove(&target);
                changed = true;
                merged = true;
                break;
            }
        }
    }

    changed
}

pub(super) fn is_pure_inst(inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::LoadLocal { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::LoadPtr {
            volatile: false, ..
        }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::Select { .. }
        | IrInst::MakeSlice { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. }
        | IrInst::StateTag { .. }
        | IrInst::Phi { .. } => true,
        IrInst::UnOp { op, mode, .. } => {
            *op == IrUnOp::Not || matches!(mode, ArithMode::Wrapping | ArithMode::Saturating)
        }
        IrInst::BinOp { op, mode, .. } => {
            (matches!(mode, ArithMode::Wrapping | ArithMode::Saturating)
                && matches!(
                    op,
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul | IrBinOp::Shl | IrBinOp::Shr
                ))
                || matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                )
        }
        _ => false,
    }
}

pub fn dce(func: &mut IrFunction) -> bool {
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            *uses.entry(v).or_default() += 1;
        }
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        let before = bb.insts.len();
        bb.insts.retain(|inst| {
            if is_pure_inst(inst)
                && let Some(d) = inst.dst()
                && uses.get(&d).copied().unwrap_or(0) == 0
            {
                return false;
            }
            true
        });
        if bb.insts.len() < before {
            changed = true;
        }
    }
    changed
}

/// Root-seeded aggressive DCE across pure instructions and non-address-taken local slots (#245).
/// Eliminates self-referential dead local update cycles inside loops (such as `Cursor`/`CursorMut`
/// `rem_slot` decrements after `strip_disabled_asserts` removes bounds assertions in `--release`).
pub fn eliminate_dead_local_cycles(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    let mut def_map: HashMap<ValueId, (usize, usize)> = HashMap::new();
    let mut stores_by_slot: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_map.insert(d, (bi, ii));
            }
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    addr_taken.insert(*slot);
                }
                IrInst::StoreLocal { slot, .. } => {
                    stores_by_slot.entry(*slot).or_default().push((bi, ii));
                }
                _ => {}
            }
        }
    }

    let mut live_insts: HashSet<(usize, usize)> = HashSet::new();
    let mut live_slots: HashSet<SlotId> = HashSet::new();
    let mut work: Vec<(usize, usize)> = Vec::new();

    // Seed roots: terminators and any instruction with observable side effects.
    for (bi, bb) in func.blocks.iter().enumerate() {
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&loc) = def_map.get(&v)
            && live_insts.insert(loc)
        {
            work.push(loc);
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            let is_removable = is_pure_inst(inst)
                || matches!(inst, IrInst::StoreLocal { slot, .. } if !addr_taken.contains(slot));
            if !is_removable && live_insts.insert((bi, ii)) {
                work.push((bi, ii));
            }
        }
    }

    // Backwards reachability over SSA defs and local slot reads -> writes.
    while let Some((bi, ii)) = work.pop() {
        let inst = &func.blocks[bi].insts[ii];
        inst.for_each_use(|u| {
            if let Some(&loc) = def_map.get(&u)
                && live_insts.insert(loc)
            {
                work.push(loc);
            }
        });
        if let IrInst::LoadLocal { slot, .. } = inst
            && live_slots.insert(*slot)
            && let Some(stores) = stores_by_slot.get(slot)
        {
            for &st_loc in stores {
                if live_insts.insert(st_loc) {
                    work.push(st_loc);
                }
            }
        }
    }

    let mut changed = false;
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let before = bb.insts.len();
        let mut idx = 0usize;
        bb.insts.retain(|_| {
            let keep = live_insts.contains(&(bi, idx));
            idx += 1;
            keep
        });
        if bb.insts.len() < before {
            changed = true;
        }
    }
    changed
}

/// B2a (#97, `OptGoal::Speed` only): correlated-branch jump threading via path
/// duplication. When a small join block `J` (1..=6 non-Phi pure/scalar insts)
/// has a single leading `Phi` whose incoming value from predecessor `P` is a
/// constant that statically determines `J`'s terminating `Branch`, duplicate
/// `J`'s body into a dedicated block `J_dup` ending in `Goto(known_target)` and
/// redirect `P -> J_dup`.
pub fn thread_correlated_branches(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    for _ in 0..8 {
        let loop_blocks: HashSet<BlockId> = crate::cfg::Cfg::build(func)
            .natural_loops()
            .iter()
            .flat_map(|lp| lp.body.iter().copied())
            .collect();
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut bb_idx_map: HashMap<BlockId, usize> = HashMap::new();
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut external_use: HashSet<ValueId> = HashSet::new();

        for (bi, bb) in func.blocks.iter().enumerate() {
            bb_idx_map.insert(bb.id, bi);
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bb.id);
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_vals.insert(*dst, *val);
                    }
                    IrInst::ConstBool { dst, val } => {
                        const_vals.insert(*dst, i64::from(*val));
                    }
                    _ => {}
                }
            }
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if def_block.get(&v).copied() != Some(bb.id) {
                        external_use.insert(v);
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if def_block.get(&v).copied() != Some(bb.id) {
                        external_use.insert(v);
                    }
                }
                _ => {}
            }
        }

        let mut plan: Option<(usize, BlockId, ValueId, IrType, i64, BlockId)> = None;
        for (ji, jbb) in func.blocks.iter().enumerate() {
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = jbb.term
            else {
                continue;
            };
            if then_bb == else_bb
                || jbb.insts.len() < 2
                || jbb.insts.len() > 7
                || loop_blocks.contains(&jbb.id)
            {
                continue;
            }
            // Require exactly 1 leading Phi and 1..=6 non-Phi instructions.
            let IrInst::Phi {
                dst: phi_dst,
                ty: phi_ty,
                incoming,
            } = &jbb.insts[0]
            else {
                continue;
            };
            if incoming.len() < 2 {
                continue;
            }
            let body = &jbb.insts[1..];
            if body.iter().any(|i| {
                matches!(
                    i,
                    IrInst::Phi { .. }
                        | IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::InlineAsm { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::MemCopy { .. }
                        | IrInst::MemSet { .. }
                        | IrInst::BcdCompare { .. }
                        | IrInst::BcdRight { .. }
                        | IrInst::BcdChain { .. }
                        | IrInst::BcdChainConst { .. }
                        | IrInst::BcdFromInt { .. }
                )
            }) {
                continue;
            }
            // No value defined inside `J` may escape `J`.
            if jbb
                .insts
                .iter()
                .filter_map(IrInst::dst)
                .any(|d| external_use.contains(&d))
            {
                continue;
            }

            // Check if `cond` is directly `phi_dst` or a comparison of `phi_dst` against a constant.
            let eval_cond = |pv: i64| -> Option<bool> {
                if cond == *phi_dst {
                    return Some(pv != 0);
                }
                let cmp_inst = body.iter().find(|i| i.dst() == Some(cond))?;
                let IrInst::BinOp { op, lhs, rhs, .. } = cmp_inst else {
                    return None;
                };
                let (l, r) = if *lhs == *phi_dst {
                    (pv, *const_vals.get(rhs)?)
                } else if *rhs == *phi_dst {
                    (*const_vals.get(lhs)?, pv)
                } else {
                    return None;
                };
                match op {
                    IrBinOp::Eq => Some(l == r),
                    IrBinOp::Ne => Some(l != r),
                    IrBinOp::Lt => Some(l < r),
                    IrBinOp::Le => Some(l <= r),
                    IrBinOp::Gt => Some(l > r),
                    IrBinOp::Ge => Some(l >= r),
                    _ => None,
                }
            };

            for &(pred_id, inc_v) in incoming {
                if pred_id == jbb.id {
                    continue;
                }
                if let Some(&cv) = const_vals.get(&inc_v)
                    && let Some(branch_taken) = eval_cond(cv)
                {
                    let target = if branch_taken { then_bb } else { else_bb };
                    // Ensure `target` has no Phi referencing `jbb.id` whose incoming value
                    // wouldn't trivially duplicate, or handle updating it cleanly.
                    plan = Some((ji, pred_id, *phi_dst, phi_ty.clone(), cv, target));
                    break;
                }
            }
            if plan.is_some() {
                break;
            }
        }

        let Some((ji, pred_id, phi_dst, phi_ty, const_val, target_bb)) = plan else {
            break;
        };
        let Some(&pi) = bb_idx_map.get(&pred_id) else {
            break;
        };
        let j_id = func.blocks[ji].id;
        let dup_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;

        // Build `J_dup` with fresh ValueIds and `phi_dst` replaced by `const_val`.
        let mut vmap: HashMap<ValueId, ValueId> = HashMap::new();
        let const_v = func.next_val;
        func.next_val += 1;
        vmap.insert(phi_dst, const_v);

        let mut dup_insts = Vec::with_capacity(func.blocks[ji].insts.len());
        dup_insts.push(if phi_ty == IrType::Bool {
            IrInst::ConstBool {
                dst: const_v,
                val: const_val != 0,
            }
        } else {
            IrInst::ConstInt {
                dst: const_v,
                ty: phi_ty,
                val: const_val,
            }
        });
        let orig_body = func.blocks[ji].insts[1..].to_vec();
        for mut inst in orig_body {
            inst.for_each_use_mut(|v| {
                if let Some(&nv) = vmap.get(v) {
                    *v = nv;
                }
            });
            if let Some(d_ref) = inst.dst_mut() {
                let old_d = *d_ref;
                let new_d = func.next_val;
                func.next_val += 1;
                vmap.insert(old_d, new_d);
                *d_ref = new_d;
            }
            dup_insts.push(inst);
        }

        // Redirect `pred_id`'s edge `j_id -> dup_id`.
        match &mut func.blocks[pi].term {
            Terminator::Goto(t) if *t == j_id => *t = dup_id,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == j_id {
                    *then_bb = dup_id;
                }
                if *else_bb == j_id {
                    *else_bb = dup_id;
                }
            }
            _ => break,
        }

        // Remove `pred_id` from `J`'s Phi incoming list.
        if let IrInst::Phi { incoming, .. } = &mut func.blocks[ji].insts[0] {
            incoming.retain(|&(bid, _)| bid != pred_id);
        }

        // If `target_bb` has any Phi referencing `j_id`, add `(dup_id, same_val)` (all values are defined outside `J`).
        if let Some(&ti) = bb_idx_map.get(&target_bb) {
            for inst in &mut func.blocks[ti].insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    if let Some(&(_, v)) = incoming.iter().find(|&&(bid, _)| bid == j_id) {
                        incoming.push((dup_id, v));
                    }
                } else {
                    break;
                }
            }
        }

        func.blocks.push(BasicBlock {
            id: dup_id,
            insts: dup_insts,
            term: Terminator::Goto(target_bb),
        });
        any_changed = true;
    }
    any_changed
}

/// Folds bounded unsigned absolute-difference diamonds into a single shifted-range test (#764):
/// `(if x >= C { x -% C } else { C -% x }) <= D` -> `(x -% (C - D)) <= (2 * D)`
/// whenever `D <= C` and `C + D <= T::MAX` (so neither endpoint wraps across `0` or `T::MAX`).
pub(super) fn fold_unsigned_abs_diff_bounds(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    loop {
        let mut const_ints: HashMap<ValueId, (IntType, i64)> = HashMap::new();
        let mut pred_count: HashMap<BlockId, usize> = HashMap::new();
        let mut use_count: HashMap<ValueId, usize> = HashMap::new();
        let mut id_to_idx: HashMap<BlockId, usize> = HashMap::new();
        for (idx, bb) in func.blocks.iter().enumerate() {
            id_to_idx.insert(bb.id, idx);
            for inst in &bb.insts {
                if let IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(it),
                    val,
                } = inst
                {
                    const_ints.insert(*dst, (*it, *val));
                }
                inst.for_each_use(|v| *use_count.entry(v).or_insert(0) += 1);
            }
            match bb.term {
                Terminator::Goto(t) => *pred_count.entry(t).or_insert(0) += 1,
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    *use_count.entry(cond).or_insert(0) += 1;
                    *pred_count.entry(then_bb).or_insert(0) += 1;
                    *pred_count.entry(else_bb).or_insert(0) += 1;
                }
                Terminator::Return(Some(v)) => *use_count.entry(v).or_insert(0) += 1,
                _ => {}
            }
        }

        struct AbsDiffMatch {
            pi: usize,
            mi: usize,
            phi_idx: usize,
            cmp_idx: usize,
            it: IntType,
            x_val: ValueId,
            lo: i64,
            span: i64,
            is_le: bool,
        }
        let mut matched: Option<AbsDiffMatch> = None;

        'outer: for (pi, pred_bb) in func.blocks.iter().enumerate() {
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = pred_bb.term
            else {
                continue;
            };
            if then_bb == else_bb
                || pred_count.get(&then_bb).copied() != Some(1)
                || pred_count.get(&else_bb).copied() != Some(1)
            {
                continue;
            }
            let (Some(&ti), Some(&ei)) = (id_to_idx.get(&then_bb), id_to_idx.get(&else_bb)) else {
                continue;
            };
            let (&Terminator::Goto(m_t), &Terminator::Goto(m_e)) =
                (&func.blocks[ti].term, &func.blocks[ei].term)
            else {
                continue;
            };
            if m_t != m_e || pred_count.get(&m_t).copied() != Some(2) {
                continue;
            }
            let Some(&mi) = id_to_idx.get(&m_t) else {
                continue;
            };

            // Match `cond = (x >= C | x > C | x <= C | x < C)` on an unsigned integer type.
            let cond_match = pred_bb.insts.iter().find_map(|inst| {
                let IrInst::BinOp {
                    dst,
                    op,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } = inst
                else {
                    return None;
                };
                if *dst != cond || it.is_signed() {
                    return None;
                }
                if let Some(&(cit, c)) = const_ints.get(rhs)
                    && cit == *it
                {
                    match op {
                        IrBinOp::Ge | IrBinOp::Gt => Some((*it, *lhs, c, true)),
                        IrBinOp::Lt | IrBinOp::Le => Some((*it, *lhs, c, false)),
                        _ => None,
                    }
                } else if let Some(&(cit, c)) = const_ints.get(lhs)
                    && cit == *it
                {
                    match op {
                        IrBinOp::Le | IrBinOp::Lt => Some((*it, *rhs, c, true)),
                        IrBinOp::Gt | IrBinOp::Ge => Some((*it, *rhs, c, false)),
                        _ => None,
                    }
                } else {
                    None
                }
            });
            let Some((it, x_val, c_val, then_is_x_sub_c)) = cond_match else {
                continue;
            };

            // Verify both arms contain only `ConstInt` + a single wrapping `Sub` (`x -% C` vs `C -% x`).
            let check_arm = |bb: &BasicBlock, expect_x_sub_c: bool| -> Option<ValueId> {
                let mut sub_dst = None;
                for inst in &bb.insts {
                    match inst {
                        IrInst::ConstInt { .. } => {}
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(sit),
                            lhs,
                            rhs,
                            ..
                        } if *sit == it && sub_dst.is_none() => {
                            let ok = if expect_x_sub_c {
                                *lhs == x_val && const_ints.get(rhs).copied() == Some((it, c_val))
                            } else {
                                *rhs == x_val && const_ints.get(lhs).copied() == Some((it, c_val))
                            };
                            if !ok {
                                return None;
                            }
                            sub_dst = Some(*dst);
                        }
                        _ => return None,
                    }
                }
                sub_dst
            };
            let (Some(d_then), Some(d_else)) = (
                check_arm(&func.blocks[ti], then_is_x_sub_c),
                check_arm(&func.blocks[ei], !then_is_x_sub_c),
            ) else {
                continue;
            };
            if use_count.get(&d_then).copied() != Some(1)
                || use_count.get(&d_else).copied() != Some(1)
            {
                continue;
            }

            // Merge block must have a single Phi merging `(then_bb, d_then)` and `(else_bb, d_else)`
            // whose sole use is a constant bound comparison `abs_diff <= D` (or `<`, `>`, `>=`).
            let merge_bb = &func.blocks[mi];
            let phi_count = merge_bb
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::Phi { .. }))
                .count();
            if phi_count != 1 {
                continue;
            }
            let Some(phi_idx) = merge_bb
                .insts
                .iter()
                .position(|i| matches!(i, IrInst::Phi { .. }))
            else {
                continue;
            };
            let IrInst::Phi {
                dst: abs_val,
                ty: IrType::Int(phi_it),
                ref incoming,
            } = merge_bb.insts[phi_idx]
            else {
                continue;
            };
            if phi_it != it
                || use_count.get(&abs_val).copied() != Some(1)
                || incoming.len() != 2
                || !incoming.contains(&(then_bb, d_then))
                || !incoming.contains(&(else_bb, d_else))
            {
                continue;
            }

            for (cmp_idx, inst) in merge_bb.insts.iter().enumerate() {
                let IrInst::BinOp {
                    op,
                    ty: IrType::Int(cit),
                    lhs,
                    rhs,
                    ..
                } = inst
                else {
                    continue;
                };
                if *cit != it {
                    continue;
                }
                let bound_match = if *lhs == abs_val
                    && let Some(&(dit, d)) = const_ints.get(rhs)
                    && dit == it
                {
                    match op {
                        IrBinOp::Le => Some((true, d)),
                        IrBinOp::Lt if d > 0 => Some((true, d - 1)),
                        IrBinOp::Gt => Some((false, d)),
                        IrBinOp::Ge if d > 0 => Some((false, d - 1)),
                        _ => None,
                    }
                } else if *rhs == abs_val
                    && let Some(&(dit, d)) = const_ints.get(lhs)
                    && dit == it
                {
                    match op {
                        IrBinOp::Ge => Some((true, d)),
                        IrBinOp::Gt if d > 0 => Some((true, d - 1)),
                        IrBinOp::Lt => Some((false, d)),
                        IrBinOp::Le if d > 0 => Some((false, d - 1)),
                        _ => None,
                    }
                } else {
                    None
                };
                let Some((is_le, d_le)) = bound_match else {
                    continue;
                };
                let c_u = u128::from(c_val as u64);
                let d_u = u128::from(d_le as u64);
                let max_u = u128::from(it.max_i64() as u64);
                // Must prove both endpoints `[C - D, C + D]` stay inside `[0, T::MAX]`.
                if d_u <= c_u && c_u + d_u <= max_u {
                    let lo = (c_u - d_u) as i64;
                    let span = (2 * d_u) as i64;
                    matched = Some(AbsDiffMatch {
                        pi,
                        mi,
                        phi_idx,
                        cmp_idx,
                        it,
                        x_val,
                        lo,
                        span,
                        is_le,
                    });
                    break 'outer;
                }
            }
        }

        let Some(AbsDiffMatch {
            pi,
            mi,
            phi_idx,
            cmp_idx,
            it,
            x_val,
            lo,
            span,
            is_le,
        }) = matched
        else {
            break;
        };
        let merge_id = func.blocks[mi].id;
        func.blocks[pi].term = Terminator::Goto(merge_id);
        let c_lo = func.next_val;
        func.next_val += 1;
        let c_span = func.next_val;
        func.next_val += 1;
        let shifted = func.next_val;
        func.next_val += 1;
        let cmp_dst = func.blocks[mi].insts[cmp_idx].dst().unwrap();
        let site_id = match func.blocks[mi].insts[cmp_idx] {
            IrInst::BinOp { site_id, .. } => site_id,
            _ => 0,
        };
        let mut new_insts = Vec::with_capacity(func.blocks[mi].insts.len() + 2);
        for (i, inst) in func.blocks[mi].insts.iter().enumerate() {
            if i == phi_idx {
                continue;
            }
            if i == cmp_idx {
                new_insts.push(IrInst::ConstInt {
                    dst: c_lo,
                    ty: IrType::Int(it),
                    val: lo,
                });
                new_insts.push(IrInst::ConstInt {
                    dst: c_span,
                    ty: IrType::Int(it),
                    val: span,
                });
                new_insts.push(IrInst::BinOp {
                    dst: shifted,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(it),
                    lhs: x_val,
                    rhs: c_lo,
                    site_id,
                });
                new_insts.push(IrInst::BinOp {
                    dst: cmp_dst,
                    op: if is_le { IrBinOp::Le } else { IrBinOp::Gt },
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(it),
                    lhs: shifted,
                    rhs: c_span,
                    site_id,
                });
            } else {
                new_insts.push(inst.clone());
            }
        }
        func.blocks[mi].insts = new_insts;
        any_changed = true;
    }
    any_changed
}

/// Fuses two-sided constant-bound 16-bit range tests (`x >= LO && x <= HI`, `x >= LO && x < HI`,
/// and negated `x < LO || x > HI`) on `i16` or `u16` into a single unsigned range check
/// `((x -% LO) as u16) <= (HI - LO) as u16` (#791).
pub(crate) fn fuse_two_sided_16bit_range_tests(func: &mut IrFunction) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }

    #[derive(Clone, PartialEq, Eq)]
    enum RangeSrc {
        Val(ValueId),
        Local(SlotId),
        Global(u32, u16),
        Field(ValueId, u16),
    }

    fn invert_cmp(op: IrBinOp) -> Option<IrBinOp> {
        match op {
            IrBinOp::Lt => Some(IrBinOp::Ge),
            IrBinOp::Le => Some(IrBinOp::Gt),
            IrBinOp::Gt => Some(IrBinOp::Le),
            IrBinOp::Ge => Some(IrBinOp::Lt),
            _ => None,
        }
    }

    fn flip_cmp(op: IrBinOp) -> Option<IrBinOp> {
        match op {
            IrBinOp::Lt => Some(IrBinOp::Gt),
            IrBinOp::Le => Some(IrBinOp::Ge),
            IrBinOp::Gt => Some(IrBinOp::Lt),
            IrBinOp::Ge => Some(IrBinOp::Le),
            _ => None,
        }
    }

    fn cmp_to_interval(op: IrBinOp, c: i64, it: IntType) -> Option<(i64, i64)> {
        let min_v = it.min_i64();
        let max_v = it.max_i64();
        match op {
            IrBinOp::Ge => Some((c.max(min_v), max_v)),
            IrBinOp::Gt => (c < max_v).then_some(((c + 1).max(min_v), max_v)),
            IrBinOp::Le => Some((min_v, c.min(max_v))),
            IrBinOp::Lt => (c > min_v).then_some((min_v, (c - 1).min(max_v))),
            _ => None,
        }
    }

    fn resolve_src(bb: &BasicBlock, val: ValueId) -> RangeSrc {
        let mut globals: HashMap<ValueId, (u32, u16)> = HashMap::new();
        let mut fields: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        for inst in &bb.insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    globals.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(g, off)) = globals.get(base)
                        && let Some(sum) = off.checked_add(*byte_offset)
                    {
                        globals.insert(*dst, (g, sum));
                    } else {
                        fields.insert(*dst, (*base, *byte_offset));
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if *dst == val => {
                    return RangeSrc::Local(*slot);
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } if *dst == val => {
                    if let Some(&(g, off)) = globals.get(addr) {
                        return RangeSrc::Global(g, off);
                    }
                    if let Some(&(base, off)) = fields.get(addr) {
                        return RangeSrc::Field(base, off);
                    }
                }
                _ => {}
            }
        }
        RangeSrc::Val(val)
    }

    fn extract_bound(
        bb: &BasicBlock,
        cond: ValueId,
    ) -> Option<(ValueId, IntType, IrBinOp, i64, usize)> {
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    consts.insert(*dst, *val);
                }
                IrInst::BinOp {
                    dst,
                    op,
                    ty:
                        IrType::Int(it @ (IntType::I16 | IntType::U16))
                        | IrType::Fixed {
                            base: it @ (IntType::I16 | IntType::U16),
                            ..
                        },
                    lhs,
                    rhs,
                    ..
                } if *dst == cond => {
                    if let Some(&c) = consts.get(rhs)
                        && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                    {
                        return Some((*lhs, *it, *op, c, ii));
                    }
                    if let Some(&c) = consts.get(lhs)
                        && let Some(flipped) = flip_cmp(*op)
                    {
                        return Some((*rhs, *it, flipped, c, ii));
                    }
                }
                _ => {}
            }
        }
        None
    }

    let mut any_changed = false;
    loop {
        let id_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => *pred_counts.entry(t).or_default() += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *pred_counts.entry(then_bb).or_default() += 1;
                    if else_bb != then_bb {
                        *pred_counts.entry(else_bb).or_default() += 1;
                    }
                }
                _ => {}
            }
        }

        // Collect all external uses of values defined in each block.
        let mut def_block: HashMap<ValueId, usize> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bi);
                }
            }
        }
        let mut has_ext_use = vec![false; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if let Some(&db) = def_block.get(&v)
                        && db != bi
                    {
                        has_ext_use[db] = true;
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && let Some(&db) = def_block.get(&v)
                && db != bi
            {
                has_ext_use[db] = true;
            }
        }

        struct TwoSidedRangeMatch {
            ai: usize,
            bi: usize,
            x_a: ValueId,
            it: IntType,
            lo: i64,
            width: u16,
            pass_id: BlockId,
            fail_id: BlockId,
        }
        let mut matched: Option<TwoSidedRangeMatch> = None;

        for (ai, bb_a) in func.blocks.iter().enumerate() {
            let Terminator::Branch {
                cond: cond_a,
                then_bb: then_a,
                else_bb: else_a,
            } = bb_a.term
            else {
                continue;
            };
            if then_a == else_a {
                continue;
            }
            let Some((x_a, it_a, op_a, c_a, cmp_a_idx)) = extract_bound(bb_a, cond_a) else {
                continue;
            };
            // Ensure no memory-writing / side-effecting instruction runs after `x_a` in `bb_a`.
            if bb_a.insts[(cmp_a_idx + 1)..]
                .iter()
                .any(|inst| !is_pure_inst(inst))
            {
                continue;
            }
            let src_a = resolve_src(bb_a, x_a);

            // Try both outgoing edges of `bb_a`:
            // - `a_true_to_b = true`:  conjunction (`P1 && ...`), `bb_b = then_a`, `shared = else_a`
            // - `a_true_to_b = false`: disjunction (`P1 || ...`), `bb_b = else_a`, `shared = then_a`
            for (a_true_to_b, b_id, shared_id) in [(true, then_a, else_a), (false, else_a, then_a)]
            {
                if pred_counts.get(&b_id).copied().unwrap_or(0) != 1 || b_id == bb_a.id {
                    continue;
                }
                let Some(&bi) = id_to_idx.get(&b_id) else {
                    continue;
                };
                if has_ext_use[bi] {
                    continue;
                }
                let bb_b = &func.blocks[bi];
                if bb_b.insts.iter().any(|inst| !is_pure_inst(inst)) {
                    continue;
                }
                let Terminator::Branch {
                    cond: cond_b,
                    then_bb: then_b,
                    else_bb: else_b,
                } = bb_b.term
                else {
                    continue;
                };
                if then_b == else_b || (then_b != shared_id && else_b != shared_id) {
                    continue;
                }
                let Some((x_b, it_b, op_b, c_b, _)) = extract_bound(bb_b, cond_b) else {
                    continue;
                };
                if it_b != it_a {
                    continue;
                }
                let same_x = x_a == x_b || src_a == resolve_src(bb_b, x_b);
                if !same_x {
                    continue;
                }

                // Determine the effective conjunction condition that reaches `other_id` (not `shared_id`):
                // - If `a_true_to_b`: `bb_a` enters `bb_b` when `P1` holds (`eff_op_a = op_a`).
                // - If `!a_true_to_b`: `bb_a` enters `bb_b` when `!P1` holds (`eff_op_a = !op_a`).
                // - In `bb_b`, `other_id` is reached on `then_b` (`eff_op_b = op_b`) or `else_b` (`eff_op_b = !op_b`).
                let (other_id, b_true_to_other) = if else_b == shared_id {
                    (then_b, true)
                } else {
                    (else_b, false)
                };
                let Some(eff_op_a) = (if a_true_to_b {
                    Some(op_a)
                } else {
                    invert_cmp(op_a)
                }) else {
                    continue;
                };
                let Some(eff_op_b) = (if b_true_to_other {
                    Some(op_b)
                } else {
                    invert_cmp(op_b)
                }) else {
                    continue;
                };
                let (Some((lo1, hi1)), Some((lo2, hi2))) = (
                    cmp_to_interval(eff_op_a, c_a, it_a),
                    cmp_to_interval(eff_op_b, c_b, it_a),
                ) else {
                    continue;
                };
                let lo = lo1.max(lo2);
                let hi = hi1.min(hi2);
                // Require a true two-sided range strictly inside `[min, max]` with `lo <= hi`.
                if lo <= it_a.min_i64() || hi >= it_a.max_i64() || lo > hi {
                    continue;
                }
                let width_i64 = hi - lo;
                if !(0..65535).contains(&width_i64) {
                    continue;
                }

                // Verify Phi compatibility in `shared_id` (where `bb_a` and `bb_b` both jump).
                if let Some(&si) = id_to_idx.get(&shared_id) {
                    let phi_ok = func.blocks[si].insts.iter().all(|inst| {
                        let IrInst::Phi { incoming, .. } = inst else {
                            return true;
                        };
                        let va = incoming
                            .iter()
                            .find(|&&(p, _)| p == bb_a.id)
                            .map(|&(_, v)| v);
                        let vb = incoming.iter().find(|&&(p, _)| p == b_id).map(|&(_, v)| v);
                        match (va, vb) {
                            (Some(a), Some(b)) => a == b,
                            _ => true,
                        }
                    });
                    if !phi_ok {
                        continue;
                    }
                }

                matched = Some(TwoSidedRangeMatch {
                    ai,
                    bi,
                    x_a,
                    it: it_a,
                    lo,
                    width: width_i64 as u16,
                    pass_id: other_id,
                    fail_id: shared_id,
                });
                break;
            }
            if matched.is_some() {
                break;
            }
        }

        let Some(TwoSidedRangeMatch {
            ai,
            bi,
            x_a,
            it,
            lo,
            width,
            pass_id,
            fail_id,
        }) = matched
        else {
            break;
        };
        let a_id = func.blocks[ai].id;
        let b_id = func.blocks[bi].id;

        // Update Phis in `pass_id` (replace `b_id` -> `a_id`) and `fail_id` (drop duplicate `b_id`).
        if let Some(&pi) = id_to_idx.get(&pass_id) {
            for inst in &mut func.blocks[pi].insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred, _) in incoming.iter_mut() {
                        if *pred == b_id {
                            *pred = a_id;
                        }
                    }
                }
            }
        }
        if let Some(&fi) = id_to_idx.get(&fail_id) {
            for inst in &mut func.blocks[fi].insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    incoming.retain(|&(pred, _)| pred != b_id);
                }
            }
        }

        // Emit `((x_a -% lo) as u16) <= width` in `bb_a` and branch directly to `pass_id` / `fail_id`.
        let u16_ty = IrType::Int(IntType::U16);
        let mut alloc = || {
            let v = func.next_val;
            func.next_val += 1;
            v
        };
        let x_u16 = if it == IntType::I16 {
            let cv = alloc();
            func.blocks[ai].insts.push(IrInst::Cast {
                dst: cv,
                val: x_a,
                from_ty: IrType::Int(IntType::I16),
                to_ty: u16_ty.clone(),
            });
            cv
        } else {
            x_a
        };
        let diff_v = if lo == 0 {
            x_u16
        } else {
            let lo_v = alloc();
            let sub_v = alloc();
            func.blocks[ai].insts.push(IrInst::ConstInt {
                dst: lo_v,
                ty: u16_ty.clone(),
                val: i64::from(lo as u16),
            });
            func.blocks[ai].insts.push(IrInst::BinOp {
                dst: sub_v,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: x_u16,
                rhs: lo_v,
                site_id: 0,
            });
            sub_v
        };
        let w_v = alloc();
        let cmp_v = alloc();
        func.blocks[ai].insts.push(IrInst::ConstInt {
            dst: w_v,
            ty: u16_ty.clone(),
            val: i64::from(width),
        });
        func.blocks[ai].insts.push(IrInst::BinOp {
            dst: cmp_v,
            op: IrBinOp::Le,
            mode: ArithMode::Wrapping,
            ty: u16_ty,
            lhs: diff_v,
            rhs: w_v,
            site_id: 0,
        });
        func.blocks[ai].term = Terminator::Branch {
            cond: cmp_v,
            then_bb: pass_id,
            else_bb: fail_id,
        };
        // Remove now-unreachable `bb_b`.
        func.blocks.remove(bi);
        any_changed = true;
    }

    any_changed
}
