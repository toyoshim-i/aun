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
        bb.term.for_each_use(|v| {
            *use_counts.entry(v).or_insert(0) += 1;
        });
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
        bb.term.remap_uses(&resolve);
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
                    IrInst::BitCount {
                        dst,
                        op,
                        src_ty,
                        val,
                        ..
                    } => const_ints.get(val).map(|&(_, v)| IrInst::ConstInt {
                        dst: *dst,
                        ty: IrType::Int(IntType::U8),
                        val: i64::from(crate::bitcount::eval_bitcount(*op, *src_ty, v)),
                    }),
                    IrInst::Cast {
                        dst,
                        from_ty,
                        to_ty,
                        val,
                    } => {
                        let cv = const_ints
                            .get(val)
                            .map(|&(it, v)| crate::sccp::ConstVal::Int(it, v))
                            .or_else(|| {
                                const_fixed.get(val).map(|&(base, frac_bits, v)| {
                                    crate::sccp::ConstVal::Fixed(base, frac_bits, v)
                                })
                            })
                            .or_else(|| {
                                const_bools
                                    .get(val)
                                    .map(|&b| crate::sccp::ConstVal::Bool(b))
                            });
                        cv.and_then(|c| crate::sccp::eval_cast(from_ty, to_ty, c))
                            .map(|c| c.to_inst(*dst))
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
                        let lookup = |vid: &ValueId| {
                            const_ints
                                .get(vid)
                                .map(|&(it, v)| crate::sccp::ConstVal::Int(it, v))
                                .or_else(|| {
                                    const_fixed.get(vid).map(|&(base, frac_bits, v)| {
                                        crate::sccp::ConstVal::Fixed(base, frac_bits, v)
                                    })
                                })
                                .or_else(|| {
                                    const_bools
                                        .get(vid)
                                        .map(|&b| crate::sccp::ConstVal::Bool(b))
                                })
                        };
                        if let (Some(lc), Some(rc)) = (lookup(lhs), lookup(rhs)) {
                            crate::sccp::eval_binop(*op, *mode, ty, lc, rc)
                                .map(|cv| cv.to_inst(*dst))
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
                        IrInst::ConstInt {
                            dst,
                            ty: IrType::Fixed { base, frac_bits },
                            val,
                        } => {
                            const_fixed.insert(*dst, (*base, *frac_bits, *val));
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
                    // #538 / #1011: On 32-bit+ targets without native divmod at this width,
                    // rewrite `x % C` into `x -% (q *% C)` when `q = x / C` was already computed
                    // in the same block. Skip when the target's hardware division natively
                    // produces both quotient and remainder (e.g. M68k `divu.w`/`divs.w`).
                    if cfg.data_layout.pointer_bytes >= 4
                        && it.byte_size() > cfg.native_divmod_max_bytes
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

pub(super) fn simplify_insts_and_branches(func: &mut IrFunction, check_bounds: bool) -> bool {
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
    let mut static_base_vals: HashSet<ValueId> = HashSet::new();
    let mut u8_add_const_vals: HashMap<ValueId, (ValueId, u64)> = HashMap::new();

    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, .. } | IrInst::AddrLocal { dst, .. } => {
                    static_base_vals.insert(*dst);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16 | IntType::U32),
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
                    if static_base_vals.contains(base) {
                        static_base_vals.insert(*dst);
                    }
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
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping | ArithMode::Checked,
                    ty: IrType::Int(IntType::U16 | IntType::U32),
                    lhs,
                    rhs,
                    ..
                } => {
                    // `(x_u8 as u16/u32) + c` with `0 < c <= 0xFF00` never wraps or overflows
                    // `u16`/`u32` (max sum = 255 + 0xFF00 = 0xFFFF).
                    let pair = u8_zext_vals
                        .get(lhs)
                        .and_then(|&u8_v| const_ints.get(rhs).map(|&c| (u8_v, c)))
                        .or_else(|| {
                            u8_zext_vals
                                .get(rhs)
                                .and_then(|&u8_v| const_ints.get(lhs).map(|&c| (u8_v, c)))
                        });
                    if let Some((u8_v, c)) = pair
                        && c > 0
                        && c <= 0xFF00
                    {
                        u8_add_const_vals.insert(*dst, (u8_v, c as u64));
                    }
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
    let mut next_val = func.next_val;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut drop = vec![false; bb.insts.len()];
        let mut pre_inserts: Vec<(usize, IrInst)> = Vec::new();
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
                    } else if (*len == 0 || !check_bounds)
                        && let Some(&(u8_v, c_add)) = u8_add_const_vals.get(index)
                        && let Some(off) = c_add
                            .checked_mul(*elem_size as u64)
                            .and_then(|o| u16::try_from(o).ok())
                    {
                        if static_base_vals.contains(base) {
                            let (root, total_off) = if let Some(&(r, off1)) = field_addrs.get(base)
                                && let Some(sum) = off1.checked_add(off)
                            {
                                (r, sum)
                            } else {
                                (*base, off)
                            };
                            let shifted_base = next_val;
                            next_val += 1;
                            pre_inserts.push((
                                ii,
                                IrInst::FieldAddr {
                                    dst: shifted_base,
                                    base: root,
                                    byte_offset: total_off,
                                },
                            ));
                            *base = shifted_base;
                            *index = u8_v;
                            *len = 0;
                            changed = true;
                        } else {
                            let indexed = next_val;
                            next_val += 1;
                            pre_inserts.push((
                                ii,
                                IrInst::IndexAddr {
                                    dst: indexed,
                                    base: *base,
                                    index: u8_v,
                                    elem_size: *elem_size,
                                    len: 0,
                                    site_id: 0,
                                },
                            ));
                            *inst = IrInst::FieldAddr {
                                dst: *dst,
                                base: indexed,
                                byte_offset: off,
                            };
                            changed = true;
                            continue;
                        }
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
        if !pre_inserts.is_empty() || drop.iter().any(|&d| d) {
            let mut new_insts = Vec::with_capacity(bb.insts.len() + pre_inserts.len());
            let mut pi = 0usize;
            for (idx, inst) in std::mem::take(&mut bb.insts).into_iter().enumerate() {
                while pi < pre_inserts.len() && pre_inserts[pi].0 == idx {
                    new_insts.push(pre_inserts[pi].1.clone());
                    pi += 1;
                }
                if !drop[idx] {
                    new_insts.push(inst);
                }
            }
            bb.insts = new_insts;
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
    func.next_val = next_val;
    if !remap.is_empty() {
        apply_val_remap(func, &remap);
    }
    changed
}

/// Fold redundant branches and remove empty or unreachable blocks after MIR rewrites.
pub fn simplify_cfg(func: &mut IrFunction) -> bool {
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

    // 2. Thread empty `Goto` trampoline blocks (never redirect away from entry block 0,
    //    and never thread across an edge entering a block with leading `Phi` nodes).
    let entry_id = func.blocks[0].id;
    let blocks_with_phi: HashSet<BlockId> = func
        .blocks
        .iter()
        .filter(|bb| {
            bb.insts
                .first()
                .is_some_and(|i| matches!(i, IrInst::Phi { .. }))
        })
        .map(|bb| bb.id)
        .collect();
    let mut empty_goto: HashMap<BlockId, BlockId> = HashMap::new();
    for bb in &func.blocks {
        if bb.id != entry_id
            && bb.insts.is_empty()
            && let Terminator::Goto(t) = bb.term
            && t != bb.id
            && !blocks_with_phi.contains(&t)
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
            bb.term.for_each_succ_mut(|t| {
                let nt = resolve(*t);
                if nt != *t {
                    *t = nt;
                    changed = true;
                }
            });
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
        func.blocks[idx].term.for_each_succ(|t| {
            if reachable.insert(t) {
                q.push_back(t);
            }
        });
    }
    if reachable.len() < func.blocks.len() {
        func.blocks.retain(|b| reachable.contains(&b.id));
        changed = true;
    }

    // 3b. Prune stale `Phi` incoming edges whose predecessor was removed or no longer targets
    //     the block (e.g. after constant branch folding, `finite`, or unreachable block removal),
    //     and collapse trivial single-value Phis before attempting single-pred block merges.
    let mut actual_preds: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for bb in &func.blocks {
        bb.term.for_each_succ(|t| {
            actual_preds.entry(t).or_default().insert(bb.id);
        });
    }
    let mut pruned_any_phi = false;
    for bb in &mut func.blocks {
        let preds = actual_preds.get(&bb.id);
        for inst in &mut bb.insts {
            let IrInst::Phi { incoming, .. } = inst else {
                break;
            };
            let before = incoming.len();
            incoming.retain(|&(pred, _)| preds.is_some_and(|ps| ps.contains(&pred)));
            if incoming.len() != before {
                pruned_any_phi = true;
                changed = true;
            }
        }
    }
    if (pruned_any_phi || !blocks_with_phi.is_empty()) && crate::ssa::simplify_trivial_phis(func) {
        changed = true;
    }

    // 4. Merge single-predecessor `Goto` chains (`A -> B` where `in_deg(B) == 1 && B != entry`)
    let n = func.blocks.len();
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut in_deg = vec![0usize; n];
    for bb in &func.blocks {
        bb.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_idx.get(&t) {
                in_deg[ti] += 1;
            }
        });
    }
    let has_leading_phi: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| {
            bb.insts
                .first()
                .is_some_and(|inst| matches!(inst, IrInst::Phi { .. }))
        })
        .collect();
    let mut dead = vec![false; n];
    let mut pred_remap: HashMap<BlockId, BlockId> = HashMap::new();
    for i in 0..n {
        if dead[i] {
            continue;
        }
        let src_id = func.blocks[i].id;
        while let Terminator::Goto(target) = func.blocks[i].term {
            if target == entry_id || target == src_id {
                break;
            }
            let Some(&tidx) = id_to_idx.get(&target) else {
                break;
            };
            if dead[tidx] || in_deg[tidx] != 1 || has_leading_phi[tidx] {
                break;
            }
            let target_insts = std::mem::take(&mut func.blocks[tidx].insts);
            let target_term = func.blocks[tidx].term.clone();
            func.blocks[i].insts.extend(target_insts);
            func.blocks[i].term = target_term;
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
            dead[tidx] = true;
            pred_remap.insert(target, src_id);
            changed = true;
        }
    }
    if !pred_remap.is_empty() {
        let mut idx = 0usize;
        func.blocks.retain(|_| {
            let keep = !dead[idx];
            idx += 1;
            keep
        });
        let mut resolved: HashMap<BlockId, BlockId> = HashMap::with_capacity(pred_remap.len());
        let mut resolve_pred = |b: BlockId| -> BlockId {
            if let Some(&r) = resolved.get(&b) {
                return r;
            }
            let mut cur = b;
            while let Some(&next) = pred_remap.get(&cur) {
                if let Some(&r) = resolved.get(&next) {
                    cur = r;
                    break;
                }
                cur = next;
            }
            let mut node = b;
            while node != cur {
                resolved.insert(node, cur);
                let Some(&next) = pred_remap.get(&node) else {
                    break;
                };
                node = next;
            }
            cur
        };
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                let IrInst::Phi { incoming, .. } = inst else {
                    break;
                };
                for (pred, _) in incoming {
                    if pred_remap.contains_key(pred) {
                        *pred = resolve_pred(*pred);
                    }
                }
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
        | IrInst::BitCount { .. }
        | IrInst::AddCarry { .. }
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
        bb.term.for_each_use(|v| *uses.entry(v).or_default() += 1);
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
        bb.term.for_each_use(|v| {
            if let Some(&loc) = def_map.get(&v)
                && live_insts.insert(loc)
            {
                work.push(loc);
            }
        });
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
            bb.term.for_each_use(|v| {
                if def_block.get(&v).copied() != Some(bb.id) {
                    external_use.insert(v);
                }
            });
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
                        | IrInst::InlineAsm(_)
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
            bb.term.for_each_use(|v| {
                *use_count.entry(v).or_insert(0) += 1;
            });
            bb.term.for_each_succ(|t| {
                *pred_count.entry(t).or_insert(0) += 1;
            });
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
