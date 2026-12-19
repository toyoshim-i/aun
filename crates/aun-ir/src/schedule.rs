//! Late local scheduling of non-trapping SSA arithmetic to shorten live ranges.
use crate::{ArithMode, IrBinOp, IrFunction, IrInst, IrType, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

// Score pressure after each instruction. Constants are rematerialized, and values
// used outside the block remain live through its end. Prefer lower peak pressure,
// then less total pressure; never trade a peak increase for a shorter interval.
fn pressure(insts: &[IrInst], live_out: &HashSet<ValueId>) -> (usize, usize) {
    let mut last = HashMap::new();
    for (i, inst) in insts.iter().enumerate() {
        inst.for_each_use(|v| {
            last.insert(v, i);
        });
    }
    for &v in live_out {
        last.insert(v, insts.len());
    }
    let mut live = Vec::new();
    let mut peak = 0;
    let mut area = 0;
    for (i, inst) in insts.iter().enumerate() {
        live.retain(|end| *end > i);
        if !matches!(
            inst,
            IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::FieldAddr { .. }
        ) && let Some(dst) = inst.dst()
            && let Some(&end) = last.get(&dst)
            && end > i
        {
            live.push(end);
        }
        peak = peak.max(live.len());
        area += live.len() * live.len();
    }
    (peak, area)
}

pub(crate) fn sink_product_chains(func: &mut IrFunction) {
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                use_blocks.entry(v).or_default().insert(bi);
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            use_blocks.entry(v).or_default().insert(bi);
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut live_out: HashSet<_> = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().any(|&b| b != bi))
            .map(|(&v, _)| v)
            .collect();
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            live_out.insert(v);
        }
        sink_products(&mut bb.insts, &live_out, true);
    }
}

pub(crate) fn sink_scalar_temps(func: &mut IrFunction) {
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                use_blocks.entry(v).or_default().insert(bi);
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            use_blocks.entry(v).or_default().insert(bi);
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut live_out: HashSet<_> = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().any(|&b| b != bi))
            .map(|(&v, _)| v)
            .collect();
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            live_out.insert(v);
        }
        sink_products(&mut bb.insts, &live_out, false);
        // Bound compile time and avoid repeatedly rescheduling entire large blocks.
        for _ in 0..2 {
            let mut changed = false;
            for i in (0..bb.insts.len()).rev() {
                let IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add | IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(ty),
                    ..
                } = &bb.insts[i]
                else {
                    continue;
                };
                if ty.byte_size() > 4 || live_out.contains(dst) {
                    continue;
                }
                let dst = *dst;
                let uses: Vec<_> = bb
                    .insts
                    .iter()
                    .enumerate()
                    .filter_map(|(j, inst)| {
                        let mut used = false;
                        inst.for_each_use(|v| used |= v == dst);
                        used.then_some(j)
                    })
                    .collect();
                let [first] = uses.as_slice() else {
                    continue;
                };
                if *first <= i + 2 || *first > i + 64 {
                    continue;
                }
                // SSA operands are immutable; the wrapping operation cannot trap or
                // access memory, so it can move across side effects within this block.
                let mut best_score = pressure(&bb.insts, &live_out);
                let mut best = i;
                for j in i + 1..*first {
                    let mut candidate = bb.insts.clone();
                    let inst = candidate.remove(i);
                    candidate.insert(j, inst);
                    let score = pressure(&candidate, &live_out);
                    if score < best_score {
                        best_score = score;
                        best = j;
                    }
                }
                if best != i {
                    let inst = bb.insts.remove(i);
                    bb.insts.insert(best, inst);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}

/// Folds single-use `select(x < 0, q -% 1, q)` (and reversed-operand variants) into
/// branchless `q +% (x >> 31)`, eliminating the comparison, zero constant, and decrement.
pub(crate) fn fold_sign_decrements(func: &mut IrFunction) {
    let mut uses = HashMap::<ValueId, usize>::new();
    let mut constants = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
            if let IrInst::ConstInt { dst, val, .. } = inst {
                constants.insert(*dst, *val);
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            *uses.entry(v).or_default() += 1;
        }
    }
    let ty = IrType::Int(crate::IntType::I32);
    for bb in &mut func.blocks {
        let mut defs = HashMap::new();
        let mut remove = HashSet::new();
        let mut replacements = HashMap::new();
        for (i, inst) in bb.insts.iter().enumerate() {
            if let Some(dst) = inst.dst() {
                defs.insert(dst, i);
            }
            let IrInst::Select {
                dst,
                cond,
                true_val,
                false_val,
                ty: t,
            } = inst
            else {
                continue;
            };
            if *t != ty {
                continue;
            }
            let Some(&cmp) = defs.get(cond) else { continue };
            let IrInst::BinOp {
                op,
                lhs,
                rhs,
                ty: cmp_ty,
                ..
            } = &bb.insts[cmp]
            else {
                continue;
            };
            if *cmp_ty != ty {
                continue;
            }
            let (x, dec, q) = match op {
                IrBinOp::Lt if constants.get(rhs) == Some(&0) => (lhs, true_val, false_val),
                IrBinOp::Ge if constants.get(rhs) == Some(&0) => (lhs, false_val, true_val),
                IrBinOp::Gt if constants.get(lhs) == Some(&0) => (rhs, true_val, false_val),
                IrBinOp::Le if constants.get(lhs) == Some(&0) => (rhs, false_val, true_val),
                _ => continue,
            };
            let Some(&sub) = defs.get(dec) else { continue };
            let IrInst::BinOp {
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                lhs: base,
                rhs: one,
                ty: sub_ty,
                site_id,
                ..
            } = &bb.insts[sub]
            else {
                continue;
            };
            if *sub_ty != ty
                || base != q
                || constants.get(one) != Some(&1)
                || uses.get(cond) != Some(&1)
                || uses.get(dec) != Some(&1)
            {
                continue;
            }
            remove.insert(cmp);
            remove.insert(sub);
            replacements.insert(i, (*dst, *x, *q, *site_id));
        }
        if replacements.is_empty() {
            continue;
        }
        let old = std::mem::take(&mut bb.insts);
        for (i, inst) in old.into_iter().enumerate() {
            if let Some(&(dst, x, q, site_id)) = replacements.get(&i) {
                let shift = func.next_val;
                let mask = shift + 1;
                func.next_val += 2;
                bb.insts.push(IrInst::ConstInt {
                    dst: shift,
                    val: 31,
                    ty: ty.clone(),
                });
                for (dst, op, lhs, rhs) in
                    [(mask, IrBinOp::Shr, x, shift), (dst, IrBinOp::Add, q, mask)]
                {
                    bb.insts.push(IrInst::BinOp {
                        dst,
                        op,
                        lhs,
                        rhs,
                        ty: ty.clone(),
                        mode: ArithMode::Wrapping,
                        site_id,
                    });
                }
            } else if !remove.contains(&i) {
                bb.insts.push(inst);
            }
        }
    }
}

// #521 / #652: sinking just the final add can extend the live range of the shift.
// Move the whole single-use multiply/shift+add chain together instead.
fn sink_products(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>, extended: bool) {
    if insts.len() > 256 {
        return;
    }
    let mut mul_count = 0usize;
    let mut shr_count = 0usize;
    for i in &*insts {
        if let IrInst::BinOp { op, .. } = i {
            match op {
                IrBinOp::Mul => mul_count += 1,
                IrBinOp::Shr => shr_count += 1,
                _ => {}
            }
        }
    }
    if mul_count < 2 && (!extended || shr_count < 2) {
        return;
    }
    let mut counts = HashMap::<ValueId, usize>::new();
    let mut shifts = HashSet::new();
    for inst in &*insts {
        inst.for_each_use(|v| *counts.entry(v).or_default() += 1);
        if let IrInst::ConstInt {
            dst, val: 0..=31, ..
        } = inst
        {
            shifts.insert(*dst);
        }
    }
    let mut score = pressure(insts, live_out);
    for end in (1..insts.len()).rev() {
        let mut remaining = counts.clone();
        let mut needed = HashSet::new();
        insts[end].for_each_use(|v| {
            needed.insert(v);
            if let Some(c) = remaining.get_mut(&v) {
                *c = c.saturating_sub(1);
            }
        });
        let mut group = vec![];
        let mut has_mul_or_shr = false;
        let mut written_slots: HashSet<u32> = HashSet::new();
        for i in (end.saturating_sub(48)..end).rev() {
            if let IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } = &insts[i] {
                written_slots.insert(*slot);
                continue;
            }
            let closed = |dst: &ValueId| {
                needed.contains(dst)
                    && !live_out.contains(dst)
                    && if extended {
                        remaining.get(dst) == Some(&0)
                    } else {
                        counts.get(dst) == Some(&1)
                    }
            };
            match &insts[i] {
                IrInst::LoadLocal { dst, slot, .. } if extended => {
                    if !closed(dst) || written_slots.contains(slot) {
                        continue;
                    }
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    rhs,
                    ty,
                    ..
                } => {
                    let ty_ok = matches!(ty, IrType::Int(crate::IntType::I32))
                        || (extended && matches!(ty, IrType::Fixed { .. }));
                    if !ty_ok || !closed(dst) {
                        continue;
                    }
                    match op {
                        IrBinOp::Shr if shifts.contains(rhs) => {
                            if extended {
                                has_mul_or_shr = true;
                            }
                        }
                        IrBinOp::Mul if *mode == ArithMode::Wrapping => has_mul_or_shr = true,
                        IrBinOp::Add | IrBinOp::Sub if *mode == ArithMode::Wrapping => {}
                        IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::Eq
                        | IrBinOp::Ne
                            if extended => {}
                        _ => continue,
                    }
                }
                IrInst::Select { dst, .. }
                | IrInst::Cast {
                    dst,
                    from_ty: IrType::Int(_) | IrType::Fixed { .. },
                    to_ty: IrType::Int(_) | IrType::Fixed { .. },
                    ..
                } if extended => {
                    if !closed(dst) {
                        continue;
                    }
                }
                _ => continue,
            }
            group.push(i);
            insts[i].for_each_use(|v| {
                needed.insert(v);
                if let Some(c) = remaining.get_mut(&v) {
                    *c = c.saturating_sub(1);
                }
            });
        }
        if !has_mul_or_shr || group.len() < 2 || group.last() == Some(&(end - group.len())) {
            continue;
        }
        let mut candidate = insts.clone();
        for (k, &i) in group.iter().enumerate() {
            let inst = candidate.remove(i);
            candidate.insert(end - 1 - k, inst);
        }
        let next = pressure(&candidate, live_out);
        if next < score {
            *insts = candidate;
            score = next;
        }
    }
}

/// #768: Hoists 32-bit wrapping `Add`/`Sub` butterfly pairs (`a +% b`, `a -% b`) up to right
/// after `max(def_pos(a), def_pos(b))` when `a` and `b` have no other uses in the block.
/// Multi-stage butterflies (e.g. 8-point Hadamard in `rv_mix`) collapse `(h0,h1)->(t0,t1)`,
/// `(h2,h3)->(t2,t3)`, `(t0..t3)->(u0..u3)` before `h4..h7` are loaded, slashing peak pressure.
/// Commits only when the full hoist strictly improves `(peak, area)`.
pub(crate) fn hoist_butterfly_pairs(func: &mut IrFunction) {
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                use_blocks.entry(v).or_default().insert(bi);
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            use_blocks.entry(v).or_default().insert(bi);
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut live_out: HashSet<_> = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().any(|&b| b != bi))
            .map(|(&v, _)| v)
            .collect();
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            live_out.insert(v);
        }
        hoist_butterfly_pairs_for_pressure(&mut bb.insts, &live_out);
    }
}

fn hoist_butterfly_pairs_for_pressure(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>) {
    if insts.len() < 8 {
        return;
    }
    let init_score = pressure(insts, live_out);
    if init_score.0 <= 7 {
        return;
    }
    let mut cand = insts.clone();
    let mut best_score = init_score;
    let mut best_cand: Option<Vec<IrInst>> = None;
    for _ in 0..16 {
        let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
        let mut use_count: HashMap<ValueId, usize> = HashMap::new();
        for (i, inst) in cand.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_pos.insert(d, i);
            }
            inst.for_each_use(|v| {
                *use_count.entry(v).or_insert(0) += 1;
            });
        }
        let mut pair_ops: HashMap<(ValueId, ValueId), Vec<usize>> = HashMap::new();
        for (i, inst) in cand.iter().enumerate() {
            if let IrInst::BinOp {
                op: IrBinOp::Add | IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = inst
                && it.byte_size() == 4
                && lhs != rhs
                && !live_out.contains(lhs)
                && !live_out.contains(rhs)
                && def_pos.contains_key(lhs)
                && def_pos.contains_key(rhs)
            {
                let key = ((*lhs).min(*rhs), (*lhs).max(*rhs));
                pair_ops.entry(key).or_default().push(i);
            }
        }
        let mut best_move: Option<(usize, usize, usize)> = None; // (target, i1, i2)
        for ((a, b), idxs) in pair_ops {
            if idxs.len() != 2 {
                continue;
            }
            if use_count.get(&a).copied().unwrap_or(0) != 2
                || use_count.get(&b).copied().unwrap_or(0) != 2
            {
                continue;
            }
            let (i1, i2) = (idxs[0], idxs[1]);
            let target = def_pos[&a].max(def_pos[&b]) + 1;
            if (target < i1 || (target == i1 && i2 > i1 + 1))
                && best_move.is_none_or(|(bt, bi1, _)| (target, i1) < (bt, bi1))
            {
                best_move = Some((target, i1, i2));
            }
        }
        let Some((target, i1, i2)) = best_move else {
            break;
        };
        let inst2 = cand.remove(i2);
        let inst1 = cand.remove(i1);
        cand.insert(target, inst1);
        cand.insert(target + 1, inst2);
        let cur_score = pressure(&cand, live_out);
        if cur_score < best_score {
            best_score = cur_score;
            best_cand = Some(cand.clone());
        }
    }
    if let Some(best) = best_cand {
        *insts = best;
    }
}
