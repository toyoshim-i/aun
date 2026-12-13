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
        if !matches!(inst, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
            && let Some(dst) = inst.dst()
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
        sink_products(&mut bb.insts, &live_out);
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

/// #528: select(x < 0, q -% 1, q) equals q +% (x >> 31).
/// Avoid a predicated move for the signed floor-division correction on AC79.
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
            if *sub_ty != ty || base != q || constants.get(one) != Some(&1) {
                continue;
            }
            // Inlined callers can also use the comparison or previous octave.
            // Keep those definitions, but still avoid the predicated select.
            if uses.get(cond) == Some(&1) {
                remove.insert(cmp);
            }
            if uses.get(dec) == Some(&1) {
                remove.insert(sub);
            }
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

// #521: sinking just the final add can extend the live range of the shift.
// Move the whole single-use multiply/shift chain together instead.
fn sink_products(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>) {
    if insts.len() > 256
        || insts
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Mul,
                        ..
                    }
                )
            })
            .count()
            < 2
    {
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
        let mut needed = HashSet::new();
        insts[end].for_each_use(|v| {
            needed.insert(v);
        });
        let mut group = vec![];
        let mut mul = false;
        for i in (end.saturating_sub(40)..end).rev() {
            match &insts[i] {
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    rhs,
                    ty: IrType::Int(crate::IntType::I32),
                    ..
                } => {
                    if !needed.contains(dst)
                        || counts.get(dst) != Some(&1)
                        || live_out.contains(dst)
                    {
                        continue;
                    }
                    match op {
                        IrBinOp::Shr if shifts.contains(rhs) => {}
                        IrBinOp::Mul if *mode == ArithMode::Wrapping => mul = true,
                        IrBinOp::Add | IrBinOp::Sub if *mode == ArithMode::Wrapping => {}
                        _ => continue,
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty: IrType::Int(_),
                    to_ty: IrType::Int(_),
                    ..
                } => {
                    if !needed.contains(dst)
                        || counts.get(dst) != Some(&1)
                        || live_out.contains(dst)
                    {
                        continue;
                    }
                }
                _ => continue,
            }
            group.push(i);
            insts[i].for_each_use(|v| {
                needed.insert(v);
            });
        }
        if !mul || group.len() < 2 || group.last() == Some(&(end - group.len())) {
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
