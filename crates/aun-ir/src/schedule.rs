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
            if *t != ty || uses.get(cond) != Some(&1) {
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
            if *cmp_ty != ty || constants.get(rhs) != Some(&0) {
                continue;
            }
            let (dec, q) = match op {
                IrBinOp::Lt => (true_val, false_val),
                IrBinOp::Ge => (false_val, true_val),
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
                || uses.get(dec) != Some(&1)
            {
                continue;
            }
            remove.extend([cmp, sub]);
            replacements.insert(i, (*dst, *lhs, *q, *site_id));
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
