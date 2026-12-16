//! Share the first differences between two wrapping cubic coefficients (#658).
use crate::{ArithMode, IntType, IrBinOp, IrFunction, IrInst, IrType, Terminator, ValueId};
use std::collections::HashMap;

fn binary(i: &IrInst, op: IrBinOp) -> Option<(ValueId, ValueId, ValueId)> {
    match i {
        IrInst::BinOp {
            dst,
            op: actual,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::I32),
            lhs,
            rhs,
            ..
        } if *actual == op => Some((*dst, *lhs, *rhs)),
        _ => None,
    }
}

fn reduce(
    ops: &[IrInst],
    constants: &HashMap<ValueId, i64>,
    uses: &HashMap<ValueId, usize>,
) -> Option<(usize, Vec<IrInst>)> {
    use IrBinOp::{Add, Mul, Sub};
    let mut indices = ops
        .iter()
        .enumerate()
        .filter(|(_, i)| !matches!(i, IrInst::ConstInt { .. }))
        .map(|(n, _)| n);
    let mut next = |op| binary(&ops[indices.next()?], op);
    let (a2, a, two) = next(Mul)?;
    let (b5, b, five) = next(Mul)?;
    let (diff, x, y) = next(Sub)?;
    let (c4, c, four) = next(Mul)?;
    let (sum, u, v) = next(Add)?;
    let (c2, w, d) = next(Sub)?;
    let (da, d0, a0) = next(Sub)?;
    let (bc, b0, c0) = next(Sub)?;
    let (triple, z, three) = next(Mul)?;
    let (c3, p, q) = next(Add)?;
    if [x, y, u, v, w, d0, a0, b0, c0, z, p, q]
        != [a2, b5, diff, c4, sum, d, a, b, c, bc, da, triple]
        || [two, five, four, three].map(|id| constants.get(&id).copied())
            != [Some(2), Some(5), Some(4), Some(3)]
        || [a2, b5, diff, c4, sum]
            .iter()
            .any(|id| uses.get(id) != Some(&1))
    {
        return None;
    }
    let end = ops.iter().position(|i| i.dst() == Some(c3))?;
    let start = ops.iter().position(|i| i.dst() == Some(da))?;
    // c2 + c3 = a - 2*b + c. Keep c3 and reuse its b-c term.
    // Move c2 below c3 only when the intervening instructions cannot read it.
    if ops[start..=end].iter().any(|i| i.uses_val(c2)) {
        return None;
    }
    let sub = |dst, lhs, rhs| IrInst::BinOp {
        dst,
        op: Sub,
        mode: ArithMode::Wrapping,
        ty: IrType::Int(IntType::I32),
        lhs,
        rhs,
        site_id: 0,
    };
    let mut replacement: Vec<_> = ops[..=end]
        .iter()
        .filter(|i| matches!(i, IrInst::ConstInt { .. }))
        .cloned()
        .collect();
    replacement.push(sub(a2, a, b));
    replacement.extend(
        ops[start..=end]
            .iter()
            .filter(|i| !matches!(i, IrInst::ConstInt { .. }))
            .cloned(),
    );
    replacement.push(sub(diff, a2, bc));
    replacement.push(sub(c2, diff, c3));
    Some((end + 1, replacement))
}

pub(crate) fn share_differences(func: &mut IrFunction) {
    let mut constants = HashMap::new();
    let mut uses = HashMap::new();
    for bb in &func.blocks {
        for i in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = i {
                constants.insert(*dst, *val);
            }
            i.for_each_use(|v| *uses.entry(v).or_default() += 1);
        }
        if let Terminator::Branch { cond: v, .. } | Terminator::Return(Some(v)) = bb.term {
            *uses.entry(v).or_default() += 1;
        }
    }
    let mut changed = false;
    for bb in &mut func.blocks {
        let mut i = 0;
        while i + 10 <= bb.insts.len() {
            if let Some((_, _, rhs)) = binary(&bb.insts[i], IrBinOp::Mul)
                && constants.get(&rhs) == Some(&2)
                && let Some((n, replacement)) = reduce(&bb.insts[i..], &constants, &uses)
            {
                let len = replacement.len();
                bb.insts.splice(i..i + n, replacement);
                changed = true;
                i += len;
            } else {
                i += 1;
            }
        }
    }
    if changed {
        crate::opt::dce(func);
    }
}
