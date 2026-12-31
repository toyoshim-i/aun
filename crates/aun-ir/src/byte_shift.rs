//! Find shifts of assembled bytes whose only consumers split the result again.
//! Instruction selectors can keep the two lanes independent and pass carry between them.
use crate::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct ByteShift {
    pub hi: ValueId,
    pub lo: ValueId,
    pub count: u8,
    pub high_result: ValueId,
    pub low_result: Option<ValueId>,
}

#[derive(Clone, Copy)]
pub enum ByteOp {
    Shift(ByteShift),
    Join {
        hi: ValueId,
        lo: ValueId,
        dst: ValueId,
    },
}

/// Keys are instruction positions. None marks a private intermediate covered by a shift.
pub fn plan(f: &IrFunction, max_count: u8) -> HashMap<(usize, usize), Option<ByteOp>> {
    let mut plan = HashMap::new();
    let mut uses = HashMap::<ValueId, usize>::new();
    for b in &f.blocks {
        let mut record = |v| *uses.entry(v).or_default() += 1;
        for i in &b.insts {
            i.for_each_use(&mut record);
        }
        b.term.for_each_use(record);
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        let mut defs = HashMap::new();
        let mut low = HashMap::new();
        for (i, inst) in b.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                defs.insert(d, i);
            }
            if let IrInst::Cast {
                dst,
                val,
                from_ty: WORD,
                to_ty: BYTE,
            } = inst
            {
                low.insert(*val, (*dst, i));
            }
        }
        let def = |v| defs.get(&v).map(|&i| &b.insts[i]);
        let amount = |v| match def(v) {
            Some(IrInst::ConstInt { val, .. }) => u8::try_from(*val).ok(),
            _ => None,
        };
        let shift = |v, op| match def(v) {
            Some(IrInst::BinOp {
                op: o,
                lhs,
                rhs,
                ty: WORD,
                mode: ArithMode::Wrapping,
                ..
            }) if *o == op => Some((*lhs, amount(*rhs)?)),
            _ => None,
        };
        let byte = |v| match def(v) {
            Some(IrInst::Cast {
                val,
                from_ty: BYTE,
                to_ty: WORD,
                ..
            }) => Some(*val),
            _ => None,
        };
        let unpack = |a, b| {
            let (upper, 8) = shift(a, IrBinOp::Shl)? else {
                return None;
            };
            Some((upper, byte(upper)?, byte(b)?))
        };
        for (i, inst) in b.insts.iter().enumerate() {
            let IrInst::Cast {
                dst,
                val,
                from_ty: WORD,
                to_ty: BYTE,
            } = *inst
            else {
                continue;
            };
            let Some((word, 8)) = shift(val, IrBinOp::Shr) else {
                continue;
            };
            let Some((pair, count)) = shift(word, IrBinOp::Shl) else {
                continue;
            };
            if !(1..=max_count).contains(&count) {
                continue;
            }
            let Some(&IrInst::BinOp {
                lhs,
                rhs,
                op: IrBinOp::BitOr,
                ty: WORD,
                ..
            }) = def(pair)
            else {
                continue;
            };
            let Some((upper, hi, lo)) = unpack(lhs, rhs).or_else(|| unpack(rhs, lhs)) else {
                continue;
            };
            let lower = low.get(&word).copied();
            let private = [val, pair, lhs, rhs, upper];
            if private.iter().any(|v| uses.get(v) != Some(&1))
                || uses[&word] != 1 + usize::from(lower.is_some())
            {
                continue;
            }
            for v in private {
                plan.insert((bi, defs[&v]), None);
            }
            plan.insert((bi, i), None);
            if let Some((_, j)) = lower {
                plan.insert((bi, j), None);
            }
            plan.insert(
                (bi, defs[&word]),
                Some(ByteOp::Shift(ByteShift {
                    hi,
                    lo,
                    count,
                    high_result: dst,
                    low_result: lower.map(|p| p.0),
                })),
            );
        }
        // A word consumer still needs a register pair, but not two separate
        // zero extensions. Prefer the split result above when both apply.
        for inst in &b.insts {
            let IrInst::BinOp {
                op: IrBinOp::Shl,
                ty: WORD,
                lhs: pair,
                ..
            } = *inst
            else {
                continue;
            };
            let Some(&IrInst::BinOp {
                op: IrBinOp::BitOr,
                ty: WORD,
                lhs,
                rhs,
                ..
            }) = def(pair)
            else {
                continue;
            };
            let at = (bi, defs[&pair]);
            if plan.contains_key(&at) || uses[&pair] != 1 {
                continue;
            }
            let Some((upper, hi, lo)) = unpack(lhs, rhs).or_else(|| unpack(rhs, lhs)) else {
                continue;
            };
            if [lhs, rhs, upper].iter().any(|v| uses.get(v) != Some(&1)) {
                continue;
            }
            for v in [lhs, rhs, upper] {
                plan.insert((bi, defs[&v]), None);
            }
            plan.insert(at, Some(ByteOp::Join { hi, lo, dst: pair }));
        }
    }
    plan
}
const BYTE: IrType = IrType::Int(IntType::U8);
const WORD: IrType = IrType::Int(IntType::U16);
