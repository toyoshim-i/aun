//! Single-bit masks `1 << k`, built with `bset` when `k` is known to name a bit of a register.

use super::{Codegen, sz_suf};
use aun_ir::{IrBinOp, IrFunction, IrInst, IrType, ValueId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Values proven below 32 by the instruction that defines them, such as `x & 31`. `bset` takes
/// the bit number modulo 32, where a shift by more would leave 0.
pub(super) fn bit_numbers(
    f: &IrFunction,
    consts: &HashMap<ValueId, (u64, u16)>,
) -> HashSet<ValueId> {
    let mut below_32: HashSet<ValueId> = HashSet::new();
    let small = |v: &ValueId, max: u64| consts.get(v).is_some_and(|&(c, _)| c <= max);
    for inst in f.blocks.iter().flat_map(|bb| &bb.insts) {
        let proven = match inst {
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                lhs,
                rhs,
                ..
            } => [lhs, rhs]
                .iter()
                .any(|v| small(v, 31) || below_32.contains(v)),
            IrInst::BinOp {
                op: IrBinOp::Rem,
                ty: IrType::Int(ty),
                rhs,
                ..
            } => !ty.is_signed() && small(rhs, 32),
            IrInst::Cast {
                val,
                from_ty: IrType::Int(_),
                to_ty: IrType::Int(_),
                ..
            } => below_32.contains(val),
            _ => false,
        };
        if proven {
            below_32.extend(inst.dst());
        }
    }
    below_32
}

impl Codegen<'_> {
    /// Emits `1 << k` of any width into `d0`, or returns `false` if `k` may be too large.
    pub(super) fn try_emit_bit_mask(&mut self, fid: u32, one: ValueId, k: ValueId) -> bool {
        if self.fn_consts.get(&one).is_none_or(|&(c, _)| c != 1)
            || !self.fn_bit_numbers.contains(&k)
        {
            return false;
        }
        let bit = match self.val_reg(k) {
            Some(r) if r.starts_with('d') => r,
            _ => {
                let (ea, sf) = (self.val_ea(fid, k), sz_suf(self.val_size(fid, k)));
                let _ = writeln!(self.asm, "    move.{sf} {ea}, d1");
                "d1"
            }
        };
        let _ = writeln!(self.asm, "    moveq #0, d0\n    bset {bit}, d0");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aun_ir::{ArithMode, BasicBlock, IntType, Terminator};

    #[test]
    fn only_bounded_values_are_bit_numbers() {
        let binop = |dst, op, rhs| IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U8),
            lhs: 0,
            rhs,
            site_id: 0,
        };
        let cast = |dst, val| IrInst::Cast {
            dst,
            val,
            from_ty: IrType::Int(IntType::U8),
            to_ty: IrType::Int(IntType::U32),
        };
        let f = IrFunction {
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    binop(10, IrBinOp::BitAnd, 1),
                    cast(11, 10),
                    binop(12, IrBinOp::BitAnd, 2),
                    cast(13, 12),
                    binop(14, IrBinOp::Rem, 2),
                    binop(15, IrBinOp::Add, 1),
                ],
                term: Terminator::Return(None),
            }],
            ..Default::default()
        };
        let consts = HashMap::from([(1, (31, 1)), (2, (32, 1))]);
        let mut found: Vec<_> = bit_numbers(&f, &consts).into_iter().collect();
        found.sort_unstable();
        assert_eq!(found, [10, 11, 14]);
    }
}
