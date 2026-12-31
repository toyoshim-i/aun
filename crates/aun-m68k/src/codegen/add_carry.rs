//! Lowering of [`aun_ir::IrInst::AddCarry`] with `addx`/`subx`.

use super::*;
use aun_ir::add_carry::Step;

impl Codegen<'_> {
    /// Emits both halves of one step. The carry travels in `X`, which `move` and `moveq` keep.
    pub(super) fn emit_add_carry(&mut self, fid: u32, s: &Step) {
        let sz = s.ty.byte_size();
        let sf = sz_suf(sz);
        let op = if s.subtract { "sub" } else { "add" };
        let (l, r) = (self.val_ea(fid, s.lhs), self.val_ea(fid, s.rhs));
        if let Some(c) = s.carry_in {
            let c = self.val_ea(fid, c);
            let _ = writeln!(self.asm, "    move.b {c}, d0\n    lsr.b #1, d0");
            let _ = writeln!(
                self.asm,
                "    move.{sf} {l}, d0\n    move.{sf} {r}, d1\n    {op}x.{sf} d1, d0"
            );
        } else {
            let _ = writeln!(
                self.asm,
                "    move.{sf} {l}, d0\n    move.{sf} {r}, d1\n    {op}.{sf} d1, d0"
            );
        }
        if s.carry_out.is_some() {
            self.asm.push_str("    moveq #0, d1\n    addx.b d1, d1\n");
        }
        if let Some(d) = s.sum {
            self.emit_store_val_from_reg("d0", fid, d, sz);
        }
        if let Some(c) = s.carry_out {
            self.emit_store_val_from_reg("d1", fid, c, 1);
        }
    }
}

use std::collections::{HashMap, HashSet};

/// Only the low bit is observable if every consumer seeds X.
pub(super) fn low_bit_inputs(bb: &BasicBlock, uses: &HashMap<ValueId, usize>) -> HashSet<ValueId> {
    let mut counts = HashMap::new();
    for x in &bb.insts {
        if let IrInst::AddCarry { carry, .. } = x {
            *counts.entry(*carry).or_insert(0usize) += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(v, n)| (uses.get(&v) == Some(&n)).then_some(v))
        .collect()
}

impl Codegen<'_> {
    pub(super) fn try_emit_extend(
        &mut self,
        fid: u32,
        insts: &[IrInst],
        uses: &HashMap<ValueId, usize>,
        low_bits: &HashSet<ValueId>,
    ) -> Option<(ValueId, Option<ValueId>, usize)> {
        let constant = |v, n| self.fn_consts.get(&v).is_some_and(|&(k, _)| k == n);
        let single = |v| uses.get(&v) == Some(&1);
        if let [
            IrInst::BinOp {
                op: IrBinOp::Shr,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(IntType::U8),
                dst: r,
                lhs: value,
                rhs: one,
                ..
            },
            IrInst::BinOp {
                op: IrBinOp::Shl,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(IntType::U8),
                dst: l,
                lhs: carry,
                rhs: seven,
                ..
            },
            IrInst::BinOp {
                op: IrBinOp::BitOr,
                ty: IrType::Int(IntType::U8),
                dst,
                lhs,
                rhs,
                ..
            },
            ..,
        ] = insts
            && constant(*one, 1)
            && constant(*seven, 7)
            && single(*r)
            && single(*l)
            && ((*lhs, *rhs) == (*r, *l) || (*lhs, *rhs) == (*l, *r))
        {
            let c = self.val_ea(fid, *carry);
            let v = self.val_ea(fid, *value);
            let _ = writeln!(
                self.asm,
                "    move.b {c}, d0\n    lsr.b #1, d0\n    move.b {v}, d0\n    roxr.b #1, d0"
            );
            if let Some(IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8),
                dst: bit,
                lhs,
                rhs,
                ..
            }) = insts.get(3)
                && lhs == value
                && constant(*rhs, 1)
            {
                self.asm.push_str("    moveq #0, d1\n    addx.b d1, d1\n");
                self.emit_store_val_from_reg("d0", fid, *dst, 1);
                self.emit_store_val_from_reg("d1", fid, *bit, 1);
                return Some((*dst, Some(*bit), 4));
            }
            self.emit_store_val_from_reg("d0", fid, *dst, 1);
            return Some((*dst, None, 3));
        }
        if let [
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8),
                dst: bit,
                lhs: v,
                rhs: mask,
                ..
            },
            rest @ ..,
        ] = insts
            && constant(*mask, 1)
            && single(*bit)
        {
            let n = usize::from(matches!(
                rest.first(),
                Some(IrInst::ConstInt { val: 0, .. })
            ));
            if let Some(IrInst::BinOp {
                op: IrBinOp::Ne,
                dst,
                lhs,
                rhs,
                ..
            }) = rest.get(n)
                && lhs == bit
                && constant(*rhs, 0)
                && low_bits.contains(dst)
                && (n == 0
                    || rest[0]
                        .dst()
                        .is_some_and(|z| self.elided_consts.contains(&z)))
            {
                self.emit_copy_val_to_dst(fid, *dst, *v, 1);
                return Some((*dst, None, 2 + n));
            }
        }
        None
    }
}
