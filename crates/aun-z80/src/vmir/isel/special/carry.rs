//! `adc`/`sbc` selection for byte [`IrInst::AddCarry`] steps.

use super::*;
use std::fmt::Write;

// `HL` stays free for the pointer of a byte loop.
const CLOB_ADE: RegMask = RegMask::A.union(RegMask::DE);

impl IselCtx<'_> {
    /// Lowers one half, and the other one with it when `add_carry::settle_native` put the `Carry`
    /// right after its `Sum`.
    pub(in crate::vmir::isel) fn lower_add_carry(
        &mut self,
        inst: &IrInst,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let &IrInst::AddCarry {
            dst,
            part,
            ty: IntType::U8,
            lhs,
            rhs,
            carry,
            subtract,
        } = inst
        else {
            return None;
        };
        let (bi, ii) = (self.cur_mir_bb_idx, self.cur_mir_inst_idx);
        let (sum_dst, carry_dst) = match (part, self.func.blocks[bi].insts.get(ii + 1)) {
            (CarryPart::Carry, _) => (None, Some(dst)),
            (
                CarryPart::Sum,
                Some(&IrInst::AddCarry {
                    dst: carry_dst,
                    part: CarryPart::Carry,
                    ty: IntType::U8,
                    lhs: l,
                    rhs: r,
                    carry: c,
                    subtract: s,
                }),
            ) if (l, r, c, s) == (lhs, rhs, carry, subtract) => {
                self.skip_mir_insts.insert((bi, ii + 1));
                (Some(dst), Some(carry_dst))
            }
            _ => (Some(dst), None),
        };

        let carry_v = self.materialize_vreg(carry, insts)?;
        let lhs_v = self.materialize_vreg(lhs, insts)?;
        let mut uses = vec![(carry_v, R_A), (lhs_v, R_E)];
        let op = if subtract { "sbc" } else { "adc" };
        // `rra` moves bit 0 of the incoming carry into the flag; loads keep it.
        let mut tpl = String::from("rra\nld a, e\n");
        if lhs == rhs {
            let _ = write!(tpl, "{op} a, a");
        } else if let Some(k) = self.const_val(rhs, VRegWidth::W8) {
            let _ = write!(tpl, "{op} a, {}", k as u8);
        } else {
            uses.push((self.materialize_vreg(rhs, insts)?, R_D));
            let _ = write!(tpl, "{op} a, d");
        }
        let mut defs = Vec::new();
        let mut bind = |ctx: &mut Self, dst: ValueId, loc: PhysLoc| {
            let v = ctx.sp_vreg_for_width(VRegWidth::W8);
            defs.push((v, loc));
            ctx.sp_bind(dst, VRegWidth::W8, v);
        };
        if let Some(d) = sum_dst {
            if carry_dst.is_some() {
                tpl.push_str("\nld e, a");
                bind(self, d, R_E);
            } else {
                bind(self, d, R_A);
            }
        }
        if let Some(d) = carry_dst {
            tpl.push_str("\nld a, 0\nrla");
            bind(self, d, R_A);
        }
        push_asm(insts, tpl, &uses, &defs, CLOB_ADE);
        Some(())
    }
}
