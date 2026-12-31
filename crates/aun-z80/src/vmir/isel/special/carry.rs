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

/// An unsigned branch reads only C. SUB x,y already sets C for x<y,
/// and ADD sets it for sum<x or sum<y. Track copy identities through
/// the final register moves, before allocation pins CP's input to A.
pub(in crate::vmir::isel) fn reuse_carry(insts: &mut Vec<VmirInst>, term: &VmirTerm) {
    if !matches!(
        term,
        VmirTerm::CondJump {
            cond: Cond::C | Cond::NC,
            ..
        }
    ) {
        return;
    }
    let Some((
        &VmirInst::Alu8 {
            op: AluOp8::Cp,
            dst: None,
            lhs,
            rhs,
        },
        prefix,
    )) = insts.split_last()
    else {
        return;
    };
    if matches!(rhs, VOp8::Ind { .. }) {
        return;
    }
    let Some(idx) = prefix
        .iter()
        .rposition(|i| !matches!(i, VmirInst::Mov8 { .. }))
    else {
        return;
    };
    let VmirInst::Alu8 {
        op: op @ (AluOp8::Sub | AluOp8::Add),
        dst: Some(dst),
        lhs: left,
        rhs: right,
    } = prefix[idx]
    else {
        return;
    };
    if matches!(right, VOp8::Ind { .. }) {
        return;
    }
    let start = prefix[..idx]
        .iter()
        .rposition(|i| !matches!(i, VmirInst::Mov8 { .. }))
        .map_or(0, |i| i + 1);
    // None denotes the arithmetic result, even for a destructive update.
    let mut aliases = HashMap::new();
    let resolve =
        |map: &HashMap<VReg, Option<VOp8>>, v| map.get(&v).copied().unwrap_or(Some(VOp8::VReg(v)));
    let operand = |map: &HashMap<VReg, Option<VOp8>>, op| match op {
        VOp8::VReg(v) => resolve(map, v),
        _ => Some(op),
    };
    let copy = |map: &mut HashMap<_, _>, inst: &VmirInst| {
        if let VmirInst::Mov8 { dst, src } = *inst {
            map.insert(dst, resolve(map, src));
        }
    };
    for inst in &prefix[start..idx] {
        copy(&mut aliases, inst);
    }
    let x = resolve(&aliases, left);
    let y = operand(&aliases, right);
    aliases.insert(dst, None);
    for inst in &prefix[idx + 1..] {
        copy(&mut aliases, inst);
    }
    let a = resolve(&aliases, lhs);
    let b = operand(&aliases, rhs);
    if (op == AluOp8::Sub && a == x && b == y)
        || (op == AluOp8::Add && a.is_none() && (b == x || b == y))
    {
        insts.pop();
    }
}
