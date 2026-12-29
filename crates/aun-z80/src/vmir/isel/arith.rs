//! Binary arithmetic, materialized comparison, and unary operator lowering for MIR -> VMIR.

use super::*;

const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const R_E: PhysLoc = PhysLoc::Reg8(PhysReg8::E);
const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);

impl<'a> IselCtx<'a> {
    fn const_val(&self, vid: ValueId, w: VRegWidth) -> Option<u16> {
        match (w, self.vals.get(&vid)) {
            (VRegWidth::W8, Some(ValBinding::Const8(b))) => Some(u16::from(*b)),
            (VRegWidth::W16, Some(ValBinding::Const16(v))) => Some(*v),
            _ => None,
        }
    }

    fn const_binding(w: VRegWidth, v: u16) -> ValBinding {
        match w {
            VRegWidth::W8 => ValBinding::Const8(v as u8),
            VRegWidth::W16 => ValBinding::Const16(v),
        }
    }

    fn emit_alu8(&mut self, op: AluOp8, lhs: VReg, rhs: VOp8, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op,
            dst: Some(dst),
            lhs,
            rhs,
        });
        dst
    }

    fn emit_mov8(&mut self, cls: RegClass, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov8 { dst, src });
        dst
    }

    fn emit_mov16(&mut self, cls: RegClass, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov16 { dst, src });
        dst
    }

    fn emit_const8(&mut self, cls: RegClass, val: u8, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const8 { dst, val });
        dst
    }

    fn emit_const16(&mut self, cls: RegClass, val: u16, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const16 {
            dst,
            val: SymExpr::Addr(val),
        });
        dst
    }

    pub(super) fn emit_pair_split(&mut self, src: VReg, insts: &mut Vec<VmirInst>) -> (VReg, VReg) {
        let hi = self.vmir.new_vreg(RegClass::Gpr8);
        let lo = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::PairSplit { hi, lo, src });
        (hi, lo)
    }

    fn emit_pair_join(&mut self, hi: VReg, lo: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin { dst, hi, lo });
        dst
    }

    fn emit_add16_hl(&mut self, lhs: VReg, rhs: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::Add16 { dst, lhs, rhs });
        dst
    }

    fn emit_cpl_acc8(&mut self, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Cpl { dst, src });
        dst
    }

    /// Computes `0xFF` if bit 7 of `byte` is set, else `0x00`, in `Acc8` (`add a, a; sbc a, a`).
    pub(super) fn emit_sign_mask_acc8(&mut self, byte: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let a0 = self.emit_mov8(RegClass::Acc8, byte, insts);
        let a1 = self.emit_alu8(AluOp8::Add, a0, VOp8::VReg(a0), insts);
        self.emit_alu8(AluOp8::Sbc, a1, VOp8::VReg(a1), insts)
    }

    fn emit_shift8_n(
        &mut self,
        op: ShiftOp,
        cls: RegClass,
        mut cur: VReg,
        n: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        for _ in 0..n {
            let next = self.vmir.new_vreg(cls);
            insts.push(VmirInst::Shift8 {
                op,
                dst: next,
                src: cur,
            });
            cur = next;
        }
        cur
    }

    fn emit_rotate_mask_acc8(
        &mut self,
        mut a: VReg,
        right: bool,
        rots: u8,
        mask: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        for _ in 0..rots {
            let next = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(if right {
                VmirInst::Rrca { dst: next, src: a }
            } else {
                VmirInst::Rlca { dst: next, src: a }
            });
            a = next;
        }
        self.emit_alu8(AluOp8::And, a, VOp8::Imm(mask), insts)
    }

    fn emit_cond_split(
        &mut self,
        insts: &mut Vec<VmirInst>,
        cond: Cond,
        then_bb: VBlockId,
        else_bb: VBlockId,
        next_bb: VBlockId,
    ) {
        let term = VmirTerm::CondJump {
            cond,
            then_bb,
            else_bb,
        };
        self.split_cur_block(insts, term, next_bb);
    }

    fn emit_djnz_split(
        &mut self,
        insts: &mut Vec<VmirInst>,
        cnt_b: VReg,
        lp_bb: VBlockId,
        done_bb: VBlockId,
    ) {
        let term = VmirTerm::Djnz {
            counter_in: cnt_b,
            counter_out: cnt_b,
            target: lp_bb,
            fallthrough: done_bb,
        };
        self.split_cur_block(insts, term, done_bb);
    }

    fn emit_rt_call(
        target: &str,
        args: &[(VReg, PhysLoc)],
        rets: &[(VReg, PhysLoc)],
        clobbers: RegMask,
        insts: &mut Vec<VmirInst>,
    ) {
        insts.push(VmirInst::Call {
            target: target.to_string(),
            args: args.to_vec(),
            rets: rets.to_vec(),
            clobbers,
        });
    }

    /// Emits `cnt_b = low_byte(rhs); if cnt == 0 { goto done_bb } else { goto lp_bb }` and
    /// switches active emission into `lp_bb`. Call only after all other operands are materialized!
    fn emit_shift_guard_head(
        &mut self,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, VBlockId, VBlockId)> {
        let cnt_a = self.materialize_shift_count_acc8(rhs, insts)?;
        let cnt_b = self.emit_mov8(RegClass::B8, cnt_a, insts);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Or,
            dst: None,
            lhs: cnt_a,
            rhs: VOp8::VReg(cnt_a),
        });
        let lp_bb = self.alloc_vbid();
        let done_bb = self.alloc_vbid();
        self.emit_cond_split(insts, Cond::Z, done_bb, lp_bb, lp_bb);
        Some((cnt_b, lp_bb, done_bb))
    }

    fn emit_neg16(&mut self, v: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let zero = self.emit_const16(RegClass::Hl16, 0, insts);
        let rhs = self.emit_mov16(RegClass::BcDe16, v, insts);
        insts.push(VmirInst::ClearCarry);
        let out = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::SbcHl {
            dst: out,
            lhs: zero,
            rhs,
        });
        out
    }

    fn extend_val8_to_16(
        &mut self,
        vid: ValueId,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if let Some(ValBinding::Const8(b)) = self.vals.get(&vid).cloned() {
            let w = if signed {
                (b as i8 as i16) as u16
            } else {
                u16::from(b)
            };
            return Some(self.emit_const16(RegClass::Any16, w, insts));
        }
        let v = self.materialize_vreg(vid, insts)?;
        let lo = self.emit_mov8(RegClass::Gpr8, v, insts);
        let hi = if signed {
            let m = self.emit_sign_mask_acc8(lo, insts);
            self.emit_mov8(RegClass::Gpr8, m, insts)
        } else {
            self.emit_const8(RegClass::Gpr8, 0, insts)
        };
        Some(self.emit_pair_join(hi, lo, insts))
    }

    fn materialize_shift_count_acc8(
        &mut self,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        match self.vals.get(&rhs)?.clone() {
            ValBinding::Const8(b) => Some(self.emit_const8(RegClass::Acc8, b, insts)),
            ValBinding::Const16(w) => Some(self.emit_const8(RegClass::Acc8, w as u8, insts)),
            ValBinding::VReg(v) => match self.vmir.vregs[v.0 as usize].width {
                VRegWidth::W8 => Some(self.emit_mov8(RegClass::Acc8, v, insts)),
                VRegWidth::W16 => {
                    let (_, lo) = self.emit_pair_split(v, insts);
                    Some(self.emit_mov8(RegClass::Acc8, lo, insts))
                }
            },
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_binop(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let frac_bits = match ty {
            IrType::Fixed { frac_bits, .. } => *frac_bits,
            _ => 0,
        };
        let op = if op == IrBinOp::MulFixedTrunc && frac_bits == 0 {
            IrBinOp::Mul
        } else {
            op
        };
        if mode == ArithMode::Saturating
            && !matches!(op, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul)
        {
            return None;
        }
        if matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) {
            if is_scalar_32(self.program, ty) {
                return self.lower_materialized_cmp_32(dst, op, is_signed_int(ty), lhs, rhs, insts);
            }
            return self.lower_materialized_cmp(dst, op, ty, lhs, rhs, insts);
        }

        if is_scalar_32(self.program, ty) {
            return self.lower_binop_32(dst, op, mode, ty, lhs, rhs, insts);
        }

        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);
        self.val_width.insert(dst, w);

        if mode == ArithMode::Saturating {
            return match op {
                IrBinOp::Add | IrBinOp::Sub => {
                    self.lower_saturating_add_sub(dst, op, w, signed, lhs, rhs, insts)
                }
                IrBinOp::Mul => {
                    self.lower_saturating_mul(dst, w, signed, frac_bits, lhs, rhs, insts)
                }
                _ => None,
            };
        }
        if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
            return match w {
                VRegWidth::W8 => {
                    self.lower_fixed8_mul_div(dst, op, signed, frac_bits, lhs, rhs, insts)
                }
                VRegWidth::W16 => {
                    self.lower_fixed16_mul_div(dst, op, signed, frac_bits, lhs, rhs, insts)
                }
            };
        }

        let is_comm = matches!(
            op,
            IrBinOp::Add | IrBinOp::Mul | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        );
        match w {
            VRegWidth::W8 => {
                let (lhs, rhs) = if is_comm
                    && self.const_val(lhs, w).is_some()
                    && self.const_val(rhs, w).is_none()
                {
                    (rhs, lhs)
                } else if is_comm
                    && self.const_val(lhs, w).is_none()
                    && self.const_val(rhs, w).is_none()
                    && let Some(&ValBinding::VReg(rv)) = self.vals.get(&rhs)
                    && matches!(
                        insts.last(),
                        Some(VmirInst::Mov8 { dst: md, src: ms })
                            if *md == rv && self.vmir.vregs[ms.0 as usize].class == RegClass::Acc8
                    )
                {
                    (rhs, lhs)
                } else {
                    (lhs, rhs)
                };
                if matches!(op, IrBinOp::Add | IrBinOp::Sub) && self.const_val(rhs, w) == Some(1) {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    insts.push(if op == IrBinOp::Add {
                        VmirInst::Inc8 { dst: out, src: vl }
                    } else {
                        VmirInst::Dec8 { dst: out, src: vl }
                    });
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                if op == IrBinOp::BitOr
                    && let Some(m) = self.const_val(rhs, w).map(|v| v as u8)
                    && m.is_power_of_two()
                {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    insts.push(VmirInst::Set {
                        bit: m.trailing_zeros() as u8,
                        dst: out,
                        src: vl,
                    });
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                if op == IrBinOp::BitAnd
                    && let Some(m) = self.const_val(rhs, w).map(|v| v as u8)
                    && (!m).is_power_of_two()
                {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    insts.push(VmirInst::Res {
                        bit: (!m).trailing_zeros() as u8,
                        dst: out,
                        src: vl,
                    });
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                match op {
                    IrBinOp::Mul => self.lower_mul8(dst, lhs, rhs, insts),
                    IrBinOp::Div | IrBinOp::Rem => {
                        self.lower_divrem(dst, op, w, signed, lhs, rhs, insts)
                    }
                    IrBinOp::Shl | IrBinOp::Shr => {
                        self.lower_shift8(dst, op, signed, lhs, rhs, insts)
                    }
                    IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor => {
                        let alu = match op {
                            IrBinOp::Add => AluOp8::Add,
                            IrBinOp::Sub => AluOp8::Sub,
                            IrBinOp::BitAnd => AluOp8::And,
                            IrBinOp::BitOr => AluOp8::Or,
                            IrBinOp::BitXor => AluOp8::Xor,
                            _ => unreachable!(),
                        };
                        let a = self.materialize_acc8(lhs, insts)?;
                        let r = self.materialize_vop8(rhs)?;
                        let a_out = self.emit_alu8(alu, a, r, insts);
                        let out = self.emit_mov8(RegClass::Any8, a_out, insts);
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    _ => None,
                }
            }
            VRegWidth::W16 => {
                let (lhs, rhs) = if is_comm
                    && self.const_val(lhs, w).is_some()
                    && self.const_val(rhs, w).is_none()
                {
                    (rhs, lhs)
                } else {
                    (lhs, rhs)
                };
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && let Some(k @ 1..=3) = self.const_val(rhs, w)
                {
                    let mut cur = self.materialize_vreg(lhs, insts)?;
                    for _ in 0..k {
                        let next = self.vmir.new_vreg(RegClass::Any16);
                        insts.push(if op == IrBinOp::Add {
                            VmirInst::Inc16 {
                                dst: next,
                                src: cur,
                            }
                        } else {
                            VmirInst::Dec16 {
                                dst: next,
                                src: cur,
                            }
                        });
                        cur = next;
                    }
                    self.vals.insert(dst, ValBinding::VReg(cur));
                    return Some(());
                }
                match op {
                    IrBinOp::Mul => self.lower_mul16(dst, lhs, rhs, insts),
                    IrBinOp::Div | IrBinOp::Rem => {
                        self.lower_divrem(dst, op, w, signed, lhs, rhs, insts)
                    }
                    IrBinOp::Shl | IrBinOp::Shr => {
                        self.lower_shift16(dst, op, signed, lhs, rhs, insts)
                    }
                    IrBinOp::Add => {
                        if let Some(k) = self.const_val(rhs, w) {
                            let vl = self.materialize_vreg(lhs, insts)?;
                            let out = self.emit_ptr_add_const(vl, k, insts);
                            self.vals.insert(dst, ValBinding::VReg(out));
                            return Some(());
                        }
                        if let Some(k) = self.const_val(lhs, w) {
                            let vr = self.materialize_vreg(rhs, insts)?;
                            let out = self.emit_ptr_add_const(vr, k, insts);
                            self.vals.insert(dst, ValBinding::VReg(out));
                            return Some(());
                        }
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        let out = self.emit_mov16(RegClass::Ptr16, vl, insts);
                        let rhs_v = if vl == vr {
                            out
                        } else {
                            self.emit_mov16(RegClass::BcDe16, vr, insts)
                        };
                        insts.push(VmirInst::Add16 {
                            dst: out,
                            lhs: out,
                            rhs: rhs_v,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::Sub => {
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        let out = self.emit_mov16(RegClass::Hl16, vl, insts);
                        let rhs_v = if vl == vr {
                            out
                        } else {
                            self.emit_mov16(RegClass::BcDe16, vr, insts)
                        };
                        insts.push(VmirInst::ClearCarry);
                        insts.push(VmirInst::SbcHl {
                            dst: out,
                            lhs: out,
                            rhs: rhs_v,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                        let alu = match op {
                            IrBinOp::BitAnd => AluOp8::And,
                            IrBinOp::BitOr => AluOp8::Or,
                            IrBinOp::BitXor => AluOp8::Xor,
                            _ => unreachable!(),
                        };
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        let (lh, ll) = self.emit_pair_split(vl, insts);
                        let (rh, rl) = self.emit_pair_split(vr, insts);
                        let a_lo = self.emit_mov8(RegClass::Acc8, ll, insts);
                        let r_lo = self.emit_alu8(alu, a_lo, VOp8::VReg(rl), insts);
                        let o_lo = self.emit_mov8(RegClass::Gpr8, r_lo, insts);
                        let a_hi = self.emit_mov8(RegClass::Acc8, lh, insts);
                        let r_hi = self.emit_alu8(alu, a_hi, VOp8::VReg(rh), insts);
                        let o_hi = self.emit_mov8(RegClass::Gpr8, r_hi, insts);
                        let out = self.emit_pair_join(o_hi, o_lo, insts);
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    _ => None,
                }
            }
        }
    }

    fn emit_shift8_const(
        &mut self,
        lhs: ValueId,
        op: IrBinOp,
        signed: bool,
        amt: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if let Some(ValBinding::Const8(x)) = self.vals.get(&lhs).cloned() {
            let res = match (op, signed, amt >= 8) {
                (IrBinOp::Shl, _, true) | (IrBinOp::Shr, false, true) => 0,
                (IrBinOp::Shr, true, true) => {
                    if (x as i8) < 0 {
                        0xFF
                    } else {
                        0
                    }
                }
                (IrBinOp::Shl, _, false) => x << amt,
                (IrBinOp::Shr, true, false) => ((x as i8) >> amt) as u8,
                (IrBinOp::Shr, false, false) => x >> amt,
                _ => return None,
            };
            return Some(ValBinding::Const8(res));
        }
        if amt == 0 {
            return self.vals.get(&lhs).cloned();
        }
        if amt >= 8 && (op == IrBinOp::Shl || !signed) {
            return Some(ValBinding::Const8(0));
        }
        if op == IrBinOp::Shr && signed && amt >= 7 {
            let vl = self.materialize_vreg(lhs, insts)?;
            let m = self.emit_sign_mask_acc8(vl, insts);
            return Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, m, insts)));
        }
        if op == IrBinOp::Shl && (5..=7).contains(&amt) {
            let a = self.materialize_acc8(lhs, insts)?;
            let m = self.emit_rotate_mask_acc8(a, true, 8 - amt, 0xFFu8 << amt, insts);
            return Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, m, insts)));
        }
        if op == IrBinOp::Shr && !signed && (4..=7).contains(&amt) {
            let a = self.materialize_acc8(lhs, insts)?;
            let m = self.emit_rotate_mask_acc8(a, false, 8 - amt, 0xFFu8 >> amt, insts);
            return Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, m, insts)));
        }
        let sop = match op {
            IrBinOp::Shl => ShiftOp::Sla,
            IrBinOp::Shr if signed => ShiftOp::Sra,
            IrBinOp::Shr => ShiftOp::Srl,
            _ => unreachable!(),
        };
        let vl = self.materialize_vreg(lhs, insts)?;
        Some(ValBinding::VReg(self.emit_shift8_n(
            sop,
            RegClass::Any8,
            vl,
            amt,
            insts,
        )))
    }

    fn lower_shift8(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let const_amt = match self.vals.get(&rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(8) as u8),
            _ => None,
        };
        if let Some(amt) = const_amt {
            let binding = self.emit_shift8_const(lhs, op, signed, amt, insts)?;
            self.vals.insert(dst, binding);
            return Some(());
        }
        if self.const_val(lhs, VRegWidth::W8) == Some(0) {
            self.vals.insert(dst, ValBinding::Const8(0));
            return Some(());
        }
        let sop = match op {
            IrBinOp::Shl => ShiftOp::Sla,
            IrBinOp::Shr if signed => ShiftOp::Sra,
            IrBinOp::Shr => ShiftOp::Srl,
            _ => unreachable!(),
        };
        let vl = self.materialize_vreg(lhs, insts)?;
        let out = self.emit_mov8(RegClass::Any8, vl, insts);
        let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(rhs, insts)?;
        insts.push(VmirInst::Shift8 {
            op: sop,
            dst: out,
            src: out,
        });
        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn emit_shift16_const(
        &mut self,
        vl: VReg,
        op: IrBinOp,
        signed: bool,
        k: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        match (op, k) {
            (_, 0) => vl,
            (IrBinOp::Shl, 16..) => self.emit_const16(RegClass::Any16, 0, insts),
            (IrBinOp::Shl, 1..=6) => {
                let mut cur = self.emit_mov16(RegClass::Hl16, vl, insts);
                for _ in 0..k {
                    cur = self.emit_add16_hl(cur, cur, insts);
                }
                cur
            }
            (IrBinOp::Shl, 7) => {
                // `(H:L) << 7`: reuse one `Acc8` vreg across `rra` carry chain for AF-bank cohesion.
                let (hi, lo) = self.emit_pair_split(vl, insts);
                let a = self.emit_mov8(RegClass::Acc8, hi, insts);
                insts.push(VmirInst::Rra { dst: a, src: a });
                insts.push(VmirInst::Mov8 { dst: a, src: lo });
                insts.push(VmirInst::Rra { dst: a, src: a });
                let new_hi = self.emit_mov8(RegClass::Gpr8, a, insts);
                insts.push(VmirInst::Const8 { dst: a, val: 0 });
                insts.push(VmirInst::Rra { dst: a, src: a });
                let new_lo = self.emit_mov8(RegClass::Gpr8, a, insts);
                self.emit_pair_join(new_hi, new_lo, insts)
            }
            (IrBinOp::Shl, 8..=15) => {
                let (_, lo) = self.emit_pair_split(vl, insts);
                let sh = k - 8;
                let new_hi = if sh == 0 {
                    lo
                } else if sh >= 5 {
                    let a = self.emit_mov8(RegClass::Acc8, lo, insts);
                    let m = self.emit_rotate_mask_acc8(a, true, 8 - sh, 0xFFu8 << sh, insts);
                    self.emit_mov8(RegClass::Gpr8, m, insts)
                } else {
                    self.emit_shift8_n(ShiftOp::Sla, RegClass::Gpr8, lo, sh, insts)
                };
                let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                self.emit_pair_join(new_hi, zero, insts)
            }
            (IrBinOp::Shr, 1..=3) => {
                let (mut hi, mut lo) = self.emit_pair_split(vl, insts);
                let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
                for _ in 0..k {
                    hi = self.emit_shift8_n(hi_op, RegClass::Gpr8, hi, 1, insts);
                    lo = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, lo, 1, insts);
                }
                self.emit_pair_join(hi, lo, insts)
            }
            (IrBinOp::Shr, 4..=6) => {
                let mut hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                // Flag-writing setup before `Add16` pins `AF` bank across the `Add16; Rla` chain.
                let mut acc = if signed {
                    let (hi0, _) = self.emit_pair_split(vl, insts);
                    self.emit_sign_mask_acc8(hi0, insts)
                } else {
                    let a0 = self.emit_const8(RegClass::Acc8, 0, insts);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Or,
                        dst: None,
                        lhs: a0,
                        rhs: VOp8::VReg(a0),
                    });
                    a0
                };
                for _ in 0..(8 - k) {
                    hl = self.emit_add16_hl(hl, hl, insts);
                    let next_acc = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Rla {
                        dst: next_acc,
                        src: acc,
                    });
                    acc = next_acc;
                }
                let (hi_after, _) = self.emit_pair_split(hl, insts);
                let new_hi = self.emit_mov8(RegClass::Gpr8, acc, insts);
                self.emit_pair_join(new_hi, hi_after, insts)
            }
            (IrBinOp::Shr, 7) => {
                let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                let a = self.emit_const8(RegClass::Acc8, 0, insts);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: None,
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                let hl2 = self.emit_add16_hl(hl, hl, insts);
                let a_hi = if signed {
                    self.emit_alu8(AluOp8::Sbc, a, VOp8::VReg(a), insts)
                } else {
                    let r = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Rla { dst: r, src: a });
                    r
                };
                let (hi_after, _) = self.emit_pair_split(hl2, insts);
                let new_hi = self.emit_mov8(RegClass::Gpr8, a_hi, insts);
                self.emit_pair_join(new_hi, hi_after, insts)
            }
            (IrBinOp::Shr, 8..=15) if !signed => {
                let (hi, _) = self.emit_pair_split(vl, insts);
                let new_lo = if k == 8 {
                    hi
                } else if k >= 12 {
                    let rot = 16 - k;
                    let a = self.emit_mov8(RegClass::Acc8, hi, insts);
                    let m = self.emit_rotate_mask_acc8(a, false, rot, (1u8 << rot) - 1, insts);
                    self.emit_mov8(RegClass::Gpr8, m, insts)
                } else {
                    self.emit_shift8_n(ShiftOp::Srl, RegClass::Gpr8, hi, k - 8, insts)
                };
                let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                self.emit_pair_join(zero, new_lo, insts)
            }
            (IrBinOp::Shr, 16..) if !signed => self.emit_const16(RegClass::Any16, 0, insts),
            (IrBinOp::Shr, 8..) => {
                let (hi, _) = self.emit_pair_split(vl, insts);
                let m = self.emit_sign_mask_acc8(hi, insts);
                let new_hi = self.emit_mov8(RegClass::Gpr8, m, insts);
                let new_lo = if k >= 15 {
                    new_hi
                } else {
                    self.emit_shift8_n(ShiftOp::Sra, RegClass::Gpr8, hi, k - 8, insts)
                };
                self.emit_pair_join(new_hi, new_lo, insts)
            }
            _ => unreachable!(),
        }
    }

    fn lower_shift16(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let const_amt = match self.vals.get(&rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(16) as u8),
            _ => None,
        };
        if let Some(amt) = const_amt {
            if let Some(ValBinding::Const16(x)) = self.vals.get(&lhs).cloned() {
                let res = match (op, signed, amt >= 16) {
                    (IrBinOp::Shl, _, true) | (IrBinOp::Shr, false, true) => 0,
                    (IrBinOp::Shr, true, true) => {
                        if (x as i16) < 0 {
                            0xFFFF
                        } else {
                            0
                        }
                    }
                    (IrBinOp::Shl, _, false) => x << amt,
                    (IrBinOp::Shr, true, false) => ((x as i16) >> amt) as u16,
                    (IrBinOp::Shr, false, false) => x >> amt,
                    _ => unreachable!(),
                };
                self.vals.insert(dst, ValBinding::Const16(res));
                return Some(());
            }
            if amt == 0 {
                let b = self.vals.get(&lhs)?.clone();
                self.vals.insert(dst, b);
                return Some(());
            }
            if amt >= 16 && (op == IrBinOp::Shl || !signed) {
                self.vals.insert(dst, ValBinding::Const16(0));
                return Some(());
            }
            let vl = self.materialize_vreg(lhs, insts)?;
            let out = self.emit_shift16_const(vl, op, signed, amt, insts);
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }
        if self.const_val(lhs, VRegWidth::W16) == Some(0) {
            self.vals.insert(dst, ValBinding::Const16(0));
            return Some(());
        }
        let vl = self.materialize_vreg(lhs, insts)?;
        if op == IrBinOp::Shl {
            let out = self.emit_mov16(RegClass::Hl16, vl, insts);
            let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(rhs, insts)?;
            insts.push(VmirInst::Add16 {
                dst: out,
                lhs: out,
                rhs: out,
            });
            self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
            let res = self.emit_mov16(RegClass::Any16, out, insts);
            self.vals.insert(dst, ValBinding::VReg(res));
            return Some(());
        }
        let (hi, lo) = self.emit_pair_split(vl, insts);
        let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(rhs, insts)?;
        insts.push(VmirInst::Shift8 {
            op: if signed { ShiftOp::Sra } else { ShiftOp::Srl },
            dst: hi,
            src: hi,
        });
        insts.push(VmirInst::Shift8 {
            op: ShiftOp::Rr,
            dst: lo,
            src: lo,
        });
        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
        let out = self.emit_pair_join(hi, lo, insts);
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn lower_mul8(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(ValBinding::Const8(k)) = self.vals.get(&rhs).cloned() {
            if let Some(ValBinding::Const8(x)) = self.vals.get(&lhs).cloned() {
                self.vals.insert(dst, ValBinding::Const8(x.wrapping_mul(k)));
                return Some(());
            }
            match k {
                0 => {
                    self.vals.insert(dst, ValBinding::Const8(0));
                }
                1 => {
                    let b = self.vals.get(&lhs)?.clone();
                    self.vals.insert(dst, b);
                }
                0xFF => {
                    let a = self.materialize_acc8(lhs, insts)?;
                    let a_out = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Neg { dst: a_out, src: a });
                    let out = self.emit_mov8(RegClass::Any8, a_out, insts);
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
                0x80 => {
                    let a = self.materialize_acc8(lhs, insts)?;
                    let m = self.emit_rotate_mask_acc8(a, true, 1, 0x80, insts);
                    let out = self.emit_mov8(RegClass::Any8, m, insts);
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
                _ if k.is_power_of_two() => {
                    let b = self.emit_shift8_const(
                        lhs,
                        IrBinOp::Shl,
                        false,
                        k.trailing_zeros() as u8,
                        insts,
                    )?;
                    self.vals.insert(dst, b);
                }
                _ => {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let d = self.emit_mov8(RegClass::Gpr8, vl, insts);
                    let mut a = self.emit_mov8(RegClass::Acc8, d, insts);
                    let msb = 7 - k.leading_zeros() as usize;
                    for bit in (0..msb).rev() {
                        a = self.emit_alu8(AluOp8::Add, a, VOp8::VReg(a), insts);
                        if (k & (1u8 << bit)) != 0 {
                            a = self.emit_alu8(AluOp8::Add, a, VOp8::VReg(d), insts);
                        }
                    }
                    let out = self.emit_mov8(RegClass::Any8, a, insts);
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
            }
            return Some(());
        }
        let vl = self.materialize_vreg(lhs, insts)?;
        let vr = self.materialize_vreg(rhs, insts)?;
        let out = self.vmir.new_vreg(RegClass::Any8);
        let clob = RegMask::A
            .union(RegMask::B)
            .union(RegMask::D)
            .union(RegMask::E);
        Self::emit_rt_call(
            "__aun_mul8",
            &[(vl, R_A), (vr, R_E)],
            &[(out, R_A)],
            clob,
            insts,
        );
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn lower_mul16(
        &mut self,
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let Some(ValBinding::Const16(k)) = self.vals.get(&rhs).cloned() {
            if let Some(ValBinding::Const16(x)) = self.vals.get(&lhs).cloned() {
                self.vals
                    .insert(dst, ValBinding::Const16(x.wrapping_mul(k)));
                return Some(());
            }
            match k {
                0 => {
                    self.vals.insert(dst, ValBinding::Const16(0));
                }
                1 => {
                    let b = self.vals.get(&lhs)?.clone();
                    self.vals.insert(dst, b);
                }
                0xFFFF => {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.emit_neg16(vl, insts);
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
                _ if k.is_power_of_two() => {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.emit_shift16_const(
                        vl,
                        IrBinOp::Shl,
                        false,
                        k.trailing_zeros() as u8,
                        insts,
                    );
                    self.vals.insert(dst, ValBinding::VReg(out));
                }
                _ => {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let de = self.emit_mov16(RegClass::BcDe16, vl, insts);
                    let mut hl = self.emit_mov16(RegClass::Hl16, de, insts);
                    let msb = 15 - k.leading_zeros() as usize;
                    for bit in (0..msb).rev() {
                        hl = self.emit_add16_hl(hl, hl, insts);
                        if (k & (1u16 << bit)) != 0 {
                            hl = self.emit_add16_hl(hl, de, insts);
                        }
                    }
                    self.vals.insert(dst, ValBinding::VReg(hl));
                }
            }
            return Some(());
        }
        let vl = self.materialize_vreg(lhs, insts)?;
        let vr = self.materialize_vreg(rhs, insts)?;
        let out = self.vmir.new_vreg(RegClass::Any16);
        let clob = RegMask::A.union(RegMask::BC).union(RegMask::HL);
        Self::emit_rt_call(
            "__aun_mul16",
            &[(vl, R_DE), (vr, R_HL)],
            &[(out, R_HL)],
            clob,
            insts,
        );
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_divrem(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        w: VRegWidth,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let (Some(cl), Some(cr)) = (self.const_val(lhs, w), self.const_val(rhs, w))
            && cr != 0
        {
            let res = match (w, op, signed) {
                (VRegWidth::W8, IrBinOp::Div, false) => u16::from((cl as u8) / (cr as u8)),
                (VRegWidth::W8, IrBinOp::Rem, false) => u16::from((cl as u8) % (cr as u8)),
                (VRegWidth::W8, IrBinOp::Div, true) => {
                    u16::from((cl as u8 as i8).wrapping_div(cr as u8 as i8) as u8)
                }
                (VRegWidth::W8, IrBinOp::Rem, true) => {
                    u16::from((cl as u8 as i8).wrapping_rem(cr as u8 as i8) as u8)
                }
                (VRegWidth::W16, IrBinOp::Div, false) => cl / cr,
                (VRegWidth::W16, IrBinOp::Rem, false) => cl % cr,
                (VRegWidth::W16, IrBinOp::Div, true) => (cl as i16).wrapping_div(cr as i16) as u16,
                (VRegWidth::W16, IrBinOp::Rem, true) => (cl as i16).wrapping_rem(cr as i16) as u16,
                _ => unreachable!(),
            };
            self.vals.insert(dst, Self::const_binding(w, res));
            return Some(());
        }
        let vl = self.materialize_vreg(lhs, insts)?;
        let vr = self.materialize_vreg(rhs, insts)?;
        match w {
            VRegWidth::W8 => {
                let out = self.vmir.new_vreg(RegClass::Any8);
                let clob = if signed {
                    RegMask::A.union(RegMask::BC).union(RegMask::DE)
                } else {
                    RegMask::A
                        .union(RegMask::B)
                        .union(RegMask::D)
                        .union(RegMask::E)
                };
                let target = match (op, signed) {
                    (IrBinOp::Div, false) => "__aun_udiv8",
                    (IrBinOp::Rem, false) => "__aun_urem8",
                    (IrBinOp::Div, true) => "__aun_sdiv8",
                    (IrBinOp::Rem, true) => "__aun_srem8",
                    _ => unreachable!(),
                };
                Self::emit_rt_call(target, &[(vl, R_A), (vr, R_E)], &[(out, R_A)], clob, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
            }
            VRegWidth::W16 => {
                let out = self.vmir.new_vreg(RegClass::Any16);
                let target = match (op, signed) {
                    (IrBinOp::Div, false) => "__aun_udiv16",
                    (IrBinOp::Rem, false) => "__aun_urem16",
                    (IrBinOp::Div, true) => "__aun_sdiv16",
                    (IrBinOp::Rem, true) => "__aun_srem16",
                    _ => unreachable!(),
                };
                Self::emit_rt_call(
                    target,
                    &[(vl, R_HL), (vr, R_DE)],
                    &[(out, R_HL)],
                    RegMask::MAIN_CALLER_SAVED,
                    insts,
                );
                self.vals.insert(dst, ValBinding::VReg(out));
            }
        }
        Some(())
    }

    /// Emits bank-safe signed overflow clamping immediately after a P/V-setting instruction:
    /// tests bit 7 of the wrapped result in `ovf_bb` (never relying on `S` across an edge) so
    /// wrapped negative (bit 7 == 1, NZ) clamps to `MAX` and wrapped non-negative clamps to `MIN`.
    fn emit_signed_ovf_clamp(&mut self, res_vreg: VReg, w: VRegWidth, insts: &mut Vec<VmirInst>) {
        let (ovf_bb, pos_bb, neg_bb, done_bb) = (
            self.alloc_vbid(),
            self.alloc_vbid(),
            self.alloc_vbid(),
            self.alloc_vbid(),
        );
        self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
        let sign_byte = match w {
            VRegWidth::W8 => res_vreg,
            VRegWidth::W16 => self.emit_pair_split(res_vreg, insts).0,
        };
        insts.push(VmirInst::Bit {
            bit: 7,
            target: VOp8::VReg(sign_byte),
        });
        self.emit_cond_split(insts, Cond::NZ, pos_bb, neg_bb, pos_bb);
        match w {
            VRegWidth::W8 => insts.push(VmirInst::Const8 {
                dst: res_vreg,
                val: 0x7F,
            }),
            VRegWidth::W16 => insts.push(VmirInst::Const16 {
                dst: res_vreg,
                val: SymExpr::Addr(0x7FFF),
            }),
        }
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), neg_bb);
        match w {
            VRegWidth::W8 => insts.push(VmirInst::Const8 {
                dst: res_vreg,
                val: 0x80,
            }),
            VRegWidth::W16 => insts.push(VmirInst::Const16 {
                dst: res_vreg,
                val: SymExpr::Addr(0x8000),
            }),
        }
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_saturating_add_sub(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        w: VRegWidth,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let (lhs, rhs) = if op == IrBinOp::Add
            && self.const_val(lhs, w).is_some()
            && self.const_val(rhs, w).is_none()
        {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        if let (Some(cl), Some(cr)) = (self.const_val(lhs, w), self.const_val(rhs, w)) {
            let res = match (w, op, signed) {
                (VRegWidth::W8, IrBinOp::Add, false) => {
                    u16::from((cl as u8).saturating_add(cr as u8))
                }
                (VRegWidth::W8, IrBinOp::Sub, false) => {
                    u16::from((cl as u8).saturating_sub(cr as u8))
                }
                (VRegWidth::W8, IrBinOp::Add, true) => {
                    u16::from((cl as u8 as i8).saturating_add(cr as u8 as i8) as u8)
                }
                (VRegWidth::W8, IrBinOp::Sub, true) => {
                    u16::from((cl as u8 as i8).saturating_sub(cr as u8 as i8) as u8)
                }
                (VRegWidth::W16, IrBinOp::Add, false) => cl.saturating_add(cr),
                (VRegWidth::W16, IrBinOp::Sub, false) => cl.saturating_sub(cr),
                (VRegWidth::W16, IrBinOp::Add, true) => {
                    (cl as i16).saturating_add(cr as i16) as u16
                }
                (VRegWidth::W16, IrBinOp::Sub, true) => {
                    (cl as i16).saturating_sub(cr as i16) as u16
                }
                _ => unreachable!(),
            };
            self.vals.insert(dst, Self::const_binding(w, res));
            return Some(());
        }
        if self.const_val(rhs, w) == Some(0) {
            let b = self.vals.get(&lhs)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }
        match w {
            VRegWidth::W8 => {
                // Branchless `u8 +| 1` (`add a, 1; sbc a, 0`) / `u8 -| 1` (`sub 1; adc a, 0`).
                if !signed && self.const_val(rhs, w) == Some(1) {
                    let a0 = self.materialize_acc8(lhs, insts)?;
                    let (op1, op2) = if op == IrBinOp::Add {
                        (AluOp8::Add, AluOp8::Sbc)
                    } else {
                        (AluOp8::Sub, AluOp8::Adc)
                    };
                    let a1 = self.emit_alu8(op1, a0, VOp8::Imm(1), insts);
                    let a2 = self.emit_alu8(op2, a1, VOp8::Imm(0), insts);
                    let out = self.emit_mov8(RegClass::Any8, a2, insts);
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                let acc = self.materialize_acc8(lhs, insts)?;
                let rhs_op = self.materialize_vop8(rhs)?;
                // Place `CondJump` IMMEDIATELY after `Alu8` (never insert `Mov8` between them).
                insts.push(VmirInst::Alu8 {
                    op: if op == IrBinOp::Add {
                        AluOp8::Add
                    } else {
                        AluOp8::Sub
                    },
                    dst: Some(acc),
                    lhs: acc,
                    rhs: rhs_op,
                });
                if !signed {
                    let (sat_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.emit_cond_split(insts, Cond::NC, done_bb, sat_bb, sat_bb);
                    insts.push(VmirInst::Const8 {
                        dst: acc,
                        val: if op == IrBinOp::Add { 0xFF } else { 0x00 },
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                } else {
                    self.emit_signed_ovf_clamp(acc, VRegWidth::W8, insts);
                }
                let out = self.emit_mov8(RegClass::Any8, acc, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            VRegWidth::W16 => {
                let vl = self.materialize_vreg(lhs, insts)?;
                let vr = self.materialize_vreg(rhs, insts)?;
                let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                let rv = if vl == vr {
                    hl
                } else {
                    self.emit_mov16(RegClass::BcDe16, vr, insts)
                };
                if !signed {
                    if op == IrBinOp::Add {
                        insts.push(VmirInst::Add16 {
                            dst: hl,
                            lhs: hl,
                            rhs: rv,
                        });
                    } else {
                        insts.push(VmirInst::ClearCarry);
                        insts.push(VmirInst::SbcHl {
                            dst: hl,
                            lhs: hl,
                            rhs: rv,
                        });
                    }
                    let (sat_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.emit_cond_split(insts, Cond::NC, done_bb, sat_bb, sat_bb);
                    insts.push(VmirInst::Const16 {
                        dst: hl,
                        val: SymExpr::Addr(if op == IrBinOp::Add { 0xFFFF } else { 0x0000 }),
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                } else {
                    // Signed 16-bit add MUST use `adc hl, rr` (Z80 `add hl, rr` does NOT set P/V).
                    insts.push(VmirInst::ClearCarry);
                    insts.push(if op == IrBinOp::Add {
                        VmirInst::AdcHl {
                            dst: hl,
                            lhs: hl,
                            rhs: rv,
                        }
                    } else {
                        VmirInst::SbcHl {
                            dst: hl,
                            lhs: hl,
                            rhs: rv,
                        }
                    });
                    self.emit_signed_ovf_clamp(hl, VRegWidth::W16, insts);
                }
                let out = self.emit_mov16(RegClass::Any16, hl, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_saturating_mul(
        &mut self,
        dst: ValueId,
        w: VRegWidth,
        signed: bool,
        frac_bits: u8,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if frac_bits >= 32 {
            return None;
        }
        if let (Some(cl), Some(cr)) = (self.const_val(lhs, w), self.const_val(rhs, w)) {
            let res = match (w, signed) {
                (VRegWidth::W8, false) => {
                    ((u32::from(cl) * u32::from(cr)) >> frac_bits).min(0xFF) as u16
                }
                (VRegWidth::W8, true) => {
                    let p = (i32::from(cl as u8 as i8) * i32::from(cr as u8 as i8)) >> frac_bits;
                    u16::from(p.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8 as u8)
                }
                (VRegWidth::W16, false) => {
                    ((u32::from(cl) * u32::from(cr)) >> frac_bits).min(0xFFFF) as u16
                }
                (VRegWidth::W16, true) => {
                    let p = (i32::from(cl as i16) * i32::from(cr as i16)) >> frac_bits;
                    p.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16 as u16
                }
            };
            self.vals.insert(dst, Self::const_binding(w, res));
            return Some(());
        }
        if self.const_val(lhs, w) == Some(0) || self.const_val(rhs, w) == Some(0) {
            self.vals.insert(dst, Self::const_binding(w, 0));
            return Some(());
        }
        if frac_bits == 0 {
            if self.const_val(rhs, w) == Some(1) {
                let b = self.vals.get(&lhs)?.clone();
                self.vals.insert(dst, b);
                return Some(());
            }
            if self.const_val(lhs, w) == Some(1) {
                let b = self.vals.get(&rhs)?.clone();
                self.vals.insert(dst, b);
                return Some(());
            }
        }
        let (lhs16, rhs16) = match w {
            VRegWidth::W8 => (
                self.extend_val8_to_16(lhs, signed, insts)?,
                self.extend_val8_to_16(rhs, signed, insts)?,
            ),
            VRegWidth::W16 => (
                self.materialize_vreg(lhs, insts)?,
                self.materialize_vreg(rhs, insts)?,
            ),
        };
        let fb_v = self.emit_const8(RegClass::Any8, frac_bits, insts);
        let (target, out, ret_loc) = match (w, signed) {
            (VRegWidth::W8, false) => ("__aun_umulsat8", self.vmir.new_vreg(RegClass::Any8), R_A),
            (VRegWidth::W8, true) => ("__aun_smulsat8", self.vmir.new_vreg(RegClass::Any8), R_A),
            (VRegWidth::W16, false) => {
                ("__aun_umulsat16", self.vmir.new_vreg(RegClass::Any16), R_HL)
            }
            (VRegWidth::W16, true) => {
                ("__aun_smulsat16", self.vmir.new_vreg(RegClass::Any16), R_HL)
            }
        };
        Self::emit_rt_call(
            target,
            &[(lhs16, R_DE), (rhs16, R_BC), (fb_v, R_A)],
            &[(out, ret_loc)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        );
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fixed8_mul_div(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        frac_bits: u8,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if frac_bits >= 16 {
            return None;
        }
        if matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
            if let (Some(ValBinding::Const8(cl)), Some(ValBinding::Const8(cr))) =
                (self.vals.get(&lhs).cloned(), self.vals.get(&rhs).cloned())
            {
                let raw = if signed {
                    let p = i32::from(cl as i8) * i32::from(cr as i8);
                    if op == IrBinOp::MulFixedTrunc && p < 0 {
                        -((-p) >> frac_bits)
                    } else {
                        p >> frac_bits
                    }
                } else {
                    ((u32::from(cl) * u32::from(cr)) >> frac_bits) as i32
                };
                self.vals.insert(dst, ValBinding::Const8(raw as u8));
                return Some(());
            }
            if op == IrBinOp::Mul || !signed {
                let is_pow2 = |c: u8| {
                    c == 0
                        || if signed {
                            (c as i8) > 0 && c.is_power_of_two()
                        } else {
                            c.is_power_of_two()
                        }
                };
                let pow2_side = match (self.vals.get(&rhs), self.vals.get(&lhs)) {
                    (Some(&ValBinding::Const8(c)), _) if is_pow2(c) => Some((lhs, c)),
                    (_, Some(&ValBinding::Const8(c))) if is_pow2(c) => Some((rhs, c)),
                    _ => None,
                };
                if let Some((x_val, c)) = pow2_side {
                    if c == 0 {
                        self.vals.insert(dst, ValBinding::Const8(0));
                        return Some(());
                    }
                    let p = c.trailing_zeros() as u8;
                    let b = match p.cmp(&frac_bits) {
                        std::cmp::Ordering::Less => self.emit_shift8_const(
                            x_val,
                            IrBinOp::Shr,
                            signed,
                            frac_bits - p,
                            insts,
                        )?,
                        std::cmp::Ordering::Greater => self.emit_shift8_const(
                            x_val,
                            IrBinOp::Shl,
                            false,
                            p - frac_bits,
                            insts,
                        )?,
                        std::cmp::Ordering::Equal => self.vals.get(&x_val)?.clone(),
                    };
                    self.vals.insert(dst, b);
                    return Some(());
                }
            }
            let lhs16 = self.extend_val8_to_16(lhs, signed, insts)?;
            let rhs16 = self.extend_val8_to_16(rhs, signed, insts)?;
            let prod_lo16 = self.vmir.new_vreg(RegClass::Any16);
            let helper = if signed {
                "__aun_muls16_32"
            } else {
                "__aun_mulu16_32"
            };
            Self::emit_rt_call(
                helper,
                &[(lhs16, R_DE), (rhs16, R_BC)],
                &[(prod_lo16, R_DE)],
                RegMask::MAIN_CALLER_SAVED,
                insts,
            );
            let prod = self.emit_mov16(RegClass::Hl16, prod_lo16, insts);
            if op == IrBinOp::MulFixedTrunc && signed {
                let (hi, _) = self.emit_pair_split(prod, insts);
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(hi),
                });
                let (neg_bb, pos_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.emit_cond_split(insts, Cond::Z, pos_bb, neg_bb, neg_bb);
                let bias_v = self.emit_const16(RegClass::BcDe16, (1u16 << frac_bits) - 1, insts);
                insts.push(VmirInst::Add16 {
                    dst: prod,
                    lhs: prod,
                    rhs: bias_v,
                });
                self.split_cur_block(insts, VmirTerm::Jump(pos_bb), pos_bb);
            }
            let shifted = self.emit_shift16_const(prod, IrBinOp::Shr, signed, frac_bits, insts);
            let (_, out_lo) = self.emit_pair_split(shifted, insts);
            self.vals.insert(dst, ValBinding::VReg(out_lo));
            return Some(());
        }

        // 1B Fixed Div: `((lhs << frac_bits) / rhs)` via 16-bit signed/unsigned div.
        if let (Some(ValBinding::Const8(cl)), Some(ValBinding::Const8(cr))) =
            (self.vals.get(&lhs).cloned(), self.vals.get(&rhs).cloned())
            && cr != 0
        {
            let raw = if signed {
                let num = i16::from(cl as i8).wrapping_shl(u32::from(frac_bits));
                num.wrapping_div(i16::from(cr as i8)) as u8
            } else {
                let num = u16::from(cl).wrapping_shl(u32::from(frac_bits));
                (num / u16::from(cr)) as u8
            };
            self.vals.insert(dst, ValBinding::Const8(raw));
            return Some(());
        }
        let lhs16 = self.extend_val8_to_16(lhs, signed, insts)?;
        let num16 = self.emit_shift16_const(lhs16, IrBinOp::Shl, false, frac_bits, insts);
        let den16 = self.extend_val8_to_16(rhs, signed, insts)?;
        let quot16 = self.vmir.new_vreg(RegClass::Any16);
        let helper = if signed {
            "__aun_sdiv16"
        } else {
            "__aun_udiv16"
        };
        Self::emit_rt_call(
            helper,
            &[(num16, R_HL), (den16, R_DE)],
            &[(quot16, R_HL)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        );
        let (_, out_lo) = self.emit_pair_split(quot16, insts);
        self.vals.insert(dst, ValBinding::VReg(out_lo));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_fixed16_mul_div(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        frac_bits: u8,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if frac_bits > 16 {
            return None;
        }
        if op == IrBinOp::Div {
            return self.lower_fixed16_div(dst, signed, frac_bits, lhs, rhs, insts);
        }
        if let (Some(ValBinding::Const16(cl)), Some(ValBinding::Const16(cr))) =
            (self.vals.get(&lhs).cloned(), self.vals.get(&rhs).cloned())
        {
            let raw = if signed {
                let p = i64::from(cl as i16) * i64::from(cr as i16);
                if op == IrBinOp::MulFixedTrunc && p < 0 {
                    -((-p) >> frac_bits)
                } else {
                    p >> frac_bits
                }
            } else {
                ((u64::from(cl) * u64::from(cr)) >> frac_bits) as i64
            };
            self.vals.insert(dst, ValBinding::Const16(raw as u16));
            return Some(());
        }
        if op == IrBinOp::Mul || !signed {
            let is_pow2 = |c: u16| {
                c == 0
                    || if signed {
                        (c as i16) > 0 && c.is_power_of_two()
                    } else {
                        c.is_power_of_two()
                    }
            };
            let pow2_side = match (self.vals.get(&rhs), self.vals.get(&lhs)) {
                (Some(&ValBinding::Const16(c)), _) if is_pow2(c) => Some((lhs, c)),
                (_, Some(&ValBinding::Const16(c))) if is_pow2(c) => Some((rhs, c)),
                _ => None,
            };
            if let Some((x_val, c)) = pow2_side {
                if c == 0 {
                    self.vals.insert(dst, ValBinding::Const16(0));
                    return Some(());
                }
                let p = c.trailing_zeros() as u8;
                match p.cmp(&frac_bits) {
                    std::cmp::Ordering::Equal => {
                        let b = self.vals.get(&x_val)?.clone();
                        self.vals.insert(dst, b);
                    }
                    std::cmp::Ordering::Less => {
                        let vx = self.materialize_vreg(x_val, insts)?;
                        let out =
                            self.emit_shift16_const(vx, IrBinOp::Shr, signed, frac_bits - p, insts);
                        self.vals.insert(dst, ValBinding::VReg(out));
                    }
                    std::cmp::Ordering::Greater => {
                        let vx = self.materialize_vreg(x_val, insts)?;
                        let out =
                            self.emit_shift16_const(vx, IrBinOp::Shl, false, p - frac_bits, insts);
                        self.vals.insert(dst, ValBinding::VReg(out));
                    }
                }
                return Some(());
            }
        }
        let vl = self.materialize_vreg(lhs, insts)?;
        let vr = self.materialize_vreg(rhs, insts)?;
        if frac_bits == 8 {
            let target = if op == IrBinOp::MulFixedTrunc && signed {
                "__aun_mulfix_s16_trunc"
            } else if signed {
                "__aun_mulfix_s16"
            } else {
                "__aun_mulfix_u16"
            };
            let out = self.vmir.new_vreg(RegClass::Any16);
            Self::emit_rt_call(
                target,
                &[(vl, R_HL), (vr, R_DE)],
                &[(out, R_HL)],
                RegMask::MAIN_CALLER_SAVED,
                insts,
            );
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }
        if frac_bits < 8 {
            let hl_res = self.vmir.new_vreg(RegClass::Gpr16);
            let e_res = self.vmir.new_vreg(RegClass::Gpr8);
            let target = if signed {
                "__aun_mulfix_s16"
            } else {
                "__aun_mulfix_u16"
            };
            Self::emit_rt_call(
                target,
                &[(vl, R_HL), (vr, R_DE)],
                &[(hl_res, R_HL), (e_res, R_E)],
                RegMask::MAIN_CALLER_SAVED,
                insts,
            );
            let (mut hi, mut lo) = self.emit_pair_split(hl_res, insts);
            let mut e = e_res;
            for _ in 0..(8 - frac_bits) {
                e = self.emit_shift8_n(ShiftOp::Sla, RegClass::Gpr8, e, 1, insts);
                lo = self.emit_shift8_n(ShiftOp::Rl, RegClass::Gpr8, lo, 1, insts);
                hi = self.emit_shift8_n(ShiftOp::Rl, RegClass::Gpr8, hi, 1, insts);
            }
            let out = self.emit_pair_join(hi, lo, insts);
            if op == IrBinOp::MulFixedTrunc && signed {
                let (chk_e_bb, inc_bb, done_bb) =
                    (self.alloc_vbid(), self.alloc_vbid(), self.alloc_vbid());
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(hi),
                });
                self.emit_cond_split(insts, Cond::Z, done_bb, chk_e_bb, chk_e_bb);
                let ea = self.emit_mov8(RegClass::Acc8, e, insts);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: None,
                    lhs: ea,
                    rhs: VOp8::VReg(ea),
                });
                self.emit_cond_split(insts, Cond::Z, done_bb, inc_bb, inc_bb);
                insts.push(VmirInst::Inc16 { dst: out, src: out });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            }
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }

        // `frac_bits in 9..=16`: widen via `__aun_muls16_32` / `__aun_mulu16_32` (`HLDE = DE * BC`).
        let target = if signed {
            "__aun_muls16_32"
        } else {
            "__aun_mulu16_32"
        };
        if frac_bits == 16 {
            if op == IrBinOp::MulFixedTrunc && signed {
                let out = self.vmir.new_vreg(RegClass::Gpr16);
                let lo16 = self.vmir.new_vreg(RegClass::Gpr16);
                Self::emit_rt_call(
                    target,
                    &[(vl, R_DE), (vr, R_BC)],
                    &[(out, R_HL), (lo16, R_DE)],
                    RegMask::MAIN_CALLER_SAVED,
                    insts,
                );
                let (h, _) = self.emit_pair_split(out, insts);
                let (chk_lo_bb, inc_bb, done_bb) =
                    (self.alloc_vbid(), self.alloc_vbid(), self.alloc_vbid());
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(h),
                });
                self.emit_cond_split(insts, Cond::Z, done_bb, chk_lo_bb, chk_lo_bb);
                let (d, e) = self.emit_pair_split(lo16, insts);
                let da = self.emit_mov8(RegClass::Acc8, d, insts);
                let _ = self.emit_alu8(AluOp8::Or, da, VOp8::VReg(e), insts);
                self.emit_cond_split(insts, Cond::Z, done_bb, inc_bb, inc_bb);
                insts.push(VmirInst::Inc16 { dst: out, src: out });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                self.vals.insert(dst, ValBinding::VReg(out));
                return Some(());
            }
            let out = self.vmir.new_vreg(RegClass::Any16);
            Self::emit_rt_call(
                target,
                &[(vl, R_DE), (vr, R_BC)],
                &[(out, R_HL)],
                RegMask::MAIN_CALLER_SAVED,
                insts,
            );
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }
        let hi16 = self.vmir.new_vreg(RegClass::Gpr16);
        let lo16 = self.vmir.new_vreg(RegClass::Gpr16);
        Self::emit_rt_call(
            target,
            &[(vl, R_DE), (vr, R_BC)],
            &[(hi16, R_HL), (lo16, R_DE)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        );
        let (mut h, mut l) = self.emit_pair_split(hi16, insts);
        let (mut d, e) = self.emit_pair_split(lo16, insts);
        let sh = frac_bits - 8;
        let rem = if op == IrBinOp::MulFixedTrunc && signed {
            let a0 = self.emit_mov8(RegClass::Acc8, d, insts);
            let a1 = self.emit_alu8(AluOp8::And, a0, VOp8::Imm((1u8 << sh) - 1), insts);
            let a2 = self.emit_alu8(AluOp8::Or, a1, VOp8::VReg(e), insts);
            Some(self.emit_mov8(RegClass::Gpr8, a2, insts))
        } else {
            None
        };
        let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
        for _ in 0..sh {
            h = self.emit_shift8_n(hi_op, RegClass::Gpr8, h, 1, insts);
            l = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, l, 1, insts);
            d = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, d, 1, insts);
        }
        let out = self.emit_pair_join(l, d, insts);
        if let Some(rem) = rem {
            let (chk_rem_bb, inc_bb, done_bb) =
                (self.alloc_vbid(), self.alloc_vbid(), self.alloc_vbid());
            insts.push(VmirInst::Bit {
                bit: 7,
                target: VOp8::VReg(h),
            });
            self.emit_cond_split(insts, Cond::Z, done_bb, chk_rem_bb, chk_rem_bb);
            let ra = self.emit_mov8(RegClass::Acc8, rem, insts);
            insts.push(VmirInst::Alu8 {
                op: AluOp8::Or,
                dst: None,
                lhs: ra,
                rhs: VOp8::VReg(ra),
            });
            self.emit_cond_split(insts, Cond::Z, done_bb, inc_bb, inc_bb);
            insts.push(VmirInst::Inc16 { dst: out, src: out });
            self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        }
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    /// 16-bit Fixed Div: `((lhs << frac_bits) / rhs)` via `__aun_sdiv32` / `__aun_udiv32`
    /// (`HLDE` = dividend, stacked `[sp+2..5]` = divisor pushed `hi16` then `lo16`, returns `DE` lo16).
    fn lower_fixed16_div(
        &mut self,
        dst: ValueId,
        signed: bool,
        frac_bits: u8,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if let (Some(ValBinding::Const16(cl)), Some(ValBinding::Const16(cr))) =
            (self.vals.get(&lhs).cloned(), self.vals.get(&rhs).cloned())
            && cr != 0
        {
            let raw = if signed {
                let num = i32::from(cl as i16).wrapping_shl(u32::from(frac_bits));
                num.wrapping_div(i32::from(cr as i16)) as u16
            } else {
                let num = u32::from(cl).wrapping_shl(u32::from(frac_bits));
                (num / u32::from(cr)) as u16
            };
            self.vals.insert(dst, ValBinding::Const16(raw));
            return Some(());
        }

        // Push 32-bit sign/zero-extended divisor (`rhs_hi` first, then `rhs_lo`) before shifting
        // `lhs` so `rhs` frees its registers during the numerator shift.
        if let Some(ValBinding::Const16(cr)) = self.vals.get(&rhs).cloned() {
            let hi_val = if signed && (cr as i16) < 0 { 0xFFFF } else { 0 };
            let rhs_hi = self.emit_const16(RegClass::Any16, hi_val, insts);
            let rhs_lo = self.emit_const16(RegClass::Any16, cr, insts);
            insts.push(VmirInst::Push16(rhs_hi));
            insts.push(VmirInst::Push16(rhs_lo));
        } else {
            let vr = self.materialize_vreg(rhs, insts)?;
            let rhs_hi = if signed {
                let (d, _) = self.emit_pair_split(vr, insts);
                let m = self.emit_sign_mask_acc8(d, insts);
                self.emit_pair_join(m, m, insts)
            } else {
                self.emit_const16(RegClass::Any16, 0, insts)
            };
            insts.push(VmirInst::Push16(rhs_hi));
            insts.push(VmirInst::Push16(vr));
        }

        let (num_hi, num_lo) = if let Some(ValBinding::Const16(cl)) = self.vals.get(&lhs).cloned() {
            let num = if signed {
                i32::from(cl as i16).wrapping_shl(u32::from(frac_bits)) as u32
            } else {
                u32::from(cl).wrapping_shl(u32::from(frac_bits))
            };
            (
                self.emit_const16(RegClass::Any16, (num >> 16) as u16, insts),
                self.emit_const16(RegClass::Any16, num as u16, insts),
            )
        } else {
            let vl = self.materialize_vreg(lhs, insts)?;
            match frac_bits {
                16 => (vl, self.emit_const16(RegClass::Any16, 0, insts)),
                8 => {
                    let (d, e) = self.emit_pair_split(vl, insts);
                    let ext = if signed {
                        self.emit_sign_mask_acc8(d, insts)
                    } else {
                        self.emit_const8(RegClass::Gpr8, 0, insts)
                    };
                    let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                    (
                        self.emit_pair_join(ext, d, insts),
                        self.emit_pair_join(e, zero, insts),
                    )
                }
                1..=7 => {
                    let (d, e) = self.emit_pair_split(vl, insts);
                    let (h, l) = if signed {
                        let m = self.emit_sign_mask_acc8(d, insts);
                        (
                            self.emit_mov8(RegClass::Gpr8, m, insts),
                            self.emit_mov8(RegClass::Gpr8, m, insts),
                        )
                    } else {
                        (
                            self.emit_const8(RegClass::Gpr8, 0, insts),
                            self.emit_const8(RegClass::Gpr8, 0, insts),
                        )
                    };
                    if frac_bits == 1 {
                        for v in [e, d, l, h] {
                            let op = if v == e { ShiftOp::Sla } else { ShiftOp::Rl };
                            insts.push(VmirInst::Shift8 { op, dst: v, src: v });
                        }
                    } else {
                        let cnt_b = self.emit_const8(RegClass::B8, frac_bits, insts);
                        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                        for v in [e, d, l, h] {
                            let op = if v == e { ShiftOp::Sla } else { ShiftOp::Rl };
                            insts.push(VmirInst::Shift8 { op, dst: v, src: v });
                        }
                        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
                    }
                    (
                        self.emit_pair_join(h, l, insts),
                        self.emit_pair_join(d, e, insts),
                    )
                }
                _ => {
                    let (l, d) = self.emit_pair_split(vl, insts);
                    let h = if signed {
                        let m = self.emit_sign_mask_acc8(l, insts);
                        self.emit_mov8(RegClass::Gpr8, m, insts)
                    } else {
                        self.emit_const8(RegClass::Gpr8, 0, insts)
                    };
                    let rem_sh = frac_bits - 8;
                    if rem_sh == 1 {
                        for v in [d, l, h] {
                            let op = if v == d { ShiftOp::Sla } else { ShiftOp::Rl };
                            insts.push(VmirInst::Shift8 { op, dst: v, src: v });
                        }
                    } else {
                        let cnt_b = self.emit_const8(RegClass::B8, rem_sh, insts);
                        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                        for v in [d, l, h] {
                            let op = if v == d { ShiftOp::Sla } else { ShiftOp::Rl };
                            insts.push(VmirInst::Shift8 { op, dst: v, src: v });
                        }
                        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
                    }
                    let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                    (
                        self.emit_pair_join(h, l, insts),
                        self.emit_pair_join(d, zero, insts),
                    )
                }
            }
        };

        let out = self.vmir.new_vreg(RegClass::Any16);
        let helper = if signed {
            "__aun_sdiv32"
        } else {
            "__aun_udiv32"
        };
        Self::emit_rt_call(
            helper,
            &[(num_hi, R_HL), (num_lo, R_DE)],
            &[(out, R_DE)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        );
        let pop1 = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        let pop2 = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        insts.push(VmirInst::Pop16(pop1));
        insts.push(VmirInst::Pop16(pop2));
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    fn lower_materialized_cmp(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);
        self.val_width.insert(dst, VRegWidth::W8);

        // Branchless `Eq` / `Ne` for both 8-bit and 16-bit values.
        if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
            let diff_a = match w {
                VRegWidth::W8 => {
                    let a = self.materialize_acc8(lhs, insts)?;
                    let b = self.materialize_vop8(rhs)?;
                    if matches!(b, VOp8::Imm(0)) {
                        a
                    } else {
                        self.emit_alu8(AluOp8::Xor, a, b, insts)
                    }
                }
                VRegWidth::W16 => {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let vr = self.materialize_vreg(rhs, insts)?;
                    let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                    let rr = self.emit_mov16(RegClass::BcDe16, vr, insts);
                    insts.push(VmirInst::ClearCarry);
                    let diff16 = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::SbcHl {
                        dst: diff16,
                        lhs: hl,
                        rhs: rr,
                    });
                    let (hi, lo) = self.emit_pair_split(diff16, insts);
                    let a0 = self.emit_mov8(RegClass::Acc8, hi, insts);
                    self.emit_alu8(AluOp8::Or, a0, VOp8::VReg(lo), insts)
                }
            };
            // `cp 1` sets C=1 iff `diff_a == 0` (`Eq`); `neg` sets C=1 iff `diff_a != 0` (`Ne`).
            let flag_a = if op == IrBinOp::Eq {
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: diff_a,
                    rhs: VOp8::Imm(1),
                });
                diff_a
            } else {
                let n = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Neg {
                    dst: n,
                    src: diff_a,
                });
                n
            };
            let mask = self.emit_alu8(AluOp8::Sbc, flag_a, VOp8::VReg(flag_a), insts);
            let bit = self.emit_alu8(AluOp8::And, mask, VOp8::Imm(1), insts);
            let out = self.emit_mov8(RegClass::Any8, bit, insts);
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }

        // Branchless ordered comparisons `<` / `>=` / `>` / `<=` via `C` flag (`sbc a, a`).
        let (a_val, b_val, invert) = match op {
            IrBinOp::Lt => (lhs, rhs, false),
            IrBinOp::Ge => (lhs, rhs, true),
            IrBinOp::Gt => (rhs, lhs, false),
            IrBinOp::Le => (rhs, lhs, true),
            _ => return None,
        };
        let flag_acc = match w {
            VRegWidth::W8 => {
                let (a, b) = if signed {
                    let b_op = match self.vals.get(&b_val)?.clone() {
                        ValBinding::Const8(k) => VOp8::Imm(k ^ 0x80),
                        ValBinding::VReg(_) => {
                            let ba = self.materialize_acc8(b_val, insts)?;
                            let bx = self.emit_alu8(AluOp8::Xor, ba, VOp8::Imm(0x80), insts);
                            VOp8::VReg(self.emit_mov8(RegClass::Gpr8, bx, insts))
                        }
                        _ => return None,
                    };
                    let aa = self.materialize_acc8(a_val, insts)?;
                    let ax = self.emit_alu8(AluOp8::Xor, aa, VOp8::Imm(0x80), insts);
                    (ax, b_op)
                } else {
                    (
                        self.materialize_acc8(a_val, insts)?,
                        self.materialize_vop8(b_val)?,
                    )
                };
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a,
                    rhs: b,
                });
                a
            }
            VRegWidth::W16 => {
                // Convert signed i16 to order-preserving unsigned u16 by flipping bit 15 (`^ 0x8000`).
                let bias_sign16 = |this: &mut Self, v: VReg, insts: &mut Vec<VmirInst>| -> VReg {
                    if !signed {
                        return v;
                    }
                    let (hi, lo) = this.emit_pair_split(v, insts);
                    let a0 = this.emit_mov8(RegClass::Acc8, hi, insts);
                    let ax = this.emit_alu8(AluOp8::Xor, a0, VOp8::Imm(0x80), insts);
                    let hi2 = this.emit_mov8(RegClass::Gpr8, ax, insts);
                    this.emit_pair_join(hi2, lo, insts)
                };
                let va = self.materialize_vreg(a_val, insts)?;
                let vb = self.materialize_vreg(b_val, insts)?;
                let va_u = bias_sign16(self, va, insts);
                let vb_u = bias_sign16(self, vb, insts);
                let hl = self.emit_mov16(RegClass::Hl16, va_u, insts);
                let rr = self.emit_mov16(RegClass::BcDe16, vb_u, insts);
                // Materialize `dummy = 1` BEFORE `ClearCarry`/`SbcHl` so:
                // 1) `shadow_bank` switches `AF` to `dummy`'s bank before `SbcHl` sets `C`,
                //    guaranteeing zero `ex af, af'` between `SbcHl` and `sbc a, a`.
                // 2) `val = 1` (never `0`) prevents any peephole `ld a, 0 -> xor a` carry clobber.
                let dummy = self.emit_const8(RegClass::Acc8, 1, insts);
                insts.push(VmirInst::ClearCarry);
                let diff16 = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::SbcHl {
                    dst: diff16,
                    lhs: hl,
                    rhs: rr,
                });
                dummy
            }
        };
        let mask = self.emit_alu8(AluOp8::Sbc, flag_acc, VOp8::VReg(flag_acc), insts);
        let mut bit = self.emit_alu8(AluOp8::And, mask, VOp8::Imm(1), insts);
        if invert {
            bit = self.emit_alu8(AluOp8::Xor, bit, VOp8::Imm(1), insts);
        }
        let out = self.emit_mov8(RegClass::Any8, bit, insts);
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    pub(super) fn lower_unop(
        &mut self,
        dst: ValueId,
        op: IrUnOp,
        mode: ArithMode,
        ty: &IrType,
        val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if is_scalar_32(self.program, ty) {
            return self.lower_unop_32(dst, op, mode, ty, val, insts);
        }
        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);
        self.val_width.insert(dst, w);
        match (w, op) {
            (VRegWidth::W8, IrUnOp::Neg) => {
                if mode == ArithMode::Saturating && !signed {
                    self.vals.insert(dst, ValBinding::Const8(0));
                    return Some(());
                }
                if let Some(ValBinding::Const8(b)) = self.vals.get(&val).cloned() {
                    let res = if mode == ArithMode::Saturating && b == 0x80 {
                        0x7F
                    } else {
                        b.wrapping_neg()
                    };
                    self.vals.insert(dst, ValBinding::Const8(res));
                    return Some(());
                }
                let acc = self.materialize_acc8(val, insts)?;
                insts.push(VmirInst::Neg { dst: acc, src: acc });
                if mode == ArithMode::Saturating {
                    let (ovf_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
                    insts.push(VmirInst::Const8 {
                        dst: acc,
                        val: 0x7F,
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                }
                let out = self.emit_mov8(RegClass::Any8, acc, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            (VRegWidth::W8, IrUnOp::Not) => {
                if let Some(ValBinding::Const8(b)) = self.vals.get(&val).cloned() {
                    let res = if *ty == IrType::Bool { b ^ 1 } else { !b };
                    self.vals.insert(dst, ValBinding::Const8(res));
                    return Some(());
                }
                let a = self.materialize_acc8(val, insts)?;
                let a_out = if *ty == IrType::Bool {
                    self.emit_alu8(AluOp8::Xor, a, VOp8::Imm(1), insts)
                } else {
                    self.emit_cpl_acc8(a, insts)
                };
                let out = self.emit_mov8(RegClass::Any8, a_out, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            (VRegWidth::W16, IrUnOp::Neg) => {
                if mode == ArithMode::Saturating && !signed {
                    self.vals.insert(dst, ValBinding::Const16(0));
                    return Some(());
                }
                if let Some(ValBinding::Const16(w)) = self.vals.get(&val).cloned() {
                    let res = if mode == ArithMode::Saturating && w == 0x8000 {
                        0x7FFF
                    } else {
                        w.wrapping_neg()
                    };
                    self.vals.insert(dst, ValBinding::Const16(res));
                    return Some(());
                }
                let v = self.materialize_vreg(val, insts)?;
                let out = if mode == ArithMode::Saturating {
                    let rhs = self.emit_mov16(RegClass::BcDe16, v, insts);
                    let hl = self.emit_const16(RegClass::Hl16, 0, insts);
                    insts.push(VmirInst::ClearCarry);
                    insts.push(VmirInst::SbcHl {
                        dst: hl,
                        lhs: hl,
                        rhs,
                    });
                    let (ovf_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
                    insts.push(VmirInst::Const16 {
                        dst: hl,
                        val: SymExpr::Addr(0x7FFF),
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                    self.emit_mov16(RegClass::Any16, hl, insts)
                } else {
                    self.emit_neg16(v, insts)
                };
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            (VRegWidth::W16, IrUnOp::Not) => {
                if let Some(ValBinding::Const16(w)) = self.vals.get(&val).cloned() {
                    self.vals.insert(dst, ValBinding::Const16(!w));
                    return Some(());
                }
                let v = self.materialize_vreg(val, insts)?;
                let (hi, lo) = self.emit_pair_split(v, insts);
                let a0 = self.emit_mov8(RegClass::Acc8, lo, insts);
                let a1 = self.emit_cpl_acc8(a0, insts);
                let lo2 = self.emit_mov8(RegClass::Gpr8, a1, insts);
                let a2 = self.emit_mov8(RegClass::Acc8, hi, insts);
                let a3 = self.emit_cpl_acc8(a2, insts);
                let hi2 = self.emit_mov8(RegClass::Gpr8, a3, insts);
                let out = self.emit_pair_join(hi2, lo2, insts);
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
        }
    }
}
