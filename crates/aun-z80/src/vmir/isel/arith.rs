//! Binary arithmetic, materialized comparison, and unary operator lowering for MIR -> VMIR.

use super::*;

impl<'a> IselCtx<'a> {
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
        if mode == ArithMode::Saturating
            || (self.check_overflow
                && matches!(
                    op,
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul | IrBinOp::Shl
                )
                && mode != ArithMode::Wrapping)
        {
            return None;
        }
        if matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) {
            // Non-branch materialized comparison: emit small diamond returning 0 / 1 in u8.
            return self.lower_materialized_cmp(dst, op, ty, lhs, rhs, insts);
        }

        let w = is_scalar_1_or_2(self.program, ty)?;
        self.val_width.insert(dst, w);

        match w {
            VRegWidth::W8 => {
                // Canonicalize commutative ops:
                // 1. Move constant LHS to RHS so immediate folds into the ALU instruction.
                // 2. If neither operand is constant and RHS was just produced in `Acc8` by the
                //    preceding `Mov8 { dst: rhs, src: acc }`, swap so the value already in `A`
                //    stays in `A` as LHS (avoiding register ping-pong and extra bank switches).
                let is_comm = matches!(
                    op,
                    IrBinOp::Add
                        | IrBinOp::Mul
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                );
                let (lhs, rhs) = if is_comm
                    && matches!(self.vals.get(&lhs), Some(ValBinding::Const8(_)))
                    && !matches!(self.vals.get(&rhs), Some(ValBinding::Const8(_)))
                {
                    (rhs, lhs)
                } else if is_comm
                    && !matches!(self.vals.get(&lhs), Some(ValBinding::Const8(_)))
                    && !matches!(self.vals.get(&rhs), Some(ValBinding::Const8(_)))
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
                // Fast +/- 1 -> Inc8/Dec8 (any 8-bit register, doesn't force A!).
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && let Some(ValBinding::Const8(1)) = self.vals.get(&rhs)
                {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg(RegClass::Any8);
                    if op == IrBinOp::Add {
                        insts.push(VmirInst::Inc8 { dst: out, src: vl });
                    } else {
                        insts.push(VmirInst::Dec8 { dst: out, src: vl });
                    }
                    self.vals.insert(dst, ValBinding::VReg(out));
                    return Some(());
                }
                // Single-bit Set (`x | (1 << k)`) / Res (`x & !(1 << k)`): any 8-bit reg, no A pressure!
                if op == IrBinOp::BitOr
                    && let Some(ValBinding::Const8(m)) = self.vals.get(&rhs).cloned()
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
                    && let Some(ValBinding::Const8(m)) = self.vals.get(&rhs).cloned()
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
                // Power-of-2 8-bit Mul -> shift left (or 0 / identity).
                if op == IrBinOp::Mul
                    && let Some(ValBinding::Const8(k)) = self.vals.get(&rhs).cloned()
                {
                    if k == 0 {
                        self.vals.insert(dst, ValBinding::Const8(0));
                        return Some(());
                    }
                    if k == 1 {
                        let b = self.vals.get(&lhs)?.clone();
                        self.vals.insert(dst, b);
                        return Some(());
                    }
                    if k.is_power_of_two() {
                        let amt = k.trailing_zeros();
                        let mut cur = self.materialize_vreg(lhs, insts)?;
                        for _ in 0..amt {
                            let next = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Sla,
                                dst: next,
                                src: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        return Some(());
                    }
                }
                match op {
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
                        let a_out = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: alu,
                            dst: Some(a_out),
                            lhs: a,
                            rhs: r,
                        });
                        // Decouple result into `Any8` so long-lived values can sit in any 8-bit
                        // main/shadow GPR while adjacent `Alu8` ops still coalesce cleanly in `A`.
                        let out = self.vmir.new_vreg(RegClass::Any8);
                        insts.push(VmirInst::Mov8 {
                            dst: out,
                            src: a_out,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::Shl | IrBinOp::Shr => {
                        let Some(ValBinding::Const8(amt)) = self.vals.get(&rhs).cloned() else {
                            return None;
                        };
                        if amt > 7 {
                            return None;
                        }
                        let sop = match op {
                            IrBinOp::Shl => ShiftOp::Sla,
                            IrBinOp::Shr => {
                                if is_signed_int(ty) {
                                    ShiftOp::Sra
                                } else {
                                    ShiftOp::Srl
                                }
                            }
                            _ => unreachable!(),
                        };
                        let mut cur = self.materialize_vreg(lhs, insts)?;
                        for _ in 0..amt {
                            let next = self.vmir.new_vreg(RegClass::Any8);
                            insts.push(VmirInst::Shift8 {
                                op: sop,
                                dst: next,
                                src: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        Some(())
                    }
                    _ => None,
                }
            }
            VRegWidth::W16 => {
                // Canonicalize commutative 16-bit Mul with constant LHS.
                let (lhs, rhs) = if op == IrBinOp::Mul
                    && matches!(self.vals.get(&lhs), Some(ValBinding::Const16(_)))
                    && !matches!(self.vals.get(&rhs), Some(ValBinding::Const16(_)))
                {
                    (rhs, lhs)
                } else {
                    (lhs, rhs)
                };
                if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                    && let Some(ValBinding::Const16(k @ 1..=3)) = self.vals.get(&rhs).cloned()
                {
                    let mut cur = self.materialize_vreg(lhs, insts)?;
                    for _ in 0..k {
                        let next = self.vmir.new_vreg(RegClass::Any16);
                        if op == IrBinOp::Add {
                            insts.push(VmirInst::Inc16 {
                                dst: next,
                                src: cur,
                            });
                        } else {
                            insts.push(VmirInst::Dec16 {
                                dst: next,
                                src: cur,
                            });
                        }
                        cur = next;
                    }
                    self.vals.insert(dst, ValBinding::VReg(cur));
                    return Some(());
                }
                if op == IrBinOp::Mul
                    && let Some(ValBinding::Const16(k)) = self.vals.get(&rhs).cloned()
                {
                    if k == 0 {
                        self.vals.insert(dst, ValBinding::Const16(0));
                        return Some(());
                    }
                    if k == 1 {
                        let b = self.vals.get(&lhs)?.clone();
                        self.vals.insert(dst, b);
                        return Some(());
                    }
                    if k.is_power_of_two() && k.trailing_zeros() <= 4 {
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let mut cur = self.vmir.new_vreg(RegClass::Hl16);
                        insts.push(VmirInst::Mov16 { dst: cur, src: vl });
                        for _ in 0..k.trailing_zeros() {
                            let next = self.vmir.new_vreg(RegClass::Hl16);
                            insts.push(VmirInst::Add16 {
                                dst: next,
                                lhs: cur,
                                rhs: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        return Some(());
                    }
                }
                match op {
                    IrBinOp::Add => {
                        if let Some(ValBinding::Const16(k)) = self.vals.get(&rhs).cloned() {
                            let vl = self.materialize_vreg(lhs, insts)?;
                            let out = self.emit_ptr_add_const(vl, k, insts);
                            self.vals.insert(dst, ValBinding::VReg(out));
                            return Some(());
                        }
                        if let Some(ValBinding::Const16(k)) = self.vals.get(&lhs).cloned() {
                            let vr = self.materialize_vreg(rhs, insts)?;
                            let out = self.emit_ptr_add_const(vr, k, insts);
                            self.vals.insert(dst, ValBinding::VReg(out));
                            return Some(());
                        }
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let vr = self.materialize_vreg(rhs, insts)?;
                        // Decouple operands via Mov16 so persistent `Any16` locals (such as outer-
                        // loop pointers in `BC'`/`DE'`) are never permanently tightened to `Ptr16`
                        // or `BcDe16`; conservative coalescing eliminates the copy when unnecessary.
                        let out = self.vmir.new_vreg(RegClass::Ptr16);
                        insts.push(VmirInst::Mov16 { dst: out, src: vl });
                        let rhs_v = if vl == vr {
                            out
                        } else {
                            let tmp_r = self.vmir.new_vreg(RegClass::BcDe16);
                            insts.push(VmirInst::Mov16 {
                                dst: tmp_r,
                                src: vr,
                            });
                            tmp_r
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
                        let out = self.vmir.new_vreg(RegClass::Hl16);
                        insts.push(VmirInst::Mov16 { dst: out, src: vl });
                        let rhs_v = if vl == vr {
                            out
                        } else {
                            let tmp_r = self.vmir.new_vreg(RegClass::BcDe16);
                            insts.push(VmirInst::Mov16 {
                                dst: tmp_r,
                                src: vr,
                            });
                            tmp_r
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
                        let lh = self.vmir.new_vreg(RegClass::Gpr8);
                        let ll = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit {
                            hi: lh,
                            lo: ll,
                            src: vl,
                        });
                        let rh = self.vmir.new_vreg(RegClass::Gpr8);
                        let rl = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit {
                            hi: rh,
                            lo: rl,
                            src: vr,
                        });
                        let a_lo = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Mov8 { dst: a_lo, src: ll });
                        let r_lo = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: alu,
                            dst: Some(r_lo),
                            lhs: a_lo,
                            rhs: VOp8::VReg(rl),
                        });
                        let o_lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Mov8 {
                            dst: o_lo,
                            src: r_lo,
                        });
                        let a_hi = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Mov8 { dst: a_hi, src: lh });
                        let r_hi = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: alu,
                            dst: Some(r_hi),
                            lhs: a_hi,
                            rhs: VOp8::VReg(rh),
                        });
                        let o_hi = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Mov8 {
                            dst: o_hi,
                            src: r_hi,
                        });
                        let out = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin {
                            dst: out,
                            hi: o_hi,
                            lo: o_lo,
                        });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    IrBinOp::Shl => {
                        let amt = match self.vals.get(&rhs) {
                            Some(ValBinding::Const8(b)) => *b,
                            Some(ValBinding::Const16(w)) if *w <= 4 => *w as u8,
                            _ => return None,
                        };
                        if amt > 4 {
                            return None;
                        }
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let mut cur = if amt > 0 {
                            let tmp = self.vmir.new_vreg(RegClass::Hl16);
                            insts.push(VmirInst::Mov16 { dst: tmp, src: vl });
                            tmp
                        } else {
                            vl
                        };
                        for _ in 0..amt {
                            let next = self.vmir.new_vreg(RegClass::Hl16);
                            insts.push(VmirInst::Add16 {
                                dst: next,
                                lhs: cur,
                                rhs: cur,
                            });
                            cur = next;
                        }
                        self.vals.insert(dst, ValBinding::VReg(cur));
                        Some(())
                    }
                    IrBinOp::Shr => {
                        let amt = match self.vals.get(&rhs) {
                            Some(ValBinding::Const8(b)) => *b,
                            Some(ValBinding::Const16(w)) if *w <= 4 => *w as u8,
                            _ => return None,
                        };
                        if amt > 4 {
                            return None;
                        }
                        if amt == 0 {
                            let b = self.vals.get(&lhs)?.clone();
                            self.vals.insert(dst, b);
                            return Some(());
                        }
                        let vl = self.materialize_vreg(lhs, insts)?;
                        let mut hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let mut lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src: vl });
                        let hi_op = if is_signed_int(ty) {
                            ShiftOp::Sra
                        } else {
                            ShiftOp::Srl
                        };
                        for _ in 0..amt {
                            let nh = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Shift8 {
                                op: hi_op,
                                dst: nh,
                                src: hi,
                            });
                            let nl = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rr,
                                dst: nl,
                                src: lo,
                            });
                            hi = nh;
                            lo = nl;
                        }
                        let out = self.vmir.new_vreg(RegClass::Gpr16);
                        insts.push(VmirInst::PairJoin { dst: out, hi, lo });
                        self.vals.insert(dst, ValBinding::VReg(out));
                        Some(())
                    }
                    _ => None,
                }
            }
        }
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
                        let d = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: AluOp8::Xor,
                            dst: Some(d),
                            lhs: a,
                            rhs: b,
                        });
                        d
                    }
                }
                VRegWidth::W16 => {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let vr = self.materialize_vreg(rhs, insts)?;
                    let hl = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::Mov16 { dst: hl, src: vl });
                    let rr = self.vmir.new_vreg(RegClass::BcDe16);
                    insts.push(VmirInst::Mov16 { dst: rr, src: vr });
                    insts.push(VmirInst::ClearCarry);
                    let diff16 = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::SbcHl {
                        dst: diff16,
                        lhs: hl,
                        rhs: rr,
                    });
                    let hi = self.vmir.new_vreg(RegClass::Gpr8);
                    let lo = self.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::PairSplit {
                        hi,
                        lo,
                        src: diff16,
                    });
                    let a0 = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Mov8 { dst: a0, src: hi });
                    let d = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Or,
                        dst: Some(d),
                        lhs: a0,
                        rhs: VOp8::VReg(lo),
                    });
                    d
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
            let mask = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Alu8 {
                op: AluOp8::Sbc,
                dst: Some(mask),
                lhs: flag_a,
                rhs: VOp8::VReg(flag_a),
            });
            let bit = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Alu8 {
                op: AluOp8::And,
                dst: Some(bit),
                lhs: mask,
                rhs: VOp8::Imm(1),
            });
            let out = self.vmir.new_vreg(RegClass::Any8);
            insts.push(VmirInst::Mov8 { dst: out, src: bit });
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
        match w {
            VRegWidth::W8 => {
                let (a, b) = if signed {
                    let b_op = match self.vals.get(&b_val)?.clone() {
                        ValBinding::Const8(k) => VOp8::Imm(k ^ 0x80),
                        ValBinding::VReg(_) => {
                            let ba = self.materialize_acc8(b_val, insts)?;
                            let bx = self.vmir.new_vreg(RegClass::Acc8);
                            insts.push(VmirInst::Alu8 {
                                op: AluOp8::Xor,
                                dst: Some(bx),
                                lhs: ba,
                                rhs: VOp8::Imm(0x80),
                            });
                            let bg = self.vmir.new_vreg(RegClass::Gpr8);
                            insts.push(VmirInst::Mov8 { dst: bg, src: bx });
                            VOp8::VReg(bg)
                        }
                        _ => return None,
                    };
                    let aa = self.materialize_acc8(a_val, insts)?;
                    let ax = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(ax),
                        lhs: aa,
                        rhs: VOp8::Imm(0x80),
                    });
                    (ax, b_op)
                } else {
                    let a = self.materialize_acc8(a_val, insts)?;
                    let b = self.materialize_vop8(b_val)?;
                    (a, b)
                };
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a,
                    rhs: b,
                });
                let mask = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Sbc,
                    dst: Some(mask),
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                let mut bit = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::And,
                    dst: Some(bit),
                    lhs: mask,
                    rhs: VOp8::Imm(1),
                });
                if invert {
                    let inv = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(inv),
                        lhs: bit,
                        rhs: VOp8::Imm(1),
                    });
                    bit = inv;
                }
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 { dst: out, src: bit });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            VRegWidth::W16 => {
                // Convert signed i16 to order-preserving unsigned u16 by flipping bit 15 (`^ 0x8000`).
                let bias_sign16 = |this: &mut Self, v: VReg, insts: &mut Vec<VmirInst>| -> VReg {
                    if !signed {
                        return v;
                    }
                    let hi = this.vmir.new_vreg(RegClass::Gpr8);
                    let lo = this.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::PairSplit { hi, lo, src: v });
                    let a0 = this.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Mov8 { dst: a0, src: hi });
                    let ax = this.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(ax),
                        lhs: a0,
                        rhs: VOp8::Imm(0x80),
                    });
                    let hi2 = this.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::Mov8 { dst: hi2, src: ax });
                    let out = this.vmir.new_vreg(RegClass::Gpr16);
                    insts.push(VmirInst::PairJoin {
                        dst: out,
                        hi: hi2,
                        lo,
                    });
                    out
                };
                let va = self.materialize_vreg(a_val, insts)?;
                let vb = self.materialize_vreg(b_val, insts)?;
                let va_u = bias_sign16(self, va, insts);
                let vb_u = bias_sign16(self, vb, insts);
                let hl = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::Mov16 { dst: hl, src: va_u });
                let rr = self.vmir.new_vreg(RegClass::BcDe16);
                insts.push(VmirInst::Mov16 { dst: rr, src: vb_u });
                // Materialize `dummy = 1` BEFORE `ClearCarry`/`SbcHl` so:
                // 1) `shadow_bank` switches `AF` to `dummy`'s bank before `SbcHl` sets `C`,
                //    guaranteeing zero `ex af, af'` between `SbcHl` and `sbc a, a`.
                // 2) `val = 1` (never `0`) prevents any peephole `ld a, 0 -> xor a` carry clobber.
                let dummy = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 { dst: dummy, val: 1 });
                insts.push(VmirInst::ClearCarry);
                let diff16 = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::SbcHl {
                    dst: diff16,
                    lhs: hl,
                    rhs: rr,
                });
                let mask = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Sbc,
                    dst: Some(mask),
                    lhs: dummy,
                    rhs: VOp8::VReg(dummy),
                });
                let mut bit = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::And,
                    dst: Some(bit),
                    lhs: mask,
                    rhs: VOp8::Imm(1),
                });
                if invert {
                    let inv = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(inv),
                        lhs: bit,
                        rhs: VOp8::Imm(1),
                    });
                    bit = inv;
                }
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 { dst: out, src: bit });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
        }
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
        if mode == ArithMode::Saturating
            || (self.check_overflow && op == IrUnOp::Neg && mode != ArithMode::Wrapping)
        {
            return None;
        }
        let w = is_scalar_1_or_2(self.program, ty)?;
        self.val_width.insert(dst, w);
        match (w, op) {
            (VRegWidth::W8, IrUnOp::Neg) => {
                let a = self.materialize_acc8(val, insts)?;
                let a_out = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Neg { dst: a_out, src: a });
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 {
                    dst: out,
                    src: a_out,
                });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            (VRegWidth::W8, IrUnOp::Not) => {
                let a = self.materialize_acc8(val, insts)?;
                let a_out = self.vmir.new_vreg(RegClass::Acc8);
                if *ty == IrType::Bool {
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Xor,
                        dst: Some(a_out),
                        lhs: a,
                        rhs: VOp8::Imm(1),
                    });
                } else {
                    insts.push(VmirInst::Cpl { dst: a_out, src: a });
                }
                let out = self.vmir.new_vreg(RegClass::Any8);
                insts.push(VmirInst::Mov8 {
                    dst: out,
                    src: a_out,
                });
                self.vals.insert(dst, ValBinding::VReg(out));
                Some(())
            }
            _ => None,
        }
    }
}
