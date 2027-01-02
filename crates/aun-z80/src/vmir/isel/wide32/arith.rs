//! 32-bit arithmetic, bitwise, shift, multiply/divide, comparison, and switch
//! MIR -> VMIR instruction selection.

use super::*;

pub(super) fn eval_const_shr32(val: u32, k: u8, signed: bool) -> u32 {
    if k >= 32 {
        if signed && (val as i32) < 0 {
            u32::MAX
        } else {
            0
        }
    } else if signed {
        ((val as i32) >> k) as u32
    } else {
        val >> k
    }
}

pub(super) fn eval_const_shl32(val: u32, k: u8) -> u32 {
    if k >= 32 {
        0
    } else {
        val.wrapping_shl(u32::from(k))
    }
}

fn eval_const_binop32(op: IrBinOp, mode: ArithMode, signed: bool, a: u32, b: u32) -> Option<u32> {
    let sat = mode == ArithMode::Saturating;
    match op {
        IrBinOp::Add => Some(if sat {
            if signed {
                (a as i32).saturating_add(b as i32) as u32
            } else {
                a.saturating_add(b)
            }
        } else {
            a.wrapping_add(b)
        }),
        IrBinOp::Sub => Some(if sat {
            if signed {
                (a as i32).saturating_sub(b as i32) as u32
            } else {
                a.saturating_sub(b)
            }
        } else {
            a.wrapping_sub(b)
        }),
        IrBinOp::Mul => Some(if sat {
            if signed {
                (a as i32).saturating_mul(b as i32) as u32
            } else {
                a.saturating_mul(b)
            }
        } else {
            a.wrapping_mul(b)
        }),
        IrBinOp::Div => {
            if b == 0 {
                return None;
            }
            Some(if signed {
                (a as i32).wrapping_div(b as i32) as u32
            } else {
                a / b
            })
        }
        IrBinOp::Rem => {
            if b == 0 {
                return None;
            }
            Some(if signed {
                (a as i32).wrapping_rem(b as i32) as u32
            } else {
                a % b
            })
        }
        IrBinOp::BitAnd => Some(a & b),
        IrBinOp::BitOr => Some(a | b),
        IrBinOp::BitXor => Some(a ^ b),
        IrBinOp::Shl => Some(eval_const_shl32(a, (b & 0xFF) as u8)),
        IrBinOp::Shr => Some(eval_const_shr32(a, (b & 0xFF) as u8, signed)),
        _ => None,
    }
}

fn eval_const_cmp32(op: IrBinOp, signed: bool, a: u32, b: u32) -> Option<bool> {
    Some(if signed {
        let (sa, sb) = (a as i32, b as i32);
        match op {
            IrBinOp::Eq => sa == sb,
            IrBinOp::Ne => sa != sb,
            IrBinOp::Lt => sa < sb,
            IrBinOp::Le => sa <= sb,
            IrBinOp::Gt => sa > sb,
            IrBinOp::Ge => sa >= sb,
            _ => return None,
        }
    } else {
        match op {
            IrBinOp::Eq => a == b,
            IrBinOp::Ne => a != b,
            IrBinOp::Lt => a < b,
            IrBinOp::Le => a <= b,
            IrBinOp::Gt => a > b,
            IrBinOp::Ge => a >= b,
            _ => return None,
        }
    })
}

impl<'a> IselCtx<'a> {
    // -------------------------------------------------------------------------
    // 32-bit Unary Ops (Not / Neg / Saturating Neg)
    // -------------------------------------------------------------------------

    pub(in super::super) fn lower_unop_32(
        &mut self,
        dst: ValueId,
        op: IrUnOp,
        mode: ArithMode,
        ty: &IrType,
        val: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let signed = is_signed_int(ty);
        match op {
            IrUnOp::Not => {
                if let Some(c) = self.w32_const_u32(val) {
                    self.vals.insert(dst, ValBinding::Const32(!c));
                    return Some(());
                }
                let (lo, hi) = self.materialize_pair32(val, insts)?;
                let cpl_word = |this: &mut Self, w: VReg, insts: &mut Vec<VmirInst>| {
                    let (h, l) = this.emit_pair_split(w, insts);
                    let al0 = this.emit_mov8_to(l, RegClass::Acc8, insts);
                    let al1 = this.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Cpl { dst: al1, src: al0 });
                    let l2 = this.emit_mov8_to(al1, RegClass::Gpr8, insts);
                    let ah0 = this.emit_mov8_to(h, RegClass::Acc8, insts);
                    let ah1 = this.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Cpl { dst: ah1, src: ah0 });
                    let h2 = this.emit_mov8_to(ah1, RegClass::Gpr8, insts);
                    this.w32_pair_join(h2, l2, insts)
                };
                let out_lo = cpl_word(self, lo, insts);
                let out_hi = cpl_word(self, hi, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                Some(())
            }
            IrUnOp::Neg => {
                if mode == ArithMode::Saturating && !signed {
                    self.vals.insert(dst, ValBinding::Const32(0));
                    return Some(());
                }
                if let Some(c) = self.w32_const_u32(val) {
                    let res = if mode == ArithMode::Saturating && c == 0x8000_0000 {
                        0x7FFF_FFFF
                    } else {
                        c.wrapping_neg()
                    };
                    self.vals.insert(dst, ValBinding::Const32(res));
                    return Some(());
                }
                // `0 - src` via two `sbc hl, rr`: preserves carry cleanly across the pair and
                // sets exact `P/V` overflow iff `src == 0x8000_0000` (`i32::MIN`).
                let (lo, hi) = self.materialize_pair32(val, insts)?;
                let src_lo = self.w32_mov16(RegClass::BcDe16, lo, insts);
                let src_hi = self.w32_mov16(RegClass::BcDe16, hi, insts);
                let hl_lo = self.w32_const16(RegClass::Hl16, 0, insts);
                insts.push(VmirInst::ClearCarry);
                insts.push(VmirInst::SbcHl {
                    dst: hl_lo,
                    lhs: hl_lo,
                    rhs: src_lo,
                });
                let out_lo = self.w32_mov16(RegClass::Any16, hl_lo, insts);
                let hl_hi = self.w32_const16(RegClass::Hl16, 0, insts);
                insts.push(VmirInst::SbcHl {
                    dst: hl_hi,
                    lhs: hl_hi,
                    rhs: src_hi,
                });
                if mode == ArithMode::Saturating {
                    let (ovf_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::PO,
                            then_bb: done_bb,
                            else_bb: ovf_bb,
                        },
                        ovf_bb,
                    );
                    insts.push(VmirInst::Const16 {
                        dst: out_lo,
                        val: SymExpr::Addr(0xFFFF),
                    });
                    insts.push(VmirInst::Const16 {
                        dst: hl_hi,
                        val: SymExpr::Addr(0x7FFF),
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                }
                let out_hi = self.w32_mov16(RegClass::Any16, hl_hi, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                Some(())
            }
        }
    }

    // -------------------------------------------------------------------------
    // 32-bit Binary Ops (Add, Sub, Bitwise, Shifts, Mul/Div/Rem)
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn lower_binop_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if self.vals.contains_key(&dst) {
            return Some(());
        }
        let frac_bits = match ty {
            IrType::Fixed { frac_bits, .. } => *frac_bits,
            _ => 0,
        };
        if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
            return None;
        }
        let signed = is_signed_int(ty);

        if let (Some(ca), Some(cb)) = (self.w32_const_u32(lhs), self.w32_const_u32(rhs))
            && let Some(res) = eval_const_binop32(op, mode, signed, ca, cb)
        {
            self.vals.insert(dst, ValBinding::Const32(res));
            return Some(());
        }
        if matches!(op, IrBinOp::Shl | IrBinOp::Shr)
            && let Some(ca) = self.w32_const_u32(lhs)
            && let Some(k) = self.const_shift_amt32(rhs)
        {
            let res = if op == IrBinOp::Shl {
                eval_const_shl32(ca, k)
            } else {
                eval_const_shr32(ca, k, signed)
            };
            self.vals.insert(dst, ValBinding::Const32(res));
            return Some(());
        }

        match op {
            IrBinOp::Add | IrBinOp::Sub => {
                self.lower_add_sub_32(dst, op, mode, signed, lhs, rhs, insts)
            }
            IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                self.lower_bitwise_32(dst, op, lhs, rhs, insts)
            }
            IrBinOp::Shl | IrBinOp::Shr => self.lower_shift_32(dst, op, signed, lhs, rhs, insts),
            IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem => {
                self.lower_mul_div_rem_32(dst, op, mode, signed, lhs, rhs, insts)
            }
            _ => None,
        }
    }

    fn materialize_lo16_defer_hi16(
        &mut self,
        vid: ValueId,
        lo_cls: RegClass,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, Result<VReg, u16>)> {
        match self.vals.get(&vid)?.clone() {
            ValBinding::Pair32(lo, hi) => Some((self.w32_mov16(lo_cls, lo, insts), Ok(hi))),
            ValBinding::Const32(c) => {
                let lo = self.w32_const16(lo_cls, c as u16, insts);
                Some((lo, Err((c >> 16) as u16)))
            }
            ValBinding::ConstSlice(ptr, len) => {
                let raw_lo = self.materialize_const_slice_ptr(ptr, insts);
                Some((self.w32_mov16(lo_cls, raw_lo, insts), Err(len)))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_add_sub_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        if self.w32_const_u32(rhs) == Some(0) {
            let b = self.vals.get(&lhs)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }
        if op == IrBinOp::Add && self.w32_const_u32(lhs) == Some(0) {
            let b = self.vals.get(&rhs)?.clone();
            self.vals.insert(dst, b);
            return Some(());
        }

        // Non-saturating fast path when one addend (or subtrahend) has zero high 16 bits
        // (`<= 0xFFFF`): `add hl, de; jr nc, skip; inc hi` (or `or a; sbc hl, de; jr nc, skip; dec hi`).
        if mode != ArithMode::Saturating {
            let rhs_zero_hi = self.is_u16_bounded_32(rhs);
            let lhs_zero_hi = op == IrBinOp::Add && !rhs_zero_hi && self.is_u16_bounded_32(lhs);
            if rhs_zero_hi || lhs_zero_hi {
                let (full_id, narrow_id) = if lhs_zero_hi { (rhs, lhs) } else { (lhs, rhs) };
                let (hl_lo, l_hi_def) =
                    self.materialize_lo16_defer_hi16(full_id, RegClass::Hl16, insts)?;
                let de_lo = if let Some(c) = self.w32_const_u32(narrow_id) {
                    self.w32_const16(RegClass::BcDe16, c as u16, insts)
                } else {
                    let (n_lo, _) = self.materialize_pair32(narrow_id, insts)?;
                    self.w32_mov16(RegClass::BcDe16, n_lo, insts)
                };
                let out_hi = match l_hi_def {
                    Ok(v) => self.w32_mov16(RegClass::Any16, v, insts),
                    Err(c) => self.w32_const16(RegClass::Any16, c, insts),
                };
                if op == IrBinOp::Add {
                    insts.push(VmirInst::Add16 {
                        dst: hl_lo,
                        lhs: hl_lo,
                        rhs: de_lo,
                    });
                } else {
                    insts.push(VmirInst::ClearCarry);
                    insts.push(VmirInst::SbcHl {
                        dst: hl_lo,
                        lhs: hl_lo,
                        rhs: de_lo,
                    });
                }
                let (carry_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NC,
                        then_bb: done_bb,
                        else_bb: carry_bb,
                    },
                    carry_bb,
                );
                insts.push(if op == IrBinOp::Add {
                    VmirInst::Inc16 {
                        dst: out_hi,
                        src: out_hi,
                    }
                } else {
                    VmirInst::Dec16 {
                        dst: out_hi,
                        src: out_hi,
                    }
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                let out_lo = self.w32_mov16(RegClass::Any16, hl_lo, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
        }

        // Defer high-word `Hl16`/`BcDe16` moves and constant materialization until AFTER the
        // low-word `Add16`/`SbcHl`: Z80 16-bit loads/moves/pushes/pops and `exx` all preserve `C`,
        // avoiding unnecessary 4-pair live pressure (`IX` spills) across the low-word op.
        let (hl_lo, l_hi_def) = self.materialize_lo16_defer_hi16(lhs, RegClass::Hl16, insts)?;
        let (de_lo, r_hi_def) = if op == IrBinOp::Add && lhs == rhs {
            (hl_lo, l_hi_def)
        } else {
            self.materialize_lo16_defer_hi16(rhs, RegClass::BcDe16, insts)?
        };

        if op == IrBinOp::Add {
            insts.push(VmirInst::Add16 {
                dst: hl_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
        } else {
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: hl_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
        }
        let out_lo = self.w32_mov16(RegClass::Any16, hl_lo, insts);
        let hl_hi = match l_hi_def {
            Ok(v) => self.w32_mov16(RegClass::Hl16, v, insts),
            Err(c) => self.w32_const16(RegClass::Hl16, c, insts),
        };
        let de_hi = if op == IrBinOp::Add && l_hi_def == r_hi_def {
            hl_hi
        } else {
            match r_hi_def {
                Ok(v) => self.w32_mov16(RegClass::BcDe16, v, insts),
                Err(c) => self.w32_const16(RegClass::BcDe16, c, insts),
            }
        };
        insts.push(if op == IrBinOp::Add {
            VmirInst::AdcHl {
                dst: hl_hi,
                lhs: hl_hi,
                rhs: de_hi,
            }
        } else {
            VmirInst::SbcHl {
                dst: hl_hi,
                lhs: hl_hi,
                rhs: de_hi,
            }
        });

        if mode == ArithMode::Saturating {
            if !signed {
                let limit = if op == IrBinOp::Add { 0xFFFF } else { 0x0000 };
                let (sat_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NC,
                        then_bb: done_bb,
                        else_bb: sat_bb,
                    },
                    sat_bb,
                );
                insts.push(VmirInst::Const16 {
                    dst: out_lo,
                    val: SymExpr::Addr(limit),
                });
                insts.push(VmirInst::Const16 {
                    dst: hl_hi,
                    val: SymExpr::Addr(limit),
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            } else {
                let [ovf_bb, pos_bb, neg_bb, done_bb] = std::array::from_fn(|_| self.alloc_vbid());
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::PO,
                        then_bb: done_bb,
                        else_bb: ovf_bb,
                    },
                    ovf_bb,
                );
                let msb = self.emit_pair_split(hl_hi, insts).0;
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(msb),
                });
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: pos_bb,
                        else_bb: neg_bb,
                    },
                    pos_bb,
                );
                // Wrapped negative => positive overflow => clamp to i32::MAX (0x7FFF_FFFF).
                insts.push(VmirInst::Const16 {
                    dst: out_lo,
                    val: SymExpr::Addr(0xFFFF),
                });
                insts.push(VmirInst::Const16 {
                    dst: hl_hi,
                    val: SymExpr::Addr(0x7FFF),
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), neg_bb);
                // Wrapped non-negative => negative overflow => clamp to i32::MIN (0x8000_0000).
                insts.push(VmirInst::Const16 {
                    dst: out_lo,
                    val: SymExpr::Addr(0x0000),
                });
                insts.push(VmirInst::Const16 {
                    dst: hl_hi,
                    val: SymExpr::Addr(0x8000),
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            }
        }
        let out_hi = self.w32_mov16(RegClass::Any16, hl_hi, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    fn lower_bitwise_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let alu = match op {
            IrBinOp::BitAnd => AluOp8::And,
            IrBinOp::BitOr => AluOp8::Or,
            IrBinOp::BitXor => AluOp8::Xor,
            _ => return None,
        };
        let (var_id, const_rhs) = match (self.w32_const_u32(lhs), self.w32_const_u32(rhs)) {
            (Some(c), None) => (rhs, Some(c)),
            (None, Some(c)) => (lhs, Some(c)),
            _ => (lhs, None),
        };
        if let Some(c) = const_rhs {
            let (lo, hi) = self.materialize_pair32(var_id, insts)?;
            let apply_byte =
                |this: &mut Self, b: VReg, k: u8, insts: &mut Vec<VmirInst>| match (op, k) {
                    (IrBinOp::BitAnd, 0xFF) | (IrBinOp::BitOr | IrBinOp::BitXor, 0) => b,
                    (IrBinOp::BitAnd, 0) => {
                        let z = this.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: z, val: 0 });
                        z
                    }
                    (IrBinOp::BitOr, 0xFF) => {
                        let f = this.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::Const8 { dst: f, val: 0xFF });
                        f
                    }
                    _ => {
                        let a0 = this.emit_mov8_to(b, RegClass::Acc8, insts);
                        let a1 = this.emit_alu8_acc(alu, a0, VOp8::Imm(k), insts);
                        this.emit_mov8_to(a1, RegClass::Gpr8, insts)
                    }
                };
            let apply_word =
                |this: &mut Self, w: VReg, k16: u16, insts: &mut Vec<VmirInst>| match (op, k16) {
                    (IrBinOp::BitAnd, 0xFFFF) | (IrBinOp::BitOr | IrBinOp::BitXor, 0) => w,
                    (IrBinOp::BitAnd, 0) => this.w32_const16(RegClass::Any16, 0, insts),
                    (IrBinOp::BitOr, 0xFFFF) => this.w32_const16(RegClass::Any16, 0xFFFF, insts),
                    _ => {
                        let (h, l) = this.emit_pair_split(w, insts);
                        let nl = apply_byte(this, l, k16 as u8, insts);
                        let nh = apply_byte(this, h, (k16 >> 8) as u8, insts);
                        this.w32_pair_join(nh, nl, insts)
                    }
                };
            let out_lo = apply_word(self, lo, c as u16, insts);
            let out_hi = apply_word(self, hi, (c >> 16) as u16, insts);
            self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
            if op == IrBinOp::BitAnd {
                if c <= 0xFF {
                    self.u8_bounded32.insert(dst);
                }
                if c <= 0xFFFF {
                    self.u16_bounded32.insert(dst);
                }
                if c <= 0x7FFF {
                    self.i16_bounded32.insert(dst);
                }
            }
            return Some(());
        }

        let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
        let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;
        let apply_word = |this: &mut Self, lw: VReg, rw: VReg, insts: &mut Vec<VmirInst>| {
            let (lh, ll) = this.emit_pair_split(lw, insts);
            let (rh, rl) = this.emit_pair_split(rw, insts);
            let al0 = this.emit_mov8_to(ll, RegClass::Acc8, insts);
            let al1 = this.emit_alu8_acc(alu, al0, VOp8::VReg(rl), insts);
            let nl = this.emit_mov8_to(al1, RegClass::Gpr8, insts);
            let ah0 = this.emit_mov8_to(lh, RegClass::Acc8, insts);
            let ah1 = this.emit_alu8_acc(alu, ah0, VOp8::VReg(rh), insts);
            let nh = this.emit_mov8_to(ah1, RegClass::Gpr8, insts);
            this.w32_pair_join(nh, nl, insts)
        };
        let out_lo = apply_word(self, l_lo, r_lo, insts);
        let out_hi = apply_word(self, l_hi, r_hi, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    fn const_shift_amt32(&self, rhs: ValueId) -> Option<u8> {
        match self.vals.get(&rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(32) as u8),
            Some(ValBinding::Const32(c)) => Some((*c).min(32) as u8),
            _ => None,
        }
    }

    fn materialize_shift_amt8(&mut self, rhs: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        match self.vals.get(&rhs)?.clone() {
            ValBinding::Const8(b) => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 { dst: a, val: b });
                Some(a)
            }
            ValBinding::Const16(w) => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 {
                    dst: a,
                    val: w as u8,
                });
                Some(a)
            }
            ValBinding::Const32(c) => {
                let a = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Const8 {
                    dst: a,
                    val: c as u8,
                });
                Some(a)
            }
            ValBinding::VReg(v) => match self.vmir.vregs[v.0 as usize].width {
                VRegWidth::W8 => Some(self.emit_mov8_to(v, RegClass::Acc8, insts)),
                VRegWidth::W16 => {
                    let lo = self.emit_pair_split(v, insts).1;
                    Some(self.emit_mov8_to(lo, RegClass::Acc8, insts))
                }
            },
            ValBinding::Pair32(lo, _) => {
                let b0 = self.emit_pair_split(lo, insts).1;
                Some(self.emit_mov8_to(b0, RegClass::Acc8, insts))
            }
            _ => None,
        }
    }

    fn emit_shift4_bytes_step(
        op: IrBinOp,
        signed: bool,
        b0: VReg,
        b1: VReg,
        b2: VReg,
        b3: VReg,
        insts: &mut Vec<VmirInst>,
    ) {
        if op == IrBinOp::Shl {
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Sla,
                dst: b0,
                src: b0,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: b1,
                src: b1,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: b2,
                src: b2,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rl,
                dst: b3,
                src: b3,
            });
        } else {
            let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
            insts.push(VmirInst::Shift8 {
                op: hi_op,
                dst: b3,
                src: b3,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: b2,
                src: b2,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: b1,
                src: b1,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: b0,
                src: b0,
            });
        }
    }

    pub(in super::super) fn emit_const_shl32(
        &mut self,
        (lo, hi): (VReg, VReg),
        k: u8,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        match k {
            0 => (lo, hi),
            32.. => (
                self.w32_const16(RegClass::Any16, 0, insts),
                self.w32_const16(RegClass::Any16, 0, insts),
            ),
            24..=31 => {
                let b0 = self.emit_pair_split(lo, insts).1;
                let top = if k == 24 {
                    b0
                } else {
                    self.emit_const_shl8_pub(b0, k - 24, insts)
                };
                let z8 = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Const8 { dst: z8, val: 0 });
                let out_lo = self.w32_const16(RegClass::Any16, 0, insts);
                let out_hi = self.w32_pair_join(top, z8, insts);
                (out_lo, out_hi)
            }
            16 => (self.w32_const16(RegClass::Any16, 0, insts), lo),
            17..=23 => {
                let out_lo = self.w32_const16(RegClass::Any16, 0, insts);
                let out_hi = self.emit_const_shl16(lo, k - 16, insts);
                (out_lo, out_hi)
            }
            8..=15 => {
                let (b1, b0) = self.emit_pair_split(lo, insts);
                let (_, b2) = self.emit_pair_split(hi, insts);
                // Shift by 8 bytes first: (0, b0, b1, b2)
                let rem = k - 8;
                let (n1, n2, n3) = if rem == 0 {
                    (b0, b1, b2)
                } else {
                    let s1 = self.emit_mov8_to(b0, RegClass::Gpr8, insts);
                    let s2 = self.emit_mov8_to(b1, RegClass::Gpr8, insts);
                    let s3 = self.emit_mov8_to(b2, RegClass::Gpr8, insts);
                    if rem <= 2 {
                        for _ in 0..rem {
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Sla,
                                dst: s1,
                                src: s1,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rl,
                                dst: s2,
                                src: s2,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rl,
                                dst: s3,
                                src: s3,
                            });
                        }
                    } else {
                        let cnt = self.vmir.new_vreg(RegClass::B8);
                        insts.push(VmirInst::Const8 { dst: cnt, val: rem });
                        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Sla,
                            dst: s1,
                            src: s1,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rl,
                            dst: s2,
                            src: s2,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rl,
                            dst: s3,
                            src: s3,
                        });
                        self.split_cur_block(
                            insts,
                            VmirTerm::Djnz {
                                counter_in: cnt,
                                counter_out: cnt,
                                target: lp_bb,
                                fallthrough: done_bb,
                            },
                            done_bb,
                        );
                    }
                    (s1, s2, s3)
                };
                let z8 = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Const8 { dst: z8, val: 0 });
                let out_lo = self.w32_pair_join(n1, z8, insts);
                let out_hi = self.w32_pair_join(n3, n2, insts);
                (out_lo, out_hi)
            }
            1..=7 => {
                let (b1, b0) = self.emit_pair_split(lo, insts);
                let (b3, b2) = self.emit_pair_split(hi, insts);
                if k <= 2 {
                    for _ in 0..k {
                        Self::emit_shift4_bytes_step(IrBinOp::Shl, false, b0, b1, b2, b3, insts);
                    }
                } else {
                    let cnt = self.vmir.new_vreg(RegClass::B8);
                    insts.push(VmirInst::Const8 { dst: cnt, val: k });
                    let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                    Self::emit_shift4_bytes_step(IrBinOp::Shl, false, b0, b1, b2, b3, insts);
                    self.split_cur_block(
                        insts,
                        VmirTerm::Djnz {
                            counter_in: cnt,
                            counter_out: cnt,
                            target: lp_bb,
                            fallthrough: done_bb,
                        },
                        done_bb,
                    );
                }
                let out_lo = self.w32_pair_join(b1, b0, insts);
                let out_hi = self.w32_pair_join(b3, b2, insts);
                (out_lo, out_hi)
            }
        }
    }

    pub(in super::super) fn emit_const_shr32(
        &mut self,
        (lo, hi): (VReg, VReg),
        k: u8,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        if k == 0 {
            return (lo, hi);
        }
        if k >= 32 || (signed && k == 31) {
            if !signed {
                return (
                    self.w32_const16(RegClass::Any16, 0, insts),
                    self.w32_const16(RegClass::Any16, 0, insts),
                );
            }
            let msb = self.emit_pair_split(hi, insts).0;
            let sw = self.sign_word16_from_byte(msb, insts);
            return (sw, sw);
        }
        match k {
            24..=31 => {
                let b3 = self.emit_pair_split(hi, insts).0;
                let shifted = self.emit_const_shr8(b3, k - 24, signed, insts);
                self.emit_ext8_to_32(shifted, signed, insts)
            }
            16 => self.emit_ext16_to_32(hi, signed, insts),
            17..=23 => {
                let shifted = self.emit_const_shr16_pub(hi, k - 16, signed, insts);
                self.emit_ext16_to_32(shifted, signed, insts)
            }
            8..=15 => {
                let (b1, _) = self.emit_pair_split(lo, insts);
                let (b3, b2) = self.emit_pair_split(hi, insts);
                // Shift by 8 bytes first: (b1, b2, b3, sign_or_0)
                let rem = k - 8;
                let (n0, n1, n2) = if rem == 0 {
                    (b1, b2, b3)
                } else {
                    let hi_op = if signed { ShiftOp::Sra } else { ShiftOp::Srl };
                    let s0 = self.emit_mov8_to(b1, RegClass::Gpr8, insts);
                    let s1 = self.emit_mov8_to(b2, RegClass::Gpr8, insts);
                    let s2 = self.emit_mov8_to(b3, RegClass::Gpr8, insts);
                    if rem <= 2 {
                        for _ in 0..rem {
                            insts.push(VmirInst::Shift8 {
                                op: hi_op,
                                dst: s2,
                                src: s2,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rr,
                                dst: s1,
                                src: s1,
                            });
                            insts.push(VmirInst::Shift8 {
                                op: ShiftOp::Rr,
                                dst: s0,
                                src: s0,
                            });
                        }
                    } else {
                        let cnt = self.vmir.new_vreg(RegClass::B8);
                        insts.push(VmirInst::Const8 { dst: cnt, val: rem });
                        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                        insts.push(VmirInst::Shift8 {
                            op: hi_op,
                            dst: s2,
                            src: s2,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rr,
                            dst: s1,
                            src: s1,
                        });
                        insts.push(VmirInst::Shift8 {
                            op: ShiftOp::Rr,
                            dst: s0,
                            src: s0,
                        });
                        self.split_cur_block(
                            insts,
                            VmirTerm::Djnz {
                                counter_in: cnt,
                                counter_out: cnt,
                                target: lp_bb,
                                fallthrough: done_bb,
                            },
                            done_bb,
                        );
                    }
                    (s0, s1, s2)
                };
                let n3 = if signed {
                    let sa = self.emit_sign_mask_acc8(n2, insts);
                    self.emit_mov8_to(sa, RegClass::Gpr8, insts)
                } else {
                    let z = self.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(VmirInst::Const8 { dst: z, val: 0 });
                    z
                };
                let out_lo = self.w32_pair_join(n1, n0, insts);
                let out_hi = self.w32_pair_join(n3, n2, insts);
                (out_lo, out_hi)
            }
            1..=7 => {
                let (b1, b0) = self.emit_pair_split(lo, insts);
                let (b3, b2) = self.emit_pair_split(hi, insts);
                if k <= 2 {
                    for _ in 0..k {
                        Self::emit_shift4_bytes_step(IrBinOp::Shr, signed, b0, b1, b2, b3, insts);
                    }
                } else {
                    let cnt = self.vmir.new_vreg(RegClass::B8);
                    insts.push(VmirInst::Const8 { dst: cnt, val: k });
                    let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
                    self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
                    Self::emit_shift4_bytes_step(IrBinOp::Shr, signed, b0, b1, b2, b3, insts);
                    self.split_cur_block(
                        insts,
                        VmirTerm::Djnz {
                            counter_in: cnt,
                            counter_out: cnt,
                            target: lp_bb,
                            fallthrough: done_bb,
                        },
                        done_bb,
                    );
                }
                let out_lo = self.w32_pair_join(b1, b0, insts);
                let out_hi = self.w32_pair_join(b3, b2, insts);
                (out_lo, out_hi)
            }
            _ => unreachable!(),
        }
    }

    fn lower_shift_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let pair = self.materialize_pair32(lhs, insts)?;
        if let Some(k) = self.const_shift_amt32(rhs) {
            let (out_lo, out_hi) = if op == IrBinOp::Shl {
                self.emit_const_shl32(pair, k, insts)
            } else {
                self.emit_const_shr32(pair, k, signed, insts)
            };
            self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
            return Some(());
        }

        // Runtime 32-bit shift: skip loop when count == 0, else iterate `djnz` on 4 bytes.
        let (b1, b0) = self.emit_pair_split(pair.0, insts);
        let (b3, b2) = self.emit_pair_split(pair.1, insts);
        let a_cnt = self.materialize_shift_amt8(rhs, insts)?;
        let cnt = self.emit_mov8_to(a_cnt, RegClass::B8, insts);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Or,
            dst: None,
            lhs: a_cnt,
            rhs: VOp8::VReg(a_cnt),
        });
        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.split_cur_block(
            insts,
            VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: done_bb,
                else_bb: lp_bb,
            },
            lp_bb,
        );
        Self::emit_shift4_bytes_step(op, signed, b0, b1, b2, b3, insts);
        let lp_lbl = Some(format!("{}_sh32_lp_{}", self.vmir.sym, lp_bb.0));
        self.split_cur_block_labeled(
            insts,
            lp_lbl,
            VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: lp_bb,
                fallthrough: done_bb,
            },
            done_bb,
        );
        let out_lo = self.w32_pair_join(b1, b0, insts);
        let out_hi = self.w32_pair_join(b3, b2, insts);
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_mul_div_rem_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let sat = mode == ArithMode::Saturating;

        // Wrapping Mul by constant power-of-2 -> shift left.
        if op == IrBinOp::Mul && !sat {
            let pow2_side = match (self.w32_const_u32(lhs), self.w32_const_u32(rhs)) {
                (_, Some(0)) | (Some(0), _) => {
                    self.vals.insert(dst, ValBinding::Const32(0));
                    return Some(());
                }
                (_, Some(k)) if k.is_power_of_two() => Some((lhs, k.trailing_zeros() as u8)),
                (Some(k), _) if k.is_power_of_two() => Some((rhs, k.trailing_zeros() as u8)),
                _ => None,
            };
            if let Some((v, sh)) = pow2_side {
                let pair = self.materialize_pair32(v, insts)?;
                let (out_lo, out_hi) = self.emit_const_shl32(pair, sh, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
            // Fast inline 8-iteration 16x8 -> 24/32 multiply when one operand is u8-bounded
            // and the other is u16-bounded (avoids pulling in 62B `__aun_mulu16_32` and runs ~2x faster).
            if !signed {
                let u16_u8 = if self.is_u16_bounded_32(lhs) && self.is_u8_bounded_32(rhs) {
                    Some((lhs, rhs))
                } else if self.is_u8_bounded_32(lhs) && self.is_u16_bounded_32(rhs) {
                    Some((rhs, lhs))
                } else {
                    None
                };
                if let Some((v16, v8)) = u16_u8 {
                    let pair = self.emit_mul_u16_u8_to_32(v16, v8, insts)?;
                    self.vals.insert(dst, ValBinding::Pair32(pair.0, pair.1));
                    return Some(());
                }
            }
            // Fast 16x16 -> 32 multiply when both operands are proven 16-bit bounded.
            let both_u16 = !signed && self.is_u16_bounded_32(lhs) && self.is_u16_bounded_32(rhs);
            let both_i16 = signed && self.is_i16_bounded_32(lhs) && self.is_i16_bounded_32(rhs);
            if both_u16 || both_i16 {
                let (l_lo, _) = self.materialize_pair32(lhs, insts)?;
                let (r_lo, _) = self.materialize_pair32(rhs, insts)?;
                let out_lo = self.vmir.new_vreg(RegClass::Any16);
                let out_hi = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Call {
                    target: if both_i16 {
                        "__aun_muls16_32"
                    } else {
                        "__aun_mulu16_32"
                    }
                    .to_string(),
                    args: vec![(l_lo, R_DE), (r_lo, R_BC)],
                    rets: vec![(out_hi, R_HL), (out_lo, R_DE)],
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                    caller_save: RegMask::NONE,
                });
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
        }

        // Fast unsigned Div/Rem by constant power-of-2 or 8-bit divisor (1..=255).
        if matches!(op, IrBinOp::Div | IrBinOp::Rem)
            && !signed
            && let Some(k) = self.w32_const_u32(rhs)
        {
            if k == 1 {
                if op == IrBinOp::Div {
                    let b = self.vals.get(&lhs)?.clone();
                    self.vals.insert(dst, b);
                } else {
                    self.vals.insert(dst, ValBinding::Const32(0));
                }
                return Some(());
            }
            if k.is_power_of_two() {
                if op == IrBinOp::Div {
                    let pair = self.materialize_pair32(lhs, insts)?;
                    let (out_lo, out_hi) =
                        self.emit_const_shr32(pair, k.trailing_zeros() as u8, false, insts);
                    self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                    return Some(());
                }
                let mask_val = k - 1;
                let (lo, hi) = self.materialize_pair32(lhs, insts)?;
                let apply_mask16 =
                    |this: &mut Self, w: VReg, m: u16, insts: &mut Vec<VmirInst>| match m {
                        0 => this.w32_const16(RegClass::Any16, 0, insts),
                        0xFFFF => w,
                        _ => {
                            let (h, l) = this.emit_pair_split(w, insts);
                            let nl = if (m as u8) == 0xFF {
                                l
                            } else if (m as u8) == 0 {
                                let z = this.vmir.new_vreg(RegClass::Gpr8);
                                insts.push(VmirInst::Const8 { dst: z, val: 0 });
                                z
                            } else {
                                let a0 = this.emit_mov8_to(l, RegClass::Acc8, insts);
                                let a1 =
                                    this.emit_alu8_acc(AluOp8::And, a0, VOp8::Imm(m as u8), insts);
                                this.emit_mov8_to(a1, RegClass::Gpr8, insts)
                            };
                            let mh = (m >> 8) as u8;
                            let nh = if mh == 0xFF {
                                h
                            } else if mh == 0 {
                                let z = this.vmir.new_vreg(RegClass::Gpr8);
                                insts.push(VmirInst::Const8 { dst: z, val: 0 });
                                z
                            } else {
                                let a0 = this.emit_mov8_to(h, RegClass::Acc8, insts);
                                let a1 = this.emit_alu8_acc(AluOp8::And, a0, VOp8::Imm(mh), insts);
                                this.emit_mov8_to(a1, RegClass::Gpr8, insts)
                            };
                            this.w32_pair_join(nh, nl, insts)
                        }
                    };
                let out_lo = apply_mask16(self, lo, mask_val as u16, insts);
                let out_hi = apply_mask16(self, hi, (mask_val >> 16) as u16, insts);
                self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
                return Some(());
            }
            if (1..=255).contains(&k) {
                return self.emit_udivrem32_8(dst, op, lhs, rhs, Some(k as u8), insts);
            }
        }
        // Dynamic unsigned `u32 / u8` or `u32 % u8` when `rhs` is proven `u8`-bounded
        // (e.g. `d as u32` or `u32 & 0xFF`) -> register-only `__aun_udivrem32_8`.
        if matches!(op, IrBinOp::Div | IrBinOp::Rem)
            && !signed
            && self.w32_const_u32(rhs).is_none()
            && self.is_u8_bounded_32(rhs)
        {
            return self.emit_udivrem32_8(dst, op, lhs, rhs, None, insts);
        }

        // General 32-bit helper call: push rhs_hi, push rhs_lo, pass lhs in HLDE, pop 2 words.
        let helper = match (op, signed, sat) {
            (IrBinOp::Mul, false, true) => "__aun_umulsat32",
            (IrBinOp::Mul, true, true) => "__aun_smulsat32",
            (IrBinOp::Mul, _, false) => "__aun_mul32",
            (IrBinOp::Div, false, _) => "__aun_udiv32",
            (IrBinOp::Rem, false, _) => "__aun_urem32",
            (IrBinOp::Div, true, _) => "__aun_sdiv32",
            (IrBinOp::Rem, true, _) => "__aun_srem32",
            _ => return None,
        };
        let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;
        let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
        insts.push(VmirInst::Push16(r_hi));
        insts.push(VmirInst::Push16(r_lo));
        let out_lo = self.vmir.new_vreg(RegClass::Any16);
        let out_hi = self.vmir.new_vreg(RegClass::Any16);
        insts.push(VmirInst::Call {
            target: helper.to_string(),
            args: vec![(l_hi, R_HL), (l_lo, R_DE)],
            rets: vec![(out_hi, R_HL), (out_lo, R_DE)],
            clobbers: RegMask::MAIN_CALLER_SAVED,
            caller_save: RegMask::NONE,
        });
        // Pop stacked rhs into BC (disjoint from returned HLDE).
        let trash1 = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        let trash2 = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        insts.push(VmirInst::Pop16(trash1));
        insts.push(VmirInst::Pop16(trash2));
        self.vals.insert(dst, ValBinding::Pair32(out_lo, out_hi));
        Some(())
    }

    fn emit_udivrem32_8(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        const_k: Option<u8>,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let partner_dst = self.find_udivrem32_8_partner(op, lhs, rhs, const_k.map(u32::from));
        let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
        let div_c = if let Some(k) = const_k {
            let r = self.vmir.new_vreg(RegClass::Any8);
            insts.push(VmirInst::Const8 { dst: r, val: k });
            r
        } else if let Some(&ValBinding::VReg(v8)) = self.vals.get(&rhs)
            && self.vmir.vregs[v8.0 as usize].width == VRegWidth::W8
        {
            v8
        } else {
            let (r_lo, _) = self.materialize_pair32(rhs, insts)?;
            self.emit_pair_split(r_lo, insts).1
        };
        let quot_lo = self.vmir.new_vreg(RegClass::Any16);
        let quot_hi = self.vmir.new_vreg(RegClass::Any16);
        let rem_a = self.vmir.new_vreg(RegClass::Any8);
        let rets = if partner_dst.is_some() {
            vec![(quot_hi, R_HL), (quot_lo, R_DE), (rem_a, R_A)]
        } else if op == IrBinOp::Div {
            vec![(quot_hi, R_HL), (quot_lo, R_DE)]
        } else {
            vec![(rem_a, R_A)]
        };
        insts.push(VmirInst::Call {
            target: "__aun_udivrem32_8".to_string(),
            args: vec![(l_hi, R_HL), (l_lo, R_DE), (div_c, R_C)],
            rets,
            clobbers: RegMask::A
                .union(RegMask::B)
                .union(RegMask::DE)
                .union(RegMask::HL),
            caller_save: RegMask::NONE,
        });
        let bind_rem = |this: &mut Self, rem_dst: ValueId, insts: &mut Vec<VmirInst>| {
            if this.is_only_cast_to_8(rem_dst) {
                this.vals.insert(rem_dst, ValBinding::VReg(rem_a));
            } else {
                let (r_lo, r_hi) = this.emit_ext8_to_32(rem_a, false, insts);
                this.vals.insert(rem_dst, ValBinding::Pair32(r_lo, r_hi));
                this.u8_bounded32.insert(rem_dst);
                this.u16_bounded32.insert(rem_dst);
                this.i16_bounded32.insert(rem_dst);
            }
        };
        if let Some(pd) = partner_dst {
            let (div_dst, rem_dst) = if op == IrBinOp::Div {
                (dst, pd)
            } else {
                (pd, dst)
            };
            self.vals
                .insert(div_dst, ValBinding::Pair32(quot_lo, quot_hi));
            bind_rem(self, rem_dst, insts);
        } else if op == IrBinOp::Div {
            self.vals.insert(dst, ValBinding::Pair32(quot_lo, quot_hi));
        } else {
            bind_rem(self, dst, insts);
        }
        Some(())
    }

    fn find_unmodified_local_slot32(&self, cur_bb: &BasicBlock, vid: ValueId) -> Option<SlotId> {
        let mut clobbered: HashSet<SlotId> = HashSet::new();
        for prev in cur_bb.insts[..self.cur_mir_inst_idx].iter().rev().take(64) {
            match *prev {
                IrInst::LoadLocal { dst, slot, .. } if dst == vid => {
                    return (!clobbered.contains(&slot) && !self.slot_frame.contains_key(&slot))
                        .then_some(slot);
                }
                IrInst::StoreLocal { slot, .. } => {
                    clobbered.insert(slot);
                }
                IrInst::StorePtr { .. } => return None,
                _ => {}
            }
        }
        None
    }

    fn find_udivrem32_8_partner(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        const_k: Option<u32>,
    ) -> Option<ValueId> {
        let partner_op = if op == IrBinOp::Div {
            IrBinOp::Rem
        } else {
            IrBinOp::Div
        };
        let cur_bb = self.func.blocks.get(self.cur_mir_bb_idx)?;
        // Also recognize non-CSE'd `LoadLocal`s of unmodified non-escaped local slots for `lhs`
        // and `rhs` when no intervening store mutates them before the partner op.
        let mut lhs_slot = self.find_unmodified_local_slot32(cur_bb, lhs);
        let mut rhs_slot = self.find_unmodified_local_slot32(cur_bb, rhs);

        let mut same_lhs_vals: HashSet<ValueId> = HashSet::new();
        let mut same_rhs_vals: HashSet<ValueId> = HashSet::new();
        let mut future_consts: HashMap<ValueId, u32> = HashMap::new();
        for cand in cur_bb.insts[self.cur_mir_inst_idx + 1..].iter().take(64) {
            match cand {
                IrInst::ConstInt {
                    dst: cd,
                    ty: cty,
                    val,
                } if is_scalar_32(self.program, cty) => {
                    future_consts.insert(*cd, *val as u32);
                }
                IrInst::LoadLocal { dst: ld, slot, .. } => {
                    if Some(*slot) == lhs_slot {
                        same_lhs_vals.insert(*ld);
                    }
                    if Some(*slot) == rhs_slot {
                        same_rhs_vals.insert(*ld);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if Some(*slot) == lhs_slot {
                        lhs_slot = None;
                    }
                    if Some(*slot) == rhs_slot {
                        rhs_slot = None;
                    }
                }
                IrInst::StorePtr { .. } => {
                    lhs_slot = None;
                    rhs_slot = None;
                }
                IrInst::BinOp {
                    dst: pd,
                    op: pop,
                    mode: pmode,
                    ty: pty,
                    lhs: plhs,
                    rhs: prhs,
                    ..
                } if *pop == partner_op
                    && *pmode != ArithMode::Saturating
                    && !self.vals.contains_key(pd)
                    && self.use_counts.get(pd).copied().unwrap_or(0) > 0
                    && is_scalar_32(self.program, pty)
                    && !is_signed_int(pty)
                    && !matches!(pty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                    && (*plhs == lhs || same_lhs_vals.contains(plhs))
                    && (*prhs == rhs
                        || same_rhs_vals.contains(prhs)
                        || const_k.is_some_and(|k| {
                            self.w32_const_u32(*prhs) == Some(k)
                                || future_consts.get(prhs).copied() == Some(k)
                        })) =>
                {
                    return Some(*pd);
                }
                _ => {}
            }
        }
        None
    }

    fn is_only_cast_to_8(&self, vid: ValueId) -> bool {
        let is_narrow_cast8 = |inst: &IrInst| {
            matches!(
                inst,
                IrInst::Cast {
                    val,
                    from_ty: IrType::Int(IntType::U32 | IntType::I32),
                    to_ty: IrType::Int(IntType::U8 | IntType::I8),
                    ..
                } if *val == vid
            )
        };
        if self.use_counts.get(&vid).copied() == Some(1)
            && let Some(cur_bb) = self.func.blocks.get(self.cur_mir_bb_idx)
        {
            for inst in &cur_bb.insts[self.cur_mir_inst_idx + 1..] {
                let mut used = false;
                inst.for_each_use(|u| {
                    if u == vid {
                        used = true;
                    }
                });
                if used {
                    return is_narrow_cast8(inst);
                }
            }
        }
        let mut seen = false;
        for bb in &self.func.blocks {
            for inst in &bb.insts {
                let mut used = false;
                inst.for_each_use(|u| {
                    if u == vid {
                        used = true;
                    }
                });
                if !used {
                    continue;
                }
                if is_narrow_cast8(inst) {
                    seen = true;
                } else {
                    return false;
                }
            }
            let term_uses = match &bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => *v == vid,
                Terminator::Switch(sw) => sw.discr == vid,
                _ => false,
            };
            if term_uses {
                return false;
            }
        }
        seen
    }

    fn is_u8_bounded_32(&self, vid: ValueId) -> bool {
        if self.u8_bounded32.contains(&vid) || self.w32_const_u32(vid).is_some_and(|c| c <= 0xFF) {
            return true;
        }
        let check_bb = |bb: &BasicBlock, limit: usize| -> Option<bool> {
            for inst in bb.insts[..limit].iter().rev().take(64) {
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && *dst == vid
                {
                    return Some(
                        self.func
                            .local_range(*slot)
                            .is_some_and(|(lo, hi)| lo >= 0 && hi <= 255),
                    );
                }
            }
            None
        };
        if let Some(cur_bb) = self.func.blocks.get(self.cur_mir_bb_idx)
            && let Some(res) = check_bb(cur_bb, self.cur_mir_inst_idx)
        {
            return res;
        }
        if self.cur_mir_bb_idx != 0
            && let Some(bb0) = self.func.blocks.first()
            && let Some(res) = check_bb(bb0, bb0.insts.len())
        {
            return res;
        }
        false
    }

    fn emit_mul_u16_u8_to_32(
        &mut self,
        v16: ValueId,
        v8: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<(VReg, VReg)> {
        let (op16_lo, _) = self.materialize_pair32(v16, insts)?;
        let op8_vreg = if let Some(k) = self.w32_const_u32(v8) {
            let r = self.vmir.new_vreg(RegClass::Gpr8);
            insts.push(VmirInst::Const8 {
                dst: r,
                val: k as u8,
            });
            r
        } else {
            let (lo8, _) = self.materialize_pair32(v8, insts)?;
            self.emit_pair_split(lo8, insts).1
        };
        let de_in = self.w32_mov16(RegClass::Fixed16(PhysReg16::DE), op16_lo, insts);
        let c_mul = self.vmir.new_vreg(RegClass::Fixed8(PhysReg8::C));
        insts.push(VmirInst::Mov8 {
            dst: c_mul,
            src: op8_vreg,
        });
        let acc_lo = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::HL));
        insts.push(VmirInst::Const16 {
            dst: acc_lo,
            val: SymExpr::Addr(0),
        });
        let acc_hi = self.vmir.new_vreg(RegClass::Fixed8(PhysReg8::A));
        insts.push(VmirInst::Const8 {
            dst: acc_hi,
            val: 0,
        });
        let cnt = self.vmir.new_vreg(RegClass::Fixed8(PhysReg8::B));
        insts.push(VmirInst::Const8 { dst: cnt, val: 8 });
        let (lp_bb, add_bb, sk_bb, done_bb) = (
            self.alloc_vbid(),
            self.alloc_vbid(),
            self.alloc_vbid(),
            self.alloc_vbid(),
        );
        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
        insts.push(VmirInst::Add16 {
            dst: acc_lo,
            lhs: acc_lo,
            rhs: acc_lo,
        });
        insts.push(VmirInst::Rla {
            dst: acc_hi,
            src: acc_hi,
        });
        insts.push(VmirInst::Shift8 {
            op: ShiftOp::Sla,
            dst: c_mul,
            src: c_mul,
        });
        self.split_cur_block(
            insts,
            VmirTerm::CondJump {
                cond: Cond::NC,
                then_bb: sk_bb,
                else_bb: add_bb,
            },
            add_bb,
        );
        insts.push(VmirInst::Add16 {
            dst: acc_lo,
            lhs: acc_lo,
            rhs: de_in,
        });
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Adc,
            dst: Some(acc_hi),
            lhs: acc_hi,
            rhs: VOp8::Imm(0),
        });
        self.split_cur_block(insts, VmirTerm::Jump(sk_bb), sk_bb);
        self.split_cur_block(
            insts,
            VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: lp_bb,
                fallthrough: done_bb,
            },
            done_bb,
        );
        let out_lo = self.w32_mov16(RegClass::Any16, acc_lo, insts);
        let hi_lo = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::Mov8 {
            dst: hi_lo,
            src: acc_hi,
        });
        let z8 = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::Const8 { dst: z8, val: 0 });
        let out_hi = self.w32_pair_join(z8, hi_lo, insts);
        Some((out_lo, out_hi))
    }

    fn is_u16_bounded_32(&self, vid: ValueId) -> bool {
        self.u16_bounded32.contains(&vid) || self.w32_const_u32(vid).is_some_and(|c| c <= 0xFFFF)
    }

    fn is_i16_bounded_32(&self, vid: ValueId) -> bool {
        self.i16_bounded32.contains(&vid)
            || self
                .w32_const_u32(vid)
                .is_some_and(|c| i16::try_from(c as i32).is_ok())
    }

    // -------------------------------------------------------------------------
    // 32-bit Comparisons (Fused Branch & Materialized Bool) & Switch
    // -------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn emit_fused_branch_cmp_32(
        &mut self,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        if let (Some(ca), Some(cb)) = (self.w32_const_u32(lhs), self.w32_const_u32(rhs))
            && let Some(res) = eval_const_cmp32(op, signed, ca, cb)
        {
            return Some(VmirTerm::Jump(if res { v_then } else { v_else }));
        }

        // Fast zero-test for Eq/Ne (and unsigned > 0 / <= 0).
        let zero_pair = match op {
            IrBinOp::Eq if self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::Z)),
            IrBinOp::Ne if self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::NZ)),
            IrBinOp::Eq if self.w32_const_u32(lhs) == Some(0) => Some((rhs, Cond::Z)),
            IrBinOp::Ne if self.w32_const_u32(lhs) == Some(0) => Some((rhs, Cond::NZ)),
            IrBinOp::Gt if !signed && self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::NZ)),
            IrBinOp::Le if !signed && self.w32_const_u32(rhs) == Some(0) => Some((lhs, Cond::Z)),
            _ => None,
        };
        if let Some((v, cond)) = zero_pair {
            let (lo, hi) = self.materialize_pair32(v, insts)?;
            let _ = self.emit_or_all4_acc8(lo, hi, insts);
            return Some(VmirTerm::CondJump {
                cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // Fast unsigned 16-bit range boundary check: `v <= 0xFFFF` / `v < 0x10000` iff `hi16 == 0`
        // (and `v > 0xFFFF` / `v >= 0x10000` iff `hi16 != 0`), avoiding a 32-bit subtract.
        let hi_zero_pair = if !signed {
            match (op, self.w32_const_u32(lhs), self.w32_const_u32(rhs)) {
                (IrBinOp::Le, _, Some(0xFFFF)) | (IrBinOp::Lt, _, Some(0x10000)) => {
                    Some((lhs, Cond::Z))
                }
                (IrBinOp::Gt, _, Some(0xFFFF)) | (IrBinOp::Ge, _, Some(0x10000)) => {
                    Some((lhs, Cond::NZ))
                }
                (IrBinOp::Ge, Some(0xFFFF), _) | (IrBinOp::Gt, Some(0x10000), _) => {
                    Some((rhs, Cond::Z))
                }
                (IrBinOp::Lt, Some(0xFFFF), _) | (IrBinOp::Le, Some(0x10000), _) => {
                    Some((rhs, Cond::NZ))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some((v, cond)) = hi_zero_pair {
            let (_, hi) = self.materialize_pair32(v, insts)?;
            let (hi_h, hi_l) = self.emit_pair_split(hi, insts);
            let a0 = self.emit_mov8_to(hi_h, RegClass::Acc8, insts);
            let _ = self.emit_alu8_acc(AluOp8::Or, a0, VOp8::VReg(hi_l), insts);
            return Some(VmirTerm::CondJump {
                cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // Fast signed `< 0` / `>= 0` test via `bit 7, msb`.
        if signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge) && self.w32_const_u32(rhs) == Some(0) {
            let (_, hi) = self.materialize_pair32(lhs, insts)?;
            let msb = self.emit_pair_split(hi, insts).0;
            insts.push(VmirInst::Bit {
                bit: 7,
                target: VOp8::VReg(msb),
            });
            return Some(VmirTerm::CondJump {
                cond: if op == IrBinOp::Lt { Cond::NZ } else { Cond::Z },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
            let (eq_bb, ne_bb) = if op == IrBinOp::Eq {
                (v_then, v_else)
            } else {
                (v_else, v_then)
            };
            let (l_lo, l_hi) = self.materialize_pair32(lhs, insts)?;
            let (r_lo, r_hi) = self.materialize_pair32(rhs, insts)?;
            let check_hi_bb = self.alloc_vbid();
            let hl_lo = self.w32_mov16(RegClass::Hl16, l_lo, insts);
            let de_lo = self.w32_mov16(RegClass::BcDe16, r_lo, insts);
            let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_lo,
                lhs: hl_lo,
                rhs: de_lo,
            });
            self.split_cur_block(
                insts,
                VmirTerm::CondJump {
                    cond: Cond::NZ,
                    then_bb: ne_bb,
                    else_bb: check_hi_bb,
                },
                check_hi_bb,
            );
            let hl_hi = self.w32_mov16(RegClass::Hl16, l_hi, insts);
            let de_hi = self.w32_mov16(RegClass::BcDe16, r_hi, insts);
            let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_hi,
                lhs: hl_hi,
                rhs: de_hi,
            });
            return Some(VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: eq_bb,
                else_bb: ne_bb,
            });
        }

        // Ordered 32-bit comparison: pre-bias signed high words BEFORE low-word `sbc hl, de`
        // so carry flows directly into high-word `sbc hl, de` with zero `push af`/`pop af`.
        let (a_id, b_id, want_lt) = match op {
            IrBinOp::Lt => (lhs, rhs, true),
            IrBinOp::Ge => (lhs, rhs, false),
            IrBinOp::Gt => (rhs, lhs, true),
            IrBinOp::Le => (rhs, lhs, false),
            _ => return None,
        };
        let _ = self.emit_ordered_cmp32_carry(a_id, b_id, signed, false, insts)?;
        Some(VmirTerm::CondJump {
            cond: if want_lt { Cond::C } else { Cond::NC },
            then_bb: v_then,
            else_bb: v_else,
        })
    }

    /// Emits ordered 32-bit `(a - b)` leaving the final borrow in Z80 `C`.
    /// Materializes constant high words *after* low-word `sbc hl, rr` (Z80 `ld rr, nn` preserves
    /// `C`) so constant compares never force `IX` allocation or spilling across the low compare.
    fn emit_ordered_cmp32_carry(
        &mut self,
        a_id: ValueId,
        b_id: ValueId,
        signed: bool,
        need_zero_acc: bool,
        insts: &mut Vec<VmirInst>,
    ) -> Option<Option<VReg>> {
        let bias = if signed { 0x8000u16 } else { 0u16 };
        let a_const = self.w32_const_u32(a_id);
        let b_const = self.w32_const_u32(b_id);
        let (hl_lo, a_hi_opt) = if let Some(ca) = a_const {
            let r = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::Const16 {
                dst: r,
                val: SymExpr::Addr((ca & 0xFFFF) as u16),
            });
            (r, None)
        } else {
            let (a_lo, a_hi) = self.materialize_biased_pair32(a_id, signed, insts)?;
            (self.w32_mov16(RegClass::Hl16, a_lo, insts), Some(a_hi))
        };
        let (de_lo, b_hi_opt) = if let Some(cb) = b_const {
            let r = self.vmir.new_vreg(RegClass::BcDe16);
            insts.push(VmirInst::Const16 {
                dst: r,
                val: SymExpr::Addr((cb & 0xFFFF) as u16),
            });
            (r, None)
        } else {
            // Keep flag-clobbering `bias_hi16` before low-word `SbcHl`, but defer moving `b_hi`
            // into `BcDe16` until after low-word `SbcHl` (16-bit moves/loads preserve `C`).
            let (b_lo, b_hi) = self.materialize_biased_pair32(b_id, signed, insts)?;
            (self.w32_mov16(RegClass::BcDe16, b_lo, insts), Some(b_hi))
        };
        let dummy_acc = if need_zero_acc {
            let d = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Const8 { dst: d, val: 0 });
            Some(d)
        } else {
            None
        };
        let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::ClearCarry);
        insts.push(VmirInst::SbcHl {
            dst: diff_lo,
            lhs: hl_lo,
            rhs: de_lo,
        });
        let hl_hi = if let Some(ca) = a_const {
            let r = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::Const16 {
                dst: r,
                val: SymExpr::Addr(((ca >> 16) as u16) ^ bias),
            });
            r
        } else {
            self.w32_mov16(RegClass::Hl16, a_hi_opt.unwrap(), insts)
        };
        let de_hi = if let Some(cb) = b_const {
            let r = self.vmir.new_vreg(RegClass::BcDe16);
            insts.push(VmirInst::Const16 {
                dst: r,
                val: SymExpr::Addr(((cb >> 16) as u16) ^ bias),
            });
            r
        } else {
            self.w32_mov16(RegClass::BcDe16, b_hi_opt.unwrap(), insts)
        };
        let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::SbcHl {
            dst: diff_hi,
            lhs: hl_hi,
            rhs: de_hi,
        });
        Some(dummy_acc)
    }

    pub(in super::super) fn lower_materialized_cmp_32(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        self.val_width.insert(dst, VRegWidth::W8);
        if let (Some(ca), Some(cb)) = (self.w32_const_u32(lhs), self.w32_const_u32(rhs))
            && let Some(res) = eval_const_cmp32(op, signed, ca, cb)
        {
            self.vals.insert(dst, ValBinding::Const8(u8::from(res)));
            return Some(());
        }

        // Branchless ordered comparison: pre-materialize `acc` BEFORE `ClearCarry` so `shadow_bank`
        // aligns `AF` bank before `SbcHl` sets `C`.
        if matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
            let (a_id, b_id, want_lt) = match op {
                IrBinOp::Lt => (lhs, rhs, true),
                IrBinOp::Ge => (lhs, rhs, false),
                IrBinOp::Gt => (rhs, lhs, true),
                IrBinOp::Le => (rhs, lhs, false),
                _ => unreachable!(),
            };
            let dummy = self
                .emit_ordered_cmp32_carry(a_id, b_id, signed, true, insts)?
                .unwrap();
            let mask = self.emit_alu8_acc(AluOp8::Sbc, dummy, VOp8::VReg(dummy), insts);
            let res_a = if want_lt {
                self.emit_alu8_acc(AluOp8::And, mask, VOp8::Imm(1), insts)
            } else {
                let inc = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Inc8 {
                    dst: inc,
                    src: mask,
                });
                inc
            };
            let out = self.emit_mov8_to(res_a, RegClass::Any8, insts);
            self.vals.insert(dst, ValBinding::VReg(out));
            return Some(());
        }

        // Eq / Ne: short-circuit via fused branch into `res = 1` / `res = 0`.
        let [t_bb, f_bb, done_bb] = std::array::from_fn(|_| self.alloc_vbid());
        let term = self.emit_fused_branch_cmp_32(op, signed, lhs, rhs, t_bb, f_bb, insts)?;
        let out = self.vmir.new_vreg(RegClass::Any8);
        self.split_cur_block(insts, term, t_bb);
        insts.push(VmirInst::Const8 { dst: out, val: 1 });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), f_bb);
        insts.push(VmirInst::Const8 { dst: out, val: 0 });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
        self.vals.insert(dst, ValBinding::VReg(out));
        Some(())
    }

    pub(in super::super) fn lower_switch_32(
        &mut self,
        sw: &SwitchTerm,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let default_vbb = self.bb_map[&sw.default_bb];
        let (d_lo, d_hi) = self.materialize_pair32(sw.discr, insts)?;
        let n = sw.cases.len();
        let mut next_ids = Vec::with_capacity(n);
        for i in 0..n {
            next_ids.push(if i + 1 < n {
                self.alloc_vbid()
            } else {
                default_vbb
            });
        }
        let mut first_term = None;
        for (i, &(val, tgt)) in sw.cases.iter().enumerate() {
            let tgt_vbb = self.bb_map[&tgt];
            let else_vbb = next_ids[i];
            let hi_vbb = self.alloc_vbid();
            let u = val as u32;
            let mut lo_insts = Vec::new();
            let hl_lo = self.w32_mov16(RegClass::Hl16, d_lo, &mut lo_insts);
            let k_lo = self.w32_const16(RegClass::BcDe16, u as u16, &mut lo_insts);
            let diff_lo = self.vmir.new_vreg(RegClass::Hl16);
            lo_insts.push(VmirInst::ClearCarry);
            lo_insts.push(VmirInst::SbcHl {
                dst: diff_lo,
                lhs: hl_lo,
                rhs: k_lo,
            });
            let lo_term = VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: hi_vbb,
                else_bb: else_vbb,
            };
            let mut hi_insts = Vec::new();
            let hl_hi = self.w32_mov16(RegClass::Hl16, d_hi, &mut hi_insts);
            let k_hi = self.w32_const16(RegClass::BcDe16, (u >> 16) as u16, &mut hi_insts);
            let diff_hi = self.vmir.new_vreg(RegClass::Hl16);
            hi_insts.push(VmirInst::ClearCarry);
            hi_insts.push(VmirInst::SbcHl {
                dst: diff_hi,
                lhs: hl_hi,
                rhs: k_hi,
            });
            let hi_term = VmirTerm::CondJump {
                cond: Cond::Z,
                then_bb: tgt_vbb,
                else_bb: else_vbb,
            };
            if i == 0 {
                insts.extend(lo_insts);
                first_term = Some(lo_term);
            } else {
                self.extra_blocks.push(VmirBlock {
                    id: next_ids[i - 1],
                    label: None,
                    insts: lo_insts,
                    term: lo_term,
                });
            }
            self.extra_blocks.push(VmirBlock {
                id: hi_vbb,
                label: None,
                insts: hi_insts,
                term: hi_term,
            });
        }
        first_term
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add32_u16_fast_path_and_deferred_hi_cmp32_verify_in_main_and_shadow() {
        let src = r#"
static mut SCORE: u32 = 0u32;
pub fn add_pts(pts: u16) -> u32 {
    SCORE = SCORE +% (pts as u32);
    SCORE
}
pub fn cmp_u32(a: u32, b: u32) -> bool { a < b }
"#;
        let ir = aun_front::compile_str(0, src).expect("front");
        let opts = crate::CompileOptions::release();
        let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        );
        let prep = aun_ir::pipeline::prepare(&ir, aun_ir::TargetArch::Z80, &prep_opts);
        let prog = prep.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(prog, &opts);
        for (fi, func) in prog.functions.iter().enumerate() {
            let v0 = lower_mir_to_vmir(
                prog,
                func,
                &analysis.fns[fi],
                &analysis.fns,
                &analysis.fn_clobbers,
                false,
                false,
            )
            .expect("vmir");
            for (is_main, cfg) in [
                (
                    true,
                    crate::vmir::regalloc::RegAllocConfig::main_only(true, false),
                ),
                (
                    false,
                    crate::vmir::regalloc::RegAllocConfig {
                        has_index_regs: true,
                        reserved_ix: false,
                        save_ix_if_used: false,
                        reserved_iy: false,
                        save_iy_if_used: false,
                        allowed_shadow_mask: RegMask::SHADOW_ALL,
                        strategy: crate::vmir::regalloc::AllocStrategy::default(),
                    },
                ),
            ] {
                let mut v = v0.clone();
                crate::vmir::opt::optimize_vmir_pre_alloc(&mut v, false);
                shadow_bank::allocate_and_switch(&mut v, &cfg).expect("alloc+switch");
                crate::vmir::verify::verify_vmir(&v, true).expect("verify");
                if is_main && func.name == "add_pts" {
                    let (slot_offs, _) = liveness::pack_live_frame_slots(&v);
                    let frame_addrs: HashMap<FrameSlotId, SymExpr> = slot_offs
                        .into_iter()
                        .map(|(sid, off)| (sid, SymExpr::SymOffset("__aun_ram".into(), off as i16)))
                        .collect();
                    let mut em = crate::lir::LirEmission::new();
                    crate::vmir::lower::lower_vmir_to_lir(&v, &frame_addrs, &mut em)
                        .expect("lower");
                    let add_fn = crate::peephole::optimize_asm(&em.into_text());
                    assert!(
                        !add_fn.contains("adc hl") && add_fn.contains("add hl,"),
                        "add_pts (u32 + u16) should use add hl, de; jr nc; inc hi:\n{add_fn}"
                    );
                }
            }
        }
    }

    #[test]
    fn fuses_same_block_udivrem32_8_and_avoids_ext_for_u8_cast_rem() {
        let src = r#"
static mut DIGITS: [u8; 8] = [0; 8];
pub fn emit_digits(s_in: u32) -> u32 {
    let mut s: u32 = s_in;
    let d: u8 = (s % 10u32) as u8;
    DIGITS[0] = d;
    s = s / 10u32;
    s
}
pub fn div_then_rem(s: u32) -> u8 {
    let q: u32 = s / 10u32;
    let r: u8 = (s % 10u32) as u8;
    DIGITS[1] = (q & 0xFFu32) as u8;
    r
}
"#;
        let ir = aun_front::compile_str(0, src).expect("front");
        let opts = crate::CompileOptions::release();
        let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
            false, false, false, false, false, false, false,
        );
        let prep = aun_ir::pipeline::prepare(&ir, aun_ir::TargetArch::Z80, &prep_opts);
        let prog = prep.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(prog, &opts);
        for (fi, func) in prog.functions.iter().enumerate() {
            let v0 = lower_mir_to_vmir(
                prog,
                func,
                &analysis.fns[fi],
                &analysis.fns,
                &analysis.fn_clobbers,
                false,
                false,
            )
            .expect("vmir");
            let div_calls = v0
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter(
                    |i| matches!(i, VmirInst::Call { target, .. } if target == "__aun_udivrem32_8"),
                )
                .count();
            assert_eq!(
                div_calls, 1,
                "{}: expected fused single __aun_udivrem32_8 call, got {div_calls}: {:#?}",
                func.name, v0.blocks
            );
            if func.name == "emit_digits" {
                assert!(
                    !v0.blocks
                        .iter()
                        .flat_map(|b| b.insts.iter())
                        .any(|i| matches!(
                            i,
                            VmirInst::PairJoin { .. } | VmirInst::PairSplit { .. }
                        )),
                    "u8-cast remainder from __aun_udivrem32_8 must avoid PairJoin/PairSplit: {:#?}",
                    v0.blocks
                );
            }
            for cfg in [
                crate::vmir::regalloc::RegAllocConfig::main_only(true, false),
                crate::vmir::regalloc::RegAllocConfig {
                    has_index_regs: true,
                    reserved_ix: false,
                    save_ix_if_used: false,
                    reserved_iy: false,
                    save_iy_if_used: false,
                    allowed_shadow_mask: RegMask::SHADOW_ALL,
                    strategy: crate::vmir::regalloc::AllocStrategy::default(),
                },
            ] {
                let mut v = v0.clone();
                crate::vmir::opt::optimize_vmir_pre_alloc(&mut v, false);
                shadow_bank::allocate_and_switch(&mut v, &cfg).expect("alloc+switch");
                crate::vmir::verify::verify_vmir(&v, true).expect("verify");
            }
        }
    }

    #[test]
    fn wide32_ptr16_uses_indexed_load_store16_and_hl16_non_indexed_walk() {
        let src = r#"
static mut ITEMS: [u32; 4] = [0u32; 4];
pub fn bump_item(idx: u8) -> u32 {
    let v: u32 = ITEMS[idx] +% 1u32;
    ITEMS[idx] = v;
    v
}
pub fn copy_u32_ptr(dst: &mut u32, src: &u32) {
    *dst = *src;
}
"#;
        let ir = aun_front::compile_str(0, src).expect("front");
        let opts = crate::CompileOptions::release();
        let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
            false, false, false, false, false, false, false,
        );
        let prep = aun_ir::pipeline::prepare(&ir, aun_ir::TargetArch::Z80, &prep_opts);
        let prog = prep.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(prog, &opts);
        for (fi, func) in prog.functions.iter().enumerate() {
            // Non-indexed mode: byte-walk cursors must use Hl16 (never Ptr16).
            let v_noidx = lower_mir_to_vmir_with_index(
                prog,
                func,
                &analysis.fns[fi],
                &analysis.fns,
                &analysis.fn_clobbers,
                false,
                false,
                false,
            )
            .expect("vmir noidx");
            if func.name == "copy_u32_ptr" {
                let ind8_bases: Vec<RegClass> = v_noidx
                    .blocks
                    .iter()
                    .flat_map(|b| b.insts.iter())
                    .filter_map(|i| match *i {
                        VmirInst::LoadInd8 { base, .. } | VmirInst::StoreInd8 { base, .. } => {
                            Some(v_noidx.vregs[base.0 as usize].class)
                        }
                        _ => None,
                    })
                    .collect();
                assert!(!ind8_bases.is_empty());
                assert!(
                    ind8_bases.iter().all(|&c| c == RegClass::Hl16),
                    "non-indexed 32-bit byte-walk must use Hl16 (not Ptr16): {ind8_bases:?}"
                );
            }
            let mut v_n = v_noidx;
            crate::vmir::opt::optimize_vmir_pre_alloc(&mut v_n, false);
            shadow_bank::allocate_and_switch(
                &mut v_n,
                &crate::vmir::regalloc::RegAllocConfig::main_only(false, true),
            )
            .expect("alloc noidx");
            crate::vmir::verify::verify_vmir(&v_n, true).expect("verify noidx");

            // Indexed mode: `bump_item` emits LoadInd16 + StoreInd16 with disp/+2.
            let v_idx = lower_mir_to_vmir_with_index(
                prog,
                func,
                &analysis.fns[fi],
                &analysis.fns,
                &analysis.fn_clobbers,
                false,
                false,
                true,
            )
            .expect("vmir idx");
            if func.name == "bump_item" {
                assert!(
                    v_idx
                        .blocks
                        .iter()
                        .flat_map(|b| b.insts.iter())
                        .any(|i| matches!(i, VmirInst::LoadInd16 { .. })),
                    "indexed 32-bit load must use LoadInd16: {:#?}",
                    v_idx.blocks
                );
                assert!(
                    v_idx
                        .blocks
                        .iter()
                        .flat_map(|b| b.insts.iter())
                        .any(|i| matches!(i, VmirInst::StoreInd16 { .. })),
                    "indexed 32-bit store must use StoreInd16: {:#?}",
                    v_idx.blocks
                );
            }
            for cfg in [
                crate::vmir::regalloc::RegAllocConfig::main_only(true, false),
                crate::vmir::regalloc::RegAllocConfig {
                    has_index_regs: true,
                    reserved_ix: false,
                    save_ix_if_used: false,
                    reserved_iy: false,
                    save_iy_if_used: false,
                    allowed_shadow_mask: RegMask::SHADOW_ALL,
                    strategy: crate::vmir::regalloc::AllocStrategy::default(),
                },
            ] {
                let mut v = v_idx.clone();
                crate::vmir::opt::optimize_vmir_pre_alloc(&mut v, false);
                shadow_bank::allocate_and_switch(&mut v, &cfg).expect("alloc idx");
                crate::vmir::verify::verify_vmir(&v, true).expect("verify idx");
            }
        }
    }

    #[test]
    fn dynamic_u8_bounded32_divisor_fuses_to_single_udivrem32_8() {
        let src = r#"
pub fn dyn_divrem(x: u32, d: u8) -> u32 {
    let dv: u32 = d as u32;
    let q: u32 = x / dv;
    let r: u32 = x % dv;
    q +% r
}
pub fn masked_div(x: u32, m: u32) -> u32 {
    x / (m & 0xFFu32)
}
"#;
        let ir = aun_front::compile_str(0, src).expect("front");
        let opts = crate::CompileOptions::release();
        let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
            false, false, false, false, false, false, false,
        );
        let prep = aun_ir::pipeline::prepare(&ir, aun_ir::TargetArch::Z80, &prep_opts);
        let prog = prep.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(prog, &opts);
        for (fi, func) in prog.functions.iter().enumerate() {
            let v0 = lower_mir_to_vmir(
                prog,
                func,
                &analysis.fns[fi],
                &analysis.fns,
                &analysis.fn_clobbers,
                false,
                false,
            )
            .expect("vmir");
            let calls: Vec<&str> = v0
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter_map(|i| match i {
                    VmirInst::Call { target, .. } => Some(target.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                calls,
                vec!["__aun_udivrem32_8"],
                "{}: expected single __aun_udivrem32_8 call without __aun_udiv32/__aun_urem32, got {calls:?}",
                func.name
            );
            for cfg in [
                crate::vmir::regalloc::RegAllocConfig::main_only(true, false),
                crate::vmir::regalloc::RegAllocConfig {
                    has_index_regs: true,
                    reserved_ix: false,
                    save_ix_if_used: false,
                    reserved_iy: false,
                    save_iy_if_used: false,
                    allowed_shadow_mask: RegMask::SHADOW_ALL,
                    strategy: crate::vmir::regalloc::AllocStrategy::default(),
                },
            ] {
                let mut v = v0.clone();
                crate::vmir::opt::optimize_vmir_pre_alloc(&mut v, false);
                shadow_bank::allocate_and_switch(&mut v, &cfg).expect("alloc+switch");
                crate::vmir::verify::verify_vmir(&v, true).expect("verify");
            }
        }
    }

    #[test]
    fn u32_le_0xffff_tests_high_word_zero_without_sbc() {
        let src = r#"
            #[inline(never)]
            pub fn fits_u16(v: u32) -> u8 {
                if v <= 0xFFFFu32 { 1u8 } else { 0u8 }
            }
            #[inline(never)]
            pub fn exceeds_u16(v: u32) -> u8 {
                if v >= 0x10000u32 { 1u8 } else { 0u8 }
            }
            pub fn main() -> u8 {
                fits_u16(0xFFFFu32) +% fits_u16(0x10000u32) +% exceeds_u16(0x10000u32)
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front");
        let out = crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release())
            .expect("z80");
        for fn_name in ["fits_u16", "exceeds_u16"] {
            let start = out
                .asm_listing
                .find(&format!("{fn_name}:"))
                .expect("fn label");
            let end = out.asm_listing[start..]
                .find("\n\n")
                .map_or(out.asm_listing.len(), |o| start + o);
            let body = &out.asm_listing[start..end];
            assert!(
                !body.contains("sbc hl,"),
                "{fn_name} should test hi16 == 0 without sbc hl:\n{body}"
            );
            assert!(
                body.contains("or l") || body.contains("or h") || body.contains("or e"),
                "{fn_name} should test hi16 bytes via OR:\n{body}"
            );
        }
    }
}
