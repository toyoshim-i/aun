use super::*;

impl<'a> EmitCtx<'a> {
    /// Returns `true` if a signed 16-bit power-of-two `Div`/`Rem` should be strength-reduced
    /// inline rather than calling `__aun_sdiv16`/`__aun_srem16`.
    /// - Under `OptGoal::Speed`, always inline to avoid the 16-round divider loop.
    /// - Under `OptGoal::Size`, inline only when no general signed 16-bit div/rem requires the
    ///   shared runtime anyway and the total number of pow2 sites is small enough that omitting
    ///   the ~110 B runtime saves bytes overall.
    pub(super) fn should_inline_signed_pow2_divrem16(&self) -> bool {
        if self.program.fn_opt_goal(self.func.id) == aun_ir::OptGoal::Speed {
            return true;
        }
        if self.runtime_needs.sdiv16 {
            return false;
        }
        let mut pow2_sites = 0usize;
        for f in &self.program.functions {
            let mut fn_consts: std::collections::HashMap<ValueId, i64> =
                std::collections::HashMap::new();
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::ConstInt { dst, val, .. } = inst {
                        fn_consts.insert(*dst, *val);
                    }
                }
            }
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::BinOp { op, ty, rhs, .. } = inst
                        && matches!(op, IrBinOp::Div | IrBinOp::Rem)
                        && self.program.type_size(ty) == 2
                        && is_signed_ty(ty)
                    {
                        let fb = match ty {
                            IrType::Fixed { frac_bits, .. } => *frac_bits,
                            _ => 0,
                        };
                        if fb == 0
                            && let Some(&c) = fn_consts.get(rhs)
                            && (2..=16384).contains(&c)
                            && (c as u16).is_power_of_two()
                        {
                            pow2_sites += 1;
                            if pow2_sites > 6 {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    pub(super) fn emit_binop_2(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        (signed, frac_bits): (bool, u8),
        lhs: ValueId,
        rhs: ValueId,
    ) {
        if op == IrBinOp::RotL {
            // Only constant counts are formed for `u16`.
            self.emit_rotl16_const(dst, lhs, self.const_vals[&rhs]);
            return;
        }
        // Fused 16-bit `x ^ (x << k)` / `x ^ (x >> k)` idioms (e.g. xorshift16)
        if op == IrBinOp::BitXor
            && let Some(&(src_v, sop, k)) = self.fused_xor_shift.get(&dst)
        {
            if let Some(&c) = self.const_vals.get(&src_v) {
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(c as u16))).unwrap();
            } else {
                self.emit_load_hl_from(src_v);
            }
            match (sop, k) {
                (IrBinOp::Shl, 7) => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Rra).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Rra).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                    emit_inst!(self.asm, Rra).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::Shl, 8) => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::Shr, 8..=15) => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    if k >= 12 {
                        let rot = 16 - k;
                        let mask = (1u16 << rot) - 1;
                        for _ in 0..rot {
                            emit_inst!(self.asm, Rlca).unwrap();
                        }
                        emit_inst!(self.asm, And, b::imm(mask)).unwrap();
                    } else {
                        for _ in 0..(k - 8) {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                        }
                    }
                    emit_inst!(self.asm, Xor, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                }
                _ => unreachable!(),
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        // Direct 2-byte `((hi as u16) << 8) | (lo as u16)` composition into `H`/`L` (#556).
        if matches!(op, IrBinOp::BitOr | IrBinOp::Add)
            && let Some(&(hi_v, lo_v)) = self.fused_byte_pack.get(&dst)
        {
            let load_byte = |ctx: &mut Self, reg: Reg8, v: ValueId| {
                if ctx.entry_a_val == Some(v) {
                    ctx.entry_a_val = None;
                    emit_inst!(ctx.asm, Ld, b::r8(reg), b::r8(Reg8::A)).unwrap();
                } else if let Some(&c) = ctx.const_vals.get(&v) {
                    emit_inst!(ctx.asm, Ld, b::r8(reg), b::arg(&((c & 0xFF) as u8))).unwrap();
                } else if let Some(&src_r) = ctx.val_in_reg.get(&v) {
                    emit_inst!(ctx.asm, Ld, b::r8(reg), b::arg(&src_r.reg8_name())).unwrap();
                } else if let Some(&(disp, _)) = ctx.ix_val_loads.get(&v) {
                    emit_inst!(
                        ctx.asm,
                        Ld,
                        b::r8(reg),
                        b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                    )
                    .unwrap();
                } else {
                    ctx.emit_load_a_from(v);
                    emit_inst!(ctx.asm, Ld, b::r8(reg), b::r8(Reg8::A)).unwrap();
                }
            };
            if self.entry_a_val == Some(lo_v) {
                load_byte(self, Reg8::L, lo_v);
                load_byte(self, Reg8::H, hi_v);
            } else {
                load_byte(self, Reg8::H, hi_v);
                load_byte(self, Reg8::L, lo_v);
            }
            self.clear_hl_tracking();
            self.emit_store_dst_hl(dst);
            return;
        }
        // DE-accumulated `u16` bit-pack `BitOr` chains
        if let Some(action) = self.bitpack_actions.get(&dst).cloned() {
            self.emit_bitpack_action(dst, action);
            return;
        }
        // Fused 16-bit `acc | ((u8 as u16) << k)` / `acc | (u8 as u16)` bit-pack chains
        if op == IrBinOp::BitOr
            && let Some(&(acc_v, term)) = self.fused_bitor_u8_term.get(&dst)
        {
            let x_bits = self.possible_bits(term.x_v) & 0x00FF & (term.mask8 as u16);
            let term_bits = if term.k >= 16 {
                0
            } else {
                x_bits.wrapping_shl(term.k as u32)
            };
            if term_bits == 0 {
                self.emit_load_hl_from(acc_v);
            } else if (term_bits & 0xFF00) == 0 {
                let acc_lo_zero = (self.possible_bits(acc_v) & 0x00FF) == 0;
                self.emit_load_hl_from(acc_v);
                let eff = self.emit_load_masked_u8_term_into_a(term);
                emit_shift_a_left_const_for_bits(self.asm, term.k, eff);
                if !acc_lo_zero {
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                }
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
            } else if (term_bits & 0x00FF) == 0 {
                let acc_hi_zero = (self.possible_bits(acc_v) & 0xFF00) == 0;
                self.emit_load_hl_from(acc_v);
                let eff = self.emit_load_masked_u8_term_into_a(term);
                emit_shift_a_left_const_for_bits(self.asm, term.k - 8, eff);
                if !acc_hi_zero {
                    emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                }
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            } else {
                self.emit_load_hl_from(acc_v);
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                let _eff = self.emit_load_masked_u8_term_into_a(term);
                emit_u8_shl16_from_a(self.asm, term.k, true);
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        // Fixed-point 16-bit Mul / Div: widen intermediate by `frac_bits`
        if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
            if matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
                if let (Some(&cl), Some(&cr)) =
                    (self.const_vals.get(&lhs), self.const_vals.get(&rhs))
                {
                    let raw = if signed {
                        let p = (cl as i16 as i64) * (cr as i16 as i64);
                        if op == IrBinOp::MulFixedTrunc && p < 0 {
                            -((-p) >> frac_bits)
                        } else {
                            p >> frac_bits
                        }
                    } else {
                        (((cl as u16 as u64) * (cr as u16 as u64)) >> frac_bits) as i64
                    };
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(raw as u16))).unwrap();
                    self.emit_store_dst_hl(dst);
                    return;
                }
                if op == IrBinOp::Mul || !signed {
                    let pow2_side = self
                        .const_vals
                        .get(&rhs)
                        .filter(|&&c| {
                            c == 0
                                || if signed {
                                    let v = c as i16;
                                    v > 0 && (v as u16).is_power_of_two()
                                } else {
                                    (c as u16).is_power_of_two()
                                }
                        })
                        .map(|&c| (lhs, c))
                        .or_else(|| {
                            self.const_vals
                                .get(&lhs)
                                .filter(|&&c| {
                                    c == 0
                                        || if signed {
                                            let v = c as i16;
                                            v > 0 && (v as u16).is_power_of_two()
                                        } else {
                                            (c as u16).is_power_of_two()
                                        }
                                })
                                .map(|&c| (rhs, c))
                        });
                    if let Some((x_val, c)) = pow2_side {
                        if c == 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        } else {
                            let p = (c as u16).trailing_zeros() as u8;
                            self.emit_load_hl_from(x_val);
                            if p < frac_bits {
                                emit_shift16_hl_const(
                                    self.asm,
                                    IrBinOp::Shr,
                                    signed,
                                    frac_bits - p,
                                );
                            } else if p > frac_bits {
                                emit_shift16_hl_const(
                                    self.asm,
                                    IrBinOp::Shl,
                                    signed,
                                    p - frac_bits,
                                );
                            }
                        }
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                    // Fast inline 24-bit shift/add for negative powers of two and two-term
                    // power-of-two fixed-point constants (e.g. -0.5, -1.0, 0.75, 0.875, 1.5).
                    // Preserves exact floor rounding (`>> frac_bits`) across all 65536 inputs.
                    let const_side = self
                        .const_vals
                        .get(&rhs)
                        .map(|&c| (lhs, c))
                        .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)));
                    if let Some((x_val, c)) = const_side {
                        let (neg, mag) = if signed {
                            let v = c as i16;
                            (v < 0, v.unsigned_abs())
                        } else {
                            (false, c as u16)
                        };
                        if mag > 0 {
                            let tz = mag.trailing_zeros() as u8;
                            let odd = mag >> tz;
                            let shift_r = (frac_bits as i16) - (tz as i16);
                            let shift_ok = (-3..=3).contains(&shift_r) || shift_r == 8;
                            if odd == 1 && neg && shift_ok {
                                // Negative power of two: `-(x << sh)` or `(-sext24(x)) >> shift_r`.
                                self.emit_load_hl_from(x_val);
                                if shift_r <= 0 {
                                    let sh = (-shift_r) as u8;
                                    if sh > 0 {
                                        emit_shift16_hl_const(self.asm, IrBinOp::Shl, true, sh);
                                    }
                                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                    emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Rla).unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                    emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::D))
                                        .unwrap();
                                    if shift_r == 8 {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        for _ in 0..shift_r {
                                            (|| -> std::fmt::Result {
                                                emit_inst!(self.asm, Sra, b::r8(Reg8::A))?;
                                                Ok(())
                                            })()
                                            .unwrap();
                                            (|| -> std::fmt::Result {
                                                emit_inst!(self.asm, Rr, b::r8(Reg8::H))?;
                                                Ok(())
                                            })()
                                            .unwrap();
                                            (|| -> std::fmt::Result {
                                                emit_inst!(self.asm, Rr, b::r8(Reg8::L))?;
                                                Ok(())
                                            })()
                                            .unwrap();
                                        }
                                    }
                                }
                                self.emit_store_dst_hl(dst);
                                return;
                            }
                            let two_term = if odd > 1 && (odd - 1).is_power_of_two() {
                                let k = (odd - 1).trailing_zeros() as u8;
                                (1..=3).contains(&k).then_some((k, false))
                            } else if odd > 1 && (odd + 1).is_power_of_two() {
                                let k = (odd + 1).trailing_zeros() as u8;
                                (1..=3).contains(&k).then_some((k, true))
                            } else {
                                None
                            };
                            if let Some((k, is_sub)) = two_term
                                && shift_ok
                            {
                                self.emit_load_hl_from(x_val);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                                if shift_r <= 0 {
                                    // Pure left-shift / integer scaling: low 16 bits do not
                                    // depend on bits 16..23.
                                    for _ in 0..k {
                                        emit_inst!(
                                            self.asm,
                                            Add,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::HL)
                                        )
                                        .unwrap();
                                    }
                                    if is_sub {
                                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(
                                            self.asm,
                                            Sbc,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::DE)
                                        )
                                        .unwrap();
                                    } else {
                                        emit_inst!(
                                            self.asm,
                                            Add,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::DE)
                                        )
                                        .unwrap();
                                    }
                                    if neg {
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                    if shift_r < 0 {
                                        emit_shift16_hl_const(
                                            self.asm,
                                            IrBinOp::Shl,
                                            signed,
                                            (-shift_r) as u8,
                                        );
                                    }
                                } else {
                                    if signed {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Rla).unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                    for _ in 0..k {
                                        emit_inst!(
                                            self.asm,
                                            Add,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::HL)
                                        )
                                        .unwrap();
                                        emit_inst!(self.asm, Rla).unwrap();
                                    }
                                    if is_sub {
                                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(
                                            self.asm,
                                            Sbc,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::DE)
                                        )
                                        .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::C))
                                            .unwrap();
                                    } else {
                                        emit_inst!(
                                            self.asm,
                                            Add,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::DE)
                                        )
                                        .unwrap();
                                        emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::r8(Reg8::C))
                                            .unwrap();
                                    }
                                    if neg {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                        emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::C))
                                            .unwrap();
                                    }
                                    if shift_r == 8 {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        let sr = if signed {
                                            b::build(b::Opcode::Sra, vec![b::r8(Reg8::A)])
                                        } else {
                                            b::build(b::Opcode::Srl, vec![b::r8(Reg8::A)])
                                        };
                                        for _ in 0..shift_r {
                                            (|| -> std::fmt::Result {
                                                self.asm.emit_instruction((sr).clone())?;
                                                Ok(())
                                            })()
                                            .unwrap();
                                            (|| -> std::fmt::Result {
                                                emit_inst!(self.asm, Rr, b::r8(Reg8::H))?;
                                                Ok(())
                                            })()
                                            .unwrap();
                                            (|| -> std::fmt::Result {
                                                emit_inst!(self.asm, Rr, b::r8(Reg8::L))?;
                                                Ok(())
                                            })()
                                            .unwrap();
                                        }
                                    }
                                }
                                self.emit_store_dst_hl(dst);
                                return;
                            }
                        }
                    }
                }
                if frac_bits <= 8 {
                    // Dedicated 24-bit fixed-point multiply: `HL` = lhs, `DE` = rhs
                    // (commutative), returns `HL` = bits 8..23 (exact Q8.8 result),
                    // `E` = bits 0..7.
                    if self.hl_val == Some(lhs) {
                        self.emit_load_de_from(rhs);
                    } else if self.hl_val == Some(rhs) {
                        self.emit_load_de_from(lhs);
                    } else {
                        self.emit_load_hl_from(lhs);
                        self.emit_load_de_from(rhs);
                    }
                    if op == IrBinOp::MulFixedTrunc && signed && frac_bits == 8 {
                        self.runtime_needs.mulfix16_trunc = true;
                        emit_inst!(
                            self.asm,
                            Call,
                            b::symbol("__aun_mulfix_s16_trunc".to_string())
                        )
                        .unwrap();
                    } else {
                        if signed {
                            self.runtime_needs.mulfix16 = true;
                        } else {
                            self.runtime_needs.mulfix16_u16 = true;
                        }
                        let suffix = if signed { "s16" } else { "u16" };
                        emit_inst!(
                            self.asm,
                            Call,
                            b::symbol(format!("__aun_mulfix_{}", suffix))
                        )
                        .unwrap();
                        if frac_bits < 8 {
                            for _ in 0..(8 - frac_bits) {
                                emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                            }
                            if op == IrBinOp::MulFixedTrunc && signed {
                                let done_lbl = self.fresh_label("mulfix_trunc_done");
                                emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jr,
                                    b::symbol("z".to_string()),
                                    b::arg(&done_lbl)
                                )
                                .unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jr,
                                    b::symbol("z".to_string()),
                                    b::arg(&done_lbl)
                                )
                                .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(done_lbl))
                                    .unwrap();
                            }
                        }
                    }
                } else {
                    self.emit_load_hl_from(rhs);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    self.emit_load_de_from(lhs);
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                    if signed {
                        self.runtime_needs.muls16_32 = true;
                        self.runtime_needs.mulu16_32 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_muls16_32".to_string()))
                            .unwrap();
                    } else {
                        self.runtime_needs.mulu16_32 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_mulu16_32".to_string()))
                            .unwrap();
                    }
                    if frac_bits < 16 {
                        for _ in 0..(frac_bits - 8) {
                            if signed {
                                emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                            } else {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                            }
                            emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                    }
                }
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_dst_hl(dst);
                return;
            } else {
                // 16-bit Fixed Div: ((lhs << frac_bits) / rhs) via 32-bit signed/unsigned div.
                self.emit_load_de_from(rhs);
                if signed {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                }
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                self.emit_load_de_from(lhs);
                if signed {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                }
                if frac_bits == 8 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                } else if frac_bits < 8 {
                    let lp = self.fresh_label("fdiv_sh");
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&frac_bits)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                    let rem_sh = frac_bits - 8;
                    if rem_sh > 0 {
                        let lp = self.fresh_label("fdiv_sh");
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&rem_sh)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                            .unwrap();
                        emit_inst!(self.asm, Sla, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                    }
                }
                let helper = if signed {
                    self.runtime_needs.sdiv32 = true;
                    self.runtime_needs.udiv32 = true;
                    "__aun_sdiv32"
                } else {
                    self.runtime_needs.udiv32 = true;
                    "__aun_udiv32"
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_dst_hl(dst);
                return;
            }
        }
        // 16-bit multiplication: constant shift-and-add or general 16x16 loop
        if op == IrBinOp::Mul {
            if let Some(&c) = self.const_vals.get(&rhs) {
                if let Some(&cl) = self.const_vals.get(&lhs) {
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r16(Reg16::HL),
                        b::arg(&((cl as u16).wrapping_mul(c as u16)))
                    )
                    .unwrap();
                } else {
                    self.emit_load_hl_from(lhs);
                    emit_mul_hl_const(c as u16, self.asm);
                }
            } else if let Some(&c) = self.const_vals.get(&lhs) {
                self.emit_load_hl_from(rhs);
                emit_mul_hl_const(c as u16, self.asm);
            } else {
                let lhs_bits = self.possible_bits(lhs);
                let rhs_bits = self.possible_bits(rhs);
                let (wide_v, narrow_v, narrow_bits) = if rhs_bits <= lhs_bits {
                    (lhs, rhs, rhs_bits)
                } else {
                    (rhs, lhs, lhs_bits)
                };
                if narrow_bits == 0 {
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                } else if narrow_bits <= 0x000F {
                    // #584: When one operand fits in 1..=4 bits (0..=1, 0..=3, 0..=7, 0..=15),
                    // emit a compact inline bit-test shift-add (or 4-iteration DJNZ loop for
                    // 4-bit operands under Size) instead of calling 16x16 `__aun_mul16`.
                    let nbits = (16 - narrow_bits.leading_zeros()) as u8;
                    // Load narrow operand's low byte into `A` BEFORE `emit_load_de_from(wide_v)`
                    // (since `emit_load_de_from` never clobbers `A`, avoiding `DE` collision).
                    if self.hl_val == Some(narrow_v) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    } else {
                        self.emit_load_a_from(narrow_v);
                    }
                    self.emit_load_de_from(wide_v);
                    self.clear_hl_tracking();
                    self.last_a_val = None;
                    let use_4bit_loop = nbits == 4
                        && self.program.fn_opt_goal(self.func.id) != aun_ir::OptGoal::Speed
                        && self.func.cycle_budget.is_none();
                    if use_4bit_loop {
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::B.intersects(vr.mask())
                                && !crate::regalloc::RegMask::DE.intersects(vr.mask())
                        });
                        for _ in 0..4 {
                            emit_inst!(self.asm, Rrca).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(4)).unwrap();
                        let lp = self.fresh_label("mul16n_lp");
                        let sk = self.fresh_label("mul16n_sk");
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                            .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(sk.to_string()))
                            .unwrap();
                        emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                    } else {
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::DE.intersects(vr.mask())
                        });
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        if nbits == 1 {
                            let sk = self.fresh_label("mul16n_sk");
                            emit_inst!(self.asm, Rrca).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk))
                                .unwrap();
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            self.asm.emit_item(crate::lir::LirItem::Label(sk)).unwrap();
                        } else {
                            for bit_idx in (1..nbits).rev() {
                                let sk = self.fresh_label("mul16n_sk");
                                emit_inst!(
                                    self.asm,
                                    Bit,
                                    b::imm(u16::from(bit_idx)),
                                    b::r8(Reg8::A)
                                )
                                .unwrap();
                                emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&sk))
                                    .unwrap();
                                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                    .unwrap();
                                self.asm.emit_item(crate::lir::LirItem::Label(sk)).unwrap();
                                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                    .unwrap();
                            }
                            let sk0 = self.fresh_label("mul16n_sk");
                            emit_inst!(self.asm, Rrca).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk0))
                                .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            self.asm.emit_item(crate::lir::LirItem::Label(sk0)).unwrap();
                        }
                    }
                } else if narrow_bits <= 0x00FF && self.use_mul16_helper {
                    // #933: 16x8->16 multiply via compact 13-byte 8-iteration `__aun_mul16x8`
                    // (`DE * A -> HL`, ~340 T vs ~700 T for 16-iteration `__aun_mul16`).
                    if self.hl_val == Some(narrow_v) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    } else {
                        self.emit_load_a_from(narrow_v);
                    }
                    self.emit_load_de_from(wide_v);
                    self.clear_hl_tracking();
                    self.last_a_val = None;
                    self.val_in_reg.retain(|_, &mut vr| {
                        !crate::regalloc::RegMask::B.intersects(vr.mask())
                            && !crate::regalloc::RegMask::DE.intersects(vr.mask())
                    });
                    self.runtime_needs.mul16x8 = true;
                    emit_inst!(self.asm, Call, b::symbol("__aun_mul16x8".to_string())).unwrap();
                } else if self.use_mul16_helper {
                    // #423: outline non-constant 16-bit multiplies (`mul16` / `mul16x8`) to the
                    // shared 19-byte `__aun_mul16` helper under `--opt=size` (3 B/site vs 13–18 B).
                    self.emit_load_de_from(lhs);
                    self.emit_load_hl_from(rhs);
                    self.clear_hl_tracking();
                    self.val_in_reg.retain(|_, &mut vr| {
                        !crate::regalloc::RegMask::BC.intersects(vr.mask())
                            && !crate::regalloc::RegMask::DE.intersects(vr.mask())
                    });
                    self.runtime_needs.mul16 = true;
                    emit_inst!(self.asm, Call, b::symbol("__aun_mul16".to_string())).unwrap();
                } else if self.program.fn_opt_goal(self.func.id) != aun_ir::OptGoal::Speed
                    && self.func.cycle_budget.is_none()
                    && self.runtime_needs.mulu16_32
                {
                    // #423: single-site `--opt=size` multiply when `__aun_mulu16_32` is already linked:
                    // reuse its low-16-bit `DE` result (6 B vs 13–18 B, 0 extra helper bytes).
                    self.emit_load_de_from(lhs);
                    self.emit_load_hl_from(rhs);
                    self.clear_hl_tracking();
                    self.val_in_reg.retain(|_, &mut vr| {
                        !crate::regalloc::RegMask::BC.intersects(vr.mask())
                            && !crate::regalloc::RegMask::DE.intersects(vr.mask())
                    });
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_mulu16_32".to_string())).unwrap();
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                } else if (lhs_bits & 0xFF00) == 0 || (rhs_bits & 0xFF00) == 0 {
                    // #202: 8x8->16 or 16x8->16 wrapping multiply in 8 DJNZ iterations (~380 T vs ~1028 T).
                    let rhs_u8 = (rhs_bits & 0xFF00) == 0;
                    let (wide_v, byte_v) = if rhs_u8 { (lhs, rhs) } else { (rhs, lhs) };
                    let lp = self.fresh_label("mul16x8_lp");
                    let sk = self.fresh_label("mul16x8_sk");
                    self.emit_load_de_from(wide_v);
                    self.emit_load_hl_from(byte_v);
                    self.clear_hl_tracking();
                    self.val_in_reg.retain(|_, &mut vr| {
                        !crate::regalloc::RegMask::BC.intersects(vr.mask())
                            && !crate::regalloc::RegMask::DE.intersects(vr.mask())
                    });
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sk.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                } else {
                    let lp = self.fresh_label("mul16_lp");
                    let sk = self.fresh_label("mul16_sk");
                    self.emit_load_de_from(lhs);
                    self.emit_load_hl_from(rhs);
                    self.clear_hl_tracking();
                    self.val_in_reg.retain(|_, &mut vr| {
                        !crate::regalloc::RegMask::BC.intersects(vr.mask())
                            && !crate::regalloc::RegMask::DE.intersects(vr.mask())
                    });
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(16)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::C)).unwrap();
                    emit_inst!(self.asm, Rl, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sk.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lp)).unwrap();
                }
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        // Compact 16-bit negation: `0 - x` (6 bytes, no DE clobber)
        if op == IrBinOp::Sub
            && mode != ArithMode::Saturating
            && self.const_vals.get(&lhs) == Some(&0)
        {
            if let Some(&c) = self.const_vals.get(&rhs) {
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::HL),
                    b::arg(&((0u16).wrapping_sub(c as u16)))
                )
                .unwrap();
            } else {
                self.emit_load_hl_from(rhs);
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sub, b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        if matches!(op, IrBinOp::Shl | IrBinOp::BitAnd)
            && let Some(&term) = self.fused_u8_shl16.get(&dst)
        {
            self.emit_u8_pack_term_into_hl(term);
            self.emit_store_dst_hl(dst);
            return;
        }
        if matches!(op, IrBinOp::Shl | IrBinOp::Shr) {
            let is_shl = op == IrBinOp::Shl;
            if let Some(&k_raw) = self.const_vals.get(&rhs) {
                let orig_k = k_raw.clamp(0, 16) as u8;
                let can_cse = self.lookup_const_addr_load(lhs).is_none()
                    && !self.const_vals.contains_key(&lhs)
                    && !self.ix_val_loads.contains_key(&lhs);
                let la_opt = if can_cse {
                    self.val_aliases
                        .get(&lhs)
                        .copied()
                        .or_else(|| self.try_val_addr(lhs))
                } else {
                    None
                };
                let (used_cse, src_addr, k) = if let Some(la) = la_opt
                    && let Some(&(prev_k, prev_da)) = self.shift_cse.get(&(la, is_shl, signed))
                    && prev_k < orig_k
                    && orig_k <= 7
                {
                    (true, prev_da, orig_k - prev_k)
                } else {
                    (false, 0, orig_k)
                };
                if used_cse {
                    let src_mem = self.fmt_ram_mem(src_addr);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&src_mem)).unwrap();
                } else {
                    self.emit_load_hl_from(lhs);
                }
                emit_shift16_hl_const(self.asm, op, signed, k);
                self.emit_store_dst_hl(dst);
                if let Some(la) = la_opt
                    && orig_k > 0
                    && orig_k < 8
                    && !self.fa.direct_reg_dsts.contains_key(&dst)
                    && let Some(da) = self.try_val_addr(dst)
                {
                    self.shift_cse.insert((la, is_shl, signed), (orig_k, da));
                }
                return;
            }
            self.emit_load_hl_from(lhs);
            let loop_lbl = self.fresh_label("sh16_lp");
            let done_lbl = self.fresh_label("sh16_dn");
            self.emit_load_a_from(rhs);
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(loop_lbl.to_string()))
                .unwrap();
            match op {
                IrBinOp::Shl => {
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                }
                IrBinOp::Shr if signed => {
                    emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                }
                IrBinOp::Shr => {
                    emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                }
                _ => unreachable!(),
            }
            emit_inst!(self.asm, Djnz, b::arg(&loop_lbl)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                .unwrap();
            self.emit_store_dst_hl(dst);
            return;
        }
        // Fold `(iy + d) + const` into `iy_addrs` with updated displacement.
        if op == IrBinOp::Add
            && mode != ArithMode::Saturating
            && let Some((base_v, c_raw)) = self
                .const_vals
                .get(&rhs)
                .map(|&c| (lhs, c))
                .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
            && let Some(&disp) = self.iy_addrs.get(&base_v)
            && let Some(new_disp) = (disp as i32)
                .checked_add(c_raw as i32)
                .filter(|&d| (0..=125).contains(&d))
        {
            self.iy_addrs.insert(dst, new_disp as i8);
            return;
        }
        // #599: Constant-fold 16-bit `Add`/`Sub` of `const_addrs` / `rom_addrs` / `const_vals`
        // with a compile-time constant (e.g. `addr_of(FIXED_GLOBAL) +% CONST`), avoiding runtime
        // `ld hl, BASE; ld de, OFF; add hl, de` and redundant `__aun_ram` scratch spills.
        if matches!(op, IrBinOp::Add | IrBinOp::Sub) && mode != ArithMode::Saturating {
            let ca_pair = if let Some(&ca) = self.const_addrs.get(&lhs)
                && let Some(&c) = self.const_vals.get(&rhs)
            {
                Some((ca, c))
            } else if op == IrBinOp::Add
                && let Some(&ca) = self.const_addrs.get(&rhs)
                && let Some(&c) = self.const_vals.get(&lhs)
            {
                Some((ca, c))
            } else {
                None
            };
            if let Some(((baddr, is_u), c_raw)) = ca_pair {
                let folded = if op == IrBinOp::Add {
                    baddr.wrapping_add(c_raw as u16)
                } else {
                    baddr.wrapping_sub(c_raw as u16)
                };
                if !is_u || folded >= self.layout.ram_base {
                    self.const_addrs.insert(dst, (folded, is_u));
                    if !is_u {
                        self.const_vals.insert(dst, i64::from(folded));
                    }
                    if !self.fa.direct_reg_dsts.contains_key(&dst)
                        && crate::analysis::is_const_addr_always_folded(
                            self.program,
                            self.func,
                            dst,
                            self.fused_skip_insts,
                        )
                    {
                        return;
                    }
                    let imm = self.fmt_addr_imm(folded, is_u);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&imm)).unwrap();
                    self.emit_store_dst_hl(dst);
                    return;
                }
            }
            if op == IrBinOp::Add {
                let ra_pair = if let Some(ra) = self.rom_addrs.get(&lhs).cloned()
                    && let Some(&c) = self.const_vals.get(&rhs)
                {
                    Some((ra, c))
                } else if let Some(ra) = self.rom_addrs.get(&rhs).cloned()
                    && let Some(&c) = self.const_vals.get(&lhs)
                {
                    Some((ra, c))
                } else {
                    None
                };
                if let Some(((sym, off), c_raw)) = ra_pair
                    && let Ok(delta) = u16::try_from(c_raw)
                    && let Some(new_off) = off.checked_add(delta)
                {
                    self.rom_addrs.insert(dst, (sym.clone(), new_off));
                    if !self.fa.direct_reg_dsts.contains_key(&dst)
                        && crate::analysis::is_const_addr_always_folded(
                            self.program,
                            self.func,
                            dst,
                            self.fused_skip_insts,
                        )
                    {
                        return;
                    }
                    if new_off == 0 {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
                    } else {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::HL),
                            b::offset_arg(b::arg(&sym), b::arg(&new_off), false)
                        )
                        .unwrap();
                    }
                    self.emit_store_dst_hl(dst);
                    return;
                }
            }
            if let (Some(&cl), Some(&cr)) = (self.const_vals.get(&lhs), self.const_vals.get(&rhs)) {
                let res = if op == IrBinOp::Add {
                    (cl as u16).wrapping_add(cr as u16)
                } else {
                    (cl as u16).wrapping_sub(cr as u16)
                };
                self.const_vals.insert(dst, i64::from(res));
                if !self.fa.direct_reg_dsts.contains_key(&dst)
                    && crate::analysis::is_const_addr_always_folded(
                        self.program,
                        self.func,
                        dst,
                        self.fused_skip_insts,
                    )
                {
                    return;
                }
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&res)).unwrap();
                self.emit_store_dst_hl(dst);
                return;
            }
        }
        // Compact 16-bit add/sub by small constant 0..=3 using `inc hl` / `dec hl`
        if matches!(op, IrBinOp::Add | IrBinOp::Sub)
            && mode != ArithMode::Saturating
            && let Some(&c_raw) = self.const_vals.get(&rhs)
            && (0..=3).contains(&c_raw)
        {
            if let Some(&cl) = self.const_vals.get(&lhs) {
                let res = if op == IrBinOp::Add {
                    (cl as u16).wrapping_add(c_raw as u16)
                } else {
                    (cl as u16).wrapping_sub(c_raw as u16)
                };
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&res)).unwrap();
            } else {
                self.emit_load_hl_from(lhs);
                let inst = if op == IrBinOp::Add {
                    b::build(b::Opcode::Inc, vec![b::r16(Reg16::HL)])
                } else {
                    b::build(b::Opcode::Dec, vec![b::r16(Reg16::HL)])
                };
                for _ in 0..c_raw {
                    self.asm.emit_instruction((inst).clone()).unwrap();
                }
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        // #858: Page-aligned 16-bit add (`x +% (hi << 8)`):
        // - When `x`'s high byte has no overlapping 1-bits with `hi` and `hi.count_ones() <= 2`,
        //   emit `set b, h` (preserves A, DE, BC, F; 2..4 B, 8..16 T).
        // - For `hi` in ±1, ±2, emit `inc h` / `dec h` (1..2 B, 4..8 T; preserves A, DE, BC).
        // - Otherwise emit `ld a, h; add a, hi; ld h, a` (4 B, 15 T vs `ld de, imm; add hl, de`
        //   4 B, 21 T, and preserves DE).
        if op == IrBinOp::Add
            && mode != ArithMode::Saturating
            && let Some((var_v, c_raw)) = self
                .const_vals
                .get(&rhs)
                .map(|&c| (lhs, c))
                .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
        {
            let w = c_raw as u16;
            let hi = (w >> 8) as u8;
            if (w & 0x00FF) == 0 && hi != 0 {
                self.emit_load_hl_from(var_v);
                if hi.count_ones() <= 2 && (((self.possible_bits(var_v) >> 8) as u8) & hi) == 0 {
                    for bit in (0u8..8u8).rev() {
                        if (hi & (1u8 << bit)) != 0 {
                            emit_inst!(self.asm, Set, b::imm(u16::from(bit)), b::r8(Reg8::H))
                                .unwrap();
                        }
                    }
                } else if matches!(hi, 1 | 2 | 0xFE | 0xFF) {
                    let (is_inc, reps) = match hi {
                        1 => (true, 1),
                        2 => (true, 2),
                        0xFF => (false, 1),
                        _ => (false, 2),
                    };
                    for _ in 0..reps {
                        if is_inc {
                            emit_inst!(self.asm, Inc, b::r8(Reg8::H)).unwrap();
                        } else {
                            emit_inst!(self.asm, Dec, b::r8(Reg8::H)).unwrap();
                        }
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(u16::from(hi))).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    self.last_a_val = None;
                }
                self.emit_store_dst_hl(dst);
                return;
            }
        }
        // Compact 16-bit bitwise ops with constant mask (avoids `ld de, imm` + redundant high/low byte ops)
        if matches!(op, IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor)
            && let Some((var_v, c_raw)) = self
                .const_vals
                .get(&rhs)
                .map(|&c| (lhs, c))
                .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
        {
            let w = c_raw as u16;
            let lo = (w & 0xFF) as u8;
            let hi = (w >> 8) as u8;
            if let Some(&cl) = self.const_vals.get(&var_v) {
                let lw = cl as u16;
                let res = match op {
                    IrBinOp::BitAnd => lw & w,
                    IrBinOp::BitOr => lw | w,
                    IrBinOp::BitXor => lw ^ w,
                    _ => unreachable!(),
                };
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&res)).unwrap();
            } else {
                self.emit_load_hl_from(var_v);
                match op {
                    IrBinOp::BitAnd => {
                        match lo {
                            0x00 => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
                            }
                            0xFF => {}
                            _ => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, And, b::arg(&lo)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        match hi {
                            0x00 => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                            }
                            0xFF => {}
                            _ => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, And, b::arg(&hi)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            }
                        }
                    }
                    IrBinOp::BitOr => {
                        match lo {
                            0x00 => {}
                            0xFF => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0xFF)).unwrap();
                            }
                            _ => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Or, b::arg(&lo)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        match hi {
                            0x00 => {}
                            0xFF => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0xFF)).unwrap();
                            }
                            _ => {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Or, b::arg(&hi)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            }
                        }
                    }
                    IrBinOp::BitXor => {
                        if lo != 0x00 {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            if lo == 0xFF {
                                emit_inst!(self.asm, Cpl).unwrap();
                            } else {
                                emit_inst!(self.asm, Xor, b::arg(&lo)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        }
                        if hi != 0x00 {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            if hi == 0xFF {
                                emit_inst!(self.asm, Cpl).unwrap();
                            } else {
                                emit_inst!(self.asm, Xor, b::arg(&hi)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        }
                    }
                    _ => unreachable!(),
                }
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        if op == IrBinOp::Add
            && mode != ArithMode::Saturating
            && self.val_in_reg.get(&rhs) == Some(&RegLoc::BC)
        {
            self.emit_load_hl_from(lhs);
            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
            self.emit_store_dst_hl(dst);
            return;
        }
        if op == IrBinOp::Add
            && mode != ArithMode::Saturating
            && self.val_in_reg.get(&lhs) == Some(&RegLoc::BC)
        {
            self.emit_load_hl_from(rhs);
            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
            self.emit_store_dst_hl(dst);
            return;
        }
        if op == IrBinOp::BitOr {
            let l_bits = self.possible_bits(lhs);
            let r_bits = self.possible_bits(rhs);
            if l_bits == 0 {
                self.emit_load_hl_from(rhs);
                self.emit_store_dst_hl(dst);
                return;
            }
            if r_bits == 0 {
                self.emit_load_hl_from(lhs);
                self.emit_store_dst_hl(dst);
                return;
            }
            // Disjoint high-byte + low-byte composition without redundant `or l` / `or h` (#556).
            let disjoint_hi_lo = if (l_bits & 0x00FF) == 0 && (r_bits & 0xFF00) == 0 {
                Some((lhs, rhs))
            } else if (r_bits & 0x00FF) == 0 && (l_bits & 0xFF00) == 0 {
                Some((rhs, lhs))
            } else {
                None
            };
            if let Some((hi_op, lo_op)) = disjoint_hi_lo
                && !self.const_addrs.contains_key(&hi_op)
                && !self.rom_addrs.contains_key(&hi_op)
                && !self.const_addrs.contains_key(&lo_op)
                && !self.rom_addrs.contains_key(&lo_op)
                && self
                    .ix_val_loads
                    .get(&hi_op)
                    .is_none_or(|&(disp, _)| disp <= 126)
            {
                let load_hi = |ctx: &mut Self, v: ValueId| {
                    if let Some(&c) = ctx.const_vals.get(&v) {
                        emit_inst!(
                            ctx.asm,
                            Ld,
                            b::r8(Reg8::H),
                            b::arg(&(((c >> 8) & 0xFF) as u8))
                        )
                        .unwrap();
                    } else if let Some(&src_r) = ctx.val_in_reg.get(&v) {
                        let hi_r = match src_r {
                            RegLoc::BC => Reg8::B,
                            RegLoc::DE => Reg8::D,
                            _ => {
                                ctx.emit_load_hi_byte_a_from(v);
                                emit_inst!(ctx.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                                return;
                            }
                        };
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::H), b::r8(hi_r)).unwrap();
                    } else {
                        ctx.emit_load_hi_byte_a_from(v);
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    }
                };
                let load_lo = |ctx: &mut Self, v: ValueId| {
                    if let Some(&c) = ctx.const_vals.get(&v) {
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::L), b::arg(&((c & 0xFF) as u8)))
                            .unwrap();
                    } else if let Some(&src_r) = ctx.val_in_reg.get(&v) {
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::L), b::arg(&src_r.reg8_name()))
                            .unwrap();
                    } else {
                        ctx.emit_load_a_from(v);
                        emit_inst!(ctx.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    }
                };
                load_hi(self, hi_op);
                load_lo(self, lo_op);
                self.clear_hl_tracking();
                self.emit_store_dst_hl(dst);
                return;
            }
            let half_opt = if (r_bits & 0x00FF) == 0 {
                Some((lhs, rhs, true))
            } else if (r_bits & 0xFF00) == 0 {
                Some((lhs, rhs, false))
            } else if (l_bits & 0x00FF) == 0 {
                Some((rhs, lhs, true))
            } else if (l_bits & 0xFF00) == 0 {
                Some((rhs, lhs, false))
            } else {
                None
            };
            if let Some((hl_op, byte_op, is_lo_zero)) = half_opt
                && !self.const_addrs.contains_key(&byte_op)
                && !self.rom_addrs.contains_key(&byte_op)
            {
                if is_lo_zero {
                    let ix_ok = self
                        .ix_val_loads
                        .get(&byte_op)
                        .is_none_or(|&(disp, _)| disp <= 126);
                    if ix_ok {
                        self.emit_load_hl_from(hl_op);
                        self.emit_load_hi_byte_a_from(byte_op);
                        emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        self.emit_store_dst_hl(dst);
                        return;
                    }
                } else {
                    self.emit_load_hl_from(hl_op);
                    self.emit_load_a_from(byte_op);
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    self.emit_store_dst_hl(dst);
                    return;
                }
            }
        }
        // TODO(#79): for both widths the result is still stored when the value was
        // already saturated. Skipping that store has to keep volatile accesses intact.
        // Unsigned 16-bit ±1 only has to test for the one value that saturates.
        if mode == ArithMode::Saturating && !signed && matches!(op, IrBinOp::Add | IrBinOp::Sub) {
            let is_one = |v| self.const_vals.get(v).is_some_and(|&c| c & 0xFFFF == 1);
            let stepped = if is_one(&rhs) {
                Some(lhs)
            } else if op == IrBinOp::Add && is_one(&lhs) {
                Some(rhs)
            } else {
                None
            };
            if let Some(value) = stepped {
                self.emit_load_hl_from(value);
                let lbl = self.fresh_label("sat16");
                if op == IrBinOp::Add {
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&lbl)).unwrap();
                }
                emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
                self.emit_store_dst_hl(dst);
                return;
            }
        }
        // #206: Signed 16-bit division / remainder by positive power of two (2..=16384).
        if signed
            && frac_bits == 0
            && matches!(op, IrBinOp::Div | IrBinOp::Rem)
            && let Some(&c_raw) = self.const_vals.get(&rhs)
            && (2..=16384).contains(&c_raw)
            && (c_raw as u16).is_power_of_two()
            && self.should_inline_signed_pow2_divrem16()
        {
            let k = (c_raw as u16).trailing_zeros() as u8;
            let bias = (c_raw as u16) - 1;
            self.emit_load_hl_from(lhs);
            self.clear_hl_tracking();
            if op == IrBinOp::Div {
                let non_neg = self.fresh_label("sdivp2");
                emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&non_neg)).unwrap();
                if bias == 1 {
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                } else {
                    self.val_in_reg
                        .retain(|_, &mut vr| !crate::regalloc::RegMask::DE.intersects(vr.mask()));
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bias)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                }
                self.asm
                    .emit_item(crate::lir::LirItem::Label(non_neg))
                    .unwrap();
                emit_shift16_hl_const(self.asm, IrBinOp::Shr, true, k);
            } else {
                // Signed remainder by 2^k preserving dividend sign:
                // let m = n & (2^k - 1); if m == 0 || n >= 0 { m } else { m | !(2^k - 1) }.
                let zero_hi = self.fresh_label("sremp2_pos");
                let done = self.fresh_label("sremp2_done");
                if k <= 7 {
                    let mask_lo = bias as u8;
                    let neg_or = !mask_lo;
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, And, b::arg(&mask_lo)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&zero_hi)).unwrap();
                    emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&zero_hi)).unwrap();
                    emit_inst!(self.asm, Or, b::arg(&neg_or)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0xFF)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(zero_hi))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(done))
                        .unwrap();
                } else if k == 8 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&zero_hi)).unwrap();
                    emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&zero_hi)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0xFF)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(zero_hi))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(done))
                        .unwrap();
                } else {
                    let mask_hi = (bias >> 8) as u8;
                    let neg_or_hi = !mask_hi;
                    self.val_in_reg
                        .retain(|_, &mut vr| !crate::regalloc::RegMask::DE.intersects(vr.mask()));
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, And, b::arg(&mask_hi)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&zero_hi)).unwrap();
                    emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&zero_hi)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Or, b::arg(&neg_or_hi)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(zero_hi))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(done))
                        .unwrap();
                }
            }
            self.emit_store_dst_hl(dst);
            return;
        }
        // For commutative 16-bit Add, keep a dynamic operand (or one already in HL) in HL and load
        // a constant / address immediate directly into DE (`ld de, IMM; add hl, de`, #599).
        let (eff_lhs, eff_rhs) = if op == IrBinOp::Add {
            let is_imm = |v: ValueId| {
                self.const_vals.contains_key(&v)
                    || self.const_addrs.contains_key(&v)
                    || self.rom_addrs.contains_key(&v)
            };
            if (is_imm(lhs) && !is_imm(rhs))
                || (self.hl_val == Some(rhs) && self.hl_val != Some(lhs))
            {
                (rhs, lhs)
            } else {
                (lhs, rhs)
            }
        } else {
            (lhs, rhs)
        };
        self.emit_load_hl_from(eff_lhs);
        self.emit_load_de_from(eff_rhs);
        match (op, mode) {
            (IrBinOp::Add, ArithMode::Saturating) if !signed => {
                let lbl = self.fresh_label("sat16");
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0xFFFF)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Sub, ArithMode::Saturating) if !signed => {
                let lbl = self.fresh_label("sat16");
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x0000)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Add, ArithMode::Saturating) => {
                let lbl = self.fresh_label("sat16");
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Sub, ArithMode::Saturating) => {
                let lbl = self.fresh_label("sat16");
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x7FFF)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0x8000)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Add, _) => {
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            (IrBinOp::Sub, _) => {
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
            }
            (IrBinOp::BitAnd, _) => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, And, b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, And, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
            (IrBinOp::BitOr, _) => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
            (IrBinOp::BitXor, _) => {
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
            }
            (op @ (IrBinOp::Div | IrBinOp::Rem), _)
                if !signed && self.fused_divrem_partner.contains_key(&dst) =>
            {
                let (_, partner_dst) = self.fused_divrem_partner[&dst];
                let (quot_dst, rem_dst) = if op == IrBinOp::Div {
                    (dst, partner_dst)
                } else {
                    (partner_dst, dst)
                };
                self.runtime_needs.udiv16 = true;
                emit_inst!(self.asm, Call, b::symbol("__aun_udivmod16".to_string())).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                // `__aun_udivmod16` returns `BC` = quotient, `HL` = remainder.
                let rem_uses_bc = matches!(
                    self.fa.direct_reg_dsts.get(&rem_dst),
                    Some(RegLoc::BC | RegLoc::B | RegLoc::C)
                );
                if rem_uses_bc {
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                    self.emit_store_dst_hl(quot_dst);
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    self.emit_store_dst_hl(rem_dst);
                } else {
                    self.emit_store_dst_hl(rem_dst);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                    self.emit_store_dst_hl(quot_dst);
                }
                return;
            }
            (IrBinOp::Div, _) => {
                let helper = if signed {
                    self.runtime_needs.sdiv16 = true;
                    "__aun_sdiv16"
                } else {
                    self.runtime_needs.udiv16 = true;
                    "__aun_udiv16"
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
            }
            (IrBinOp::Rem, _) => {
                let helper = if signed {
                    self.runtime_needs.sdiv16 = true;
                    "__aun_srem16"
                } else {
                    self.runtime_needs.udiv16 = true;
                    "__aun_urem16"
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
            }
            other => unreachable!("unhandled 2-byte binop {other:?}"),
        }
        self.emit_store_dst_hl(dst);
    }

    pub(super) fn emit_binop_4(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        // Nonzero-fraction fixed32 Mul/Div are rejected before optimization;
        // these helpers operate on integer raw values only.
        let da = self.val_addr(dst);
        let da_mem = self.fmt_ram_mem(da);
        let da2_mem = self.fmt_ram_mem(da.wrapping_add(2));
        match op {
            IrBinOp::Add => {
                self.emit_load_word32(lhs, false, "hl", false);
                self.emit_load_word32(rhs, false, "de", false);
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                self.emit_load_word32(lhs, true, "hl", false);
                if mode != ArithMode::Saturating
                    && self
                        .const_vals
                        .get(&rhs)
                        .is_some_and(|&c| ((c as u32) >> 16) == 0)
                {
                    let lbl = self.fresh_label("adc0");
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                        .unwrap();
                } else {
                    self.emit_load_word32(rhs, true, "de", false);
                    emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                }
                if mode == ArithMode::Saturating {
                    self.emit_clamp32(op, signed, &da_mem);
                }
                emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
            }
            IrBinOp::Sub => {
                self.emit_load_word32(lhs, false, "hl", false);
                self.emit_load_word32(rhs, false, "de", false);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                self.emit_load_word32(lhs, true, "hl", false);
                if mode != ArithMode::Saturating
                    && self
                        .const_vals
                        .get(&rhs)
                        .is_some_and(|&c| ((c as u32) >> 16) == 0)
                {
                    let lbl = self.fresh_label("sbc0");
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                    emit_inst!(self.asm, Dec, b::r16(Reg16::HL)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                        .unwrap();
                } else {
                    self.emit_load_word32(rhs, true, "de", false);
                    emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                }
                if mode == ArithMode::Saturating {
                    self.emit_clamp32(op, signed, &da_mem);
                }
                emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
            }
            IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                let op_mnem = match op {
                    IrBinOp::BitAnd => b::Opcode::And,
                    IrBinOp::BitOr => b::Opcode::Or,
                    IrBinOp::BitXor => b::Opcode::Xor,
                    _ => unreachable!(),
                };
                for (hi, off) in [(false, 0u16), (true, 2u16)] {
                    self.emit_load_word32(lhs, hi, "hl", false);
                    self.emit_load_word32(rhs, hi, "de", false);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    self.asm
                        .emit_instruction(b::build(op_mnem, vec![b::r8(Reg8::E)]))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    self.asm
                        .emit_instruction(b::build(op_mnem, vec![b::r8(Reg8::D)]))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    let d_off_mem = self.fmt_ram_mem(da.wrapping_add(off));
                    emit_inst!(self.asm, Ld, b::arg(&d_off_mem), b::r16(Reg16::HL)).unwrap();
                }
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                if let Some(&k_raw) = self.const_vals.get(&rhs) {
                    let k = k_raw.max(0);
                    if k == 0 {
                        if let Some(&c) = self.const_vals.get(&lhs) {
                            self.emit_const32_to(da, true, c);
                        } else {
                            self.emit_copy32_from_val(lhs, da, true);
                        }
                    } else if k >= 32 || (op == IrBinOp::Shr && signed && k >= 31) {
                        if op == IrBinOp::Shr && signed {
                            self.emit_load_word32(lhs, true, "hl", false);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            self.emit_store_hlde_to(da, true);
                        } else {
                            self.emit_const32_to(da, true, 0);
                        }
                    } else if op == IrBinOp::Shl && (24..=31).contains(&k) {
                        self.emit_load_word32(lhs, false, "hl", false);
                        if k == 24 {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            for _ in 0..(k - 24) {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
                        self.emit_store_hlde_to(da, true);
                    } else if op == IrBinOp::Shr && (24..=31).contains(&k) {
                        self.emit_load_word32(lhs, true, "hl", false);
                        for _ in 0..(k - 24) {
                            if signed {
                                emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                            } else {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                            }
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::H)).unwrap();
                        if signed {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                        }
                        self.emit_store_hlde_to(da, true);
                    } else if k == 16 {
                        if op == IrBinOp::Shl {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                            self.emit_load_word32(lhs, false, "hl", false);
                            emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                        } else {
                            self.emit_load_word32(lhs, true, "de", false);
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::DE)).unwrap();
                            if signed {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                        }
                    } else if (17..=23).contains(&k) {
                        if op == IrBinOp::Shl {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                            self.emit_load_word32(lhs, false, "hl", false);
                            emit_shift16_hl_const(self.asm, IrBinOp::Shl, false, (k - 16) as u8);
                            emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                        } else {
                            self.emit_load_word32(lhs, true, "hl", false);
                            emit_shift16_hl_const(self.asm, IrBinOp::Shr, signed, (k - 16) as u8);
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                            if signed {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                        }
                    } else if k == 8 {
                        self.emit_load_hlde_from(lhs);
                        if op == IrBinOp::Shl {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                            if signed {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                            }
                        }
                        self.emit_store_hlde_to(da, true);
                    } else if op == IrBinOp::Shl && (9..=11).contains(&k) {
                        self.emit_load_hlde_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                        for _ in 0..(k - 8) {
                            emit_inst!(self.asm, Sla, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                .unwrap();
                        }
                        self.emit_store_hlde_to(da, true);
                    } else if op == IrBinOp::Shl && (12..=15).contains(&k) {
                        let lp = self.fresh_label("sh32_lp");
                        self.emit_load_hlde_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&(k - 8))).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                            .unwrap();
                        emit_inst!(self.asm, Sla, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::B.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    } else if op == IrBinOp::Shr && (9..=10).contains(&k) {
                        self.emit_load_hlde_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                        for _ in 0..(k - 8) {
                            if signed {
                                emit_inst!(self.asm, Sra, b::r8(Reg8::L)).unwrap();
                            } else {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::L)).unwrap();
                            }
                            emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                        }
                        if signed {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        }
                        self.emit_store_hlde_to(da, true);
                    } else if op == IrBinOp::Shr && (11..=15).contains(&k) {
                        let lp = self.fresh_label("sh32_lp");
                        self.emit_load_hlde_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&(k - 8))).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                            .unwrap();
                        if signed {
                            emit_inst!(self.asm, Sra, b::r8(Reg8::L)).unwrap();
                        } else {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::L)).unwrap();
                        }
                        emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                        if signed {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        }
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::B.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    } else if (op == IrBinOp::Shl && k <= 3) || (op == IrBinOp::Shr && k <= 2) {
                        self.emit_load_hlde_from(lhs);
                        for _ in 0..k {
                            if op == IrBinOp::Shl {
                                emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                    .unwrap();
                            } else {
                                if signed {
                                    emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                }
                                emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                            }
                        }
                        self.emit_store_hlde_to(da, true);
                    } else {
                        let lp = self.fresh_label("sh32_lp");
                        self.emit_load_hlde_from(lhs);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                            .unwrap();
                        if op == IrBinOp::Shl {
                            emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                .unwrap();
                        } else {
                            if signed {
                                emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                            } else {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                            }
                            emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                        }
                        emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                        self.val_in_reg.retain(|_, &mut vr| {
                            !crate::regalloc::RegMask::B.intersects(vr.mask())
                        });
                        self.emit_store_hlde_to(da, true);
                    }
                } else {
                    let lp = self.fresh_label("sh32_lp");
                    let dn = self.fresh_label("sh32_dn");
                    self.emit_load_hlde_from(lhs);
                    self.emit_load_a_from(rhs);
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&dn)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                        .unwrap();
                    if op == IrBinOp::Shl {
                        emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Adc, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                    } else {
                        if signed {
                            emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                        } else {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                        }
                        emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                    }
                    emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(dn.to_string()))
                        .unwrap();
                    self.emit_store_hlde_to(da, true);
                }
            }
            IrBinOp::Mul
                if (self.u16_bound_vals.contains(&lhs) && self.u8_bound_vals.contains(&rhs))
                    || (self.u16_bound_vals.contains(&rhs)
                        && self.u8_bound_vals.contains(&lhs)) =>
            {
                let (op16, op8) =
                    if self.u16_bound_vals.contains(&lhs) && self.u8_bound_vals.contains(&rhs) {
                        (lhs, rhs)
                    } else {
                        (rhs, lhs)
                    };
                let op16_src = self.fused_mul16_32_cast.get(&op16).copied();
                let op8_src = self.fused_mul16_32_cast.get(&op8).copied();
                if let Some((src, from_sz)) = op16_src {
                    if from_sz == 1 {
                        self.emit_load_a_from(src);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                    } else {
                        self.emit_load_de_from(src);
                    }
                } else if let Some(&c) = self.const_vals.get(&op16) {
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r16(Reg16::DE),
                        b::arg(&((c as u32 & 0xFFFF) as u16))
                    )
                    .unwrap();
                } else {
                    self.emit_load_de_from(op16);
                }
                if let Some((src, _)) = op8_src {
                    self.emit_load_a_from(src);
                } else if let Some(&c) = self.const_vals.get(&op8) {
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&((c as u32 & 0xFF) as u8))
                    )
                    .unwrap();
                } else {
                    self.emit_load_a_from(op8);
                }
                let lp = self.fresh_label("m16x8_lp");
                let sk = self.fresh_label("m16x8_sk");
                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(8)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Rla).unwrap();
                emit_inst!(self.asm, Sla, b::r8(Reg8::C)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&sk)).unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(sk.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_hlde_to(da, true);
            }
            IrBinOp::Mul
                if !signed
                    && self.u16_bound_vals.contains(&lhs)
                    && self.u16_bound_vals.contains(&rhs) =>
            {
                self.emit_load_mul16_32_operands(lhs, rhs, false);
                self.runtime_needs.mulu16_32 = true;
                emit_inst!(self.asm, Call, b::symbol("__aun_mulu16_32".to_string())).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_hlde_to(da, true);
            }
            IrBinOp::Mul
                if signed
                    && self.i16_bound_vals.contains(&lhs)
                    && self.i16_bound_vals.contains(&rhs) =>
            {
                self.emit_load_mul16_32_operands(lhs, rhs, true);
                self.runtime_needs.mulu16_32 = true;
                self.runtime_needs.muls16_32 = true;
                emit_inst!(self.asm, Call, b::symbol("__aun_muls16_32".to_string())).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_hlde_to(da, true);
            }
            op @ (IrBinOp::Div | IrBinOp::Rem)
                if !signed
                    && (self
                        .const_vals
                        .get(&rhs)
                        .is_some_and(|&c| (1..=255).contains(&c))
                        || (self.u8_bound_vals.contains(&rhs)
                            && !self.const_vals.contains_key(&rhs))) =>
            {
                if let Some(&c) = self.const_vals.get(&rhs) {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::arg(&((c & 0xFF) as u8))).unwrap();
                } else {
                    let rhs_m = self.fmt_val_addr_mem(rhs, 0);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&rhs_m)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                }
                self.emit_load_hlde_from(lhs);
                self.runtime_needs.udiv32_8 = true;
                emit_inst!(self.asm, Call, b::symbol("__aun_udivrem32_8".to_string())).unwrap();
                let emit_store_rem32 = |this: &mut EmitCtx<'_>, addr: u16| {
                    let r0 = this.fmt_ram_mem(addr);
                    let r2 = this.fmt_ram_mem(addr.wrapping_add(2));
                    emit_inst!(this.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(this.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    emit_inst!(this.asm, Ld, b::arg(&r0), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(this.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                    emit_inst!(this.asm, Ld, b::arg(&r2), b::r16(Reg16::HL)).unwrap();
                };
                if let Some(&(_, partner_dst)) = self.fused_divrem_partner.get(&dst) {
                    let partner_addr = self.val_loc(partner_dst);
                    let (quot_addr, rem_addr) = if op == IrBinOp::Div {
                        (da, partner_addr)
                    } else {
                        (partner_addr, da)
                    };
                    self.emit_store_hlde_to(quot_addr, true);
                    emit_store_rem32(self, rem_addr);
                } else if op == IrBinOp::Div {
                    self.emit_store_hlde_to(da, true);
                } else {
                    emit_store_rem32(self, da);
                }
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
            }
            op @ (IrBinOp::Div | IrBinOp::Rem)
                if !signed && self.fused_divrem_partner.contains_key(&dst) =>
            {
                let (_, partner_dst) = self.fused_divrem_partner[&dst];
                self.emit_load_hlde_from(rhs);
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                self.emit_load_hlde_from(lhs);
                self.runtime_needs.udiv32 = true;
                emit_inst!(self.asm, Call, b::symbol("__aun_udivrem32".to_string())).unwrap();
                let partner_addr = self.val_loc(partner_dst);
                let (quot_addr, rem_addr) = if op == IrBinOp::Div {
                    (da, partner_addr)
                } else {
                    (partner_addr, da)
                };
                self.emit_store_hlde_to(quot_addr, true);
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                self.emit_store_hlde_to(rem_addr, true);
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
            }
            IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem => {
                self.emit_load_hlde_from(rhs);
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                self.emit_load_hlde_from(lhs);
                let helper = match (op, signed) {
                    (IrBinOp::Mul, false) if mode == ArithMode::Saturating => {
                        self.runtime_needs.umulsat32 = true;
                        "__aun_umulsat32"
                    }
                    (IrBinOp::Mul, true) if mode == ArithMode::Saturating => {
                        self.runtime_needs.smulsat32 = true;
                        "__aun_smulsat32"
                    }
                    (IrBinOp::Mul, _) => {
                        self.runtime_needs.mul32 = true;
                        "__aun_mul32"
                    }
                    (IrBinOp::Div, false) => {
                        self.runtime_needs.udiv32 = true;
                        "__aun_udiv32"
                    }
                    (IrBinOp::Rem, false) => {
                        self.runtime_needs.udiv32 = true;
                        "__aun_urem32"
                    }
                    (IrBinOp::Div, true) => {
                        self.runtime_needs.sdiv32 = true;
                        "__aun_sdiv32"
                    }
                    (IrBinOp::Rem, true) => {
                        self.runtime_needs.sdiv32 = true;
                        "__aun_srem32"
                    }
                    _ => unreachable!(),
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_hlde_to(da, true);
            }
            other => unreachable!("unhandled 4-byte binop {other:?}"),
        }
    }
}
