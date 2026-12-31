use super::*;

impl<'a> EmitCtx<'a> {
    pub(in crate::codegen) fn emit_binop(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let signed = is_signed_ty(ty);
        let frac_bits = match ty {
            IrType::Fixed { frac_bits, .. } => *frac_bits,
            _ => 0,
        };

        if let Some(&(src_v, is_right)) = self.fused_rot1_u8.get(&dst) {
            self.emit_load_a_from(src_v);
            if is_right {
                emit_inst!(self.asm, Rrca).unwrap();
            } else {
                emit_inst!(self.asm, Rlca).unwrap();
            }
            self.emit_store_dst_a(dst);
            return;
        }

        if op == IrBinOp::Mul && mode == ArithMode::Saturating && self.program.type_size(ty) <= 2 {
            let size = self.program.type_size(ty);
            self.emit_saturating_mul(dst, signed, frac_bits, size, lhs, rhs);
            return;
        }

        let is_cmp = matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        );
        if is_cmp {
            self.emit_binop_cmp(dst, op, ty, signed, lhs, rhs);
            return;
        }

        match self.program.type_size(ty) {
            1 => self.emit_binop_1(dst, op, mode, (signed, frac_bits), lhs, rhs),
            2 => self.emit_binop_2(dst, op, mode, (signed, frac_bits), lhs, rhs),
            4 => self.emit_binop_4(dst, op, mode, signed, lhs, rhs),
            _ => {}
        }
    }

    pub(super) fn emit_binop_cmp(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        if let Some(&(d0, d1, want_diff)) = self.fused_sign_diff_cmp.get(&dst) {
            self.emit_signed_i16_sign_diff_flags(d0, d1);
            self.emit_bool_from_cc(if want_diff { "c" } else { "nc" }, dst);
            return;
        }
        let sz = self.program.type_size(ty);
        // Fast idioms for comparisons against 0 / constants (0 scratch spills, branchless #548!)
        if sz == 1 {
            let zero_target = if self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                Some((lhs, matches!(op, IrBinOp::Eq | IrBinOp::Le)))
            } else if self.const_vals.get(&lhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge)))
            {
                Some((rhs, matches!(op, IrBinOp::Eq | IrBinOp::Ge)))
            } else {
                None
            };
            if let Some((var_v, want_zero)) = zero_target {
                self.emit_load_a_from(var_v);
                if (self.possible_bits(var_v) & !1u16) == 0 {
                    // #572: operand is already proven {0, 1} (`and 0x01`, bool, etc.):
                    // `!= 0` is an identity copy; `== 0` is a 2-byte `xor 0x01`.
                    if want_zero {
                        emit_inst!(self.asm, Xor, b::imm(1)).unwrap();
                    }
                    self.emit_store_dst_a(dst);
                } else {
                    self.emit_a_zero_bool(want_zero, dst);
                }
                return;
            }
        }
        if sz == 2 && signed {
            let zero_cmp = if self.const_vals.get(&rhs) == Some(&0) {
                Some((lhs, op))
            } else if self.const_vals.get(&lhs) == Some(&0) {
                let flipped = match op {
                    IrBinOp::Eq => IrBinOp::Eq,
                    IrBinOp::Ne => IrBinOp::Ne,
                    IrBinOp::Lt => IrBinOp::Gt,
                    IrBinOp::Le => IrBinOp::Ge,
                    IrBinOp::Gt => IrBinOp::Lt,
                    IrBinOp::Ge => IrBinOp::Le,
                    _ => unreachable!(),
                };
                Some((rhs, flipped))
            } else {
                None
            };
            if let Some((var_v, norm_op)) = zero_cmp {
                match norm_op {
                    IrBinOp::Lt | IrBinOp::Ge => {
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        if norm_op == IrBinOp::Ge {
                            emit_inst!(self.asm, Ccf).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Rla).unwrap();
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    IrBinOp::Gt => {
                        let done = self.fresh_label("cmp");
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done))
                            .unwrap();
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(done.to_string()))
                            .unwrap();
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    IrBinOp::Le => {
                        let done = self.fresh_label("cmp");
                        self.emit_load_hl_from(var_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done))
                            .unwrap();
                        emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&done))
                            .unwrap();
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(done.to_string()))
                            .unwrap();
                        self.emit_store_dst_a(dst);
                        return;
                    }
                    _ => {}
                }
            }
            if let Some((var_v, want_lt, h_k)) = self.match_signed_i16_high_byte_cmp(op, lhs, rhs) {
                if h_k == 0 {
                    self.emit_load_hl_from(var_v);
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                    if !want_lt {
                        emit_inst!(self.asm, Ccf).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                    emit_inst!(self.asm, Rla).unwrap();
                    self.emit_store_dst_a(dst);
                } else {
                    self.emit_signed_i16_high_byte_xor_cp(var_v, h_k);
                    self.emit_bool_from_cc(if want_lt { "c" } else { "nc" }, dst);
                }
                return;
            }
        }
        if sz == 2 {
            let zero_target = if self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                Some((lhs, matches!(op, IrBinOp::Eq | IrBinOp::Le)))
            } else if self.const_vals.get(&lhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge)))
            {
                Some((rhs, matches!(op, IrBinOp::Eq | IrBinOp::Ge)))
            } else {
                None
            };
            if let Some((var_v, want_zero)) = zero_target {
                if (self.possible_bits(var_v) & !1u16) == 0 {
                    // #572: 16-bit operand is already proven {0, 1} (e.g., `x & 1u16`):
                    // high byte is 0 and low byte is already normalized 0/1.
                    self.emit_load_lo_byte_a_from(var_v);
                    if want_zero {
                        emit_inst!(self.asm, Xor, b::imm(1)).unwrap();
                    }
                    self.emit_store_dst_a(dst);
                } else {
                    self.emit_or_zero_16_var(var_v);
                    self.emit_a_zero_bool(want_zero, dst);
                }
                return;
            }
        }
        if sz == 2
            && !signed
            && let Some((var_v, want_lt, hi_k)) =
                self.match_unsigned_u16_high_byte_cmp(op, lhs, rhs)
        {
            self.emit_load_high_byte_to_a(var_v);
            if want_lt {
                emit_inst!(self.asm, Cp, b::arg(&hi_k)).unwrap();
                self.emit_bool_from_cc("c", dst);
            } else if hi_k == 1 {
                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                self.emit_bool_from_cc("c", dst);
            } else {
                emit_inst!(self.asm, Cp, b::arg(&hi_k)).unwrap();
                self.emit_bool_from_cc("nc", dst);
            }
            return;
        }
        if sz == 4 {
            if !signed
                && let Some((var_v, want_lt, hi_k)) =
                    self.match_unsigned_u32_high_word_cmp(op, lhs, rhs)
            {
                self.emit_load_word32(var_v, true, "hl", false);
                if hi_k == 1 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                    self.emit_a_zero_bool(want_lt, dst);
                } else {
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&hi_k)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    self.emit_bool_from_cc(if want_lt { "c" } else { "nc" }, dst);
                }
                return;
            }
            let zero_target = if self.const_vals.get(&rhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
            {
                Some((
                    lhs,
                    match op {
                        IrBinOp::Eq | IrBinOp::Le => "z",
                        IrBinOp::Ne | IrBinOp::Gt => "nz",
                        _ => unreachable!(),
                    },
                ))
            } else if self.const_vals.get(&lhs) == Some(&0)
                && (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Lt | IrBinOp::Ge)))
            {
                Some((
                    rhs,
                    match op {
                        IrBinOp::Eq | IrBinOp::Ge => "z",
                        IrBinOp::Ne | IrBinOp::Lt => "nz",
                        _ => unreachable!(),
                    },
                ))
            } else {
                None
            };
            if let Some((var_v, cc)) = zero_target {
                self.emit_load_hlde_from(var_v);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                self.emit_a_zero_bool(cc == "z", dst);
                return;
            }
        }
        if sz == 1
            && !signed
            && matches!(op, IrBinOp::Gt | IrBinOp::Le)
            && let Some(&c_raw) = self.const_vals.get(&rhs)
            && (0..255).contains(&c_raw)
        {
            self.emit_load_a_from(lhs);
            emit_inst!(self.asm, Cp, b::arg(&((c_raw + 1) as u8))).unwrap();
            let cc = if op == IrBinOp::Gt { "nc" } else { "c" };
            self.emit_bool_from_cc(cc, dst);
            return;
        }

        let (a_val, b_val, cc) = match op {
            IrBinOp::Eq => (lhs, rhs, "z"),
            IrBinOp::Ne => (lhs, rhs, "nz"),
            IrBinOp::Lt => (lhs, rhs, "c"),
            IrBinOp::Ge => (lhs, rhs, "nc"),
            IrBinOp::Le => (rhs, lhs, "nc"),
            IrBinOp::Gt => (rhs, lhs, "c"),
            _ => unreachable!(),
        };
        let ordered = !matches!(op, IrBinOp::Eq | IrBinOp::Ne);
        // #860: For commutative 8-bit `==`/`!=`, if `b_val` is in memory while `a_val` is a
        // constant, 8-bit register, or IX-indexed load, swap operands to avoid `ld d, a; sub/cp d`.
        let is_cheap_u8_rhs = |v: ValueId| -> bool {
            self.const_vals.contains_key(&v)
                || self.val_in_reg.get(&v).is_some_and(|r| r.byte_size() == 1)
                || self.ix_val_loads.contains_key(&v)
        };
        let (a_val, b_val) =
            if sz == 1 && !ordered && !is_cheap_u8_rhs(b_val) && is_cheap_u8_rhs(a_val) {
                (b_val, a_val)
            } else {
                (a_val, b_val)
            };
        match sz {
            1 => {
                if !ordered {
                    // Branchless 8-bit `==` / `!=`: `sub rhs` leaves `A == 0` iff equal (#548).
                    if let Some(&c) = self.const_vals.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Sub, b::arg(&((c & 0xFF) as u8))).unwrap();
                    } else if let Some(&reg) = self.val_in_reg.get(&b_val)
                        && reg.byte_size() == 1
                    {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Sub, b::arg(&reg.reg8_name())).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(
                            self.asm,
                            Sub,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                        )
                        .unwrap();
                    } else if !self.cur_bb_in_loop
                        && self.entry_a_val != Some(b_val)
                        && self.lookup_const_addr_load(b_val).is_some()
                        && let b::Arg::Mem(b_imm) = self.fmt_val_mem(b_val)
                    {
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::Arg::Imm(b_imm)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Sub, b::mem(b::r16(Reg16::HL))).unwrap();
                    } else {
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                    }
                    self.emit_a_zero_bool(op == IrBinOp::Eq, dst);
                    return;
                }
                if !signed {
                    if let Some(&c) = self.const_vals.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::arg(&((c & 0xFF) as u8))).unwrap();
                    } else if let Some(&reg) = self.val_in_reg.get(&b_val)
                        && reg.byte_size() == 1
                    {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::arg(&reg.reg8_name())).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(
                            self.asm,
                            Cp,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                        )
                        .unwrap();
                    } else if !self.cur_bb_in_loop
                        && self.entry_a_val != Some(b_val)
                        && self.lookup_const_addr_load(b_val).is_some()
                        && let b::Arg::Mem(b_imm) = self.fmt_val_mem(b_val)
                    {
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::Arg::Imm(b_imm)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                    } else {
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                    }
                } else if let Some(&c) = self.const_vals.get(&b_val) {
                    let cb = (c as u8) ^ 0x80;
                    if let Some(&ca) = self.const_vals.get(&a_val) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                            .unwrap();
                    } else {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    }
                    emit_inst!(self.asm, Cp, b::arg(&cb)).unwrap();
                } else {
                    self.emit_load_a_from(b_val);
                    emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    if let Some(&ca) = self.const_vals.get(&a_val) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((ca as u8) ^ 0x80)))
                            .unwrap();
                    } else {
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Xor, b::imm(0x80)).unwrap();
                    }
                    emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                }
                self.emit_bool_from_cc(cc, dst);
            }
            2 => {
                if signed && ordered {
                    if let Some((var_v, want_gt, h_k)) =
                        self.match_signed_i16_lo0_gt_cmp(op, lhs, rhs)
                    {
                        self.emit_signed_i16_lo0_gt_flags(var_v, h_k);
                        self.emit_bool_from_cc(if want_gt { "c" } else { "nc" }, dst);
                        return;
                    }
                    let use_helper = self.cmp_s16_helper_mode.uses_helper(self.cur_bb_in_loop);
                    let (sa, sb, want_lt) = match op {
                        IrBinOp::Lt => (lhs, rhs, true),
                        IrBinOp::Ge => (lhs, rhs, false),
                        IrBinOp::Gt => (rhs, lhs, true),
                        IrBinOp::Le => (rhs, lhs, false),
                        _ => unreachable!(),
                    };
                    self.emit_load_hl_from(sa);
                    self.emit_load_de_from(sb);
                    if use_helper {
                        self.runtime_needs.cmp_s16 = true;
                        emit_inst!(self.asm, Call, b::symbol("__aun_cmp_s16".to_string())).unwrap();
                        let cc = if want_lt { "c" } else { "nc" };
                        self.emit_bool_from_cc(cc, dst);
                    } else {
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        self.emit_signed_lt_bool(want_lt, dst);
                    }
                } else {
                    self.emit_load_hl_from(a_val);
                    self.emit_load_de_from(b_val);
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    self.emit_bool_from_cc(cc, dst);
                }
            }
            4 => {
                self.emit_cmp32_flags(a_val, b_val, signed, ordered);
                self.emit_bool_from_cc(cc, dst);
            }
            _ => {}
        }
    }

    pub(super) fn emit_binop_1(
        &mut self,
        dst: ValueId,
        op: IrBinOp,
        mode: ArithMode,
        (signed, frac_bits): (bool, u8),
        lhs: ValueId,
        rhs: ValueId,
    ) {
        if op == IrBinOp::BitXor
            && let Some(&(d0, d1, want_diff)) = self.fused_sign_diff_cmp.get(&dst)
        {
            self.emit_signed_i16_sign_diff_flags(d0, d1);
            self.emit_bool_from_cc(if want_diff { "c" } else { "nc" }, dst);
            return;
        }
        if op == IrBinOp::RotL
            && let Some(&k) = self.const_vals.get(&rhs)
        {
            self.emit_rotl8_const(dst, lhs, k);
            return;
        }
        if matches!(op, IrBinOp::Shl | IrBinOp::Shr | IrBinOp::RotL) {
            if let Some(&k_raw) = self.const_vals.get(&rhs) {
                let k = k_raw.clamp(0, 8) as u8;
                if let Some(&cl) = self.const_vals.get(&lhs) {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&((cl & 0xFF) as u8))).unwrap();
                } else {
                    self.emit_load_a_from(lhs);
                }
                match (op, k) {
                    (_, 0) => {}
                    (IrBinOp::Shl, 8) => {
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    }
                    (IrBinOp::Shr, 8) if !signed => {
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    }
                    (IrBinOp::Shr, 8) => {
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    }
                    (IrBinOp::Shl, 1..=7) => {
                        let lhs_bits = self.possible_bits(lhs) & 0x00FF;
                        emit_shift_a_left_const_for_bits(self.asm, k, lhs_bits);
                    }
                    (IrBinOp::Shr, 2..=3) if !signed => {
                        // #590: `rrca` x k + `and (0xFF >> k)` is faster for k=2 (4 B / 15 T vs
                        // 4 B / 16 T) and both smaller and faster for k=3 (5 B / 19 T vs
                        // 6 B / 24 T), also avoiding Size-mode 6 B micro-outlining.
                        for _ in 0..k {
                            emit_inst!(self.asm, Rrca).unwrap();
                        }
                        if (self.possible_bits(lhs) & ((1u16 << k) - 1)) != 0 {
                            emit_inst!(self.asm, And, b::arg(&(0xFFu8 >> k))).unwrap();
                        }
                    }
                    (IrBinOp::Shr, 1..=3) => {
                        for _ in 0..k {
                            if signed {
                                emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                            }
                        }
                    }
                    (IrBinOp::Shr, 4..=7) if !signed => {
                        for _ in 0..(8 - k) {
                            emit_inst!(self.asm, Rlca).unwrap();
                        }
                        if (self.possible_bits(lhs) & ((1u16 << k) - 1)) != 0 {
                            emit_inst!(self.asm, And, b::arg(&(0xFFu8 >> k))).unwrap();
                        }
                    }
                    _ => {
                        let loop_lbl = self.fresh_label("sh_lp");
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(loop_lbl.to_string()))
                            .unwrap();
                        match op {
                            IrBinOp::Shl => {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            }
                            IrBinOp::Shr if signed => (|| -> std::fmt::Result {
                                emit_inst!(self.asm, Sra, b::r8(Reg8::A))?;
                                Ok(())
                            })()
                            .unwrap(),
                            IrBinOp::Shr => {
                                emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                            }
                            _ => unreachable!(),
                        }
                        emit_inst!(self.asm, Djnz, b::arg(&loop_lbl)).unwrap();
                    }
                }
                self.emit_store_dst_a(dst);
                return;
            }
            if self.const_vals.get(&lhs).is_some_and(|&c| (c & 0xFF) == 0) {
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.emit_store_dst_a(dst);
                return;
            }
            let loop_lbl = self.fresh_label("sh_lp");
            let done_lbl = self.fresh_label("sh_dn");
            if self.val_in_reg.get(&lhs) == Some(&RegLoc::B) {
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::E)).unwrap();
            } else {
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::A)).unwrap();
                self.emit_load_a_from(lhs);
            }
            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(loop_lbl.to_string()))
                .unwrap();
            match op {
                IrBinOp::Shl => {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                }
                IrBinOp::RotL => {
                    emit_inst!(self.asm, Rlca).unwrap();
                }
                IrBinOp::Shr if signed => {
                    emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                }
                IrBinOp::Shr => {
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                }
                _ => unreachable!(),
            }
            emit_inst!(self.asm, Djnz, b::arg(&loop_lbl)).unwrap();
            self.asm
                .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                .unwrap();
            self.emit_store_dst_a(dst);
            return;
        }
        // Fast 8-bit `C - x` (including `0 - x` -> `neg`) (non-saturating)
        if mode != ArithMode::Saturating
            && op == IrBinOp::Sub
            && let Some(&cl_raw) = self.const_vals.get(&lhs)
        {
            let cl = (cl_raw & 0xFF) as u8;
            if let Some(&cr) = self.const_vals.get(&rhs) {
                let b = cl.wrapping_sub((cr & 0xFF) as u8);
                if b == 0 {
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                }
            } else if cl == 0 {
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Neg).unwrap();
            } else {
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&cl)).unwrap();
                emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
            }
            self.emit_store_dst_a(dst);
            return;
        }
        // Fast 8-bit saturating Add / Sub with constant, B/C register, or `(ix + d)` RHS (#67-2)
        if mode == ArithMode::Saturating && matches!(op, IrBinOp::Add | IrBinOp::Sub) {
            // For commutative unsigned/signed saturating Add, normalize constant to RHS.
            let (s_lhs, s_rhs) = if op == IrBinOp::Add
                && self.const_vals.contains_key(&lhs)
                && !self.const_vals.contains_key(&rhs)
            {
                (rhs, lhs)
            } else {
                (lhs, rhs)
            };
            let direct_rhs: Option<b::Arg> = if let Some(&c_raw) = self.const_vals.get(&s_rhs) {
                let c = (c_raw & 0xFF) as u8;
                if c == 0 {
                    self.emit_load_a_from(s_lhs);
                    self.emit_store_dst_a(dst);
                    return;
                }
                Some(b::imm(c.into()))
            } else if let Some(&reg) = self.val_in_reg.get(&s_rhs)
                && reg.byte_size() == 1
            {
                Some(b::arg(reg.reg8_name()))
            } else if let Some(&(disp, _)) = self.ix_val_loads.get(&s_rhs) {
                Some(b::index(crate::lir::IndexReg::IX, i16::from(disp)))
            } else {
                None
            };
            // Unsigned ±1 needs no branch: the carry of the step folds it back.
            if !signed && self.const_vals.get(&s_rhs).is_some_and(|&c| c & 0xFF == 1) {
                self.emit_load_a_from(s_lhs);
                if op == IrBinOp::Add {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(0x01)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::imm(0x00)).unwrap();
                } else {
                    emit_inst!(self.asm, Sub, b::imm(0x01)).unwrap();
                    emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0x00)).unwrap();
                }
                self.emit_store_dst_a(dst);
                return;
            }
            if let Some(rhs_op) = direct_rhs {
                self.emit_load_a_from(s_lhs);
                let lbl = self.fresh_label("sat");
                match op {
                    IrBinOp::Add => {
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&rhs_op)).unwrap();
                    }
                    IrBinOp::Sub => {
                        emit_inst!(self.asm, Sub, b::arg(&rhs_op)).unwrap();
                    }
                    _ => unreachable!(),
                }
                if !signed {
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                    if op == IrBinOp::Add {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                    } else {
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
                    emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x80)).unwrap();
                }
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
                self.emit_store_dst_a(dst);
                return;
            }
        }
        // Fast 8-bit immediate arithmetic/bitwise when `rhs` is a constant (non-saturating)
        if mode != ArithMode::Saturating
            && let Some(&c_raw) = self.const_vals.get(&rhs)
            && matches!(
                op,
                IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
            )
        {
            let c = (c_raw & 0xFF) as u8;
            self.emit_load_a_from(lhs);
            match (op, c) {
                (IrBinOp::Add, 0)
                | (IrBinOp::Sub, 0)
                | (IrBinOp::BitOr, 0)
                | (IrBinOp::BitXor, 0) => {}
                (IrBinOp::Add, 1) => {
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::Add, 2) => {
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::Add, _) => {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&c)).unwrap();
                }
                (IrBinOp::Sub, 1) => {
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::Sub, 2) => {
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::Sub, _) => {
                    emit_inst!(self.asm, Sub, b::arg(&c)).unwrap();
                }
                (IrBinOp::BitAnd, 0) => {
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                }
                (IrBinOp::BitAnd, 0xFF) => {}
                (IrBinOp::BitAnd, _) => {
                    emit_inst!(self.asm, And, b::arg(&c)).unwrap();
                }
                (IrBinOp::BitOr, 0xFF) => {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                }
                (IrBinOp::BitOr, _) => {
                    emit_inst!(self.asm, Or, b::arg(&c)).unwrap();
                }
                (IrBinOp::BitXor, 0xFF) => {
                    emit_inst!(self.asm, Cpl).unwrap();
                }
                (IrBinOp::BitXor, _) => {
                    emit_inst!(self.asm, Xor, b::arg(&c)).unwrap();
                }
                _ => unreachable!(),
            }
            self.emit_store_dst_a(dst);
            return;
        }
        // Direct `B`/`C` or `(ix + d)` RHS for 8-bit non-saturating ALU ops (0 scratch!)
        if mode != ArithMode::Saturating
            && matches!(
                op,
                IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
            )
        {
            if let Some(&reg) = self.val_in_reg.get(&rhs)
                && reg.byte_size() == 1
            {
                let r = reg.reg8_name();
                self.emit_load_a_from(lhs);
                match op {
                    IrBinOp::Add => {
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&r)).unwrap();
                    }
                    IrBinOp::Sub => {
                        emit_inst!(self.asm, Sub, b::arg(&r)).unwrap();
                    }
                    IrBinOp::BitAnd => {
                        emit_inst!(self.asm, And, b::arg(&r)).unwrap();
                    }
                    IrBinOp::BitOr => {
                        emit_inst!(self.asm, Or, b::arg(&r)).unwrap();
                    }
                    IrBinOp::BitXor => {
                        emit_inst!(self.asm, Xor, b::arg(&r)).unwrap();
                    }
                    _ => unreachable!(),
                }
                self.emit_store_dst_a(dst);
                return;
            }
            if let Some(&(rdisp, _)) = self.ix_val_loads.get(&rhs) {
                self.emit_load_a_from(lhs);
                match op {
                    IrBinOp::Add => {
                        emit_inst!(
                            self.asm,
                            Add,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                        )
                        .unwrap();
                    }
                    IrBinOp::Sub => {
                        emit_inst!(
                            self.asm,
                            Sub,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                        )
                        .unwrap();
                    }
                    IrBinOp::BitAnd => {
                        emit_inst!(
                            self.asm,
                            And,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                        )
                        .unwrap();
                    }
                    IrBinOp::BitOr => {
                        emit_inst!(
                            self.asm,
                            Or,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                        )
                        .unwrap();
                    }
                    IrBinOp::BitXor => {
                        emit_inst!(
                            self.asm,
                            Xor,
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                        )
                        .unwrap();
                    }
                    _ => unreachable!(),
                }
                self.emit_store_dst_a(dst);
                return;
            }
        }
        // Fixed-point 8-bit Mul / Div require intermediate widening by `frac_bits`
        if frac_bits > 0 && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div) {
            if matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
                if let (Some(&cl), Some(&cr)) =
                    (self.const_vals.get(&lhs), self.const_vals.get(&rhs))
                {
                    let raw = if signed {
                        let p = (cl as i8 as i32) * (cr as i8 as i32);
                        if op == IrBinOp::MulFixedTrunc && p < 0 {
                            -((-p) >> frac_bits)
                        } else {
                            p >> frac_bits
                        }
                    } else {
                        (((cl as u8 as u32) * (cr as u8 as u32)) >> frac_bits) as i32
                    };
                    let b = raw as u8;
                    if b == 0 {
                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                    }
                    self.emit_store_dst_a(dst);
                    return;
                }
                if op == IrBinOp::Mul || !signed {
                    let pow2_side = self
                        .const_vals
                        .get(&rhs)
                        .filter(|&&c| {
                            c == 0
                                || if signed {
                                    let v = c as i8;
                                    v > 0 && (v as u8).is_power_of_two()
                                } else {
                                    (c as u8).is_power_of_two()
                                }
                        })
                        .map(|&c| (lhs, c))
                        .or_else(|| {
                            self.const_vals
                                .get(&lhs)
                                .filter(|&&c| {
                                    c == 0
                                        || if signed {
                                            let v = c as i8;
                                            v > 0 && (v as u8).is_power_of_two()
                                        } else {
                                            (c as u8).is_power_of_two()
                                        }
                                })
                                .map(|&c| (rhs, c))
                        });
                    if let Some((x_val, c)) = pow2_side {
                        if c == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            let p = (c as u8).trailing_zeros() as u8;
                            self.emit_load_a_from(x_val);
                            if p < frac_bits {
                                for _ in 0..(frac_bits - p) {
                                    if signed {
                                        emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                                    } else {
                                        emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                                    }
                                }
                            } else if p > frac_bits {
                                emit_shift_a_left_const(self.asm, p - frac_bits);
                            }
                        }
                        self.emit_store_dst_a(dst);
                        return;
                    }
                }
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                if signed {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                }
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                self.emit_load_a_from(lhs);
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                if signed {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                }
                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                if signed {
                    self.runtime_needs.muls16_32 = true;
                    self.runtime_needs.mulu16_32 = true;
                    emit_inst!(self.asm, Call, b::symbol("__aun_muls16_32".to_string())).unwrap();
                } else {
                    self.runtime_needs.mulu16_32 = true;
                    emit_inst!(self.asm, Call, b::symbol("__aun_mulu16_32".to_string())).unwrap();
                }
                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                if op == IrBinOp::MulFixedTrunc && signed {
                    let pos_lbl = self.fresh_label("fm8_trunc_pos");
                    let bias = (1u16 << frac_bits) - 1;
                    emit_inst!(self.asm, Bit, b::imm(7), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&pos_lbl)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bias)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(pos_lbl))
                        .unwrap();
                }
                emit_shift16_hl_const(self.asm, IrBinOp::Shr, signed, frac_bits);
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_dst_a(dst);
                return;
            } else {
                // 8-bit Fixed Div: ((lhs << frac_bits) / rhs) via 16-bit signed/unsigned div.
                self.emit_load_a_from(rhs);
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                if signed {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                }
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                self.emit_load_a_from(lhs);
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                if signed {
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                }
                emit_shift16_hl_const(self.asm, IrBinOp::Shl, false, frac_bits);
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                let helper = if signed {
                    self.runtime_needs.sdiv16 = true;
                    "__aun_sdiv16"
                } else {
                    self.runtime_needs.udiv16 = true;
                    "__aun_udiv16"
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
                self.emit_store_dst_a(dst);
                return;
            }
        }
        // Fast 8-bit constant multiply via inline shift-add (0 B clobber!)
        if op == IrBinOp::Mul
            && let Some((x_val, c_raw)) = self
                .const_vals
                .get(&rhs)
                .map(|&c| (lhs, c))
                .or_else(|| self.const_vals.get(&lhs).map(|&c| (rhs, c)))
        {
            let k = (c_raw & 0xFF) as u8;
            match k {
                0 => {
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                }
                1 => self.emit_load_a_from(x_val),
                0xFF => {
                    self.emit_load_a_from(x_val);
                    emit_inst!(self.asm, Neg).unwrap();
                }
                0x80 => {
                    self.emit_load_a_from(x_val);
                    emit_inst!(self.asm, Rrca).unwrap();
                    emit_inst!(self.asm, And, b::imm(0x80)).unwrap();
                }
                _ if k.is_power_of_two() => {
                    self.emit_load_a_from(x_val);
                    for _ in 0..k.trailing_zeros() {
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    }
                }
                _ => {
                    self.emit_load_a_from(x_val);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                    let top_bit = 7 - k.leading_zeros() as usize;
                    for bit in (0..top_bit).rev() {
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        if (k & (1u8 << bit)) != 0 {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        }
                    }
                }
            }
            self.emit_store_dst_a(dst);
            return;
        }
        let rhs_reg = if matches!(op, IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem) {
            "e"
        } else {
            "d"
        };
        self.emit_load_a_from(rhs);
        emit_inst!(self.asm, Ld, b::arg(&rhs_reg), b::r8(Reg8::A)).unwrap();
        self.emit_load_a_from(lhs);
        match (op, mode) {
            (IrBinOp::Add, ArithMode::Saturating) if !signed => {
                let lbl = self.fresh_label("sat");
                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Sub, ArithMode::Saturating) if !signed => {
                let lbl = self.fresh_label("sat");
                emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Add, ArithMode::Saturating) => {
                let lbl = self.fresh_label("sat");
                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x80)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Sub, ArithMode::Saturating) => {
                let lbl = self.fresh_label("sat");
                emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("po".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x7F)).unwrap();
                emit_inst!(self.asm, Jp, b::symbol("m".to_string()), b::arg(&lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0x80)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                    .unwrap();
            }
            (IrBinOp::Add, _) => {
                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
            }
            (IrBinOp::Sub, _) => {
                emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
            }
            (IrBinOp::BitAnd, _) => {
                emit_inst!(self.asm, And, b::r8(Reg8::D)).unwrap();
            }
            (IrBinOp::BitOr, _) => {
                emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
            }
            (IrBinOp::BitXor, _) => {
                emit_inst!(self.asm, Xor, b::r8(Reg8::D)).unwrap();
            }
            (IrBinOp::Mul, _) => {
                self.runtime_needs.mul8 = true;
                emit_inst!(self.asm, Call, b::symbol("__aun_mul8".to_string())).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::B.intersects(vr.mask()));
            }
            (IrBinOp::Div, _) => {
                let helper = if signed {
                    self.runtime_needs.sdiv8 = true;
                    "__aun_sdiv8"
                } else {
                    self.runtime_needs.udiv8 = true;
                    "__aun_udiv8"
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
            }
            (IrBinOp::Rem, _) => {
                let helper = if signed {
                    self.runtime_needs.sdiv8 = true;
                    "__aun_srem8"
                } else {
                    self.runtime_needs.udiv8 = true;
                    "__aun_urem8"
                };
                emit_inst!(self.asm, Call, b::arg(&helper)).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !crate::regalloc::RegMask::BC.intersects(vr.mask()));
            }
            other => unreachable!("unhandled 1-byte binop {other:?}"),
        }
        self.emit_store_dst_a(dst);
    }
}

/// Returns whether `inst` uses `v` exclusively in truthy-only contexts (`== 0`/`!= 0`, stores
/// into `valid_slots`, or arguments at interprocedurally proven `truthy_only_params` positions).
fn is_truthy_inst_use(
    inst: &IrInst,
    v: ValueId,
    valid_slots: &std::collections::HashSet<SlotId>,
    zero_vals: &std::collections::HashSet<ValueId>,
    truthy_only_params: &std::collections::HashSet<(u32, usize)>,
) -> bool {
    match inst {
        IrInst::StoreLocal { slot, val, .. } if *val == v => valid_slots.contains(slot),
        IrInst::BinOp {
            op: IrBinOp::Eq | IrBinOp::Ne,
            lhs,
            rhs,
            ..
        } => (*lhs == v && zero_vals.contains(rhs)) || (*rhs == v && zero_vals.contains(lhs)),
        IrInst::Call { func, args, .. } => args
            .iter()
            .enumerate()
            .all(|(ai, &a)| a != v || truthy_only_params.contains(&(*func, ai))),
        _ => false,
    }
}

fn is_truthy_term_use(term: &Terminator, v: ValueId) -> bool {
    matches!(term, Terminator::Branch { cond, .. } if *cond == v)
}

/// Computes the maximal subset of `initial_slots` in `func` whose loaded values are only ever
/// consumed in truthy-only contexts (under the current `truthy_only_params` set) (#572, #969).
pub(crate) fn shrink_truthy_only_slots(
    func: &IrFunction,
    initial_slots: std::collections::HashSet<SlotId>,
    truthy_only_params: &std::collections::HashSet<(u32, usize)>,
) -> std::collections::HashSet<SlotId> {
    use std::collections::{HashMap, HashSet};

    if initial_slots.is_empty() {
        return initial_slots;
    }
    let mut zero_vals: HashSet<ValueId> = HashSet::new();
    let mut slot_loads: HashMap<ValueId, SlotId> = HashMap::new();
    let mut val_inst_uses: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    let mut val_term_uses: HashMap<ValueId, Vec<usize>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val: 0, .. }
                | IrInst::ConstBool {
                    dst, val: false, ..
                } => {
                    zero_vals.insert(*dst);
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    slot_loads.insert(*dst, *slot);
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                val_inst_uses.entry(v).or_default().push((bi, ii));
            });
        }
        match &bb.term {
            Terminator::Branch { cond, .. } => {
                val_term_uses.entry(*cond).or_default().push(bi);
            }
            Terminator::Return(Some(v)) => {
                val_term_uses.entry(*v).or_default().push(bi);
            }
            Terminator::Switch(sw) => {
                val_term_uses.entry(sw.discr).or_default().push(bi);
            }
            _ => {}
        }
    }

    let mut valid_slots = initial_slots;
    loop {
        let mut removed = false;
        for (&lv, &slot) in &slot_loads {
            if !valid_slots.contains(&slot) {
                continue;
            }
            let iuses = val_inst_uses.get(&lv);
            let tuses = val_term_uses.get(&lv);
            let bad = iuses.is_some_and(|list| {
                list.iter().any(|&(bi, ii)| {
                    !is_truthy_inst_use(
                        &func.blocks[bi].insts[ii],
                        lv,
                        &valid_slots,
                        &zero_vals,
                        truthy_only_params,
                    )
                })
            }) || tuses.is_some_and(|list| {
                list.iter()
                    .any(|&bi| !is_truthy_term_use(&func.blocks[bi].term, lv))
            });
            if bad {
                valid_slots.remove(&slot);
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
    valid_slots
}

/// Identifies comparison-produced `bool` SSA values whose uses only observe truthiness
/// (`0` vs non-zero: `Terminator::Branch`, `== 0`/`!= 0`, stores into non-escaping
/// local `bool` slots that are likewise truthy-only, or arguments to interprocedurally
/// proven private WPO truthy-only `bool` parameters) (#572, #969).
pub(in crate::codegen) fn compute_truthy_only_bools(
    func: &IrFunction,
    truthy_only_params: &std::collections::HashSet<(u32, usize)>,
) -> std::collections::HashSet<ValueId> {
    use std::collections::{HashMap, HashSet};

    let mut addr_taken_slots: HashSet<SlotId> = HashSet::new();
    let mut zero_vals: HashSet<ValueId> = HashSet::new();
    let mut cmp_dsts: Vec<ValueId> = Vec::new();
    let mut val_inst_uses: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    let mut val_term_uses: HashMap<ValueId, Vec<usize>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    addr_taken_slots.insert(*slot);
                }
                IrInst::ConstInt { dst, val: 0, .. }
                | IrInst::ConstBool {
                    dst, val: false, ..
                } => {
                    zero_vals.insert(*dst);
                }
                IrInst::BinOp {
                    dst,
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                } => {
                    cmp_dsts.push(*dst);
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                val_inst_uses.entry(v).or_default().push((bi, ii));
            });
        }
        match &bb.term {
            Terminator::Branch { cond, .. } => {
                val_term_uses.entry(*cond).or_default().push(bi);
            }
            Terminator::Return(Some(v)) => {
                val_term_uses.entry(*v).or_default().push(bi);
            }
            Terminator::Switch(sw) => {
                val_term_uses.entry(sw.discr).or_default().push(bi);
            }
            _ => {}
        }
    }

    let initial_slots: HashSet<SlotId> = func
        .locals
        .iter()
        .enumerate()
        .filter(|&(idx, l)| {
            idx >= func.param_count && l.ty == IrType::Bool && !addr_taken_slots.contains(&l.id)
        })
        .map(|(_, l)| l.id)
        .collect();
    let valid_slots = shrink_truthy_only_slots(func, initial_slots, truthy_only_params);

    let all_uses_truthy = |v: ValueId| -> bool {
        let iuses = val_inst_uses.get(&v);
        let tuses = val_term_uses.get(&v);
        let has_any = iuses.is_some_and(|u| !u.is_empty()) || tuses.is_some_and(|u| !u.is_empty());
        if !has_any {
            return false;
        }
        if let Some(list) = iuses {
            for &(bi, ii) in list {
                if !is_truthy_inst_use(
                    &func.blocks[bi].insts[ii],
                    v,
                    &valid_slots,
                    &zero_vals,
                    truthy_only_params,
                ) {
                    return false;
                }
            }
        }
        if let Some(list) = tuses {
            for &bi in list {
                if !is_truthy_term_use(&func.blocks[bi].term, v) {
                    return false;
                }
            }
        }
        true
    };

    let mut out = HashSet::new();
    for v in cmp_dsts {
        if all_uses_truthy(v) {
            out.insert(v);
        }
    }
    out
}
