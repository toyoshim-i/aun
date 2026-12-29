//! Branch-compare and `DJNZ` countdown-latch fusion for MIR -> VMIR lowering.

use super::*;

impl<'a> IselCtx<'a> {
    pub(super) fn detect_fused_branch_cmp(&self, bb: &BasicBlock) -> Option<FusedBranchCmp> {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            return None;
        };
        if self.use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            return None;
        }
        // Only fuse if the compare is the last non-const instruction before the terminator
        // (so no intervening instruction overwrites Z80 flags!).
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op:
                        op @ (IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge),
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *dst == cond => {
                    // Detect `(x & (1 << k)) != 0` / `== 0` (and unsigned `> 0` / `<= 0`) -> `bit k, r`.
                    let mut bit_and_idx = None;
                    let mut bit_test = None;
                    if matches!(ty, IrType::Int(IntType::U8 | IntType::I8)) {
                        let zero_test = match op {
                            IrBinOp::Ne if self.const_u8_in_bb(bb, *rhs) == Some(0) => {
                                Some((*lhs, Cond::NZ))
                            }
                            IrBinOp::Eq if self.const_u8_in_bb(bb, *rhs) == Some(0) => {
                                Some((*lhs, Cond::Z))
                            }
                            IrBinOp::Gt
                                if !is_signed_int(ty)
                                    && self.const_u8_in_bb(bb, *rhs) == Some(0) =>
                            {
                                Some((*lhs, Cond::NZ))
                            }
                            IrBinOp::Le
                                if !is_signed_int(ty)
                                    && self.const_u8_in_bb(bb, *rhs) == Some(0) =>
                            {
                                Some((*lhs, Cond::Z))
                            }
                            _ => None,
                        };
                        if let Some((and_v, bcond)) = zero_test
                            && self.use_counts.get(&and_v).copied().unwrap_or(0) == 1
                        {
                            for (ai, ainst) in bb.insts[..ii].iter().enumerate().rev() {
                                if let IrInst::BinOp {
                                    dst: ad,
                                    op: IrBinOp::BitAnd,
                                    ty: IrType::Int(IntType::U8 | IntType::I8),
                                    lhs: al,
                                    rhs: ar,
                                    ..
                                } = ainst
                                    && *ad == and_v
                                {
                                    let mask_hit = match (
                                        self.const_u8_in_bb(bb, *al),
                                        self.const_u8_in_bb(bb, *ar),
                                    ) {
                                        (_, Some(m)) if m.is_power_of_two() => {
                                            Some((*al, m.trailing_zeros() as u8))
                                        }
                                        (Some(m), _) if m.is_power_of_two() => {
                                            Some((*ar, m.trailing_zeros() as u8))
                                        }
                                        _ => None,
                                    };
                                    if let Some((xval, bit)) = mask_hit {
                                        bit_and_idx = Some(ai);
                                        bit_test = Some((xval, bit, bcond));
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    return Some(FusedBranchCmp {
                        cmp_idx: ii,
                        bit_and_idx,
                        bit_test,
                        then_bb,
                        else_bb,
                    });
                }
                _ => return None,
            }
        }
        None
    }

    /// Detects the canonical `u8` countdown loop latch (`cnt = cnt - 1; branch(cnt != 0)`),
    /// returning the instructions to fuse directly into `VmirTerm::Djnz`.
    pub(super) fn detect_fused_djnz(&self, bb: &BasicBlock) -> Option<FusedDjnz> {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            return None;
        };
        if self.use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            return None;
        }
        // Scan backward from end of block: Cmp -> StoreLocal -> BinOp(Sub 1 / Add -1) -> LoadLocal.
        let n = bb.insts.len();
        if n < 4 {
            return None;
        }
        let cmp_idx = n - 1;
        let IrInst::BinOp {
            dst: cmp_dst,
            op: cmp_op,
            ty: cmp_ty,
            lhs: cmp_lhs,
            rhs: cmp_rhs,
            ..
        } = &bb.insts[cmp_idx]
        else {
            return None;
        };
        if *cmp_dst != cond || !matches!(cmp_ty, IrType::Int(IntType::U8)) {
            return None;
        }
        let is_zero = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(0)))
                || bb
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::ConstInt { dst, val: 0, .. } if *dst == vid))
        };
        let (cmp_val, target_bb, fallthrough_bb) = match cmp_op {
            IrBinOp::Ne if is_zero(*cmp_rhs) => (*cmp_lhs, then_bb, else_bb),
            IrBinOp::Gt if is_zero(*cmp_rhs) => (*cmp_lhs, then_bb, else_bb),
            IrBinOp::Eq if is_zero(*cmp_rhs) => (*cmp_lhs, else_bb, then_bb),
            _ => return None,
        };
        // Accept either direct `dec_val` in `Cmp` OR an immediate reload `cmp_val = LoadLocal(slot)`
        // right after `StoreLocal(slot, dec_val)`.
        let mut search_end = cmp_idx;
        let mut reload_idx: Option<usize> = None;
        let mut expected_slot: Option<SlotId> = None;
        let mut dec_val = cmp_val;
        for ii in (0..cmp_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::LoadLocal { dst, slot, ty }
                    if *dst == cmp_val
                        && matches!(ty, IrType::Int(IntType::U8))
                        && self.use_counts.get(&cmp_val).copied().unwrap_or(0) == 1
                        && self.slot_vreg.contains_key(slot)
                        && !self.slot_frame.contains_key(slot) =>
                {
                    reload_idx = Some(ii);
                    expected_slot = Some(*slot);
                    search_end = ii;
                    break;
                }
                _ => break,
            }
        }
        // Find StoreLocal of `dec_val` right before `search_end` (skipping ConstInt).
        let mut store_idx = None;
        for ii in (0..search_end).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::StoreLocal { slot, val, ty }
                    if matches!(ty, IrType::Int(IntType::U8))
                        && self.slot_vreg.contains_key(slot)
                        && !self.slot_frame.contains_key(slot)
                        && match expected_slot {
                            Some(es) => *slot == es,
                            None => *val == dec_val,
                        } =>
                {
                    dec_val = *val;
                    store_idx = Some((ii, *slot));
                    break;
                }
                _ => return None,
            }
        }
        let (store_idx, slot) = store_idx?;
        let expected_dec_uses = if reload_idx.is_some() { 1 } else { 2 };
        if self.use_counts.get(&dec_val).copied().unwrap_or(0) != expected_dec_uses {
            return None;
        }
        // Find Sub(load_val, 1) or Add(load_val, 255 / -1) right before `store_idx`.
        let mut dec_idx = None;
        let is_one = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(1)))
                || bb
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::ConstInt { dst, val: 1, .. } if *dst == vid))
        };
        let is_neg_one = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(255)))
                || bb.insts.iter().any(|i| {
                    matches!(i, IrInst::ConstInt { dst, val, .. } if *dst == vid && (*val == -1 || *val == 255))
                })
        };
        for ii in (0..store_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    lhs,
                    rhs,
                    ..
                } if *dst == dec_val && *mode != ArithMode::Saturating => {
                    if (*op == IrBinOp::Sub && is_one(*rhs))
                        || (*op == IrBinOp::Add && is_neg_one(*rhs))
                    {
                        dec_idx = Some((ii, *lhs));
                    }
                    break;
                }
                _ => return None,
            }
        }
        let (dec_idx, load_val) = dec_idx?;
        if self.use_counts.get(&load_val).copied().unwrap_or(0) != 1 {
            return None;
        }
        let mut load_idx = None;
        for ii in (0..dec_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::LoadLocal { dst, slot: ls, .. } if *dst == load_val && *ls == slot => {
                    load_idx = Some(ii);
                    break;
                }
                _ => return None,
            }
        }
        let load_idx = load_idx?;
        let mut skip_insts = vec![load_idx, dec_idx, store_idx, cmp_idx];
        if let Some(ri) = reload_idx {
            skip_insts.push(ri);
        }
        Some(FusedDjnz {
            slot,
            target_bb,
            fallthrough_bb,
            skip_insts,
        })
    }

    pub(super) fn emit_fused_branch_cmp(
        &mut self,
        cmp_inst: &IrInst,
        then_bb: BlockId,
        else_bb: BlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let IrInst::BinOp {
            op,
            ref ty,
            lhs,
            rhs,
            ..
        } = *cmp_inst
        else {
            return None;
        };
        let v_then = self.bb_map[&then_bb];
        let v_else = self.bb_map[&else_bb];
        if is_scalar_32(self.program, ty) {
            return self.emit_fused_branch_cmp_32(
                op,
                is_signed_int(ty),
                lhs,
                rhs,
                v_then,
                v_else,
                insts,
            );
        }
        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);

        match w {
            VRegWidth::W8 => {
                // Fast signed zero-sign tests: `x < 0` / `x >= 0` -> `bit 7, r` (2B, 8T, no A!).
                if signed
                    && matches!(op, IrBinOp::Lt | IrBinOp::Ge)
                    && matches!(self.vals.get(&rhs), Some(ValBinding::Const8(0)))
                {
                    let vx = self.materialize_vreg(lhs, insts)?;
                    insts.push(VmirInst::Bit {
                        bit: 7,
                        target: VOp8::VReg(vx),
                    });
                    let cond = if op == IrBinOp::Lt { Cond::NZ } else { Cond::Z };
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }
                // Signed 8-bit ordered comparison: `(a ^ 0x80) <u (b ^ 0x80)`.
                if signed && !matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                    let (a_val, b_val, cond) = match op {
                        IrBinOp::Lt => (lhs, rhs, Cond::C),
                        IrBinOp::Ge => (lhs, rhs, Cond::NC),
                        IrBinOp::Gt => (rhs, lhs, Cond::C),
                        IrBinOp::Le => (rhs, lhs, Cond::NC),
                        _ => unreachable!(),
                    };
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
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Cp,
                        dst: None,
                        lhs: ax,
                        rhs: b_op,
                    });
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }
                // Fast zero-test: `x == 0`, `x != 0`, and unsigned `x > 0`, `x <= 0` -> `or a` (1B, 4T).
                if (matches!(op, IrBinOp::Eq | IrBinOp::Ne)
                    || (!signed && matches!(op, IrBinOp::Gt | IrBinOp::Le)))
                    && matches!(self.vals.get(&rhs), Some(ValBinding::Const8(0)))
                {
                    let a = self.materialize_acc8(lhs, insts)?;
                    insts.push(VmirInst::Alu8 {
                        op: AluOp8::Or,
                        dst: None,
                        lhs: a,
                        rhs: VOp8::VReg(a),
                    });
                    let cond = match op {
                        IrBinOp::Eq | IrBinOp::Le => Cond::Z,
                        IrBinOp::Ne | IrBinOp::Gt => Cond::NZ,
                        _ => unreachable!(),
                    };
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }
                let (a_val, b_val, cond) = match op {
                    IrBinOp::Eq => (lhs, rhs, Cond::Z),
                    IrBinOp::Ne => (lhs, rhs, Cond::NZ),
                    IrBinOp::Lt => (lhs, rhs, Cond::C),
                    IrBinOp::Ge => (lhs, rhs, Cond::NC),
                    IrBinOp::Gt => (rhs, lhs, Cond::C),
                    IrBinOp::Le => (rhs, lhs, Cond::NC),
                    _ => return None,
                };
                let a = self.materialize_acc8(a_val, insts)?;
                let b = self.materialize_vop8(b_val)?;
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a,
                    rhs: b,
                });
                Some(VmirTerm::CondJump {
                    cond,
                    then_bb: v_then,
                    else_bb: v_else,
                })
            }
            VRegWidth::W16 => {
                if signed && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
                    // Fast-path sign-bit test vs 0 (`bit 7, hi`: 2B, 8T, no A!):
                    // `x < 0` / `0 > x` -> bit 7 set (`NZ`); `x >= 0` / `0 <= x` -> bit 7 clear (`Z`).
                    let zero_sign = match op {
                        IrBinOp::Lt
                            if matches!(self.vals.get(&rhs), Some(ValBinding::Const16(0))) =>
                        {
                            Some((lhs, Cond::NZ))
                        }
                        IrBinOp::Ge
                            if matches!(self.vals.get(&rhs), Some(ValBinding::Const16(0))) =>
                        {
                            Some((lhs, Cond::Z))
                        }
                        IrBinOp::Gt
                            if matches!(self.vals.get(&lhs), Some(ValBinding::Const16(0))) =>
                        {
                            Some((rhs, Cond::NZ))
                        }
                        IrBinOp::Le
                            if matches!(self.vals.get(&lhs), Some(ValBinding::Const16(0))) =>
                        {
                            Some((rhs, Cond::Z))
                        }
                        _ => None,
                    };
                    if let Some((x_val, cond)) = zero_sign {
                        let vx = self.materialize_vreg(x_val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src: vx });
                        insts.push(VmirInst::Bit {
                            bit: 7,
                            target: VOp8::VReg(hi),
                        });
                        return Some(VmirTerm::CondJump {
                            cond,
                            then_bb: v_then,
                            else_bb: v_else,
                        });
                    }

                    // 256B-aligned high-byte signed 16-bit constant compare (`7B, 25-30T`, no `sbc hl, de`):
                    //   x <  (hi<<8)       <=> (x_hi ^ 0x80) <u (hi ^ 0x80)   (C)
                    //   x >= (hi<<8)       <=> (x_hi ^ 0x80) >=u (hi ^ 0x80)  (NC)
                    //   x <= (hi<<8 | 0xFF)<=> x < ((hi+1)<<8)                (C)
                    //   x >  (hi<<8 | 0xFF)<=> x >= ((hi+1)<<8)               (NC)
                    let aligned_hi = {
                        let normalized = match (self.vals.get(&lhs), self.vals.get(&rhs)) {
                            (_, Some(ValBinding::Const16(k))) => Some((lhs, op, *k as i16)),
                            (Some(ValBinding::Const16(k)), _) => {
                                let flipped = match op {
                                    IrBinOp::Lt => IrBinOp::Gt,
                                    IrBinOp::Le => IrBinOp::Ge,
                                    IrBinOp::Gt => IrBinOp::Lt,
                                    IrBinOp::Ge => IrBinOp::Le,
                                    _ => unreachable!(),
                                };
                                Some((rhs, flipped, *k as i16))
                            }
                            _ => None,
                        };
                        normalized.and_then(|(x_val, x_op, k)| {
                            let (bound, want_lt) = match x_op {
                                IrBinOp::Lt => (k, true),
                                IrBinOp::Ge => (k, false),
                                IrBinOp::Le => match k.checked_add(1) {
                                    Some(b) => (b, true),
                                    None => return Some((x_val, None, true)),
                                },
                                IrBinOp::Gt => match k.checked_add(1) {
                                    Some(b) => (b, false),
                                    None => return Some((x_val, None, false)),
                                },
                                _ => unreachable!(),
                            };
                            if bound == i16::MIN {
                                Some((x_val, None, !want_lt))
                            } else if (bound as u16 & 0xFF) == 0 {
                                Some((x_val, Some(((bound as u16) >> 8) as u8 ^ 0x80), want_lt))
                            } else {
                                None
                            }
                        })
                    };
                    if let Some((x_val, biased_hi_opt, want_lt)) = aligned_hi {
                        let Some(biased_hi) = biased_hi_opt else {
                            return Some(VmirTerm::Jump(if want_lt { v_then } else { v_else }));
                        };
                        let vx = self.materialize_vreg(x_val, insts)?;
                        let hi = self.vmir.new_vreg(RegClass::Gpr8);
                        let lo = self.vmir.new_vreg(RegClass::Gpr8);
                        insts.push(VmirInst::PairSplit { hi, lo, src: vx });
                        let a0 = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Mov8 { dst: a0, src: hi });
                        let a1 = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Alu8 {
                            op: AluOp8::Xor,
                            dst: Some(a1),
                            lhs: a0,
                            rhs: VOp8::Imm(0x80),
                        });
                        insts.push(VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a1,
                            rhs: VOp8::Imm(biased_hi),
                        });
                        return Some(VmirTerm::CondJump {
                            cond: if want_lt { Cond::C } else { Cond::NC },
                            then_bb: v_then,
                            else_bb: v_else,
                        });
                    }

                    // General signed 16-bit ordered compare via bias `x ^ 0x8000` -> unsigned `<u`:
                    //   a <  b  <=> (a ^ 0x8000) <u (b ^ 0x8000)   (C)
                    //   a >= b  <=> !((a ^ 0x8000) <u (b ^ 0x8000)) (NC)
                    //   a >  b  <=> (b ^ 0x8000) <u (a ^ 0x8000)   (C)
                    //   a <= b  <=> !((b ^ 0x8000) <u (a ^ 0x8000)) (NC)
                    let (a_val, b_val, cond) = match op {
                        IrBinOp::Lt => (lhs, rhs, Cond::C),
                        IrBinOp::Ge => (lhs, rhs, Cond::NC),
                        IrBinOp::Gt => (rhs, lhs, Cond::C),
                        IrBinOp::Le => (rhs, lhs, Cond::NC),
                        _ => unreachable!(),
                    };
                    let lhs_biased = self.bias_signed16(a_val, insts)?;
                    let rhs_biased = self.bias_signed16(b_val, insts)?;
                    let hl = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::Mov16 {
                        dst: hl,
                        src: lhs_biased,
                    });
                    let de = self.vmir.new_vreg(RegClass::BcDe16);
                    insts.push(VmirInst::Mov16 {
                        dst: de,
                        src: rhs_biased,
                    });
                    let tmp_hl = self.vmir.new_vreg(RegClass::Hl16);
                    insts.push(VmirInst::ClearCarry);
                    insts.push(VmirInst::SbcHl {
                        dst: tmp_hl,
                        lhs: hl,
                        rhs: de,
                    });
                    return Some(VmirTerm::CondJump {
                        cond,
                        then_bb: v_then,
                        else_bb: v_else,
                    });
                }

                let (a_val, b_val, cond) = match op {
                    IrBinOp::Eq => (lhs, rhs, Cond::Z),
                    IrBinOp::Ne => (lhs, rhs, Cond::NZ),
                    IrBinOp::Lt => (lhs, rhs, Cond::C),
                    IrBinOp::Ge => (lhs, rhs, Cond::NC),
                    IrBinOp::Gt => (rhs, lhs, Cond::C),
                    IrBinOp::Le => (rhs, lhs, Cond::NC),
                    _ => return None,
                };
                let vl = self.materialize_vreg(a_val, insts)?;
                let vr = self.materialize_vreg(b_val, insts)?;
                let dst = self.vmir.new_vreg(RegClass::Hl16);
                insts.push(VmirInst::ClearCarry);
                insts.push(VmirInst::SbcHl {
                    dst,
                    lhs: vl,
                    rhs: vr,
                });
                Some(VmirTerm::CondJump {
                    cond,
                    then_bb: v_then,
                    else_bb: v_else,
                })
            }
        }
    }

    fn bias_signed16(&mut self, vid: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        if let Some(ValBinding::Const16(k)) = self.vals.get(&vid) {
            let biased = *k ^ 0x8000;
            let dst = self.vmir.new_vreg(RegClass::Any16);
            insts.push(VmirInst::Const16 {
                dst,
                val: SymExpr::Addr(biased),
            });
            return Some(dst);
        }
        let v = self.materialize_vreg(vid, insts)?;
        let hi = self.vmir.new_vreg(RegClass::Gpr8);
        let lo = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::PairSplit { hi, lo, src: v });
        let a = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Mov8 { dst: a, src: hi });
        let a2 = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Xor,
            dst: Some(a2),
            lhs: a,
            rhs: VOp8::Imm(0x80),
        });
        let hi2 = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::Mov8 { dst: hi2, src: a2 });
        let biased = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin {
            dst: biased,
            hi: hi2,
            lo,
        });
        Some(biased)
    }

    pub(super) fn lower_switch(
        &mut self,
        sw: &SwitchTerm,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let default_vbb = self.bb_map[&sw.default_bb];
        if sw.cases.is_empty() {
            return Some(VmirTerm::Jump(default_vbb));
        }
        if is_scalar_32(self.program, &sw.ty) {
            return self.lower_switch_32(sw, insts);
        }
        let w = is_scalar_1_or_2(self.program, &sw.ty)?;

        match w {
            VRegWidth::W8 => {
                let discr_v = self.materialize_vreg(sw.discr, insts)?;
                let n = sw.cases.len();
                let mut next_ids = Vec::with_capacity(n);
                for i in 0..n {
                    if i + 1 < n {
                        next_ids.push(self.alloc_vbid());
                    } else {
                        next_ids.push(default_vbb);
                    }
                }
                let mut first_term = None;
                for (i, &(val, tgt)) in sw.cases.iter().enumerate() {
                    let tgt_vbb = self.bb_map[&tgt];
                    let else_vbb = next_ids[i];
                    let a = self.vmir.new_vreg(RegClass::Acc8);
                    let cmp_insts = vec![
                        VmirInst::Mov8 {
                            dst: a,
                            src: discr_v,
                        },
                        VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a,
                            rhs: VOp8::Imm(val as u8),
                        },
                    ];
                    let term = VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: tgt_vbb,
                        else_bb: else_vbb,
                    };
                    if i == 0 {
                        insts.extend(cmp_insts);
                        first_term = Some(term);
                    } else {
                        self.extra_blocks.push(VmirBlock {
                            id: next_ids[i - 1],
                            label: None,
                            insts: cmp_insts,
                            term,
                        });
                    }
                }
                first_term
            }
            VRegWidth::W16 => {
                let discr_v = self.materialize_vreg(sw.discr, insts)?;
                let hi = self.vmir.new_vreg(RegClass::Gpr8);
                let lo = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::PairSplit {
                    hi,
                    lo,
                    src: discr_v,
                });
                let n = sw.cases.len();
                let mut next_ids = Vec::with_capacity(n);
                for i in 0..n {
                    if i + 1 < n {
                        next_ids.push(self.alloc_vbid());
                    } else {
                        next_ids.push(default_vbb);
                    }
                }
                let mut first_term = None;
                for (i, &(val, tgt)) in sw.cases.iter().enumerate() {
                    let tgt_vbb = self.bb_map[&tgt];
                    let else_vbb = next_ids[i];
                    let hi_vbb = self.alloc_vbid();
                    let w16 = val as u16;
                    let a_lo = self.vmir.new_vreg(RegClass::Acc8);
                    let lo_insts = vec![
                        VmirInst::Mov8 { dst: a_lo, src: lo },
                        VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a_lo,
                            rhs: VOp8::Imm((w16 & 0xFF) as u8),
                        },
                    ];
                    let lo_term = VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: hi_vbb,
                        else_bb: else_vbb,
                    };
                    let a_hi = self.vmir.new_vreg(RegClass::Acc8);
                    let hi_insts = vec![
                        VmirInst::Mov8 { dst: a_hi, src: hi },
                        VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a_hi,
                            rhs: VOp8::Imm((w16 >> 8) as u8),
                        },
                    ];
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
    }
}

pub(super) struct FusedBranchCmp {
    pub(super) cmp_idx: usize,
    pub(super) bit_and_idx: Option<usize>,
    pub(super) bit_test: Option<(ValueId, u8, Cond)>,
    pub(super) then_bb: BlockId,
    pub(super) else_bb: BlockId,
}

pub(super) struct FusedDjnz {
    pub(super) slot: SlotId,
    pub(super) target_bb: BlockId,
    pub(super) fallthrough_bb: BlockId,
    pub(super) skip_insts: Vec<usize>,
}
