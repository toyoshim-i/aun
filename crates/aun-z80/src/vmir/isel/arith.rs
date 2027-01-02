//! Binary arithmetic, materialized comparison, and unary operator lowering for MIR -> VMIR.

use super::*;
use std::cell::Cell;

pub(super) const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
pub(super) const R_E: PhysLoc = PhysLoc::Reg8(PhysReg8::E);
pub(super) const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
pub(super) const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
pub(super) const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);

#[derive(Copy, Clone)]
pub(super) struct BinArgs {
    pub(super) dst: ValueId,
    pub(super) op: IrBinOp,
    pub(super) w: VRegWidth,
    pub(super) signed: bool,
    pub(super) frac_bits: u8,
    pub(super) lhs: ValueId,
    pub(super) rhs: ValueId,
}

impl<'a> IselCtx<'a> {
    pub(super) fn const_val(&self, vid: ValueId, w: VRegWidth) -> Option<u16> {
        match (w, self.vals.get(&vid)) {
            (VRegWidth::W8, Some(ValBinding::Const8(b))) => Some(u16::from(*b)),
            (VRegWidth::W16, Some(ValBinding::Const16(v))) => Some(*v),
            (VRegWidth::W16, Some(ValBinding::GlobalAddr(gid, off))) => {
                let g = self.program.globals.get(*gid as usize)?;
                if g.is_extern {
                    return None;
                }
                let fa = g.fixed_addr?;
                Some((fa as u16).wrapping_add(*off as u16))
            }
            _ => None,
        }
    }

    fn fold_global_addr_offset(
        &self,
        lhs: ValueId,
        rhs_k: u16,
        is_sub: bool,
    ) -> Option<ValBinding> {
        let &ValBinding::GlobalAddr(gid, off) = self.vals.get(&lhs)? else {
            return None;
        };
        let g = self.program.globals.get(gid as usize)?;
        if !g.is_extern
            && let Some(fa) = g.fixed_addr
        {
            let base = (fa as u16).wrapping_add(off as u16);
            let folded = if is_sub {
                base.wrapping_sub(rhs_k)
            } else {
                base.wrapping_add(rhs_k)
            };
            return Some(ValBinding::Const16(folded));
        }
        let new_off = if is_sub {
            off.checked_sub(rhs_k as i16)?
        } else {
            off.checked_add(rhs_k as i16)?
        };
        if (g.in_rom || g.is_extern) && new_off < 0 {
            return None;
        }
        Some(ValBinding::GlobalAddr(gid, new_off))
    }

    pub(super) fn const_binding(w: VRegWidth, v: u16) -> ValBinding {
        match w {
            VRegWidth::W8 => ValBinding::Const8(v as u8),
            VRegWidth::W16 => ValBinding::Const16(v),
        }
    }

    fn cur_mir_bb_idx(&self) -> usize {
        self.cur_mir_bb_idx
    }

    fn mir_def_inst(&self, vid: ValueId, budget: &Cell<usize>) -> Option<&'a IrInst> {
        let cur = self.cur_mir_bb_idx();
        let scan = |bi: usize| -> Option<&'a IrInst> {
            for inst in self.func.blocks.get(bi)?.insts.iter().rev() {
                let rem = budget.get();
                if rem == 0 {
                    return None;
                }
                budget.set(rem - 1);
                if inst.dst() == Some(vid) {
                    return Some(inst);
                }
            }
            None
        };
        scan(cur)
            .or_else(|| (cur != 0).then(|| scan(0)).flatten())
            .or_else(|| {
                (1..self.func.blocks.len())
                    .rev()
                    .find_map(|bi| (bi != cur && budget.get() > 0).then(|| scan(bi)).flatten())
            })
    }

    pub(super) fn possible_bits(&self, vid: ValueId) -> u16 {
        self.possible_bits_inner(vid, 4, &Cell::new(256))
    }

    fn possible_bits_inner(&self, vid: ValueId, depth: u8, budget: &Cell<usize>) -> u16 {
        match self.vals.get(&vid) {
            Some(ValBinding::Const8(b)) => return u16::from(*b),
            Some(ValBinding::Const16(w)) => return *w,
            _ => {}
        }
        let wmask = if self.val_width.get(&vid) == Some(&VRegWidth::W8) {
            0x00FF
        } else {
            0xFFFF
        };
        if depth == 0 || budget.get() == 0 {
            return wmask;
        }
        let Some(inst) = self.mir_def_inst(vid, budget) else {
            return wmask;
        };
        let get_c = |v| match self.vals.get(&v) {
            Some(ValBinding::Const8(b)) => Some(i64::from(*b)),
            Some(ValBinding::Const16(w)) => Some(i64::from(*w)),
            Some(ValBinding::Const32(c)) => Some(i64::from(*c)),
            _ => None,
        };
        let get_slot = |slot: SlotId, ty: &IrType| {
            let mut mask = aun_ir::known_bits::type_possible_mask(self.program, ty)?;
            if let Some((lo, hi)) = self.func.local_range(slot)
                && lo >= 0
                && hi <= 0xFFFF
            {
                mask &= aun_ir::known_bits::mask_up_to(hi as u16);
            }
            if mask > 0x000F
                && !self.slot_frame.contains_key(&slot)
                && (slot as usize) >= self.func.param_count
                && self.func.blocks.len() <= 16
                && budget.get() > 0
            {
                let (mut acc, mut any, mut ok) = (0u16, false, true);
                'b: for bb in &self.func.blocks {
                    for si in &bb.insts {
                        let rem = budget.get();
                        if rem == 0 {
                            ok = false;
                            break 'b;
                        }
                        budget.set(rem - 1);
                        if let IrInst::StoreLocal { slot: s, val, .. } = si
                            && *s == slot
                        {
                            any = true;
                            acc |= self.possible_bits_inner(*val, depth - 1, budget);
                        }
                    }
                }
                if ok && any {
                    mask &= acc;
                }
            }
            Some(mask)
        };
        aun_ir::known_bits::eval_inst_possible_bits(
            self.program,
            inst,
            &self.u8_bounded32,
            get_c,
            |v| self.possible_bits_inner(v, depth - 1, budget),
            get_slot,
        )
        .unwrap_or(wmask)
            & wmask
    }

    pub(super) fn is_low_byte_only(&self, dst: ValueId) -> bool {
        self.use_counts.get(&dst).copied() == Some(1)
            && self
                .func
                .blocks
                .get(self.cur_mir_bb_idx())
                .is_some_and(|bb| {
                    bb.insts.iter().take(256).any(|inst| {
                        matches!(
                            inst,
                            IrInst::Cast {
                                val,
                                from_ty: IrType::Int(IntType::U16 | IntType::I16),
                                to_ty: IrType::Int(IntType::U8 | IntType::I8),
                                ..
                            } if *val == dst
                        )
                    })
                })
    }

    pub(super) fn alu_op_of(op: IrBinOp) -> AluOp8 {
        match op {
            IrBinOp::Add => AluOp8::Add,
            IrBinOp::Sub => AluOp8::Sub,
            IrBinOp::BitAnd => AluOp8::And,
            IrBinOp::BitOr => AluOp8::Or,
            IrBinOp::BitXor => AluOp8::Xor,
            _ => unreachable!(),
        }
    }

    pub(super) fn alloc_vbids<const N: usize>(&mut self) -> [VBlockId; N] {
        std::array::from_fn(|_| self.alloc_vbid())
    }

    pub(super) fn emit_alu8_flags(op: AluOp8, lhs: VReg, rhs: VOp8, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Alu8 {
            op,
            dst: None,
            lhs,
            rhs,
        });
    }

    pub(super) fn emit_alu8_in(op: AluOp8, a: VReg, rhs: VOp8, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Alu8 {
            op,
            dst: Some(a),
            lhs: a,
            rhs,
        });
    }

    pub(super) fn emit_bit(bit: u8, reg: VReg, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Bit {
            bit,
            target: VOp8::VReg(reg),
        });
    }

    pub(super) fn emit_set_const(dst: VReg, w: VRegWidth, val: u16, insts: &mut Vec<VmirInst>) {
        insts.push(match w {
            VRegWidth::W8 => VmirInst::Const8 {
                dst,
                val: val as u8,
            },
            VRegWidth::W16 => VmirInst::Const16 {
                dst,
                val: SymExpr::Addr(val),
            },
        });
    }

    pub(super) fn emit_add16_inplace(dst: VReg, rhs: VReg, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Add16 { dst, lhs: dst, rhs });
    }

    pub(super) fn emit_shl16(&mut self, vl: VReg, k: u8, insts: &mut Vec<VmirInst>) -> VReg {
        self.emit_shift16_const(vl, IrBinOp::Shl, false, k, false, insts)
    }

    pub(super) fn emit_sbc16_hl(
        &mut self,
        lhs: VReg,
        rhs: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        insts.push(VmirInst::ClearCarry);
        let dst = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::SbcHl { dst, lhs, rhs });
        dst
    }

    pub(super) fn emit_add_neg_bias16(&mut self, hl: VReg, bias: u16, insts: &mut Vec<VmirInst>) {
        let (h, _) = self.emit_pair_split(hl, insts);
        Self::emit_bit(7, h, insts);
        let [neg_bb, pos_bb] = self.alloc_vbids();
        self.emit_cond_split(insts, Cond::Z, pos_bb, neg_bb, neg_bb);
        if bias <= 3 {
            for _ in 0..bias {
                insts.push(VmirInst::Inc16 { dst: hl, src: hl });
            }
        } else {
            let b_v = self.emit_const16(RegClass::BcDe16, bias, insts);
            Self::emit_add16_inplace(hl, b_v, insts);
        }
        self.split_cur_block(insts, VmirTerm::Jump(pos_bb), pos_bb);
    }

    pub(super) fn emit_neg_nonzero_inc16(
        &mut self,
        sign_byte: VReg,
        nz_lhs: VReg,
        nz_rhs: VReg,
        out: VReg,
        insts: &mut Vec<VmirInst>,
    ) {
        let [chk_bb, inc_bb, done_bb] = self.alloc_vbids();
        Self::emit_bit(7, sign_byte, insts);
        self.emit_cond_split(insts, Cond::Z, done_bb, chk_bb, chk_bb);
        let a = self.emit_mov8(RegClass::Acc8, nz_lhs, insts);
        let rhs = if nz_lhs == nz_rhs { a } else { nz_rhs };
        Self::emit_alu8_flags(AluOp8::Or, a, VOp8::VReg(rhs), insts);
        self.emit_cond_split(insts, Cond::Z, done_bb, inc_bb, inc_bb);
        insts.push(VmirInst::Inc16 { dst: out, src: out });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
    }

    pub(super) fn emit_shift_left_bytes(
        &mut self,
        bytes: &[VReg],
        n: u8,
        insts: &mut Vec<VmirInst>,
    ) {
        let step = |insts: &mut Vec<VmirInst>| {
            for (i, &v) in bytes.iter().enumerate() {
                let op = if i == 0 { ShiftOp::Sla } else { ShiftOp::Rl };
                insts.push(VmirInst::Shift8 { op, dst: v, src: v });
            }
        };
        if n == 1 {
            step(insts);
        } else {
            let cnt_b = self.emit_const8(RegClass::B8, n, insts);
            let [lp_bb, done_bb] = self.alloc_vbids();
            self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
            step(insts);
            self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
        }
    }

    fn eval_const_shift(w: VRegWidth, op: IrBinOp, signed: bool, x: u16, amt: u8) -> u16 {
        let bits = if w == VRegWidth::W8 { 8 } else { 16 };
        if amt >= bits {
            return match (op, signed, w) {
                (IrBinOp::Shr, true, VRegWidth::W8) if (x as u8 as i8) < 0 => 0xFF,
                (IrBinOp::Shr, true, VRegWidth::W16) if (x as i16) < 0 => 0xFFFF,
                _ => 0,
            };
        }
        match (op, signed, w) {
            (IrBinOp::Shl, _, VRegWidth::W8) => u16::from((x as u8) << amt),
            (IrBinOp::Shr, true, VRegWidth::W8) => u16::from(((x as u8 as i8) >> amt) as u8),
            (IrBinOp::Shr, false, VRegWidth::W8) => u16::from((x as u8) >> amt),
            (IrBinOp::Shl, _, VRegWidth::W16) => x << amt,
            (IrBinOp::Shr, true, VRegWidth::W16) => ((x as i16) >> amt) as u16,
            (IrBinOp::Shr, false, VRegWidth::W16) => x >> amt,
            _ => unreachable!(),
        }
    }

    pub(super) fn emit_ext_byte_gpr8(
        &mut self,
        sign_src: VReg,
        signed: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        if signed {
            let m = self.emit_sign_mask_acc8(sign_src, insts);
            self.emit_mov8(RegClass::Gpr8, m, insts)
        } else {
            self.emit_const8(RegClass::Gpr8, 0, insts)
        }
    }

    pub(super) fn rt1(
        &mut self,
        target: &str,
        args: &[(VReg, PhysLoc)],
        ret_loc: PhysLoc,
        clobbers: RegMask,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let cls = match ret_loc {
            PhysLoc::Reg8(_) => RegClass::Any8,
            _ => RegClass::Any16,
        };
        let out = self.vmir.new_vreg(cls);
        Self::emit_rt_call(target, args, &[(out, ret_loc)], clobbers, insts);
        out
    }

    pub(super) fn rt_main(
        &mut self,
        target: &str,
        args: &[(VReg, PhysLoc)],
        ret_loc: PhysLoc,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        self.rt1(target, args, ret_loc, RegMask::MAIN_CALLER_SAVED, insts)
    }

    pub(super) fn try_fold_fixed_mul_pow2(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<Option<ValBinding>> {
        let is_p2 = |c: u16| {
            let pos = !a.signed
                || if a.w == VRegWidth::W8 {
                    (c as u8 as i8) > 0
                } else {
                    (c as i16) > 0
                };
            c == 0 || (pos && c.is_power_of_two())
        };
        let Some((xv, c)) = self
            .const_val(a.rhs, a.w)
            .filter(|&c| is_p2(c))
            .map(|c| (a.lhs, c))
            .or_else(|| {
                self.const_val(a.lhs, a.w)
                    .filter(|&c| is_p2(c))
                    .map(|c| (a.rhs, c))
            })
        else {
            return Some(None);
        };
        if c == 0 {
            return Some(Some(Self::const_binding(a.w, 0)));
        }
        let p = c.trailing_zeros() as u8;
        let b = if p == a.frac_bits {
            self.vals.get(&xv)?.clone()
        } else {
            let (sop, amt) = if p < a.frac_bits {
                (IrBinOp::Shr, a.frac_bits - p)
            } else {
                (IrBinOp::Shl, p - a.frac_bits)
            };
            match a.w {
                VRegWidth::W8 => self.emit_shift8_const(xv, sop, a.signed, amt, insts)?,
                VRegWidth::W16 => {
                    let vx = self.materialize_vreg(xv, insts)?;
                    ValBinding::VReg(self.emit_shift16_const(
                        vx,
                        sop,
                        a.signed && sop == IrBinOp::Shr,
                        amt,
                        false,
                        insts,
                    ))
                }
            }
        };
        Some(Some(b))
    }

    pub(super) fn emit_alu8(
        &mut self,
        op: AluOp8,
        lhs: VReg,
        rhs: VOp8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op,
            dst: Some(dst),
            lhs,
            rhs,
        });
        dst
    }

    pub(super) fn emit_mov8(
        &mut self,
        cls: RegClass,
        src: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov8 { dst, src });
        dst
    }

    pub(super) fn emit_mov16(
        &mut self,
        cls: RegClass,
        src: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov16 { dst, src });
        dst
    }

    pub(super) fn emit_const8(
        &mut self,
        cls: RegClass,
        val: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Const8 { dst, val });
        dst
    }

    pub(super) fn emit_const16(
        &mut self,
        cls: RegClass,
        val: u16,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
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

    pub(super) fn emit_pair_join(&mut self, hi: VReg, lo: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin { dst, hi, lo });
        dst
    }

    pub(super) fn emit_add16_hl(
        &mut self,
        lhs: VReg,
        rhs: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::Add16 { dst, lhs, rhs });
        dst
    }

    pub(super) fn emit_cpl_acc8(&mut self, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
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

    pub(super) fn emit_shift8_n(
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

    pub(super) fn emit_rotate_mask_acc8(
        &mut self,
        mut a: VReg,
        right: bool,
        rots: u8,
        mask: Option<u8>,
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
        match mask {
            Some(m) => self.emit_alu8(AluOp8::And, a, VOp8::Imm(m), insts),
            None => a,
        }
    }

    pub(super) fn emit_cond_split(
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

    pub(super) fn emit_djnz_split(
        &mut self,
        insts: &mut Vec<VmirInst>,
        cnt_b: VReg,
        lp_bb: VBlockId,
        done_bb: VBlockId,
    ) {
        self.emit_djnz_split_labeled(insts, None, cnt_b, lp_bb, done_bb);
    }

    pub(super) fn emit_djnz_split_labeled(
        &mut self,
        insts: &mut Vec<VmirInst>,
        label: Option<String>,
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
        self.split_cur_block_labeled(insts, label, term, done_bb);
    }

    pub(super) fn emit_rt_call(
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
            caller_save: RegMask::NONE,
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
        Self::emit_alu8_flags(AluOp8::Or, cnt_a, VOp8::VReg(cnt_a), insts);
        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.emit_cond_split(insts, Cond::Z, done_bb, lp_bb, lp_bb);
        Some((cnt_b, lp_bb, done_bb))
    }

    pub(super) fn emit_neg16(&mut self, v: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let (h, l) = self.emit_pair_split(v, insts);
        let a0 = self.emit_const8(RegClass::Acc8, 0, insts);
        let a1 = self.emit_alu8(AluOp8::Sub, a0, VOp8::VReg(l), insts);
        let l2 = self.emit_mov8(RegClass::Gpr8, a1, insts);
        let a2 = self.emit_alu8(AluOp8::Sbc, a1, VOp8::VReg(a1), insts);
        let a3 = self.emit_alu8(AluOp8::Sub, a2, VOp8::VReg(h), insts);
        let h2 = self.emit_mov8(RegClass::Gpr8, a3, insts);
        self.emit_pair_join(h2, l2, insts)
    }

    pub(super) fn extend_val8_to_16(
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
        let hi = self.emit_ext_byte_gpr8(lo, signed, insts);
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
        if let Some(&(src_v, is_right)) = self.rot1_u8.get(&dst) {
            let s_in = self.materialize_vreg(src_v, insts)?;
            let s_out = self.vmir.new_vreg(RegClass::Any8);
            insts.push(VmirInst::Shift8 {
                op: if is_right { ShiftOp::Rrc } else { ShiftOp::Rlc },
                dst: s_out,
                src: s_in,
            });
            self.vals.insert(dst, ValBinding::VReg(s_out));
            self.val_width.insert(dst, VRegWidth::W8);
            return Some(());
        }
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
        let mut a = BinArgs {
            dst,
            op,
            w,
            signed,
            frac_bits,
            lhs,
            rhs,
        };

        let is_comm = matches!(
            op,
            IrBinOp::Add | IrBinOp::Mul | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        );
        let b = if mode == ArithMode::Saturating {
            match op {
                IrBinOp::Add | IrBinOp::Sub => self.lower_saturating_add_sub(a, insts)?,
                IrBinOp::Mul => self.lower_saturating_mul(a, insts)?,
                _ => return None,
            }
        } else if frac_bits > 0
            && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div)
        {
            match w {
                VRegWidth::W8 => self.lower_fixed8_mul_div(a, insts)?,
                VRegWidth::W16 => self.lower_fixed16_mul_div(a, insts)?,
            }
        } else {
            let swap = is_comm
                && ((self.const_val(lhs, w).is_some() && self.const_val(rhs, w).is_none())
                    || (w == VRegWidth::W8
                        && self.const_val(lhs, w).is_none()
                        && self.const_val(rhs, w).is_none()
                        && matches!(
                            (self.vals.get(&rhs), insts.last()),
                            (Some(&ValBinding::VReg(rv)), Some(VmirInst::Mov8 { dst: md, src: ms }))
                                if *md == rv && self.vmir.vregs[ms.0 as usize].class == RegClass::Acc8
                        )));
            if swap {
                std::mem::swap(&mut a.lhs, &mut a.rhs);
            }
            match w {
                VRegWidth::W8 => {
                    if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                        && self.const_val(a.rhs, w) == Some(1)
                    {
                        let vl = self.materialize_vreg(a.lhs, insts)?;
                        let out = self.vmir.new_vreg(RegClass::Any8);
                        insts.push(if op == IrBinOp::Add {
                            VmirInst::Inc8 { dst: out, src: vl }
                        } else {
                            VmirInst::Dec8 { dst: out, src: vl }
                        });
                        ValBinding::VReg(out)
                    } else if let Some(m) = self.const_val(a.rhs, w).map(|v| v as u8)
                        && ((op == IrBinOp::BitOr && m.is_power_of_two())
                            || (op == IrBinOp::BitAnd && (!m).is_power_of_two()))
                    {
                        let vl = self.materialize_vreg(a.lhs, insts)?;
                        let out = self.vmir.new_vreg(RegClass::Any8);
                        insts.push(if op == IrBinOp::BitOr {
                            VmirInst::Set {
                                bit: m.trailing_zeros() as u8,
                                dst: out,
                                src: vl,
                            }
                        } else {
                            VmirInst::Res {
                                bit: (!m).trailing_zeros() as u8,
                                dst: out,
                                src: vl,
                            }
                        });
                        ValBinding::VReg(out)
                    } else {
                        match op {
                            IrBinOp::Mul => self.lower_mul8(a, insts)?,
                            IrBinOp::Div | IrBinOp::Rem => self.lower_divrem(a, insts)?,
                            IrBinOp::Shl | IrBinOp::Shr => self.lower_shift8(a, insts)?,
                            IrBinOp::RotL => self.lower_rotl8(a, insts)?,
                            IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor => {
                                let acc = self.materialize_acc8(a.lhs, insts)?;
                                let r = self.materialize_vop8(a.rhs)?;
                                let a_out = self.emit_alu8(Self::alu_op_of(op), acc, r, insts);
                                ValBinding::VReg(self.emit_mov8(RegClass::Any8, a_out, insts))
                            }
                            _ => return None,
                        }
                    }
                }
                VRegWidth::W16 => {
                    let is_ptr = matches!(ty, IrType::Ref { .. } | IrType::VolatileRef { .. });
                    match op {
                        IrBinOp::Mul => self.lower_mul16(a, insts)?,
                        IrBinOp::Div | IrBinOp::Rem => self.lower_divrem(a, insts)?,
                        IrBinOp::Shl | IrBinOp::Shr => self.lower_shift16(a, insts)?,
                        IrBinOp::RotL => self.lower_rotl16_const(a.lhs, a.rhs, insts)?,
                        IrBinOp::Add => {
                            if let (Some(cl), Some(cr)) =
                                (self.const_val(a.lhs, w), self.const_val(a.rhs, w))
                            {
                                ValBinding::Const16(cl.wrapping_add(cr))
                            } else if let Some(k) = self.const_val(a.rhs, w) {
                                if k == 0 {
                                    self.vals.get(&a.lhs)?.clone()
                                } else if (k & 0x00FF) == 0
                                    && !self.is_bound_32(a.lhs)
                                    && self.possible_bits(a.lhs) <= 0x00FF
                                {
                                    let v = self.materialize_vreg(a.lhs, insts)?;
                                    let lo = self.emit_pair_split(v, insts).1;
                                    let hi = self.vmir.new_vreg(RegClass::Gpr8);
                                    insts.push(VmirInst::Const8 {
                                        dst: hi,
                                        val: (k >> 8) as u8,
                                    });
                                    ValBinding::VReg(self.emit_pair_join(hi, lo, insts))
                                } else if let Some(folded) =
                                    self.fold_global_addr_offset(a.lhs, k, false)
                                {
                                    folded
                                } else {
                                    let v = self.materialize_vreg(a.lhs, insts)?;
                                    ValBinding::VReg(self.emit_add16_const(v, k, is_ptr, insts))
                                }
                            } else {
                                let (vl, vr) = (
                                    self.materialize_vreg(a.lhs, insts)?,
                                    self.materialize_vreg(a.rhs, insts)?,
                                );
                                // Non-pointer integer 16-bit adds belong in `HL` (`add hl, de` =
                                // 11T/1B), never in `IX`/`IY` (`push; pop ix; add ix, de; push ix;
                                // pop hl` = 65T/8B). Keep `Ptr16` only for actual pointers/index regs.
                                let lhs_is_idx = matches!(
                                    self.vmir.vregs[vl.0 as usize].class,
                                    RegClass::Index16
                                        | RegClass::Ptr16
                                        | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
                                );
                                let add_cls = if is_ptr || lhs_is_idx {
                                    RegClass::Ptr16
                                } else {
                                    RegClass::Hl16
                                };
                                let out = self.emit_mov16(add_cls, vl, insts);
                                let rv = if vl == vr {
                                    out
                                } else {
                                    self.emit_mov16(RegClass::BcDe16, vr, insts)
                                };
                                Self::emit_add16_inplace(out, rv, insts);
                                let res = if is_ptr {
                                    out
                                } else {
                                    self.emit_mov16(RegClass::Any16, out, insts)
                                };
                                ValBinding::VReg(res)
                            }
                        }
                        IrBinOp::Sub => {
                            if let (Some(cl), Some(cr)) =
                                (self.const_val(a.lhs, w), self.const_val(a.rhs, w))
                            {
                                ValBinding::Const16(cl.wrapping_sub(cr))
                            } else if let Some(k) = self.const_val(a.rhs, w) {
                                if k == 0 {
                                    self.vals.get(&a.lhs)?.clone()
                                } else if let Some(folded) =
                                    self.fold_global_addr_offset(a.lhs, k, true)
                                {
                                    folded
                                } else {
                                    let v = self.materialize_vreg(a.lhs, insts)?;
                                    ValBinding::VReg(self.emit_add16_const(
                                        v,
                                        k.wrapping_neg(),
                                        is_ptr,
                                        insts,
                                    ))
                                }
                            } else if self.const_val(a.lhs, w) == Some(0) {
                                let vr = self.materialize_vreg(a.rhs, insts)?;
                                ValBinding::VReg(self.emit_neg16(vr, insts))
                            } else {
                                let (vl, vr) = (
                                    self.materialize_vreg(a.lhs, insts)?,
                                    self.materialize_vreg(a.rhs, insts)?,
                                );
                                let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                                let rv = if vl == vr {
                                    hl
                                } else {
                                    self.emit_mov16(RegClass::BcDe16, vr, insts)
                                };
                                let diff = self.emit_sbc16_hl(hl, rv, insts);
                                let res = if is_ptr {
                                    diff
                                } else {
                                    self.emit_mov16(RegClass::Any16, diff, insts)
                                };
                                ValBinding::VReg(res)
                            }
                        }
                        IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                            self.lower_bitop16(a, insts)?
                        }
                        _ => return None,
                    }
                }
            }
        };
        self.vals.insert(dst, b);
        Some(())
    }

    fn emit_add16_const(
        &mut self,
        vl: VReg,
        k: u16,
        is_ptr: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        if k == 0 {
            return vl;
        }
        if k <= 3 {
            let mut cur = vl;
            for _ in 0..k {
                let next = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Inc16 {
                    dst: next,
                    src: cur,
                });
                cur = next;
            }
            return cur;
        }
        let neg_k = k.wrapping_neg();
        if neg_k <= 3 {
            let mut cur = vl;
            for _ in 0..neg_k {
                let next = self.vmir.new_vreg(RegClass::Any16);
                insts.push(VmirInst::Dec16 {
                    dst: next,
                    src: cur,
                });
                cur = next;
            }
            return cur;
        }
        // High-byte-only ±1..±3 (`±0x0100..±0x0300`): 1..3x `inc/dec hi` avoids `DE` clobber
        // whenever `vl` is not pinned to an index register (`IX`/`IY`).
        let is_index_vreg = matches!(
            self.vmir.vregs[vl.0 as usize].class,
            RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
        );
        if !is_index_vreg && (k & 0x00FF) == 0 {
            let hi_delta = (k >> 8) as u8;
            let hi_steps = match hi_delta {
                1..=3 => Some((true, hi_delta)),
                0xFD..=0xFF => Some((false, hi_delta.wrapping_neg())),
                _ => None,
            };
            if let Some((is_inc, steps)) = hi_steps {
                let (mut hi, lo) = self.emit_pair_split(vl, insts);
                for _ in 0..steps {
                    let next = self.vmir.new_vreg(RegClass::Gpr8);
                    insts.push(if is_inc {
                        VmirInst::Inc8 { dst: next, src: hi }
                    } else {
                        VmirInst::Dec8 { dst: next, src: hi }
                    });
                    hi = next;
                }
                return self.emit_pair_join(hi, lo, insts);
            }
        }
        let out = self.emit_ptr_add_const(vl, k, insts);
        if is_ptr {
            out
        } else {
            self.emit_mov16(RegClass::Any16, out, insts)
        }
    }

    fn emit_bitop8_const(
        &mut self,
        b: VReg,
        is_zero: bool,
        op: IrBinOp,
        imm: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        if is_zero {
            return match (op, imm) {
                (IrBinOp::BitAnd, _) | (IrBinOp::BitOr | IrBinOp::BitXor, 0) => b,
                _ => self.emit_const8(RegClass::Gpr8, imm, insts),
            };
        }
        match (op, imm) {
            (IrBinOp::BitAnd, 0xFF) | (IrBinOp::BitOr | IrBinOp::BitXor, 0x00) => b,
            (IrBinOp::BitAnd, 0x00) => self.emit_const8(RegClass::Gpr8, 0, insts),
            (IrBinOp::BitOr, 0xFF) => self.emit_const8(RegClass::Gpr8, 0xFF, insts),
            (IrBinOp::BitAnd, m) if (!m).is_power_of_two() => {
                let dst = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Res {
                    bit: (!m).trailing_zeros() as u8,
                    dst,
                    src: b,
                });
                dst
            }
            (IrBinOp::BitOr, m) if m.is_power_of_two() => {
                let dst = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::Set {
                    bit: m.trailing_zeros() as u8,
                    dst,
                    src: b,
                });
                dst
            }
            (IrBinOp::BitXor, 0xFF) => {
                let a = self.emit_mov8(RegClass::Acc8, b, insts);
                let c = self.emit_cpl_acc8(a, insts);
                self.emit_mov8(RegClass::Gpr8, c, insts)
            }
            _ => {
                let a = self.emit_mov8(RegClass::Acc8, b, insts);
                let r = self.emit_alu8(Self::alu_op_of(op), a, VOp8::Imm(imm), insts);
                self.emit_mov8(RegClass::Gpr8, r, insts)
            }
        }
    }

    fn lower_bitop16(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        let (op, lhs, rhs) = (a.op, a.lhs, a.rhs);
        if let (Some(cl), Some(cr)) = (
            self.const_val(lhs, VRegWidth::W16),
            self.const_val(rhs, VRegWidth::W16),
        ) {
            return Some(ValBinding::Const16(match op {
                IrBinOp::BitAnd => cl & cr,
                IrBinOp::BitOr => cl | cr,
                _ => cl ^ cr,
            }));
        }
        let l_bits = self.possible_bits(lhs);
        if let Some(k) = self.const_val(rhs, VRegWidth::W16) {
            if (op == IrBinOp::BitAnd && (l_bits & k) == 0) || (op == IrBinOp::BitOr && k == 0xFFFF)
            {
                return Some(ValBinding::Const16(if op == IrBinOp::BitAnd {
                    0
                } else {
                    0xFFFF
                }));
            }
            if (op == IrBinOp::BitAnd && (l_bits & !k) == 0) || (op != IrBinOp::BitAnd && k == 0) {
                return self.vals.get(&lhs).cloned();
            }
            let vl = self.materialize_vreg(lhs, insts)?;
            let (lh, ll) = self.emit_pair_split(vl, insts);
            let o_lo = self.emit_bitop8_const(ll, (l_bits & 0xFF) == 0, op, k as u8, insts);
            let o_hi =
                self.emit_bitop8_const(lh, (l_bits & 0xFF00) == 0, op, (k >> 8) as u8, insts);
            return Some(ValBinding::VReg(self.emit_pair_join(o_hi, o_lo, insts)));
        }
        let r_bits = self.possible_bits(rhs);
        if op == IrBinOp::BitAnd && (l_bits & r_bits) == 0 {
            return Some(ValBinding::Const16(0));
        }
        if l_bits == 0 || r_bits == 0 {
            return self
                .vals
                .get(if l_bits == 0 { &rhs } else { &lhs })
                .cloned();
        }
        let (vl, vr) = (
            self.materialize_vreg(lhs, insts)?,
            self.materialize_vreg(rhs, insts)?,
        );
        let ((lh, ll), (rh, rl)) = (
            self.emit_pair_split(vl, insts),
            self.emit_pair_split(vr, insts),
        );
        let mut pair_byte = |lb: VReg, l0: bool, rb: VReg, r0: bool| match op {
            IrBinOp::BitAnd if l0 => lb,
            IrBinOp::BitAnd if r0 => rb,
            IrBinOp::BitOr | IrBinOp::BitXor if l0 => rb,
            IrBinOp::BitOr | IrBinOp::BitXor if r0 => lb,
            _ => {
                let acc = self.emit_mov8(RegClass::Acc8, lb, insts);
                let r = self.emit_alu8(Self::alu_op_of(op), acc, VOp8::VReg(rb), insts);
                self.emit_mov8(RegClass::Gpr8, r, insts)
            }
        };
        let o_lo = pair_byte(ll, (l_bits & 0xFF) == 0, rl, (r_bits & 0xFF) == 0);
        let o_hi = pair_byte(lh, (l_bits & 0xFF00) == 0, rh, (r_bits & 0xFF00) == 0);
        Some(ValBinding::VReg(self.emit_pair_join(o_hi, o_lo, insts)))
    }

    pub(super) fn emit_shift8_const(
        &mut self,
        lhs: ValueId,
        op: IrBinOp,
        signed: bool,
        amt: u8,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if let Some(ValBinding::Const8(x)) = self.vals.get(&lhs).cloned() {
            return Some(ValBinding::Const8(Self::eval_const_shift(
                VRegWidth::W8,
                op,
                signed,
                u16::from(x),
                amt,
            ) as u8));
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
        if op == IrBinOp::Shl && (2..=4).contains(&amt) {
            let mut a = self.materialize_acc8(lhs, insts)?;
            for _ in 0..amt {
                a = self.emit_alu8(AluOp8::Add, a, VOp8::VReg(a), insts);
            }
            return Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, a, insts)));
        }
        if (op == IrBinOp::Shl && (5..=7).contains(&amt))
            || (op == IrBinOp::Shr && !signed && (2..=7).contains(&amt))
        {
            let bits = self.possible_bits(lhs);
            let (right, rots, mask) = if op == IrBinOp::Shl {
                (
                    true,
                    8 - amt,
                    ((bits & !(0xFFu16 >> amt)) != 0).then_some(0xFFu8 << amt),
                )
            } else {
                let r = amt <= 3;
                (
                    r,
                    if r { amt } else { 8 - amt },
                    ((bits & ((1u16 << amt) - 1)) != 0).then_some(0xFFu8 >> amt),
                )
            };
            let a = self.materialize_acc8(lhs, insts)?;
            let m = self.emit_rotate_mask_acc8(a, right, rots, mask, insts);
            return Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, m, insts)));
        }
        let sop = match op {
            IrBinOp::Shl => ShiftOp::Sla,
            IrBinOp::Shr if signed => ShiftOp::Sra,
            _ => ShiftOp::Srl,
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

    fn push_rot_acc8(&mut self, a: VReg, right: bool, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(if right {
            VmirInst::Rrca { dst, src: a }
        } else {
            VmirInst::Rlca { dst, src: a }
        });
        dst
    }

    /// `rlca`/`rrca` the shorter way round; a run-time count goes through [`Self::lower_shift8`].
    fn lower_rotl8(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        let Some(k) = self.const_val(a.rhs, VRegWidth::W8) else {
            return self.lower_shift8(a, insts);
        };
        let k = k % 8;
        let (right, steps) = if k > 4 { (true, 8 - k) } else { (false, k) };
        let mut v = self.materialize_acc8(a.lhs, insts)?;
        for _ in 0..steps {
            v = self.push_rot_acc8(v, right, insts);
        }
        Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, v, insts)))
    }

    fn lower_shift8(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        let const_amt = match self.vals.get(&a.rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(8) as u8),
            _ => None,
        };
        if let Some(amt) = const_amt {
            return self.emit_shift8_const(a.lhs, a.op, a.signed, amt, insts);
        }
        let const_lhs = self.const_val(a.lhs, VRegWidth::W8);
        if const_lhs == Some(0) {
            return Some(ValBinding::Const8(0));
        }
        let sop = match a.op {
            IrBinOp::Shl => ShiftOp::Sla,
            IrBinOp::Shr if a.signed => ShiftOp::Sra,
            _ => ShiftOp::Srl,
        };
        let vl_opt = if const_lhs.is_some() {
            None
        } else {
            Some(self.materialize_vreg(a.lhs, insts)?)
        };
        // Compute count in `Acc8` -> `B8` and set `Z` via `or a`, then reload the value to shift
        // into the SAME `Acc8` vreg (`ld a, r` / `ld a, imm` / `ld a, (nn)` all preserve `Z` and
        // pin the same `AF` bank across `CondJump(Z)`), so the shift runs in `A` without stealing
        // a GPR like `C` across the loop.
        let cnt_a = self.materialize_shift_count_acc8(a.rhs, insts)?;
        let cnt_b = self.emit_mov8(RegClass::B8, cnt_a, insts);
        Self::emit_alu8_flags(AluOp8::Or, cnt_a, VOp8::VReg(cnt_a), insts);
        if let Some(k) = const_lhs {
            insts.push(VmirInst::Const8 {
                dst: cnt_a,
                val: k as u8,
            });
        } else {
            insts.push(VmirInst::Mov8 {
                dst: cnt_a,
                src: vl_opt.unwrap(),
            });
        }
        let [lp_bb, done_bb] = self.alloc_vbids();
        self.emit_cond_split(insts, Cond::Z, done_bb, lp_bb, lp_bb);
        if a.op == IrBinOp::Shl {
            Self::emit_alu8_in(AluOp8::Add, cnt_a, VOp8::VReg(cnt_a), insts);
        } else if a.op == IrBinOp::RotL {
            insts.push(VmirInst::Rlca {
                dst: cnt_a,
                src: cnt_a,
            });
        } else {
            insts.push(VmirInst::Shift8 {
                op: sop,
                dst: cnt_a,
                src: cnt_a,
            });
        }
        let lp_lbl = Some(format!("{}_sh_lp_{}", self.vmir.sym, lp_bb.0));
        self.emit_djnz_split_labeled(insts, lp_lbl, cnt_b, lp_bb, done_bb);
        let out = self.emit_mov8(RegClass::Any8, cnt_a, insts);
        Some(ValBinding::VReg(out))
    }

    pub(super) fn emit_shift16_const(
        &mut self,
        vl: VReg,
        op: IrBinOp,
        signed: bool,
        k: u8,
        low_byte_only: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        self.emit_shift16_const_bits(vl, op, signed, k, low_byte_only, 0xFFFF, insts)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_shift16_const_bits(
        &mut self,
        vl: VReg,
        op: IrBinOp,
        signed: bool,
        k: u8,
        low_byte_only: bool,
        lhs_bits: u16,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        match (op, k) {
            (_, 0) => vl,
            (IrBinOp::Shl, 16..) => self.emit_const16(RegClass::Any16, 0, insts),
            (IrBinOp::Shl, 2..=7) if (u32::from(lhs_bits) << k) <= 0xFF => {
                // Result provably stays within the low byte (#1071): shift in `A` (`add a, a` or
                // unmasked `rrca`) instead of widening to 16-bit `add hl, hl` / `rra` carry chain.
                let (_, lo) = self.emit_pair_split(vl, insts);
                let mut a = self.emit_mov8(RegClass::Acc8, lo, insts);
                if k <= 4 {
                    for _ in 0..k {
                        a = self.emit_alu8(AluOp8::Add, a, VOp8::VReg(a), insts);
                    }
                } else {
                    a = self.emit_rotate_mask_acc8(a, true, 8 - k, None, insts);
                }
                let new_lo = self.emit_mov8(RegClass::Gpr8, a, insts);
                let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                self.emit_pair_join(zero, new_lo, insts)
            }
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
                } else if (2..=4).contains(&sh) {
                    let mut a = self.emit_mov8(RegClass::Acc8, lo, insts);
                    for _ in 0..sh {
                        a = self.emit_alu8(AluOp8::Add, a, VOp8::VReg(a), insts);
                    }
                    self.emit_mov8(RegClass::Gpr8, a, insts)
                } else if sh >= 5 {
                    let a = self.emit_mov8(RegClass::Acc8, lo, insts);
                    let mask = ((lhs_bits & !(0xFFu16 >> sh)) != 0).then_some(0xFFu8 << sh);
                    let m = self.emit_rotate_mask_acc8(a, true, 8 - sh, mask, insts);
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
            (IrBinOp::Shr, 4..=7) => {
                let mut hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                if low_byte_only {
                    for _ in 0..(8 - k) {
                        hl = self.emit_add16_hl(hl, hl, insts);
                    }
                    let (hi_after, _) = self.emit_pair_split(hl, insts);
                    return self.emit_pair_join(hi_after, hi_after, insts);
                }
                // Flag-writing setup before `Add16` pins `AF` bank across the `Add16; Rla/Sbc` chain.
                let mut acc = if signed && k < 7 {
                    let (hi0, _) = self.emit_pair_split(vl, insts);
                    self.emit_sign_mask_acc8(hi0, insts)
                } else {
                    let a0 = self.emit_const8(RegClass::Acc8, 0, insts);
                    Self::emit_alu8_flags(AluOp8::Or, a0, VOp8::VReg(a0), insts);
                    a0
                };
                if signed && k == 7 {
                    hl = self.emit_add16_hl(hl, hl, insts);
                    acc = self.emit_alu8(AluOp8::Sbc, acc, VOp8::VReg(acc), insts);
                } else {
                    for _ in 0..(8 - k) {
                        hl = self.emit_add16_hl(hl, hl, insts);
                        let next = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Rla {
                            dst: next,
                            src: acc,
                        });
                        acc = next;
                    }
                }
                let (hi_after, _) = self.emit_pair_split(hl, insts);
                let new_hi = self.emit_mov8(RegClass::Gpr8, acc, insts);
                self.emit_pair_join(new_hi, hi_after, insts)
            }
            (IrBinOp::Shr, 8..=15) if !signed => {
                let (hi, _) = self.emit_pair_split(vl, insts);
                let new_lo = if k == 8 {
                    hi
                } else if k >= 12 {
                    let rot = 16 - k;
                    let a = self.emit_mov8(RegClass::Acc8, hi, insts);
                    let m =
                        self.emit_rotate_mask_acc8(a, false, rot, Some((1u8 << rot) - 1), insts);
                    self.emit_mov8(RegClass::Gpr8, m, insts)
                } else {
                    self.emit_shift8_n(ShiftOp::Srl, RegClass::Gpr8, hi, k - 8, insts)
                };
                let new_hi = if low_byte_only {
                    new_lo
                } else {
                    self.emit_const8(RegClass::Gpr8, 0, insts)
                };
                self.emit_pair_join(new_hi, new_lo, insts)
            }
            (IrBinOp::Shr, 16..) if !signed => self.emit_const16(RegClass::Any16, 0, insts),
            (IrBinOp::Shr, 8..=14) if low_byte_only => {
                let (hi, _) = self.emit_pair_split(vl, insts);
                let new_lo = self.emit_shift8_n(ShiftOp::Sra, RegClass::Gpr8, hi, k - 8, insts);
                self.emit_pair_join(new_lo, new_lo, insts)
            }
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

    fn lower_shift16(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        let const_amt = match self.vals.get(&a.rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(16) as u8),
            _ => None,
        };
        if let Some(amt) = const_amt {
            if let Some(ValBinding::Const16(x)) = self.vals.get(&a.lhs).cloned() {
                return Some(ValBinding::Const16(Self::eval_const_shift(
                    VRegWidth::W16,
                    a.op,
                    a.signed,
                    x,
                    amt,
                )));
            }
            if amt == 0 {
                return self.vals.get(&a.lhs).cloned();
            }
            if amt >= 16 && (a.op == IrBinOp::Shl || !a.signed) {
                return Some(ValBinding::Const16(0));
            }
            let low_only = a.op == IrBinOp::Shr && self.is_low_byte_only(a.dst);
            let lhs_bits = self.possible_bits(a.lhs);
            let vl = self.materialize_vreg(a.lhs, insts)?;
            return Some(ValBinding::VReg(self.emit_shift16_const_bits(
                vl, a.op, a.signed, amt, low_only, lhs_bits, insts,
            )));
        }
        if self.const_val(a.lhs, VRegWidth::W16) == Some(0) {
            return Some(ValBinding::Const16(0));
        }
        let vl = self.materialize_vreg(a.lhs, insts)?;
        let out = if a.op == IrBinOp::Shl {
            let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
            let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(a.rhs, insts)?;
            Self::emit_add16_inplace(hl, hl, insts);
            let lp_lbl = Some(format!("{}_sh16_lp_{}", self.vmir.sym, lp_bb.0));
            self.emit_djnz_split_labeled(insts, lp_lbl, cnt_b, lp_bb, done_bb);
            self.emit_mov16(RegClass::Any16, hl, insts)
        } else {
            let (hi, lo) = self.emit_pair_split(vl, insts);
            let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(a.rhs, insts)?;
            let hi_op = if a.signed { ShiftOp::Sra } else { ShiftOp::Srl };
            insts.push(VmirInst::Shift8 {
                op: hi_op,
                dst: hi,
                src: hi,
            });
            insts.push(VmirInst::Shift8 {
                op: ShiftOp::Rr,
                dst: lo,
                src: lo,
            });
            let lp_lbl = Some(format!("{}_sh16_lp_{}", self.vmir.sym, lp_bb.0));
            self.emit_djnz_split_labeled(insts, lp_lbl, cnt_b, lp_bb, done_bb);
            self.emit_pair_join(hi, lo, insts)
        };
        Some(ValBinding::VReg(out))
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

        if let (Some(cl), Some(cr)) = (self.const_val(lhs, w), self.const_val(rhs, w)) {
            let res = match (w, signed, op) {
                (_, _, IrBinOp::Eq) => cl == cr,
                (_, _, IrBinOp::Ne) => cl != cr,
                (VRegWidth::W8, false, IrBinOp::Lt) => (cl as u8) < (cr as u8),
                (VRegWidth::W8, false, IrBinOp::Le) => (cl as u8) <= (cr as u8),
                (VRegWidth::W8, false, IrBinOp::Gt) => (cl as u8) > (cr as u8),
                (VRegWidth::W8, false, IrBinOp::Ge) => (cl as u8) >= (cr as u8),
                (VRegWidth::W8, true, IrBinOp::Lt) => (cl as u8 as i8) < (cr as u8 as i8),
                (VRegWidth::W8, true, IrBinOp::Le) => (cl as u8 as i8) <= (cr as u8 as i8),
                (VRegWidth::W8, true, IrBinOp::Gt) => (cl as u8 as i8) > (cr as u8 as i8),
                (VRegWidth::W8, true, IrBinOp::Ge) => (cl as u8 as i8) >= (cr as u8 as i8),
                (VRegWidth::W16, false, IrBinOp::Lt) => cl < cr,
                (VRegWidth::W16, false, IrBinOp::Le) => cl <= cr,
                (VRegWidth::W16, false, IrBinOp::Gt) => cl > cr,
                (VRegWidth::W16, false, IrBinOp::Ge) => cl >= cr,
                (VRegWidth::W16, true, IrBinOp::Lt) => (cl as i16) < (cr as i16),
                (VRegWidth::W16, true, IrBinOp::Le) => (cl as i16) <= (cr as i16),
                (VRegWidth::W16, true, IrBinOp::Gt) => (cl as i16) > (cr as i16),
                (VRegWidth::W16, true, IrBinOp::Ge) => (cl as i16) >= (cr as i16),
                _ => return None,
            };
            self.vals.insert(dst, ValBinding::Const8(u8::from(res)));
            return Some(());
        }

        let (flag_acc, invert) = if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
            let diff_a = match w {
                VRegWidth::W8 => {
                    let (a_id, b_id) =
                        if self.const_val(lhs, w) == Some(0) && self.const_val(rhs, w).is_none() {
                            (rhs, lhs)
                        } else {
                            (lhs, rhs)
                        };
                    let a = self.materialize_acc8(a_id, insts)?;
                    let b = self.materialize_vop8(b_id)?;
                    if matches!(b, VOp8::Imm(0)) {
                        a
                    } else {
                        self.emit_alu8(AluOp8::Xor, a, b, insts)
                    }
                }
                VRegWidth::W16 => {
                    let zero_side = if self.const_val(rhs, w) == Some(0) {
                        Some(lhs)
                    } else if self.const_val(lhs, w) == Some(0) {
                        Some(rhs)
                    } else {
                        None
                    };
                    if let Some(nz) = zero_side {
                        let v = self.materialize_vreg(nz, insts)?;
                        let (hi, lo) = self.emit_pair_split(v, insts);
                        let a0 = self.emit_mov8(RegClass::Acc8, hi, insts);
                        self.emit_alu8(AluOp8::Or, a0, VOp8::VReg(lo), insts)
                    } else {
                        let (vl, vr) = (
                            self.materialize_vreg(lhs, insts)?,
                            self.materialize_vreg(rhs, insts)?,
                        );
                        let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                        let rr = self.emit_mov16(RegClass::BcDe16, vr, insts);
                        let diff16 = self.emit_sbc16_hl(hl, rr, insts);
                        let (hi, lo) = self.emit_pair_split(diff16, insts);
                        let a0 = self.emit_mov8(RegClass::Acc8, hi, insts);
                        self.emit_alu8(AluOp8::Or, a0, VOp8::VReg(lo), insts)
                    }
                }
            };
            if op == IrBinOp::Ne && self.truthy_only_bools.contains(&dst) {
                let v = self.emit_mov8(RegClass::Any8, diff_a, insts);
                self.vals.insert(dst, ValBinding::VReg(v));
                return Some(());
            }
            // `Eq`: `neg` sets C=1 iff `diff_a != 0` -> `sbc a, a; inc a` yields 1 iff `diff_a == 0` (5B/20T).
            // `Ne`: `cp 1` sets C=1 iff `diff_a == 0` -> `sbc a, a; inc a` yields 1 iff `diff_a != 0` (5B/19T).
            let fa = if op == IrBinOp::Eq {
                let n = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Neg {
                    dst: n,
                    src: diff_a,
                });
                n
            } else {
                Self::emit_alu8_flags(AluOp8::Cp, diff_a, VOp8::Imm(1), insts);
                diff_a
            };
            (fa, true)
        } else {
            // Fast 8-bit high-byte-only path for W16 byte-boundary constant comparisons (#205):
            // normalize `(op, k)` to half-open `(bound, want_lt)` and compare `hi` alone when `(bound & 0xFF) == 0`.
            let byte_boundary = if w == VRegWidth::W16 {
                let const_norm = match (self.const_val(lhs, w), self.const_val(rhs, w)) {
                    (_, Some(k)) => Some((lhs, op, k)),
                    (Some(k), _) => {
                        let flipped = match op {
                            IrBinOp::Lt => IrBinOp::Gt,
                            IrBinOp::Le => IrBinOp::Ge,
                            IrBinOp::Gt => IrBinOp::Lt,
                            IrBinOp::Ge => IrBinOp::Le,
                            _ => return None,
                        };
                        Some((rhs, flipped, k))
                    }
                    (None, None) => None,
                };
                if let Some((var_v, x_op, k)) = const_norm {
                    if !signed {
                        match (x_op, k) {
                            (IrBinOp::Lt, 0) | (IrBinOp::Gt, 0xFFFF) => {
                                self.vals.insert(dst, ValBinding::Const8(0));
                                return Some(());
                            }
                            (IrBinOp::Ge, 0) | (IrBinOp::Le, 0xFFFF) => {
                                self.vals.insert(dst, ValBinding::Const8(1));
                                return Some(());
                            }
                            _ => {}
                        }
                        let (bound, want_lt) = match x_op {
                            IrBinOp::Lt => (k, true),
                            IrBinOp::Ge => (k, false),
                            IrBinOp::Le => (k + 1, true),
                            IrBinOp::Gt => (k + 1, false),
                            _ => unreachable!(),
                        };
                        if bound == 1 {
                            let vx = self.materialize_vreg(var_v, insts)?;
                            let (hi, lo) = self.emit_pair_split(vx, insts);
                            let a0 = self.emit_mov8(RegClass::Acc8, hi, insts);
                            let or_a = self.emit_alu8(AluOp8::Or, a0, VOp8::VReg(lo), insts);
                            let fa = if want_lt {
                                let n = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::Neg { dst: n, src: or_a });
                                n
                            } else {
                                Self::emit_alu8_flags(AluOp8::Cp, or_a, VOp8::Imm(1), insts);
                                or_a
                            };
                            Some((fa, true))
                        } else if (bound & 0x00FF) == 0 {
                            let hi_k = (bound >> 8) as u8;
                            let vx = self.materialize_vreg(var_v, insts)?;
                            let (hi, _) = self.emit_pair_split(vx, insts);
                            let a = self.emit_mov8(RegClass::Acc8, hi, insts);
                            if hi_k == 1 && want_lt {
                                let n = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::Neg { dst: n, src: a });
                                Some((n, true))
                            } else {
                                Self::emit_alu8_flags(AluOp8::Cp, a, VOp8::Imm(hi_k), insts);
                                Some((a, !want_lt))
                            }
                        } else {
                            None
                        }
                    } else {
                        let ks = k as i16;
                        match (x_op, ks) {
                            (IrBinOp::Lt, i16::MIN) | (IrBinOp::Gt, i16::MAX) => {
                                self.vals.insert(dst, ValBinding::Const8(0));
                                return Some(());
                            }
                            (IrBinOp::Ge, i16::MIN) | (IrBinOp::Le, i16::MAX) => {
                                self.vals.insert(dst, ValBinding::Const8(1));
                                return Some(());
                            }
                            _ => {}
                        }
                        let (bound, want_lt) = match x_op {
                            IrBinOp::Lt => (ks, true),
                            IrBinOp::Ge => (ks, false),
                            IrBinOp::Le => (ks + 1, true),
                            IrBinOp::Gt => (ks + 1, false),
                            _ => unreachable!(),
                        };
                        if (bound as u16 & 0x00FF) == 0 {
                            let vx = self.materialize_vreg(var_v, insts)?;
                            let (hi, _) = self.emit_pair_split(vx, insts);
                            let a0 = self.emit_mov8(RegClass::Acc8, hi, insts);
                            if bound == 0 {
                                let rot = self.vmir.new_vreg(RegClass::Acc8);
                                insts.push(VmirInst::Rlca { dst: rot, src: a0 });
                                Some((rot, !want_lt))
                            } else {
                                let biased_hi = ((bound as u16) >> 8) as u8 ^ 0x80;
                                let a1 = self.emit_alu8(AluOp8::Xor, a0, VOp8::Imm(0x80), insts);
                                Self::emit_alu8_flags(AluOp8::Cp, a1, VOp8::Imm(biased_hi), insts);
                                Some((a1, !want_lt))
                            }
                        } else {
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(pair) = byte_boundary {
                pair
            } else {
                // Branchless ordered comparisons `<` / `>=` / `>` / `<=` via `C` flag (`sbc a, a`).
                let (a_val, b_val, inv) = match op {
                    IrBinOp::Lt => (lhs, rhs, false),
                    IrBinOp::Ge => (lhs, rhs, true),
                    IrBinOp::Gt => (rhs, lhs, false),
                    IrBinOp::Le => (rhs, lhs, true),
                    _ => return None,
                };
                let in_loop = self.loop_bbs.contains(&self.cur_mir_bb_id);
                let fa = match w {
                    VRegWidth::W16 if signed && self.cmp_s16_mode.uses_helper(in_loop) => {
                        // `__aun_cmp_s16` returns the carry and leaves `A` alone.
                        self.emit_cmp_s16_call(a_val, b_val, insts)?;
                        let dummy = self.vmir.new_vreg(RegClass::Acc8);
                        let call = insts.len() - 1;
                        insts.insert(call, VmirInst::Const8 { dst: dummy, val: 1 });
                        dummy
                    }
                    VRegWidth::W8 => {
                        let (a, b) = if signed {
                            let b_op = match self.vals.get(&b_val)?.clone() {
                                ValBinding::Const8(k) => VOp8::Imm(k ^ 0x80),
                                ValBinding::VReg(_) => {
                                    let ba = self.materialize_acc8(b_val, insts)?;
                                    let bx =
                                        self.emit_alu8(AluOp8::Xor, ba, VOp8::Imm(0x80), insts);
                                    VOp8::VReg(self.emit_mov8(RegClass::Gpr8, bx, insts))
                                }
                                _ => return None,
                            };
                            let aa = self.materialize_acc8(a_val, insts)?;
                            (
                                self.emit_alu8(AluOp8::Xor, aa, VOp8::Imm(0x80), insts),
                                b_op,
                            )
                        } else {
                            (
                                self.materialize_acc8(a_val, insts)?,
                                self.materialize_vop8(b_val)?,
                            )
                        };
                        Self::emit_alu8_flags(AluOp8::Cp, a, b, insts);
                        a
                    }
                    VRegWidth::W16 => {
                        let mut bias16 = |id: ValueId| {
                            if signed && let Some(k) = self.const_val(id, w) {
                                return Some(self.emit_const16(RegClass::Any16, k ^ 0x8000, insts));
                            }
                            let v = self.materialize_vreg(id, insts)?;
                            if !signed {
                                return Some(v);
                            }
                            let (hi, lo) = self.emit_pair_split(v, insts);
                            let hi2 =
                                self.emit_bitop8_const(hi, false, IrBinOp::BitXor, 0x80, insts);
                            Some(self.emit_pair_join(hi2, lo, insts))
                        };
                        let (va_u, vb_u) = (bias16(a_val)?, bias16(b_val)?);
                        let hl = self.emit_mov16(RegClass::Hl16, va_u, insts);
                        let rr = self.emit_mov16(RegClass::BcDe16, vb_u, insts);
                        // `dummy = 1` before `SbcHl` pins `AF` bank and avoids `ld a, 0 -> xor a` clobber.
                        let dummy = self.emit_const8(RegClass::Acc8, 1, insts);
                        let _ = self.emit_sbc16_hl(hl, rr, insts);
                        dummy
                    }
                };
                (fa, inv)
            }
        };
        let mask = self.emit_alu8(AluOp8::Sbc, flag_acc, VOp8::VReg(flag_acc), insts);
        let bit = if invert {
            let inc = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Inc8 {
                dst: inc,
                src: mask,
            });
            inc
        } else {
            self.emit_alu8(AluOp8::And, mask, VOp8::Imm(1), insts)
        };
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
        let sat = mode == ArithMode::Saturating;
        let b = if op == IrUnOp::Neg && sat && !signed {
            Self::const_binding(w, 0)
        } else if let Some(c) = self.const_val(val, w) {
            let res = match (w, op) {
                (VRegWidth::W8, IrUnOp::Neg) if sat && c == 0x80 => 0x7F,
                (VRegWidth::W16, IrUnOp::Neg) if sat && c == 0x8000 => 0x7FFF,
                (_, IrUnOp::Neg) => c.wrapping_neg(),
                (_, IrUnOp::Not) if *ty == IrType::Bool => c ^ 1,
                (_, IrUnOp::Not) => !c,
            };
            Self::const_binding(w, res)
        } else {
            let out = match (w, op) {
                (VRegWidth::W8, IrUnOp::Neg) => {
                    let acc = self.materialize_acc8(val, insts)?;
                    insts.push(VmirInst::Neg { dst: acc, src: acc });
                    if sat {
                        let [ovf_bb, done_bb] = self.alloc_vbids();
                        self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
                        Self::emit_set_const(acc, w, 0x7F, insts);
                        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                    }
                    self.emit_mov8(RegClass::Any8, acc, insts)
                }
                (VRegWidth::W8, IrUnOp::Not) => {
                    let a = self.materialize_acc8(val, insts)?;
                    let a_out = if *ty == IrType::Bool {
                        self.emit_alu8(AluOp8::Xor, a, VOp8::Imm(1), insts)
                    } else {
                        self.emit_cpl_acc8(a, insts)
                    };
                    self.emit_mov8(RegClass::Any8, a_out, insts)
                }
                (VRegWidth::W16, IrUnOp::Neg) => {
                    let v = self.materialize_vreg(val, insts)?;
                    if sat {
                        let rhs = self.emit_mov16(RegClass::BcDe16, v, insts);
                        let zero = self.emit_const16(RegClass::Hl16, 0, insts);
                        let hl = self.emit_sbc16_hl(zero, rhs, insts);
                        let [ovf_bb, done_bb] = self.alloc_vbids();
                        self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
                        Self::emit_set_const(hl, w, 0x7FFF, insts);
                        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                        self.emit_mov16(RegClass::Any16, hl, insts)
                    } else {
                        self.emit_neg16(v, insts)
                    }
                }
                (VRegWidth::W16, IrUnOp::Not) => {
                    let v = self.materialize_vreg(val, insts)?;
                    let (hi, lo) = self.emit_pair_split(v, insts);
                    let lo2 = self.emit_bitop8_const(lo, false, IrBinOp::BitXor, 0xFF, insts);
                    let hi2 = self.emit_bitop8_const(hi, false, IrBinOp::BitXor, 0xFF, insts);
                    self.emit_pair_join(hi2, lo2, insts)
                }
            };
            ValBinding::VReg(out)
        };
        self.vals.insert(dst, b);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lower_vmir_and_peep(src: &str, fn_name: &str, size_mode: bool) -> String {
        let mut ir = aun_front::compile_str(0, src).expect("front");
        ir.opt_goal = if size_mode {
            aun_ir::OptGoal::Size
        } else {
            aun_ir::OptGoal::Speed
        };
        let mut opts = crate::CompileOptions::release();
        opts.no_shadow_regs = true;
        let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        );
        let prep = aun_ir::pipeline::prepare(&ir, aun_ir::TargetArch::Z80, &prep_opts);
        let prog = prep.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(prog, &opts);
        let (fi, func) = prog
            .functions
            .iter()
            .enumerate()
            .find(|(_, f)| f.name == fn_name)
            .expect("fn");
        let v_orig = lower_mir_to_vmir(
            prog,
            func,
            &analysis.fns[fi],
            &analysis.fns,
            &analysis.fn_clobbers,
            false,
            false,
        )
        .expect("vmir");
        let mut main_asm = String::new();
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
            let mut v = v_orig.clone();
            crate::vmir::opt::optimize_vmir_pre_alloc(&mut v, size_mode);
            shadow_bank::allocate_and_switch(&mut v, &cfg).expect("alloc+switch");
            crate::vmir::verify::verify_vmir(&v, true).expect("verify_vmir");
            if is_main {
                let (slot_offs, _) = liveness::pack_live_frame_slots(&v);
                let frame_addrs: HashMap<FrameSlotId, SymExpr> = slot_offs
                    .into_iter()
                    .map(|(sid, off)| (sid, SymExpr::SymOffset("__aun_ram".into(), off as i16)))
                    .collect();
                let mut em = crate::lir::LirEmission::new();
                crate::vmir::lower::lower_vmir_to_lir(&v, &frame_addrs, &mut em).expect("lower");
                main_asm = crate::peephole::optimize_asm(&em.into_text());
            }
        }
        main_asm
    }

    #[test]
    fn shift8_runs_in_acc8_and_const_sub16_and_hi_byte_add_and_cmp16_zero_fold() {
        let src = r#"
pub fn shift_r(x: u8, n: u8) -> u8 { x >> n }
pub fn shift_l(n: u8) -> u8 { 1u8 << n }
pub fn sub_k(x: u16) -> u16 { x -% 10u16 }
pub fn add_hi(x: u16) -> u16 { x +% 0x0100u16 }
pub fn eq_zero(x: u16) -> bool { x == 0u16 }
pub fn lt_u16(a: u16, b: u16) -> bool { a < b }
pub fn ge_u16(a: u16, b: u16) -> bool { a >= b }
"#;
        let sr = lower_vmir_and_peep(src, "shift_r", false);
        assert!(
            sr.contains("srl a") && sr.contains("djnz"),
            "shift_r must shift in A via srl a + djnz:\n{sr}"
        );
        let sl = lower_vmir_and_peep(src, "shift_l", false);
        assert!(
            sl.contains("add a, a") && sl.contains("djnz"),
            "shift_l must shift in A via add a, a + djnz:\n{sl}"
        );
        let sk = lower_vmir_and_peep(src, "sub_k", false);
        assert!(
            !sk.contains("sbc hl"),
            "sub_k must lower Sub(x, const) to Add(x, -k):\n{sk}"
        );
        let ah = lower_vmir_and_peep(src, "add_hi", false);
        assert!(
            ah.contains("inc h") && !ah.contains("add hl"),
            "add_hi must emit inc h without add hl:\n{ah}"
        );
        let ez = lower_vmir_and_peep(src, "eq_zero", false);
        assert!(
            !ez.contains("sbc hl"),
            "materialized u16 == 0 must avoid sbc hl:\n{ez}"
        );
        let lt = lower_vmir_and_peep(src, "lt_u16", false);
        assert!(
            !lt.contains("ld a, 1") && !lt.contains("ld a, 0x01") && lt.contains("sbc a, a"),
            "dead ld a, 1 before sbc a, a must be removed:\n{lt}"
        );
        let ge = lower_vmir_and_peep(src, "ge_u16", false);
        assert!(
            ge.contains("sbc a, a") && ge.contains("inc a") && !ge.contains("xor"),
            "inverted materialized cmp must fold to sbc a, a; inc a:\n{ge}"
        );
    }

    #[test]
    fn issue599_fixed_and_symbolic_global_addr_offset_folding() {
        let src = r#"
target t599 : z80 {
    space MainRam : flat @ 0x0100..0xBFFF;
    stack MainStack @ 0xBF00..0xBFFF;
}
static mut ANIM_PACK: [u8; 8192] @ 0xD100;
static mut SYM_BUF: [u8; 64] = [0u8; 64];
const OFF: u16 = 0x1040u16;

pub fn fixed_add(idx: u8) -> u16 {
    addr_of(ANIM_PACK) +% OFF +% ((idx as u16) << 1u16)
}
pub fn fixed_comm(idx: u8) -> u16 {
    OFF +% addr_of(ANIM_PACK) +% (idx as u16)
}
pub fn fixed_sub() -> u16 {
    addr_of(ANIM_PACK) -% 0x0100u16
}
pub fn sym_add() -> u16 {
    addr_of(SYM_BUF) +% 4u16
}
"#;
        let fa = lower_vmir_and_peep(src, "fixed_add", false);
        assert!(
            fa.contains("0xE140") && !fa.contains("0xD100") && !fa.contains("0x1040"),
            "issue #599 fixed_add must fold to 0xE140:\n{fa}"
        );
        let fc = lower_vmir_and_peep(src, "fixed_comm", false);
        assert!(
            fc.contains("0xE140") && !fc.contains("0xD100"),
            "issue #599 fixed_comm must fold commuted add to 0xE140:\n{fc}"
        );
        let fs = lower_vmir_and_peep(src, "fixed_sub", false);
        assert!(
            fs.contains("0xD000") && !fs.contains("0xD100"),
            "issue #599 fixed_sub must fold to 0xD000:\n{fs}"
        );
        let sa = lower_vmir_and_peep(src, "sym_add", false);
        assert!(
            sa.contains("+ 4") && !sa.contains("add hl,"),
            "issue #599 sym_add must fold symbolic offset:\n{sa}"
        );
    }

    #[test]
    fn issue205_and_issue962_byte_boundary_and_shorter_branchless_eq_ne() {
        let src = r#"
pub fn lt256(x: u16) -> bool { x < 256u16 }
pub fn le255(x: u16) -> bool { x <= 255u16 }
pub fn ge256(x: u16) -> bool { x >= 256u16 }
pub fn lt512(x: u16) -> bool { x < 512u16 }
pub fn ge512(x: u16) -> bool { x >= 512u16 }
pub fn flipped_le(x: u16) -> bool { 256u16 <= x }
pub fn s_lt0(x: i16) -> bool { x < 0i16 }
pub fn s_ge0(x: i16) -> bool { x >= 0i16 }
pub fn s_lt_m256(x: i16) -> bool { x < -256i16 }
pub fn eq8(a: u8, b: u8) -> bool { a == b }
pub fn ne8(a: u8, b: u8) -> bool { a != b }
pub fn eq16(a: u16, b: u16) -> bool { a == b }
pub fn ne16(a: u16, b: u16) -> bool { a != b }
"#;
        for name in [
            "lt256",
            "le255",
            "ge256",
            "lt512",
            "ge512",
            "flipped_le",
            "s_lt0",
            "s_ge0",
            "s_lt_m256",
        ] {
            let asm = lower_vmir_and_peep(src, name, false);
            assert!(
                !asm.contains("sbc hl,"),
                "issue #205 {name} must not emit 16-bit sbc hl:\n{asm}"
            );
        }
        for name in ["eq8", "eq16"] {
            let asm = lower_vmir_and_peep(src, name, false);
            assert!(
                asm.contains("neg")
                    && asm.contains("sbc a, a")
                    && asm.contains("inc a")
                    && !asm.contains("and "),
                "issue #962 {name} must use neg; sbc a, a; inc a without and 1:\n{asm}"
            );
        }
        for name in ["ne8", "ne16"] {
            let asm = lower_vmir_and_peep(src, name, false);
            assert!(
                asm.contains("cp 0x01")
                    && asm.contains("sbc a, a")
                    && asm.contains("inc a")
                    && !asm.contains("and "),
                "issue #962 {name} must use cp 1; sbc a, a; inc a without and 1:\n{asm}"
            );
        }
    }
}
