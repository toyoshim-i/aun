//! Binary arithmetic, materialized comparison, and unary operator lowering for MIR -> VMIR.

use super::*;
use std::cell::Cell;

const R_A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const R_E: PhysLoc = PhysLoc::Reg8(PhysReg8::E);
const R_BC: PhysLoc = PhysLoc::Reg16(PhysReg16::BC);
const R_DE: PhysLoc = PhysLoc::Reg16(PhysReg16::DE);
const R_HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);

#[derive(Copy, Clone)]
struct BinArgs {
    dst: ValueId,
    op: IrBinOp,
    w: VRegWidth,
    signed: bool,
    frac_bits: u8,
    lhs: ValueId,
    rhs: ValueId,
}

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

    fn cur_mir_bb_idx(&self) -> usize {
        self.cur_first_block
            .as_ref()
            .map_or(self.cur_vbid.0, |b| b.id.0) as usize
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

    fn possible_bits(&self, vid: ValueId) -> u16 {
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

    fn is_low_byte_only(&self, dst: ValueId) -> bool {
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

    fn alu_op_of(op: IrBinOp) -> AluOp8 {
        match op {
            IrBinOp::Add => AluOp8::Add,
            IrBinOp::Sub => AluOp8::Sub,
            IrBinOp::BitAnd => AluOp8::And,
            IrBinOp::BitOr => AluOp8::Or,
            IrBinOp::BitXor => AluOp8::Xor,
            _ => unreachable!(),
        }
    }

    fn alloc_vbids<const N: usize>(&mut self) -> [VBlockId; N] {
        std::array::from_fn(|_| self.alloc_vbid())
    }

    fn emit_alu8_flags(op: AluOp8, lhs: VReg, rhs: VOp8, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Alu8 {
            op,
            dst: None,
            lhs,
            rhs,
        });
    }

    fn emit_alu8_in(op: AluOp8, a: VReg, rhs: VOp8, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Alu8 {
            op,
            dst: Some(a),
            lhs: a,
            rhs,
        });
    }

    fn emit_bit(bit: u8, reg: VReg, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Bit {
            bit,
            target: VOp8::VReg(reg),
        });
    }

    fn emit_set_const(dst: VReg, w: VRegWidth, val: u16, insts: &mut Vec<VmirInst>) {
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

    fn emit_add16_inplace(dst: VReg, rhs: VReg, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Add16 { dst, lhs: dst, rhs });
    }

    fn emit_shl16(&mut self, vl: VReg, k: u8, insts: &mut Vec<VmirInst>) -> VReg {
        self.emit_shift16_const(vl, IrBinOp::Shl, false, k, false, insts)
    }

    fn emit_sbc16_hl(&mut self, lhs: VReg, rhs: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        insts.push(VmirInst::ClearCarry);
        let dst = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::SbcHl { dst, lhs, rhs });
        dst
    }

    fn emit_add_neg_bias16(&mut self, hl: VReg, bias: u16, insts: &mut Vec<VmirInst>) {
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

    fn emit_neg_nonzero_inc16(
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

    fn emit_shift_left_bytes(&mut self, bytes: &[VReg], n: u8, insts: &mut Vec<VmirInst>) {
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

    fn emit_ext_byte_gpr8(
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

    fn rt1(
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

    fn rt_main(
        &mut self,
        target: &str,
        args: &[(VReg, PhysLoc)],
        ret_loc: PhysLoc,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        self.rt1(target, args, ret_loc, RegMask::MAIN_CALLER_SAVED, insts)
    }

    fn try_fold_fixed_mul_pow2(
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
        Self::emit_alu8_flags(AluOp8::Or, cnt_a, VOp8::VReg(cnt_a), insts);
        let (lp_bb, done_bb) = (self.alloc_vbid(), self.alloc_vbid());
        self.emit_cond_split(insts, Cond::Z, done_bb, lp_bb, lp_bb);
        Some((cnt_b, lp_bb, done_bb))
    }

    fn emit_neg16(&mut self, v: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let (h, l) = self.emit_pair_split(v, insts);
        let a0 = self.emit_const8(RegClass::Acc8, 0, insts);
        let a1 = self.emit_alu8(AluOp8::Sub, a0, VOp8::VReg(l), insts);
        let l2 = self.emit_mov8(RegClass::Gpr8, a1, insts);
        let a2 = self.emit_alu8(AluOp8::Sbc, a1, VOp8::VReg(a1), insts);
        let a3 = self.emit_alu8(AluOp8::Sub, a2, VOp8::VReg(h), insts);
        let h2 = self.emit_mov8(RegClass::Gpr8, a3, insts);
        self.emit_pair_join(h2, l2, insts)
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
                    if matches!(op, IrBinOp::Add | IrBinOp::Sub)
                        && let Some(k @ 1..=3) = self.const_val(a.rhs, w)
                    {
                        let mut cur = self.materialize_vreg(a.lhs, insts)?;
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
                        ValBinding::VReg(cur)
                    } else {
                        match op {
                            IrBinOp::Mul => self.lower_mul16(a, insts)?,
                            IrBinOp::Div | IrBinOp::Rem => self.lower_divrem(a, insts)?,
                            IrBinOp::Shl | IrBinOp::Shr => self.lower_shift16(a, insts)?,
                            IrBinOp::Add => {
                                if let Some(k) = self.const_val(a.rhs, w) {
                                    let v = self.materialize_vreg(a.lhs, insts)?;
                                    ValBinding::VReg(self.emit_ptr_add_const(v, k, insts))
                                } else {
                                    let (vl, vr) = (
                                        self.materialize_vreg(a.lhs, insts)?,
                                        self.materialize_vreg(a.rhs, insts)?,
                                    );
                                    let out = self.emit_mov16(RegClass::Ptr16, vl, insts);
                                    let rv = if vl == vr {
                                        out
                                    } else {
                                        self.emit_mov16(RegClass::BcDe16, vr, insts)
                                    };
                                    Self::emit_add16_inplace(out, rv, insts);
                                    ValBinding::VReg(out)
                                }
                            }
                            IrBinOp::Sub => {
                                if let (Some(cl), Some(cr)) =
                                    (self.const_val(a.lhs, w), self.const_val(a.rhs, w))
                                {
                                    ValBinding::Const16(cl.wrapping_sub(cr))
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
                                    ValBinding::VReg(self.emit_sbc16_hl(hl, rv, insts))
                                }
                            }
                            IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                                self.lower_bitop16(a, insts)?
                            }
                            _ => return None,
                        }
                    }
                }
            }
        };
        self.vals.insert(dst, b);
        Some(())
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

    fn emit_shift8_const(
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
        if op == IrBinOp::Shl && (1..=4).contains(&amt) {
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

    fn lower_shift8(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        let const_amt = match self.vals.get(&a.rhs) {
            Some(ValBinding::Const8(b)) => Some(*b),
            Some(ValBinding::Const16(w)) => Some((*w).min(8) as u8),
            _ => None,
        };
        if let Some(amt) = const_amt {
            return self.emit_shift8_const(a.lhs, a.op, a.signed, amt, insts);
        }
        if self.const_val(a.lhs, VRegWidth::W8) == Some(0) {
            return Some(ValBinding::Const8(0));
        }
        let sop = match a.op {
            IrBinOp::Shl => ShiftOp::Sla,
            IrBinOp::Shr if a.signed => ShiftOp::Sra,
            _ => ShiftOp::Srl,
        };
        let vl = self.materialize_vreg(a.lhs, insts)?;
        let out = self.emit_mov8(RegClass::Any8, vl, insts);
        let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(a.rhs, insts)?;
        insts.push(VmirInst::Shift8 {
            op: sop,
            dst: out,
            src: out,
        });
        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
        Some(ValBinding::VReg(out))
    }

    fn emit_shift16_const(
        &mut self,
        vl: VReg,
        op: IrBinOp,
        signed: bool,
        k: u8,
        low_byte_only: bool,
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
                    let m = self.emit_rotate_mask_acc8(a, true, 8 - sh, Some(0xFFu8 << sh), insts);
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
            let vl = self.materialize_vreg(a.lhs, insts)?;
            return Some(ValBinding::VReg(
                self.emit_shift16_const(vl, a.op, a.signed, amt, low_only, insts),
            ));
        }
        if self.const_val(a.lhs, VRegWidth::W16) == Some(0) {
            return Some(ValBinding::Const16(0));
        }
        let vl = self.materialize_vreg(a.lhs, insts)?;
        let out = if a.op == IrBinOp::Shl {
            let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
            let (cnt_b, lp_bb, done_bb) = self.emit_shift_guard_head(a.rhs, insts)?;
            Self::emit_add16_inplace(hl, hl, insts);
            self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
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
            self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
            self.emit_pair_join(hi, lo, insts)
        };
        Some(ValBinding::VReg(out))
    }

    fn lower_mul8(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        if let Some(ValBinding::Const8(k)) = self.vals.get(&a.rhs).cloned() {
            if let Some(ValBinding::Const8(x)) = self.vals.get(&a.lhs).cloned() {
                return Some(ValBinding::Const8(x.wrapping_mul(k)));
            }
            return match k {
                0 => Some(ValBinding::Const8(0)),
                1 => self.vals.get(&a.lhs).cloned(),
                0xFF => {
                    let acc = self.materialize_acc8(a.lhs, insts)?;
                    let a_out = self.vmir.new_vreg(RegClass::Acc8);
                    insts.push(VmirInst::Neg {
                        dst: a_out,
                        src: acc,
                    });
                    Some(ValBinding::VReg(self.emit_mov8(
                        RegClass::Any8,
                        a_out,
                        insts,
                    )))
                }
                0x80 => {
                    let acc = self.materialize_acc8(a.lhs, insts)?;
                    let m = self.emit_rotate_mask_acc8(acc, true, 1, Some(0x80), insts);
                    Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, m, insts)))
                }
                _ if k.is_power_of_two() => self.emit_shift8_const(
                    a.lhs,
                    IrBinOp::Shl,
                    false,
                    k.trailing_zeros() as u8,
                    insts,
                ),
                _ => {
                    let vl = self.materialize_vreg(a.lhs, insts)?;
                    let d = self.emit_mov8(RegClass::Gpr8, vl, insts);
                    let mut acc = self.emit_mov8(RegClass::Acc8, d, insts);
                    for bit in (0..(7 - k.leading_zeros() as usize)).rev() {
                        acc = self.emit_alu8(AluOp8::Add, acc, VOp8::VReg(acc), insts);
                        if (k & (1u8 << bit)) != 0 {
                            acc = self.emit_alu8(AluOp8::Add, acc, VOp8::VReg(d), insts);
                        }
                    }
                    Some(ValBinding::VReg(self.emit_mov8(RegClass::Any8, acc, insts)))
                }
            };
        }
        let (vl, vr) = (
            self.materialize_vreg(a.lhs, insts)?,
            self.materialize_vreg(a.rhs, insts)?,
        );
        let c = RegMask::A.union(RegMask::B).union(RegMask::DE);
        Some(ValBinding::VReg(self.rt1(
            "__aun_mul8",
            &[(vl, R_A), (vr, R_E)],
            R_A,
            c,
            insts,
        )))
    }

    fn emit_mul16_const(&mut self, vl: VReg, k: u16, insts: &mut Vec<VmirInst>) -> VReg {
        if k == 1 {
            return vl;
        }
        if k == 0xFFFF {
            return self.emit_neg16(vl, insts);
        }
        if k.is_power_of_two() {
            return self.emit_shl16(vl, k.trailing_zeros() as u8, insts);
        }
        let neg_k = k.wrapping_neg();
        if neg_k.is_power_of_two() {
            let sh = self.emit_shl16(vl, neg_k.trailing_zeros() as u8, insts);
            return self.emit_neg16(sh, insts);
        }
        if (k & 0x00FF) == 0 {
            let s = self.emit_mul16_const(vl, k >> 8, insts);
            return self.emit_shl16(s, 8, insts);
        }
        if let Some((p, is_sub)) = (k >= 257 && (k - 1).is_power_of_two())
            .then(|| ((k - 1).trailing_zeros() as u8, false))
            .or_else(|| {
                (k >= 255 && (k + 1).is_power_of_two())
                    .then(|| ((k + 1).trailing_zeros() as u8, true))
            })
        {
            let de = self.emit_mov16(RegClass::BcDe16, vl, insts);
            let sh = self.emit_shl16(vl, p, insts);
            let hl = self.emit_mov16(RegClass::Hl16, sh, insts);
            return if is_sub {
                self.emit_sbc16_hl(hl, de, insts)
            } else {
                self.emit_add16_hl(hl, de, insts)
            };
        }
        let bin = |n: u16| -> Vec<i8> {
            (0..=(15 - n.leading_zeros()))
                .map(|b| i8::from((n >> b) & 1 != 0))
                .collect()
        };
        let naf = |mut n: u32| -> Vec<i8> {
            let mut d = Vec::with_capacity(17);
            while n > 0 {
                let s = if (n & 1) != 0 { 2 - (n & 3) as i8 } else { 0 };
                n = ((n as i32 - i32::from(s)) as u32) >> 1;
                d.push(s);
            }
            d
        };
        let size_mode = self.program.fn_opt_goal(self.func.id) == OptGoal::Size
            && self.func.cycle_budget.is_none();
        let score = |digits: &[i8], neg: bool| -> (usize, usize) {
            let sh = digits.len() - 1;
            let adds = digits[..sh].iter().filter(|&&x| x > 0).count();
            let subs = digits[..sh].iter().filter(|&&x| x < 0).count();
            let b = sh + adds + 3 * subs + if neg { 6 } else { 0 };
            let t = 11 * (sh + adds) + 19 * subs + if neg { 24 } else { 0 };
            if size_mode { (b, t) } else { (t, b) }
        };
        let (digits, negate) = [
            (bin(k), false),
            (naf(u32::from(k)), false),
            (bin(neg_k), true),
            (naf(u32::from(neg_k)), true),
        ]
        .into_iter()
        .min_by_key(|(d, neg)| score(d, *neg))
        .unwrap();
        let de = self.emit_mov16(RegClass::BcDe16, vl, insts);
        let mut hl = self.emit_mov16(RegClass::Hl16, de, insts);
        for &d in digits[..digits.len() - 1].iter().rev() {
            hl = self.emit_add16_hl(hl, hl, insts);
            if d > 0 {
                hl = self.emit_add16_hl(hl, de, insts);
            } else if d < 0 {
                hl = self.emit_sbc16_hl(hl, de, insts);
            }
        }
        if negate {
            self.emit_neg16(hl, insts)
        } else {
            hl
        }
    }

    fn emit_mul16_djnz_loop(
        &mut self,
        wide_v: VReg,
        narrow_lo: VReg,
        nbits: u8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let a0 = self.emit_mov8(RegClass::Acc8, narrow_lo, insts);
        let a = self.emit_rotate_mask_acc8(a0, true, 8 - nbits, None, insts);
        let de = self.emit_mov16(RegClass::BcDe16, wide_v, insts);
        let hl = self.emit_const16(RegClass::Hl16, 0, insts);
        let cnt_b = self.emit_const8(RegClass::B8, nbits, insts);
        let [lp_bb, add_bb, sk_bb, done_bb] = self.alloc_vbids();
        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
        Self::emit_add16_inplace(hl, hl, insts);
        Self::emit_alu8_in(AluOp8::Add, a, VOp8::VReg(a), insts);
        self.emit_cond_split(insts, Cond::NC, sk_bb, add_bb, add_bb);
        Self::emit_add16_inplace(hl, de, insts);
        self.split_cur_block(insts, VmirTerm::Jump(sk_bb), sk_bb);
        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
        hl
    }

    fn lower_mul16(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        if let Some(ValBinding::Const16(k)) = self.vals.get(&a.rhs).cloned() {
            if let Some(ValBinding::Const16(x)) = self.vals.get(&a.lhs).cloned() {
                return Some(ValBinding::Const16(x.wrapping_mul(k)));
            }
            return match k {
                0 => Some(ValBinding::Const16(0)),
                1 => self.vals.get(&a.lhs).cloned(),
                _ => {
                    let vl = self.materialize_vreg(a.lhs, insts)?;
                    Some(ValBinding::VReg(self.emit_mul16_const(vl, k, insts)))
                }
            };
        }
        let (l_bits, r_bits) = (self.possible_bits(a.lhs), self.possible_bits(a.rhs));
        let (wide_id, narrow_id, narrow_bits) = if r_bits <= l_bits {
            (a.lhs, a.rhs, r_bits)
        } else {
            (a.rhs, a.lhs, l_bits)
        };
        if narrow_bits == 0 {
            return Some(ValBinding::Const16(0));
        }
        let (wide_v, narrow_v) = (
            self.materialize_vreg(wide_id, insts)?,
            self.materialize_vreg(narrow_id, insts)?,
        );
        let out = if narrow_bits <= 0x000F {
            let nbits = (16 - narrow_bits.leading_zeros()) as u8;
            let (_, narrow_lo) = self.emit_pair_split(narrow_v, insts);
            let size_mode = self.program.fn_opt_goal(self.func.id) == OptGoal::Size
                && self.func.cycle_budget.is_none();
            if nbits == 1 {
                let res = self.emit_const16(RegClass::Any16, 0, insts);
                let acc = self.emit_mov8(RegClass::Acc8, narrow_lo, insts);
                insts.push(VmirInst::Rrca { dst: acc, src: acc });
                let [set_bb, done_bb] = self.alloc_vbids();
                self.emit_cond_split(insts, Cond::NC, done_bb, set_bb, set_bb);
                insts.push(VmirInst::Mov16 {
                    dst: res,
                    src: wide_v,
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                res
            } else if nbits == 4 && size_mode {
                self.emit_mul16_djnz_loop(wide_v, narrow_lo, 4, insts)
            } else {
                let de = self.emit_mov16(RegClass::BcDe16, wide_v, insts);
                let hl = self.emit_const16(RegClass::Hl16, 0, insts);
                let acc = self.emit_mov8(RegClass::Acc8, narrow_lo, insts);
                for bit in (1..nbits).rev() {
                    let [add_bb, sk_bb] = self.alloc_vbids();
                    Self::emit_bit(bit, acc, insts);
                    self.emit_cond_split(insts, Cond::Z, sk_bb, add_bb, add_bb);
                    Self::emit_add16_inplace(hl, de, insts);
                    self.split_cur_block(insts, VmirTerm::Jump(sk_bb), sk_bb);
                    Self::emit_add16_inplace(hl, hl, insts);
                }
                let [add0_bb, done_bb] = self.alloc_vbids();
                insts.push(VmirInst::Rrca { dst: acc, src: acc });
                self.emit_cond_split(insts, Cond::NC, done_bb, add0_bb, add0_bb);
                Self::emit_add16_inplace(hl, de, insts);
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                hl
            }
        } else if narrow_bits <= 0x00FF {
            let (_, narrow_lo) = self.emit_pair_split(narrow_v, insts);
            let hot_speed = self.program.fn_opt_goal(self.func.id) == OptGoal::Speed
                && (self.func.is_hot || self.fa.is_loop_hot || self.func.cycle_budget.is_some());
            if hot_speed {
                self.emit_mul16_djnz_loop(wide_v, narrow_lo, 8, insts)
            } else {
                let c = RegMask::A.union(RegMask::B).union(RegMask::HL);
                self.rt1(
                    "__aun_mul16x8",
                    &[(wide_v, R_DE), (narrow_lo, R_A)],
                    R_HL,
                    c,
                    insts,
                )
            }
        } else if self.is_low_byte_only(a.dst) {
            let ((_, wl), (_, nl)) = (
                self.emit_pair_split(wide_v, insts),
                self.emit_pair_split(narrow_v, insts),
            );
            let c = RegMask::A.union(RegMask::B).union(RegMask::DE);
            let lo = self.rt1("__aun_mul8", &[(wl, R_A), (nl, R_E)], R_A, c, insts);
            let lo = self.emit_mov8(RegClass::Gpr8, lo, insts);
            self.emit_pair_join(lo, lo, insts)
        } else {
            let c = RegMask::A.union(RegMask::BC).union(RegMask::HL);
            self.rt1(
                "__aun_mul16",
                &[(wide_v, R_DE), (narrow_v, R_HL)],
                R_HL,
                c,
                insts,
            )
        };
        Some(ValBinding::VReg(out))
    }

    fn should_inline_signed_pow2_divrem(&self, w: VRegWidth) -> bool {
        if self.program.fn_opt_goal(self.func.id) == OptGoal::Speed
            || self.func.cycle_budget.is_some()
        {
            return true;
        }
        let (want_sz, max_p2) = match w {
            VRegWidth::W8 => (1u16, 64i64),
            VRegWidth::W16 => (2u16, 16384i64),
        };
        let mut pow2_sites = 0usize;
        for f in &self.program.functions {
            let consts: HashMap<ValueId, i64> = f
                .blocks
                .iter()
                .flat_map(|bb| bb.insts.iter())
                .filter_map(|i| match i {
                    IrInst::ConstInt { dst, val, .. } => Some((*dst, *val)),
                    _ => None,
                })
                .collect();
            for inst in f.blocks.iter().flat_map(|bb| bb.insts.iter()) {
                if let IrInst::BinOp { op, ty, rhs, .. } = inst
                    && matches!(op, IrBinOp::Div | IrBinOp::Rem)
                    && self.program.type_size(ty) == want_sz
                    && is_signed_int(ty)
                {
                    let is_p2 = !matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits != 0)
                        && consts.get(rhs).is_some_and(|&c| {
                            (2..=max_p2).contains(&c) && (c as u16).is_power_of_two()
                        });
                    if !is_p2 || {
                        pow2_sites += 1;
                        pow2_sites > 6
                    } {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn lower_signed_pow2_divrem(
        &mut self,
        a: BinArgs,
        c: u16,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        let (k, bias) = (c.trailing_zeros() as u8, c - 1);
        let vl = self.materialize_vreg(a.lhs, insts)?;
        let out = match (a.w, a.op) {
            (VRegWidth::W8, IrBinOp::Div) => {
                let acc = self.emit_mov8(RegClass::Acc8, vl, insts);
                let [neg_bb, pos_bb] = self.alloc_vbids();
                Self::emit_bit(7, acc, insts);
                self.emit_cond_split(insts, Cond::Z, pos_bb, neg_bb, neg_bb);
                if bias == 1 {
                    insts.push(VmirInst::Inc8 { dst: acc, src: acc });
                } else {
                    Self::emit_alu8_in(AluOp8::Add, acc, VOp8::Imm(bias as u8), insts);
                }
                self.split_cur_block(insts, VmirTerm::Jump(pos_bb), pos_bb);
                self.emit_shift8_n(ShiftOp::Sra, RegClass::Any8, acc, k, insts)
            }
            (VRegWidth::W8, IrBinOp::Rem) => {
                let mask = bias as u8;
                let acc = self.emit_mov8(RegClass::Acc8, vl, insts);
                let [chk_bb, neg_bb, done_bb] = self.alloc_vbids();
                Self::emit_alu8_in(AluOp8::And, acc, VOp8::Imm(mask), insts);
                self.emit_cond_split(insts, Cond::Z, done_bb, chk_bb, chk_bb);
                Self::emit_bit(7, vl, insts);
                self.emit_cond_split(insts, Cond::Z, done_bb, neg_bb, neg_bb);
                Self::emit_alu8_in(AluOp8::Or, acc, VOp8::Imm(!mask), insts);
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                self.emit_mov8(RegClass::Any8, acc, insts)
            }
            (VRegWidth::W16, IrBinOp::Div) => {
                let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                self.emit_add_neg_bias16(hl, bias, insts);
                let low_only = self.is_low_byte_only(a.dst);
                self.emit_shift16_const(hl, IrBinOp::Shr, true, k, low_only, insts)
            }
            (VRegWidth::W16, IrBinOp::Rem) => {
                let (h, l) = self.emit_pair_split(vl, insts);
                let [chk_bb, neg_bb, pos_bb, done_bb] = self.alloc_vbids();
                let out_hi = self.vmir.new_vreg(RegClass::Gpr8);
                let out_lo = if k <= 7 {
                    self.vmir.new_vreg(RegClass::Gpr8)
                } else {
                    l
                };
                let (a_rem, d_hi) = if k <= 7 {
                    let a0 = self.emit_mov8(RegClass::Acc8, l, insts);
                    (
                        self.emit_alu8(AluOp8::And, a0, VOp8::Imm(bias as u8), insts),
                        h,
                    )
                } else if k == 8 {
                    let a0 = self.emit_mov8(RegClass::Acc8, l, insts);
                    Self::emit_alu8_flags(AluOp8::Or, a0, VOp8::VReg(a0), insts);
                    (a0, h)
                } else {
                    let a0 = self.emit_mov8(RegClass::Acc8, h, insts);
                    let a1 = self.emit_alu8(AluOp8::And, a0, VOp8::Imm((bias >> 8) as u8), insts);
                    let dh = self.emit_mov8(RegClass::Gpr8, a1, insts);
                    Self::emit_alu8_flags(AluOp8::Or, a1, VOp8::VReg(l), insts);
                    (a1, dh)
                };
                self.emit_cond_split(insts, Cond::Z, pos_bb, chk_bb, chk_bb);
                Self::emit_bit(7, h, insts);
                self.emit_cond_split(insts, Cond::Z, pos_bb, neg_bb, neg_bb);
                if k <= 7 {
                    let a2 = self.emit_alu8(AluOp8::Or, a_rem, VOp8::Imm(!(bias as u8)), insts);
                    insts.push(VmirInst::Mov8 {
                        dst: out_lo,
                        src: a2,
                    });
                    Self::emit_set_const(out_hi, VRegWidth::W8, 0xFF, insts);
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), pos_bb);
                    insts.push(VmirInst::Mov8 {
                        dst: out_lo,
                        src: a_rem,
                    });
                    Self::emit_set_const(out_hi, VRegWidth::W8, 0, insts);
                } else if k == 8 {
                    Self::emit_set_const(out_hi, VRegWidth::W8, 0xFF, insts);
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), pos_bb);
                    Self::emit_set_const(out_hi, VRegWidth::W8, 0, insts);
                } else {
                    let a2 = self.emit_mov8(RegClass::Acc8, d_hi, insts);
                    let a3 = self.emit_alu8(AluOp8::Or, a2, VOp8::Imm(!((bias >> 8) as u8)), insts);
                    insts.push(VmirInst::Mov8 {
                        dst: out_hi,
                        src: a3,
                    });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), pos_bb);
                    insts.push(VmirInst::Mov8 {
                        dst: out_hi,
                        src: d_hi,
                    });
                }
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                self.emit_pair_join(out_hi, out_lo, insts)
            }
            _ => unreachable!(),
        };
        Some(ValBinding::VReg(out))
    }

    fn lower_divrem(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        if let (Some(cl), Some(cr)) = (self.const_val(a.lhs, a.w), self.const_val(a.rhs, a.w))
            && cr != 0
        {
            let res = match (a.w, a.op, a.signed) {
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
            return Some(Self::const_binding(a.w, res));
        }
        if let Some(cr) = self.const_val(a.rhs, a.w) {
            if cr == 1 {
                return if a.op == IrBinOp::Div {
                    self.vals.get(&a.lhs).cloned()
                } else {
                    Some(Self::const_binding(a.w, 0))
                };
            }
            let max_p2 = if a.w == VRegWidth::W8 { 64 } else { 16384 };
            if a.signed
                && (2..=max_p2).contains(&cr)
                && cr.is_power_of_two()
                && self.should_inline_signed_pow2_divrem(a.w)
            {
                return self.lower_signed_pow2_divrem(a, cr, insts);
            }
        }
        let (vl, vr) = (
            self.materialize_vreg(a.lhs, insts)?,
            self.materialize_vreg(a.rhs, insts)?,
        );
        let out = match a.w {
            VRegWidth::W8 => {
                let clob = if a.signed {
                    RegMask::A.union(RegMask::BC).union(RegMask::DE)
                } else {
                    RegMask::A.union(RegMask::B).union(RegMask::DE)
                };
                let target = match (a.op, a.signed) {
                    (IrBinOp::Div, false) => "__aun_udiv8",
                    (IrBinOp::Rem, false) => "__aun_urem8",
                    (IrBinOp::Div, true) => "__aun_sdiv8",
                    _ => "__aun_srem8",
                };
                self.rt1(target, &[(vl, R_A), (vr, R_E)], R_A, clob, insts)
            }
            VRegWidth::W16 => {
                let target = match (a.op, a.signed) {
                    (IrBinOp::Div, false) => "__aun_udiv16",
                    (IrBinOp::Rem, false) => "__aun_urem16",
                    (IrBinOp::Div, true) => "__aun_sdiv16",
                    _ => "__aun_srem16",
                };
                self.rt_main(target, &[(vl, R_HL), (vr, R_DE)], R_HL, insts)
            }
        };
        Some(ValBinding::VReg(out))
    }

    /// Emits bank-safe signed overflow clamping immediately after a P/V-setting instruction:
    /// tests bit 7 of the wrapped result in `ovf_bb` (never relying on `S` across an edge) so
    /// wrapped negative (bit 7 == 1, NZ) clamps to `MAX` and wrapped non-negative clamps to `MIN`.
    fn emit_signed_ovf_clamp(&mut self, res_vreg: VReg, w: VRegWidth, insts: &mut Vec<VmirInst>) {
        let [ovf_bb, pos_bb, neg_bb, done_bb] = self.alloc_vbids();
        self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
        let sign_byte = match w {
            VRegWidth::W8 => res_vreg,
            VRegWidth::W16 => self.emit_pair_split(res_vreg, insts).0,
        };
        Self::emit_bit(7, sign_byte, insts);
        self.emit_cond_split(insts, Cond::NZ, pos_bb, neg_bb, pos_bb);
        let (max_v, min_v) = match w {
            VRegWidth::W8 => (0x7F, 0x80),
            VRegWidth::W16 => (0x7FFF, 0x8000),
        };
        Self::emit_set_const(res_vreg, w, max_v, insts);
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), neg_bb);
        Self::emit_set_const(res_vreg, w, min_v, insts);
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
    }

    fn lower_saturating_add_sub(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        let (op, w, signed) = (a.op, a.w, a.signed);
        let (lhs, rhs) = if op == IrBinOp::Add
            && self.const_val(a.lhs, w).is_some()
            && self.const_val(a.rhs, w).is_none()
        {
            (a.rhs, a.lhs)
        } else {
            (a.lhs, a.rhs)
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
            return Some(Self::const_binding(w, res));
        }
        if self.const_val(rhs, w) == Some(0) {
            return self.vals.get(&lhs).cloned();
        }
        let out = match w {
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
                    self.emit_mov8(RegClass::Any8, a2, insts)
                } else {
                    let acc = self.materialize_acc8(lhs, insts)?;
                    let rhs_op = self.materialize_vop8(rhs)?;
                    // Place `CondJump` IMMEDIATELY after `Alu8` (never insert `Mov8` between them).
                    Self::emit_alu8_in(Self::alu_op_of(op), acc, rhs_op, insts);
                    if !signed {
                        let [sat_bb, done_bb] = self.alloc_vbids();
                        self.emit_cond_split(insts, Cond::NC, done_bb, sat_bb, sat_bb);
                        Self::emit_set_const(
                            acc,
                            w,
                            if op == IrBinOp::Add { 0xFF } else { 0 },
                            insts,
                        );
                        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                    } else {
                        self.emit_signed_ovf_clamp(acc, w, insts);
                    }
                    self.emit_mov8(RegClass::Any8, acc, insts)
                }
            }
            VRegWidth::W16 => {
                let (vl, vr) = (
                    self.materialize_vreg(lhs, insts)?,
                    self.materialize_vreg(rhs, insts)?,
                );
                let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
                let rv = if vl == vr {
                    hl
                } else {
                    self.emit_mov16(RegClass::BcDe16, vr, insts)
                };
                if !signed {
                    if op == IrBinOp::Add {
                        Self::emit_add16_inplace(hl, rv, insts);
                    } else {
                        insts.push(VmirInst::ClearCarry);
                        insts.push(VmirInst::SbcHl {
                            dst: hl,
                            lhs: hl,
                            rhs: rv,
                        });
                    }
                    let [sat_bb, done_bb] = self.alloc_vbids();
                    self.emit_cond_split(insts, Cond::NC, done_bb, sat_bb, sat_bb);
                    Self::emit_set_const(hl, w, if op == IrBinOp::Add { 0xFFFF } else { 0 }, insts);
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
                    self.emit_signed_ovf_clamp(hl, w, insts);
                }
                self.emit_mov16(RegClass::Any16, hl, insts)
            }
        };
        Some(ValBinding::VReg(out))
    }

    fn lower_saturating_mul(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if a.frac_bits >= 32 {
            return None;
        }
        if let (Some(cl), Some(cr)) = (self.const_val(a.lhs, a.w), self.const_val(a.rhs, a.w)) {
            let res = match (a.w, a.signed) {
                (VRegWidth::W8, false) => {
                    ((u32::from(cl) * u32::from(cr)) >> a.frac_bits).min(0xFF) as u16
                }
                (VRegWidth::W8, true) => {
                    let p = (i32::from(cl as u8 as i8) * i32::from(cr as u8 as i8)) >> a.frac_bits;
                    u16::from(p.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8 as u8)
                }
                (VRegWidth::W16, false) => {
                    ((u32::from(cl) * u32::from(cr)) >> a.frac_bits).min(0xFFFF) as u16
                }
                (VRegWidth::W16, true) => {
                    let p = (i32::from(cl as i16) * i32::from(cr as i16)) >> a.frac_bits;
                    p.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16 as u16
                }
            };
            return Some(Self::const_binding(a.w, res));
        }
        if self.const_val(a.lhs, a.w) == Some(0) || self.const_val(a.rhs, a.w) == Some(0) {
            return Some(Self::const_binding(a.w, 0));
        }
        if a.frac_bits == 0 {
            if self.const_val(a.rhs, a.w) == Some(1) {
                return self.vals.get(&a.lhs).cloned();
            }
            if self.const_val(a.lhs, a.w) == Some(1) {
                return self.vals.get(&a.rhs).cloned();
            }
        }
        let (lhs16, rhs16) = match a.w {
            VRegWidth::W8 => (
                self.extend_val8_to_16(a.lhs, a.signed, insts)?,
                self.extend_val8_to_16(a.rhs, a.signed, insts)?,
            ),
            VRegWidth::W16 => (
                self.materialize_vreg(a.lhs, insts)?,
                self.materialize_vreg(a.rhs, insts)?,
            ),
        };
        let fb_v = self.emit_const8(RegClass::Any8, a.frac_bits, insts);
        let (target, ret_loc) = match (a.w, a.signed) {
            (VRegWidth::W8, false) => ("__aun_umulsat8", R_A),
            (VRegWidth::W8, true) => ("__aun_smulsat8", R_A),
            (VRegWidth::W16, false) => ("__aun_umulsat16", R_HL),
            (VRegWidth::W16, true) => ("__aun_smulsat16", R_HL),
        };
        Some(ValBinding::VReg(self.rt_main(
            target,
            &[(lhs16, R_DE), (rhs16, R_BC), (fb_v, R_A)],
            ret_loc,
            insts,
        )))
    }

    fn lower_fixed8_mul_div(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if a.frac_bits >= 16 {
            return None;
        }
        if matches!(a.op, IrBinOp::Mul | IrBinOp::MulFixedTrunc) {
            if let (Some(ValBinding::Const8(cl)), Some(ValBinding::Const8(cr))) = (
                self.vals.get(&a.lhs).cloned(),
                self.vals.get(&a.rhs).cloned(),
            ) {
                let raw = if a.signed {
                    let p = i32::from(cl as i8) * i32::from(cr as i8);
                    if a.op == IrBinOp::MulFixedTrunc && p < 0 {
                        -((-p) >> a.frac_bits)
                    } else {
                        p >> a.frac_bits
                    }
                } else {
                    ((u32::from(cl) * u32::from(cr)) >> a.frac_bits) as i32
                };
                return Some(ValBinding::Const8(raw as u8));
            }
            if (a.op == IrBinOp::Mul || !a.signed)
                && let Some(b) = self.try_fold_fixed_mul_pow2(a, insts)?
            {
                return Some(b);
            }
            let (lhs16, rhs16) = (
                self.extend_val8_to_16(a.lhs, a.signed, insts)?,
                self.extend_val8_to_16(a.rhs, a.signed, insts)?,
            );
            let helper = if a.signed {
                "__aun_muls16_32"
            } else {
                "__aun_mulu16_32"
            };
            let prod_lo16 = self.rt_main(helper, &[(lhs16, R_DE), (rhs16, R_BC)], R_DE, insts);
            let prod = self.emit_mov16(RegClass::Hl16, prod_lo16, insts);
            if a.op == IrBinOp::MulFixedTrunc && a.signed {
                self.emit_add_neg_bias16(prod, (1u16 << a.frac_bits) - 1, insts);
            }
            let shifted =
                self.emit_shift16_const(prod, IrBinOp::Shr, a.signed, a.frac_bits, true, insts);
            return Some(ValBinding::VReg(self.emit_pair_split(shifted, insts).1));
        }

        // 1B Fixed Div: `((lhs << frac_bits) / rhs)` via 16-bit signed/unsigned div.
        if let (Some(ValBinding::Const8(cl)), Some(ValBinding::Const8(cr))) = (
            self.vals.get(&a.lhs).cloned(),
            self.vals.get(&a.rhs).cloned(),
        ) && cr != 0
        {
            let raw = if a.signed {
                i16::from(cl as i8)
                    .wrapping_shl(u32::from(a.frac_bits))
                    .wrapping_div(i16::from(cr as i8)) as u8
            } else {
                (u16::from(cl).wrapping_shl(u32::from(a.frac_bits)) / u16::from(cr)) as u8
            };
            return Some(ValBinding::Const8(raw));
        }
        let lhs16 = self.extend_val8_to_16(a.lhs, a.signed, insts)?;
        let num16 = self.emit_shl16(lhs16, a.frac_bits, insts);
        let den16 = self.extend_val8_to_16(a.rhs, a.signed, insts)?;
        let helper = if a.signed {
            "__aun_sdiv16"
        } else {
            "__aun_udiv16"
        };
        let quot16 = self.rt_main(helper, &[(num16, R_HL), (den16, R_DE)], R_HL, insts);
        Some(ValBinding::VReg(self.emit_pair_split(quot16, insts).1))
    }

    fn lower_fixed16_mul_div(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if a.frac_bits > 16 {
            return None;
        }
        if a.op == IrBinOp::Div {
            return self.lower_fixed16_div(a, insts);
        }
        if let (Some(ValBinding::Const16(cl)), Some(ValBinding::Const16(cr))) = (
            self.vals.get(&a.lhs).cloned(),
            self.vals.get(&a.rhs).cloned(),
        ) {
            let raw = if a.signed {
                let p = i64::from(cl as i16) * i64::from(cr as i16);
                if a.op == IrBinOp::MulFixedTrunc && p < 0 {
                    -((-p) >> a.frac_bits)
                } else {
                    p >> a.frac_bits
                }
            } else {
                ((u64::from(cl) * u64::from(cr)) >> a.frac_bits) as i64
            };
            return Some(ValBinding::Const16(raw as u16));
        }
        if (a.op == IrBinOp::Mul || !a.signed)
            && let Some(b) = self.try_fold_fixed_mul_pow2(a, insts)?
        {
            return Some(b);
        }
        let (vl, vr) = (
            self.materialize_vreg(a.lhs, insts)?,
            self.materialize_vreg(a.rhs, insts)?,
        );
        if a.frac_bits == 8 {
            let target = match (a.signed, a.op == IrBinOp::MulFixedTrunc) {
                (true, true) => "__aun_mulfix_s16_trunc",
                (true, false) => "__aun_mulfix_s16",
                _ => "__aun_mulfix_u16",
            };
            return Some(ValBinding::VReg(self.rt_main(
                target,
                &[(vl, R_HL), (vr, R_DE)],
                R_HL,
                insts,
            )));
        }
        if a.frac_bits < 8 {
            let (hl_res, e_res) = (
                self.vmir.new_vreg(RegClass::Gpr16),
                self.vmir.new_vreg(RegClass::Gpr8),
            );
            let target = if a.signed {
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
            for _ in 0..(8 - a.frac_bits) {
                e = self.emit_shift8_n(ShiftOp::Sla, RegClass::Gpr8, e, 1, insts);
                lo = self.emit_shift8_n(ShiftOp::Rl, RegClass::Gpr8, lo, 1, insts);
                hi = self.emit_shift8_n(ShiftOp::Rl, RegClass::Gpr8, hi, 1, insts);
            }
            let out = self.emit_pair_join(hi, lo, insts);
            if a.op == IrBinOp::MulFixedTrunc && a.signed {
                self.emit_neg_nonzero_inc16(hi, e, e, out, insts);
            }
            return Some(ValBinding::VReg(out));
        }

        // `frac_bits in 9..=16`: widen via `__aun_muls16_32` / `__aun_mulu16_32` (`HLDE = DE * BC`).
        let target = if a.signed {
            "__aun_muls16_32"
        } else {
            "__aun_mulu16_32"
        };
        if a.frac_bits == 16 && !(a.op == IrBinOp::MulFixedTrunc && a.signed) {
            return Some(ValBinding::VReg(self.rt_main(
                target,
                &[(vl, R_DE), (vr, R_BC)],
                R_HL,
                insts,
            )));
        }
        let (hi16, lo16) = (
            self.vmir.new_vreg(RegClass::Gpr16),
            self.vmir.new_vreg(RegClass::Gpr16),
        );
        Self::emit_rt_call(
            target,
            &[(vl, R_DE), (vr, R_BC)],
            &[(hi16, R_HL), (lo16, R_DE)],
            RegMask::MAIN_CALLER_SAVED,
            insts,
        );
        if a.frac_bits == 16 {
            let ((h, _), (d, e)) = (
                self.emit_pair_split(hi16, insts),
                self.emit_pair_split(lo16, insts),
            );
            self.emit_neg_nonzero_inc16(h, d, e, hi16, insts);
            return Some(ValBinding::VReg(hi16));
        }
        let (mut h, mut l) = self.emit_pair_split(hi16, insts);
        let (mut d, e) = self.emit_pair_split(lo16, insts);
        let sh = a.frac_bits - 8;
        let rem = if a.op == IrBinOp::MulFixedTrunc && a.signed {
            let a0 = self.emit_mov8(RegClass::Acc8, d, insts);
            let a1 = self.emit_alu8(AluOp8::And, a0, VOp8::Imm((1u8 << sh) - 1), insts);
            let a2 = self.emit_alu8(AluOp8::Or, a1, VOp8::VReg(e), insts);
            Some(self.emit_mov8(RegClass::Gpr8, a2, insts))
        } else {
            None
        };
        let hi_op = if a.signed { ShiftOp::Sra } else { ShiftOp::Srl };
        for _ in 0..sh {
            h = self.emit_shift8_n(hi_op, RegClass::Gpr8, h, 1, insts);
            l = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, l, 1, insts);
            d = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, d, 1, insts);
        }
        let out = self.emit_pair_join(l, d, insts);
        if let Some(rem) = rem {
            self.emit_neg_nonzero_inc16(h, rem, rem, out, insts);
        }
        Some(ValBinding::VReg(out))
    }

    /// 16-bit Fixed Div: `((lhs << frac_bits) / rhs)` via `__aun_sdiv32` / `__aun_udiv32`
    /// (`HLDE` = dividend, stacked `[sp+2..5]` = divisor pushed `hi16` then `lo16`, returns `DE` lo16).
    fn lower_fixed16_div(&mut self, a: BinArgs, insts: &mut Vec<VmirInst>) -> Option<ValBinding> {
        if let (Some(ValBinding::Const16(cl)), Some(ValBinding::Const16(cr))) = (
            self.vals.get(&a.lhs).cloned(),
            self.vals.get(&a.rhs).cloned(),
        ) && cr != 0
        {
            let raw = if a.signed {
                i32::from(cl as i16)
                    .wrapping_shl(u32::from(a.frac_bits))
                    .wrapping_div(i32::from(cr as i16)) as u16
            } else {
                (u32::from(cl).wrapping_shl(u32::from(a.frac_bits)) / u32::from(cr)) as u16
            };
            return Some(ValBinding::Const16(raw));
        }

        // Push 32-bit sign/zero-extended divisor (`rhs_hi` first, then `rhs_lo`) before shifting
        // `lhs` so `rhs` frees its registers during the numerator shift.
        if let Some(ValBinding::Const16(cr)) = self.vals.get(&a.rhs).cloned() {
            let hi_val = if a.signed && (cr as i16) < 0 {
                0xFFFF
            } else {
                0
            };
            let rhs_hi = self.emit_const16(RegClass::Any16, hi_val, insts);
            let rhs_lo = self.emit_const16(RegClass::Any16, cr, insts);
            insts.push(VmirInst::Push16(rhs_hi));
            insts.push(VmirInst::Push16(rhs_lo));
        } else {
            let vr = self.materialize_vreg(a.rhs, insts)?;
            let rhs_hi = if a.signed {
                let (d, _) = self.emit_pair_split(vr, insts);
                let m = self.emit_sign_mask_acc8(d, insts);
                self.emit_pair_join(m, m, insts)
            } else {
                self.emit_const16(RegClass::Any16, 0, insts)
            };
            insts.push(VmirInst::Push16(rhs_hi));
            insts.push(VmirInst::Push16(vr));
        }

        let (num_hi, num_lo) = if let Some(ValBinding::Const16(cl)) = self.vals.get(&a.lhs).cloned()
        {
            let num = if a.signed {
                i32::from(cl as i16).wrapping_shl(u32::from(a.frac_bits)) as u32
            } else {
                u32::from(cl).wrapping_shl(u32::from(a.frac_bits))
            };
            (
                self.emit_const16(RegClass::Any16, (num >> 16) as u16, insts),
                self.emit_const16(RegClass::Any16, num as u16, insts),
            )
        } else {
            let vl = self.materialize_vreg(a.lhs, insts)?;
            match a.frac_bits {
                16 => (vl, self.emit_const16(RegClass::Any16, 0, insts)),
                8 => {
                    let (d, e) = self.emit_pair_split(vl, insts);
                    let ext = self.emit_ext_byte_gpr8(d, a.signed, insts);
                    let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                    (
                        self.emit_pair_join(ext, d, insts),
                        self.emit_pair_join(e, zero, insts),
                    )
                }
                1..=7 => {
                    let (d, e) = self.emit_pair_split(vl, insts);
                    let h = self.emit_ext_byte_gpr8(d, a.signed, insts);
                    let l = self.emit_mov8(RegClass::Gpr8, h, insts);
                    self.emit_shift_left_bytes(&[e, d, l, h], a.frac_bits, insts);
                    (
                        self.emit_pair_join(h, l, insts),
                        self.emit_pair_join(d, e, insts),
                    )
                }
                _ => {
                    let (l, d) = self.emit_pair_split(vl, insts);
                    let h = self.emit_ext_byte_gpr8(l, a.signed, insts);
                    self.emit_shift_left_bytes(&[d, l, h], a.frac_bits - 8, insts);
                    let zero = self.emit_const8(RegClass::Gpr8, 0, insts);
                    (
                        self.emit_pair_join(h, l, insts),
                        self.emit_pair_join(d, zero, insts),
                    )
                }
            }
        };

        let helper = if a.signed {
            "__aun_sdiv32"
        } else {
            "__aun_udiv32"
        };
        let out = self.rt_main(helper, &[(num_hi, R_HL), (num_lo, R_DE)], R_DE, insts);
        for _ in 0..2 {
            let pop = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::BC));
            insts.push(VmirInst::Pop16(pop));
        }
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

        let (flag_acc, invert) = if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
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
            };
            // `cp 1` sets C=1 iff `diff_a == 0` (`Eq`); `neg` sets C=1 iff `diff_a != 0` (`Ne`).
            let fa = if op == IrBinOp::Eq {
                Self::emit_alu8_flags(AluOp8::Cp, diff_a, VOp8::Imm(1), insts);
                diff_a
            } else {
                let n = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Neg {
                    dst: n,
                    src: diff_a,
                });
                n
            };
            (fa, false)
        } else {
            // Branchless ordered comparisons `<` / `>=` / `>` / `<=` via `C` flag (`sbc a, a`).
            let (a_val, b_val, inv) = match op {
                IrBinOp::Lt => (lhs, rhs, false),
                IrBinOp::Ge => (lhs, rhs, true),
                IrBinOp::Gt => (rhs, lhs, false),
                IrBinOp::Le => (rhs, lhs, true),
                _ => return None,
            };
            let fa = match w {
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
                    let (va, vb) = (
                        self.materialize_vreg(a_val, insts)?,
                        self.materialize_vreg(b_val, insts)?,
                    );
                    let mut bias16 = |v: VReg| {
                        if !signed {
                            return v;
                        }
                        let (hi, lo) = self.emit_pair_split(v, insts);
                        let hi2 = self.emit_bitop8_const(hi, false, IrBinOp::BitXor, 0x80, insts);
                        self.emit_pair_join(hi2, lo, insts)
                    };
                    let (va_u, vb_u) = (bias16(va), bias16(vb));
                    let hl = self.emit_mov16(RegClass::Hl16, va_u, insts);
                    let rr = self.emit_mov16(RegClass::BcDe16, vb_u, insts);
                    // `dummy = 1` before `SbcHl` pins `AF` bank and avoids `ld a, 0 -> xor a` clobber.
                    let dummy = self.emit_const8(RegClass::Acc8, 1, insts);
                    let _ = self.emit_sbc16_hl(hl, rr, insts);
                    dummy
                }
            };
            (fa, inv)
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
