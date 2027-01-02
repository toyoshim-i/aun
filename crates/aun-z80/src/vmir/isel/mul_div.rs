//! Multiplication, division, saturating arithmetic, and fixed-point MIR -> VMIR lowering.

use super::arith::{BinArgs, R_A, R_BC, R_DE, R_E, R_HL};
use super::*;

impl<'a> IselCtx<'a> {
    pub(super) fn lower_mul8(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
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

    pub(super) fn emit_mul16_const(
        &mut self,
        vl: VReg,
        k: u16,
        lhs_single_use: bool,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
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
            let s = self.emit_mul16_const(vl, k >> 8, lhs_single_use, insts);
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
        let (de, mut hl) = if lhs_single_use {
            let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
            let de = self.emit_mov16(RegClass::BcDe16, hl, insts);
            (de, hl)
        } else {
            let de = self.emit_mov16(RegClass::BcDe16, vl, insts);
            let hl = self.emit_mov16(RegClass::Hl16, vl, insts);
            (de, hl)
        };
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

    fn emit_mul16_djnz16(
        &mut self,
        wide_v: VReg,
        narrow_v: VReg,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let (raw_hi, raw_lo) = self.emit_pair_split(narrow_v, insts);
        // Unique spill-free Main-bank register assignment for the 16-bit DJNZ shift-add loop:
        // `HL` = accumulator, `DE` = multiplicand, `B` = 16-bit counter, `A:C` = multiplier.
        // Move `raw_hi`/`raw_lo` into `A`/`C` BEFORE defining `de` (`DE`) so `narrow_v` (often
        // already in `DE`) dies before `de` goes live and never collides with `DE`.
        let nb_hi = self.emit_mov8(RegClass::Fixed8(PhysReg8::A), raw_hi, insts);
        let nb_lo = self.emit_mov8(RegClass::Fixed8(PhysReg8::C), raw_lo, insts);
        let de = self.emit_mov16(RegClass::Fixed16(PhysReg16::DE), wide_v, insts);
        let hl = self.emit_const16(RegClass::Hl16, 0, insts);
        let cnt_b = self.emit_const8(RegClass::B8, 16, insts);
        let [lp_bb, add_bb, sk_bb, done_bb] = self.alloc_vbids();
        self.split_cur_block(insts, VmirTerm::Jump(lp_bb), lp_bb);
        Self::emit_add16_inplace(hl, hl, insts);
        insts.push(VmirInst::Shift8 {
            op: ShiftOp::Sla,
            dst: nb_lo,
            src: nb_lo,
        });
        insts.push(VmirInst::Rla {
            dst: nb_hi,
            src: nb_hi,
        });
        self.emit_cond_split(insts, Cond::NC, sk_bb, add_bb, add_bb);
        Self::emit_add16_inplace(hl, de, insts);
        self.split_cur_block(insts, VmirTerm::Jump(sk_bb), sk_bb);
        self.emit_djnz_split(insts, cnt_b, lp_bb, done_bb);
        self.emit_mov16(RegClass::Any16, hl, insts)
    }

    fn should_inline_mul16(&self) -> bool {
        let hot_speed = self.program.fn_opt_goal(self.func.id) == OptGoal::Speed
            && (self.func.is_hot || self.fa.is_loop_hot || self.func.cycle_budget.is_some());
        if hot_speed || self.func.cycle_budget.is_some() {
            return true;
        }
        // Single-site mul16 (even under OptGoal::Size): inline 11-16B loop beats 3B call + 13-19B
        // runtime helper in both size and speed.
        let mut sites = 0usize;
        for (fi, f) in self.program.functions.iter().enumerate() {
            let size_goal =
                self.program.fn_opt_goal(f.id) == OptGoal::Size && f.cycle_budget.is_none();
            let f_hot_speed = !size_goal
                && (f.is_hot
                    || f.cycle_budget.is_some()
                    || self.all_fns.get(fi).is_some_and(|fa| fa.is_loop_hot));
            if f.is_test || f.blocks.is_empty() || f_hot_speed {
                continue;
            }
            let consts: HashSet<ValueId> = f
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter_map(|inst| match inst {
                    IrInst::ConstInt { dst, .. } => Some(*dst),
                    _ => None,
                })
                .collect();
            for b in &f.blocks {
                for inst in &b.insts {
                    if let IrInst::BinOp {
                        op: IrBinOp::Mul,
                        mode,
                        ty: IrType::Int(IntType::U16 | IntType::I16),
                        lhs,
                        rhs,
                        ..
                    } = inst
                        && *mode != ArithMode::Saturating
                        && !consts.contains(lhs)
                        && !consts.contains(rhs)
                    {
                        sites += 1;
                        if sites >= 2 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    pub(super) fn lower_mul16(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
        if let Some(ValBinding::Const16(k)) = self.vals.get(&a.rhs).cloned() {
            if let Some(ValBinding::Const16(x)) = self.vals.get(&a.lhs).cloned() {
                return Some(ValBinding::Const16(x.wrapping_mul(k)));
            }
            return match k {
                0 => Some(ValBinding::Const16(0)),
                1 => self.vals.get(&a.lhs).cloned(),
                _ => {
                    let vl = self.materialize_vreg(a.lhs, insts)?;
                    let vl_multi_load_slot = self.slot_vreg.iter().any(|(&slot, &sv)| {
                        sv == vl
                            && self
                                .func
                                .blocks
                                .iter()
                                .flat_map(|b| b.insts.iter())
                                .filter(|i| {
                                    matches!(
                                        i,
                                        IrInst::LoadLocal { slot: s, .. }
                                            | IrInst::AddrLocal { slot: s, .. }
                                            if *s == slot
                                    )
                                })
                                .take(2)
                                .count()
                                >= 2
                    });
                    let lhs_single_use =
                        self.use_counts.get(&a.lhs) == Some(&1) && !vl_multi_load_slot;
                    Some(ValBinding::VReg(self.emit_mul16_const(
                        vl,
                        k,
                        lhs_single_use,
                        insts,
                    )))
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
            if self.should_inline_mul16() {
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
        } else if self.should_inline_mul16() {
            self.emit_mul16_djnz16(wide_v, narrow_v, insts)
        } else {
            let c = RegMask::A.union(RegMask::BC).union(RegMask::HL);
            // Multiplication is commutative: avoid a 5-byte `DE <-> HL` swap when the operands'
            // hints already align with `(HL, DE)` (e.g. ABI params `(a: u16 in HL, b: u16 in DE)`).
            let swap_abi = self.vmir.vregs[wide_v.0 as usize].hint == Some(R_HL)
                || self.vmir.vregs[narrow_v.0 as usize].hint == Some(R_DE);
            let args = if swap_abi {
                [(narrow_v, R_DE), (wide_v, R_HL)]
            } else {
                [(wide_v, R_DE), (narrow_v, R_HL)]
            };
            self.rt1("__aun_mul16", &args, R_HL, c, insts)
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

    fn find_unmodified_local_slot16(&self, cur_bb: &BasicBlock, vid: ValueId) -> Option<SlotId> {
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

    /// Scans ahead in the current MIR block for a matching unsigned 16-bit `Div`/`Rem` partner
    /// on equivalent `(lhs, rhs)` so both lower to a single `__aun_udivmod16` call (#151, #562).
    fn find_udivmod16_partner(
        &self,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Option<(usize, ValueId)> {
        let partner_op = if op == IrBinOp::Div {
            IrBinOp::Rem
        } else {
            IrBinOp::Div
        };
        let cur_bb = self.func.blocks.get(self.cur_mir_bb_idx)?;
        let mut lhs_slot = self.find_unmodified_local_slot16(cur_bb, lhs);
        let mut rhs_slot = self.find_unmodified_local_slot16(cur_bb, rhs);
        let lhs_const = self.const_val(lhs, VRegWidth::W16);
        let rhs_const = self.const_val(rhs, VRegWidth::W16);

        let mut same_lhs_vals: HashSet<ValueId> = HashSet::new();
        let mut same_rhs_vals: HashSet<ValueId> = HashSet::new();
        let mut future_consts: HashMap<ValueId, u16> = HashMap::new();
        for (rel_j, cand) in cur_bb.insts[self.cur_mir_inst_idx + 1..]
            .iter()
            .enumerate()
            .take(64)
        {
            let cand_ii = self.cur_mir_inst_idx + 1 + rel_j;
            match cand {
                IrInst::ConstInt {
                    dst: cd,
                    ty: cty,
                    val,
                } if is_scalar_1_or_2(self.program, cty) == Some(VRegWidth::W16) => {
                    future_consts.insert(*cd, *val as u16);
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
                IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::InlineAsm(_)
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit => break,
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
                    && !self
                        .skip_mir_insts
                        .contains(&(self.cur_mir_bb_idx, cand_ii))
                    && self.use_counts.get(pd).copied().unwrap_or(0) > 0
                    && is_scalar_1_or_2(self.program, pty) == Some(VRegWidth::W16)
                    && !is_signed_int(pty)
                    && !matches!(pty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                    && (*plhs == lhs
                        || same_lhs_vals.contains(plhs)
                        || lhs_const.is_some_and(|c| {
                            self.const_val(*plhs, VRegWidth::W16) == Some(c)
                                || future_consts.get(plhs).copied() == Some(c)
                        }))
                    && (*prhs == rhs
                        || same_rhs_vals.contains(prhs)
                        || rhs_const.is_some_and(|c| {
                            self.const_val(*prhs, VRegWidth::W16) == Some(c)
                                || future_consts.get(prhs).copied() == Some(c)
                        })) =>
                {
                    return Some((cand_ii, *pd));
                }
                _ => {}
            }
        }
        None
    }

    pub(super) fn lower_divrem(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<ValBinding> {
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
        if a.w == VRegWidth::W16
            && !a.signed
            && let Some((partner_ii, partner_dst)) = self.find_udivmod16_partner(a.op, a.lhs, a.rhs)
        {
            let (vl, vr) = (
                self.materialize_vreg(a.lhs, insts)?,
                self.materialize_vreg(a.rhs, insts)?,
            );
            let q = self.vmir.new_vreg(RegClass::Any16);
            let r = self.vmir.new_vreg(RegClass::Any16);
            // `__aun_udivmod16`: HL = lhs, DE = rhs -> BC = quotient, HL = remainder.
            insts.push(VmirInst::Call {
                target: "__aun_udivmod16".to_string(),
                args: vec![(vl, R_HL), (vr, R_DE)],
                rets: vec![(q, R_BC), (r, R_HL)],
                clobbers: RegMask::MAIN_CALLER_SAVED,
                caller_save: RegMask::NONE,
            });
            let (my_v, partner_v) = if a.op == IrBinOp::Div { (q, r) } else { (r, q) };
            self.val_width.insert(partner_dst, VRegWidth::W16);
            self.vals.insert(partner_dst, ValBinding::VReg(partner_v));
            self.skip_mir_insts
                .insert((self.cur_mir_bb_idx, partner_ii));
            return Some(ValBinding::VReg(my_v));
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

    /// Emits compact signed overflow clamping immediately after a P/V+S-setting instruction:
    /// `jp po, done; ld res, MAX; jp m, done; inc res` (`ld hl/a, imm` preserves `S`, and `ovf_bb`
    /// has a single `CondJump` predecessor so `shadow_bank` preserves its `AF` bank across the edge).
    /// Wrapped negative (`S=1`, `M`) => positive overflow => keep `MAX`; wrapped non-negative
    /// (`S=0`, `P`) => negative overflow => `inc MAX` => `MIN` (`0x80` / `0x8000`).
    pub(super) fn emit_signed_ovf_clamp(
        &mut self,
        res_vreg: VReg,
        w: VRegWidth,
        insts: &mut Vec<VmirInst>,
    ) {
        let [ovf_bb, neg_bb, done_bb] = self.alloc_vbids();
        self.emit_cond_split(insts, Cond::PO, done_bb, ovf_bb, ovf_bb);
        let max_v = match w {
            VRegWidth::W8 => 0x7F,
            VRegWidth::W16 => 0x7FFF,
        };
        Self::emit_set_const(res_vreg, w, max_v, insts);
        self.emit_cond_split(insts, Cond::M, done_bb, neg_bb, neg_bb);
        insts.push(match w {
            VRegWidth::W8 => VmirInst::Inc8 {
                dst: res_vreg,
                src: res_vreg,
            },
            VRegWidth::W16 => VmirInst::Inc16 {
                dst: res_vreg,
                src: res_vreg,
            },
        });
        self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
    }

    pub(super) fn lower_saturating_add_sub(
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
                // Fast `u16 -| 1` (#721): `ld a, h; or l; jr z, done; dec hl` (6B, 14/18T,
                // preserves `DE`, and enables `sink_sat16_store_above_zero_join` -> `ret z`).
                if !signed && op == IrBinOp::Sub && self.const_val(rhs, w) == Some(1) {
                    let vl = self.materialize_vreg(lhs, insts)?;
                    let out = self.vmir.new_vreg_with_hint(RegClass::Gpr16, R_HL);
                    insts.push(VmirInst::Mov16 { dst: out, src: vl });
                    let (hi, lo) = self.emit_pair_split(out, insts);
                    let a0 = self.emit_mov8(RegClass::Acc8, hi, insts);
                    let _ = self.emit_alu8(AluOp8::Or, a0, VOp8::VReg(lo), insts);
                    let [dec_bb, done_bb] = self.alloc_vbids();
                    self.emit_cond_split(insts, Cond::Z, done_bb, dec_bb, dec_bb);
                    insts.push(VmirInst::Dec16 { dst: out, src: out });
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
                    self.emit_mov16(RegClass::Any16, out, insts)
                } else {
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
                        Self::emit_set_const(
                            hl,
                            w,
                            if op == IrBinOp::Add { 0xFFFF } else { 0 },
                            insts,
                        );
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
            }
        };
        Some(ValBinding::VReg(out))
    }

    pub(super) fn lower_saturating_mul(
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

    pub(super) fn lower_fixed8_mul_div(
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

    pub(super) fn lower_fixed16_mul_div(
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
        if (a.op == IrBinOp::Mul || !a.signed)
            && let Some(v) = self.try_fixed16_mul_sparse_const(a, insts)?
        {
            return Some(ValBinding::VReg(v));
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

    /// Multiplies by a fixed-point constant `±(2^k ± 1) * 2^n` or `-(2^n)` with shifts and one
    /// addition on 24 bits, which rounds down like the multiply helpers. `Some(None)` leaves
    /// other constants to those helpers.
    fn try_fixed16_mul_sparse_const(
        &mut self,
        a: BinArgs,
        insts: &mut Vec<VmirInst>,
    ) -> Option<Option<VReg>> {
        let Some((x, c)) = self
            .const_val(a.rhs, a.w)
            .map(|c| (a.lhs, c))
            .or_else(|| self.const_val(a.lhs, a.w).map(|c| (a.rhs, c)))
            .filter(|&(_, c)| c != 0)
        else {
            return Some(None);
        };
        let neg = a.signed && (c as i16) < 0;
        let mag = if neg { c.wrapping_neg() } else { c };
        let n = mag.trailing_zeros() as u8;
        let odd = mag >> n;
        let (k, subtract) = match odd {
            1 => (0, false),
            3 | 5 | 9 => ((odd - 1).trailing_zeros() as u8, false),
            7 => (3, true),
            _ => return Some(None),
        };
        if n >= a.frac_bits {
            // An integer factor: the bits above the low 16 do not matter.
            let factor = (mag >> a.frac_bits).wrapping_mul(if neg { u16::MAX } else { 1 });
            let v = self.materialize_vreg(x, insts)?;
            return Some(Some(self.emit_mul16_const(v, factor, false, insts)));
        }
        let down = a.frac_bits - n;
        if down > 8 {
            return Some(None);
        }
        let v = self.materialize_vreg(x, insts)?;
        let ext = if a.signed {
            let (hi, _) = self.emit_pair_split(v, insts);
            let mask = self.emit_sign_mask_acc8(hi, insts);
            Some(self.emit_mov8(RegClass::Gpr8, mask, insts))
        } else {
            None
        };
        let mut hl = self.emit_mov16(RegClass::Hl16, v, insts);
        let mut top = match ext {
            Some(ext) => self.emit_mov8(RegClass::Acc8, ext, insts),
            None => self.emit_const8(RegClass::Acc8, 0, insts),
        };
        if k > 0 {
            let once = self.emit_mov16(RegClass::BcDe16, v, insts);
            (top, hl) = self.emit_shl24(top, hl, k, insts);
            hl = if subtract {
                self.emit_sbc16_hl(hl, once, insts)
            } else {
                self.emit_add16_hl(hl, once, insts)
            };
            let op = if subtract { AluOp8::Sbc } else { AluOp8::Adc };
            top = self.emit_alu8(op, top, ext.map_or(VOp8::Imm(0), VOp8::VReg), insts);
        }
        if neg {
            let high = self.emit_mov8(RegClass::Gpr8, top, insts);
            let (mid, low) = self.emit_pair_split(hl, insts);
            let mut bytes = [low, mid, high];
            for (i, byte) in bytes.iter_mut().enumerate() {
                let zero = self.emit_const8(RegClass::Acc8, 0, insts);
                let op = if i == 0 { AluOp8::Sub } else { AluOp8::Sbc };
                top = self.emit_alu8(op, zero, VOp8::VReg(*byte), insts);
                if i < 2 {
                    *byte = self.emit_mov8(RegClass::Gpr8, top, insts);
                }
            }
            hl = self.emit_pair_join(bytes[1], bytes[0], insts);
        }
        let (high, low) = if down >= 3 {
            // Moving the wanted 16 bits up to a byte boundary is shorter than moving them down.
            if down < 8 {
                hl = self.emit_mov16(RegClass::Hl16, hl, insts);
            }
            (top, hl) = self.emit_shl24(top, hl, 8 - down, insts);
            let (mid, _) = self.emit_pair_split(hl, insts);
            (self.emit_mov8(RegClass::Gpr8, top, insts), mid)
        } else {
            let (mut mid, mut low) = self.emit_pair_split(hl, insts);
            let op = if a.signed { ShiftOp::Sra } else { ShiftOp::Srl };
            for _ in 0..down {
                top = self.emit_shift8_n(op, RegClass::Acc8, top, 1, insts);
                mid = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, mid, 1, insts);
                low = self.emit_shift8_n(ShiftOp::Rr, RegClass::Gpr8, low, 1, insts);
            }
            (mid, low)
        };
        Some(Some(self.emit_pair_join(high, low, insts)))
    }

    /// Shifts `top:hl` left by `n` bits.
    fn emit_shl24(
        &mut self,
        mut top: VReg,
        mut hl: VReg,
        n: u8,
        insts: &mut Vec<VmirInst>,
    ) -> (VReg, VReg) {
        for _ in 0..n {
            hl = self.emit_add16_hl(hl, hl, insts);
            let next = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Rla {
                dst: next,
                src: top,
            });
            top = next;
        }
        (top, hl)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lower_vmir_fn(src: &str, fn_name: &str, size_mode: bool) -> String {
        let mut ir = aun_front::compile_str(0, src).expect("front");
        ir.opt_goal = if size_mode {
            aun_ir::OptGoal::Size
        } else {
            aun_ir::OptGoal::Speed
        };
        let prep_opts = aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        );
        let prep = aun_ir::pipeline::prepare(&ir, aun_ir::TargetArch::Z80, &prep_opts);
        let prog = prep.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
            prog,
            &crate::CompileOptions::release(),
        );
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
        let mut out_asm = String::new();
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
            crate::vmir::verify::verify_vmir(&v, true).expect("verify");
            if is_main {
                let (slot_offs, _) = liveness::pack_live_frame_slots(&v);
                let frame_addrs: HashMap<FrameSlotId, SymExpr> = slot_offs
                    .into_iter()
                    .map(|(sid, off)| (sid, SymExpr::SymOffset("__aun_ram".into(), off as i16)))
                    .collect();
                let mut em = crate::lir::LirEmission::new();
                crate::vmir::lower::lower_vmir_to_lir(&v, &frame_addrs, &mut em).expect("lower");
                out_asm = crate::peephole::optimize_asm(&em.into_text());
            }
        }
        out_asm
    }

    #[test]
    fn mul16_inlines_single_site_and_speed_keeps_helper_multi_site_size_and_compact_sat_clamp() {
        // Single-site mul16 inlines 16-iter djnz loop even under Size goal (no __aun_mul16 call).
        let single_asm = lower_vmir_fn("pub fn m1(a: u16, b: u16) -> u16 { a *% b }", "m1", true);
        assert!(
            !single_asm.contains("call __aun_mul16")
                && single_asm.contains("rla")
                && single_asm.contains("djnz"),
            "single-site VMIR mul16 should inline rla+djnz loop:\n{single_asm}"
        );

        // Multi-site mul16 under Size goal shares `__aun_mul16`.
        let multi_asm = lower_vmir_fn(
            "#[inline(never)] pub fn m1(a: u16, b: u16) -> u16 { a *% b }\n\
             #[inline(never)] pub fn m2(a: u16, b: u16) -> u16 { (a +% 1u16) *% b }",
            "m1",
            true,
        );
        assert!(
            multi_asm.contains("__aun_mul16"),
            "multi-site Size VMIR mul16 should share __aun_mul16:\n{multi_asm}"
        );

        // Constant mul16 coalesces hl with vl (no `ex de, hl; ld h, d; ld l, e`).
        let cmul_asm = lower_vmir_fn("pub fn m3(a: u16) -> u16 { a *% 3u16 }", "m3", false);
        assert!(
            !cmul_asm.contains("ex de, hl"),
            "emit_mul16_const should coalesce hl with vl:\n{cmul_asm}"
        );

        // Single-use global LoadMem16 * const coalesces into `ld hl, (nn)` (3B) instead of `ld de, (nn)` (4B).
        let gmul_asm = lower_vmir_fn(
            "static mut G: u16 = 0u16;\npub fn mg() -> u16 { G *% 3u16 }",
            "mg",
            false,
        );
        assert!(
            gmul_asm.contains("ld hl, (") && !gmul_asm.contains("ld de, ("),
            "single-use LoadMem16 in emit_mul16_const should coalesce into HL:\n{gmul_asm}"
        );

        // Compact signed saturating add clamp uses `jp/ret po` + `0x7FFF` + `jp/ret m` + `inc hl`.
        let sat_asm = lower_vmir_fn(
            "pub fn sadd(a: i16, b: i16) -> i16 { a +| b }",
            "sadd",
            false,
        );
        assert!(
            (sat_asm.contains("ret po") || sat_asm.contains("jp po"))
                && (sat_asm.contains("ret m") || sat_asm.contains("jp m"))
                && sat_asm.contains("inc hl")
                && !sat_asm.contains("bit 7"),
            "signed saturating add should use compact PO/M/inc hl clamp:\n{sat_asm}"
        );
    }

    #[test]
    fn issue721_u16_sat_dec_one_and_issue151_562_udivmod16_fusion() {
        let sat1_asm = lower_vmir_fn(
            "static mut T: u16 = 0u16;\npub fn tick() -> u16 { T = T -| 1u16; T }",
            "tick",
            true,
        );
        assert!(
            sat1_asm.contains("ret z")
                && sat1_asm.contains("dec hl")
                && !sat1_asm.contains("sbc hl,")
                && !sat1_asm.contains("jr z,"),
            "issue #721 u16 -| 1 should skip store on zero path and fold to ret z:\n{sat1_asm}"
        );

        let divrem_src = r#"
static mut OUT_Q: u16 = 0u16;
static mut OUT_R: u16 = 0u16;

pub fn divrem_const(s: u16) {
    let q: u16 = s / 60u16;
    let r: u16 = s % 60u16;
    OUT_Q = q;
    OUT_R = r;
}

pub fn divrem_dyn(a: u16, b: u16) -> u16 {
    let r: u16 = a % b;
    let q: u16 = a / b;
    OUT_R = r;
    q
}
"#;
        for name in ["divrem_const", "divrem_dyn"] {
            let asm = lower_vmir_fn(divrem_src, name, false);
            assert_eq!(
                asm.matches("call __aun_udivmod16").count(),
                1,
                "issue #151/#562 {name}: expected single fused __aun_udivmod16 call:\n{asm}"
            );
            assert!(
                !asm.contains("__aun_udiv16") && !asm.contains("__aun_urem16"),
                "issue #151/#562 {name}: unexpected unfused udiv16/urem16:\n{asm}"
            );
        }
    }
}
