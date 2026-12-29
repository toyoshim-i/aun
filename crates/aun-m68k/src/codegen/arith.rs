//! Arithmetic, shift, cast, comparison, and fixed-point lowering for Motorola 68000.

use super::{Codegen, sz_suf};
use crate::layout::type_size;
use aun_ir::codegen_util::is_signed_ty;
use aun_ir::{
    BasicBlock, IntType, IrBinOp, IrInst, IrProgram, IrType, IrUnOp, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Fused single-bit test feeding `Terminator::Branch` lowered directly to `tst.{b,w,l}` + `bmi`/`bpl`
/// (sign bit) or `btst #k, <ea>` + `bne`/`beq` (#1001).
#[derive(Debug, Clone, Copy)]
pub(super) struct FusedBitBranch {
    /// Trailing instructions in `bb` absorbed (starting from the earliest absorbed instruction).
    pub(super) absorbed: usize,
    pub(super) val: ValueId,
    pub(super) load_addr: Option<ValueId>,
    pub(super) sz: u16,
    pub(super) bit: u8,
    pub(super) branch_if_set: bool,
}

pub(super) fn detect_fused_bit_branch(
    program: &IrProgram,
    bb: &BasicBlock,
    total_uses: &HashMap<ValueId, usize>,
    fn_consts: &HashMap<ValueId, (u64, u16)>,
    elided_consts: &HashSet<ValueId>,
) -> Option<FusedBitBranch> {
    let Terminator::Branch { cond, .. } = bb.term else {
        return None;
    };
    if total_uses.get(&cond).copied().unwrap_or(0) != 1 || bb.insts.len() < 2 {
        return None;
    }
    let is_elided_const = |inst: &IrInst| matches!(inst, IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } if elided_consts.contains(dst));
    let prev_non_const = |mut idx: usize| -> Option<usize> {
        while idx > 0 {
            idx -= 1;
            if !is_elided_const(&bb.insts[idx]) {
                return Some(idx);
            }
        }
        None
    };

    let n = bb.insts.len();
    let cmp_idx = prev_non_const(n)?;
    let IrInst::BinOp {
        dst: cmp_dst,
        op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
        lhs: cmp_lhs,
        rhs: cmp_rhs,
        ty: cmp_ty,
        ..
    } = &bb.insts[cmp_idx]
    else {
        return None;
    };
    if *cmp_dst != cond {
        return None;
    }
    let sz = type_size(program, cmp_ty);
    if !matches!(sz, 1 | 2 | 4) {
        return None;
    }
    let and_idx = prev_non_const(cmp_idx)?;
    let IrInst::BinOp {
        dst: and_dst,
        op: IrBinOp::BitAnd,
        lhs: a_lhs,
        rhs: a_rhs,
        ty: a_ty,
        ..
    } = &bb.insts[and_idx]
    else {
        return None;
    };
    if total_uses.get(and_dst).copied().unwrap_or(0) != 1 || type_size(program, a_ty) != sz {
        return None;
    }
    let cmp_c = if *cmp_lhs == *and_dst {
        fn_consts.get(cmp_rhs).map(|&(c, _)| c)?
    } else if *cmp_rhs == *and_dst {
        fn_consts.get(cmp_lhs).map(|&(c, _)| c)?
    } else {
        return None;
    };
    let (val, raw_mask) = if let Some(&(m, _)) = fn_consts.get(a_rhs) {
        (*a_lhs, m)
    } else if let Some(&(m, _)) = fn_consts.get(a_lhs) {
        (*a_rhs, m)
    } else {
        return None;
    };
    let width_mask = match sz {
        1 => 0xFFu32,
        2 => 0xFFFFu32,
        _ => 0xFFFF_FFFFu32,
    };
    let mask = (raw_mask as u32) & width_mask;
    if !mask.is_power_of_two() {
        return None;
    }
    let bit = mask.trailing_zeros() as u8;
    let cmp_v = (cmp_c as u32) & width_mask;
    let branch_if_set = if cmp_v == 0 {
        *cmp_op == IrBinOp::Ne
    } else if cmp_v == mask {
        *cmp_op == IrBinOp::Eq
    } else {
        return None;
    };

    let mut first_absorbed = and_idx;
    let mut load_addr = None;
    if sz == 1
        && total_uses.get(&val).copied().unwrap_or(0) == 1
        && let Some(ld_idx) = prev_non_const(and_idx)
        && let IrInst::LoadPtr {
            dst: ld_dst,
            addr,
            ty: ld_ty,
            volatile: false,
        } = &bb.insts[ld_idx]
        && *ld_dst == val
        && type_size(program, ld_ty) == 1
    {
        first_absorbed = ld_idx;
        load_addr = Some(*addr);
    }

    Some(FusedBitBranch {
        absorbed: n - first_absorbed,
        val,
        load_addr,
        sz,
        bit,
        branch_if_set,
    })
}

impl Codegen<'_> {
    /// Emits a single-bit branch test (`tst.{b,w,l}` + `bmi`/`bpl` for sign bit, or `btst #k, ea`
    /// + `bne`/`beq` for other single bits) (#1001). Returns `(br_true, br_false)`.
    pub(super) fn emit_fused_bit_branch(
        &mut self,
        fid: u32,
        fb: FusedBitBranch,
    ) -> (&'static str, &'static str) {
        let is_sign = (fb.sz == 1 && fb.bit == 7)
            || (fb.sz == 2 && fb.bit == 15)
            || (fb.sz == 4 && fb.bit == 31);
        if let Some(addr) = fb.load_addr {
            let mem_ea = self.resolve_ptr_ea(fid, addr, "a0", "d0");
            if is_sign {
                let _ = writeln!(self.asm, "    tst.b {mem_ea}");
                return if fb.branch_if_set {
                    ("bmi", "bpl")
                } else {
                    ("bpl", "bmi")
                };
            }
            let _ = writeln!(self.asm, "    btst #{}, {mem_ea}", fb.bit);
            return if fb.branch_if_set {
                ("bne", "beq")
            } else {
                ("beq", "bne")
            };
        }

        let sf = sz_suf(fb.sz);
        if is_sign {
            let can_direct_tst = !self.fn_consts.contains_key(&fb.val)
                && !self.val_reg(fb.val).is_some_and(|r| r.starts_with('a'))
                && !self.cur_folded_fields.contains_key(&fb.val)
                && !self.fn_remat_addrs.contains_key(&fb.val);
            if can_direct_tst {
                let ea = self.val_ea(fid, fb.val);
                let _ = writeln!(self.asm, "    tst.{sf} {ea}");
            } else {
                self.emit_load_val_reg("d0", fid, fb.val, fb.sz, false);
                let _ = writeln!(self.asm, "    tst.{sf} d0");
            }
            return if fb.branch_if_set {
                ("bmi", "bpl")
            } else {
                ("bpl", "bmi")
            };
        }

        if let Some(dr) = self.val_reg(fb.val)
            && !dr.starts_with('a')
        {
            let _ = writeln!(self.asm, "    btst #{}, {dr}", fb.bit);
        } else if !self.fn_consts.contains_key(&fb.val)
            && self.val_reg(fb.val).is_none()
            && !self.cur_folded_fields.contains_key(&fb.val)
            && !self.fn_remat_addrs.contains_key(&fb.val)
        {
            // Memory `btst #k, ea` tests a single byte (bits 0..7); compute the exact big-endian
            // byte address for 1/2/4-byte `.bss` slots.
            let byte_off = u32::from(fb.sz) - 1 - u32::from(fb.bit / 8);
            let sub_bit = fb.bit & 7;
            let ea = self.fmt_bss_ea(self.val_addr(fid, fb.val) + byte_off);
            let _ = writeln!(self.asm, "    btst #{sub_bit}, {ea}");
        } else {
            self.emit_load_val_reg("d0", fid, fb.val, fb.sz, false);
            let _ = writeln!(self.asm, "    btst #{}, d0", fb.bit);
        }
        if fb.branch_if_set {
            ("bne", "beq")
        } else {
            ("beq", "bne")
        }
    }
    pub(super) fn emit_fixed_int(
        &mut self,
        fid: u32,
        dst: ValueId,
        val: ValueId,
        base: IntType,
        frac_bits: u8,
    ) {
        let sz = base.byte_size();
        let v_sz = self.val_size(fid, val);
        self.emit_load_val_reg("d0", fid, val, v_sz, base.is_signed());
        if frac_bits > 0 {
            let mn = if base.is_signed() { "asr" } else { "lsr" };
            self.emit_shift_reg_l("d0", mn, frac_bits);
        }
        self.emit_store_val_from_reg("d0", fid, dst, sz);
    }

    pub(super) fn emit_unop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrUnOp,
        val: ValueId,
        ty: &IrType,
    ) {
        let sz = type_size(self.program, ty);
        let s_ea = self.val_ea(fid, val);
        let d_ea = self.dst_ea(fid, dst);
        let sf = sz_suf(sz);
        match op {
            IrUnOp::Not => {
                if matches!(ty, IrType::Bool) {
                    let _ = writeln!(
                        self.asm,
                        "    move.b {s_ea}, d0\n    eori.b #$01, d0\n    move.b d0, {d_ea}"
                    );
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    move.{sf} {s_ea}, d0\n    not.{sf} d0\n    move.{sf} d0, {d_ea}"
                    );
                }
            }
            IrUnOp::Neg => {
                let _ = writeln!(
                    self.asm,
                    "    move.{sf} {s_ea}, d0\n    neg.{sf} d0\n    move.{sf} d0, {d_ea}"
                );
            }
        }
    }

    pub(super) fn emit_cast(
        &mut self,
        fid: u32,
        dst: ValueId,
        val: ValueId,
        from_ty: &IrType,
        to_ty: &IrType,
    ) {
        if self.elided_consts.contains(&dst) {
            return;
        }
        let from_sz = type_size(self.program, from_ty);
        let to_sz = type_size(self.program, to_ty);
        match (from_ty, to_ty) {
            (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => {
                self.emit_load_val_reg("d0", fid, val, from_sz, is_signed_ty(from_ty));
                if *frac_bits > 0 {
                    self.emit_shift_reg_l("d0", "lsl", *frac_bits);
                }
                self.emit_store_val_from_reg("d0", fid, dst, to_sz);
            }
            (IrType::Fixed { base, frac_bits }, IrType::Int(_)) => {
                self.emit_load_val_reg("d0", fid, val, from_sz, base.is_signed());
                if *frac_bits > 0 {
                    let mn = if base.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, *frac_bits);
                }
                self.emit_store_val_from_reg("d0", fid, dst, to_sz);
            }
            (
                IrType::Fixed {
                    base: b1,
                    frac_bits: f1,
                },
                IrType::Fixed { frac_bits: f2, .. },
            ) => {
                self.emit_load_val_reg("d0", fid, val, from_sz, b1.is_signed());
                if f2 > f1 {
                    self.emit_shift_reg_l("d0", "lsl", f2 - f1);
                } else if f1 > f2 {
                    let mn = if b1.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, f1 - f2);
                }
                self.emit_store_val_from_reg("d0", fid, dst, to_sz);
            }
            (IrType::Bool, IrType::Bool) => {
                self.emit_copy_val_to_dst(fid, dst, val, 1);
            }
            (_, IrType::Bool) => {
                if let Some(&(c, _)) = self.fn_consts.get(&val) {
                    let b = u8::from(c != 0);
                    if let Some(dst_r) = self.dst_reg(dst) {
                        let _ = writeln!(self.asm, "    moveq #{b}, {dst_r}");
                    } else {
                        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
                        if b == 0 {
                            let _ = writeln!(self.asm, "    clr.b {d_ea}");
                        } else {
                            let _ = writeln!(self.asm, "    move.b #$01, {d_ea}");
                        }
                    }
                } else {
                    let s_ea = self.val_ea(fid, val);
                    let d_ea = self.dst_ea(fid, dst);
                    let sf = sz_suf(from_sz);
                    let _ = writeln!(
                        self.asm,
                        "    tst.{sf} {s_ea}\n    sne d0\n    neg.b d0\n    move.b d0, {d_ea}"
                    );
                }
            }
            _ => {
                let from_signed = is_signed_ty(from_ty);
                if let Some(dst_r) = self.dst_reg(dst) {
                    if dst_r.starts_with('a') {
                        self.emit_load_val_reg(dst_r, fid, val, from_sz, from_signed);
                    } else if from_sz >= to_sz {
                        // Truncating or same-width cast directly into `dst_r` (#997/#998).
                        if let Some(src_r) = self.val_reg(val) {
                            if src_r != dst_r {
                                let sf = if src_r.starts_with('a') && to_sz == 1 {
                                    "w" // 68000 forbids `move.b An, Dn`.
                                } else {
                                    sz_suf(to_sz)
                                };
                                let _ = writeln!(self.asm, "    move.{sf} {src_r}, {dst_r}");
                            }
                        } else if let Some(&(c, _)) = self.fn_consts.get(&val) {
                            let masked = (c as u32)
                                & match to_sz {
                                    1 => 0xFF,
                                    2 => 0xFFFF,
                                    _ => 0xFFFF_FFFF,
                                };
                            self.emit_load_imm32(dst_r, masked);
                            if to_sz < 4 {
                                self.zext_reg_bits.insert(dst, (to_sz * 8) as u8);
                            }
                        } else if self.fn_remat_addrs.contains_key(&val)
                            || self.cur_folded_fields.contains_key(&val)
                        {
                            self.emit_load_val_reg(dst_r, fid, val, from_sz, from_signed);
                        } else {
                            // Big-endian spill slot: low `to_sz` bytes sit at byte offset
                            // `from_sz - to_sz` (+1 for u16->u8, +3 for u32->u8, +2 for u32->u16)
                            // (#1007).
                            let sf = sz_suf(to_sz);
                            let be_off = u32::from(from_sz - to_sz);
                            let v_ea = self.fmt_bss_ea(self.val_addr(fid, val) + be_off);
                            let _ = writeln!(self.asm, "    move.{sf} {v_ea}, {dst_r}");
                        }
                    } else {
                        // Widening cast directly into `dst_r` without bouncing through `d0` (#997).
                        self.emit_load_val_reg(dst_r, fid, val, from_sz, from_signed);
                        if !from_signed {
                            self.zext_reg_bits.insert(dst, (from_sz * 8) as u8);
                        }
                    }
                } else {
                    self.emit_load_val_reg("d0", fid, val, from_sz, from_signed);
                    self.emit_store_val_from_reg("d0", fid, dst, to_sz);
                }
            }
        }
    }

    /// Emits `Add`/`Sub`/`BitAnd`/`BitOr`/`BitXor` writing directly into `dst_reg`
    /// (in-place on `dst_reg` when `lhs` already resides in `dst_reg`).
    pub(super) fn emit_alu_binop_to_reg(
        &mut self,
        fid: u32,
        dst_reg: &'static str,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        ty: &IrType,
    ) {
        let sz = type_size(self.program, ty);
        let sf = sz_suf(sz);
        let is_comm = matches!(
            op,
            IrBinOp::Add | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        );
        let (lhs, rhs) = if is_comm
            && self.val_reg(rhs) == Some(dst_reg)
            && self.val_reg(lhs) != Some(dst_reg)
        {
            (rhs, lhs)
        } else {
            (lhs, rhs)
        };
        let l_reg = self.val_reg(lhs);
        let r_reg = self.val_reg(rhs);
        let l_ea = self.val_ea(fid, lhs);
        let r_ea = self.val_ea(fid, rhs);

        let acc = if l_reg == Some(dst_reg) || r_reg != Some(dst_reg) {
            if l_reg != Some(dst_reg) {
                if self.fn_consts.contains_key(&lhs) {
                    self.emit_load_val_reg(dst_reg, fid, lhs, sz, false);
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {dst_reg}");
                }
            }
            dst_reg
        } else {
            let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
            "d0"
        };

        if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
            let rc32 = rc as u32;
            match op {
                IrBinOp::Add if (1..=8).contains(&rc32) => {
                    let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, {acc}");
                }
                IrBinOp::Sub if (1..=8).contains(&rc32) => {
                    let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, {acc}");
                }
                IrBinOp::Add => {
                    let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, {acc}");
                }
                IrBinOp::Sub => {
                    let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, {acc}");
                }
                IrBinOp::BitAnd => {
                    let _ = writeln!(self.asm, "    andi.{sf} #${rc32:08X}, {acc}");
                }
                IrBinOp::BitOr => {
                    let _ = writeln!(self.asm, "    ori.{sf} #${rc32:08X}, {acc}");
                }
                IrBinOp::BitXor => {
                    let _ = writeln!(self.asm, "    eori.{sf} #${rc32:08X}, {acc}");
                }
                _ => unreachable!(),
            }
        } else if op == IrBinOp::BitXor {
            if let Some(rr) = r_reg {
                let _ = writeln!(self.asm, "    eor.{sf} {rr}, {acc}");
            } else {
                let _ = writeln!(self.asm, "    move.{sf} {r_ea}, d1\n    eor.{sf} d1, {acc}");
            }
        } else {
            let mn = match op {
                IrBinOp::Add => "add",
                IrBinOp::Sub => "sub",
                IrBinOp::BitAnd => "and",
                _ => "or",
            };
            let _ = writeln!(self.asm, "    {mn}.{sf} {r_ea}, {acc}");
        }

        if acc != dst_reg {
            let _ = writeln!(self.asm, "    move.{sf} {acc}, {dst_reg}");
        }
    }

    pub(super) fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        ty: &IrType,
    ) -> Result<(), String> {
        if matches!(
            op,
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor
        ) && let Some(dst_r) = self.dst_reg(dst)
        {
            self.emit_alu_binop_to_reg(fid, dst_r, op, lhs, rhs, ty);
            return Ok(());
        }
        let sz = type_size(self.program, ty);
        let l_ea = self.val_ea(fid, lhs);
        let r_ea = self.val_ea(fid, rhs);
        let d_ea = self.dst_ea(fid, dst);
        let signed = is_signed_ty(ty);
        let sf = sz_suf(sz);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr => {
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let rc32 = rc as u32;
                    match op {
                        IrBinOp::Add if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    addq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Sub if (1..=8).contains(&rc32) => {
                            let _ = writeln!(self.asm, "    subq.{sf} #{rc32}, d0");
                        }
                        IrBinOp::Add => {
                            let _ = writeln!(self.asm, "    addi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::Sub => {
                            let _ = writeln!(self.asm, "    subi.{sf} #${rc32:08X}, d0");
                        }
                        IrBinOp::BitAnd => {
                            let _ = writeln!(self.asm, "    andi.{sf} #${rc32:08X}, d0");
                        }
                        _ => {
                            let _ = writeln!(self.asm, "    ori.{sf} #${rc32:08X}, d0");
                        }
                    }
                } else {
                    let mn = match op {
                        IrBinOp::Add => "add",
                        IrBinOp::Sub => "sub",
                        IrBinOp::BitAnd => "and",
                        _ => "or",
                    };
                    let _ = writeln!(self.asm, "    {mn}.{sf} {r_ea}, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::BitXor => {
                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let _ = writeln!(self.asm, "    eori.{sf} #${:08X}, d0", rc as u32);
                } else if let Some(rr) = self.val_reg(rhs) {
                    let _ = writeln!(self.asm, "    eor.{sf} {rr}, d0");
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {r_ea}, d1\n    eor.{sf} d1, d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let mn = if op == IrBinOp::Shl {
                    "lsl"
                } else if signed {
                    "asr"
                } else {
                    "lsr"
                };
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                    && rc < u64::from(sz) * 8
                {
                    let sh = rc as u8;
                    if sh == 0 {
                        self.emit_copy_val_to_dst(fid, dst, lhs, sz);
                    } else if sz == 4 && sh == 16 {
                        let _ = writeln!(self.asm, "    move.l {l_ea}, d0");
                        if op == IrBinOp::Shl {
                            let _ = writeln!(self.asm, "    swap d0\n    clr.w d0");
                        } else if signed {
                            let _ = writeln!(self.asm, "    swap d0\n    ext.l d0");
                        } else {
                            let _ = writeln!(self.asm, "    clr.w d0\n    swap d0");
                        }
                        let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
                    } else if sh <= 8 {
                        if let Some(dst_r) = self.dst_reg(dst)
                            && !dst_r.starts_with('a')
                        {
                            if l_ea != dst_r {
                                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {dst_r}");
                            }
                            let _ = writeln!(self.asm, "    {mn}.{sf} #{sh}, {dst_r}");
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    move.{sf} {l_ea}, d0\n    {mn}.{sf} #{sh}, d0\n    move.{sf} d0, {d_ea}"
                            );
                        }
                    } else if sh <= 16 {
                        let rem = sh - 8;
                        if let Some(dst_r) = self.dst_reg(dst)
                            && !dst_r.starts_with('a')
                        {
                            if l_ea != dst_r {
                                let _ = writeln!(self.asm, "    move.{sf} {l_ea}, {dst_r}");
                            }
                            let _ = writeln!(
                                self.asm,
                                "    {mn}.{sf} #8, {dst_r}\n    {mn}.{sf} #{rem}, {dst_r}"
                            );
                        } else {
                            let _ = writeln!(
                                self.asm,
                                "    move.{sf} {l_ea}, d0\n    {mn}.{sf} #8, d0\n    {mn}.{sf} #{rem}, d0\n    move.{sf} d0, {d_ea}"
                            );
                        }
                    } else {
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} {l_ea}, d0\n    moveq #{sh}, d1\n    {mn}.{sf} d1, d0\n    move.{sf} d0, {d_ea}"
                        );
                    }
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                    let r_sz = self.val_size(fid, rhs);
                    self.emit_load_val_reg("d1", fid, rhs, r_sz, false);
                    let _ = writeln!(self.asm, "    {mn}.{sf} d1, d0\n    move.{sf} d0, {d_ea}");
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                self.emit_load_val_reg("d1", fid, rhs, sz, signed);
                if frac_bits > 0 && sz == 4 {
                    self.emit_fixed_mul32(frac_bits, signed, op == IrBinOp::MulFixedTrunc);
                } else if sz == 4 {
                    self.runtime_needs.mul32 = true;
                    let _ = writeln!(self.asm, "    jsr __aun_mul32");
                } else {
                    let mn = if signed { "muls.w" } else { "mulu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                    if frac_bits > 0 {
                        if signed && op == IrBinOp::MulFixedTrunc {
                            let pos_lbl = self.fresh_lbl("fmul_pos");
                            let bias = (1u32 << frac_bits) - 1;
                            let _ = writeln!(
                                self.asm,
                                "    tst.l d0\n    bge {pos_lbl}\n    addi.l #${bias:08X}, d0\n{pos_lbl}:"
                            );
                        }
                        let smn = if signed { "asr" } else { "lsr" };
                        self.emit_shift_reg_l("d0", smn, frac_bits);
                    }
                }
                self.emit_store_val_from_reg("d0", fid, dst, sz);
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                if frac_bits == 0
                    && let Some(&(rc, _)) = self.fn_consts.get(&rhs)
                    && self.try_emit_const_div_rem(
                        op == IrBinOp::Rem,
                        sz,
                        signed,
                        fid,
                        lhs,
                        dst,
                        rc,
                    )
                {
                    return Ok(());
                }
                self.emit_load_val_reg("d0", fid, lhs, sz, signed);
                self.emit_load_val_reg("d1", fid, rhs, sz, signed);
                if op == IrBinOp::Div && frac_bits > 0 && sz == 4 {
                    self.emit_fixed_div32(frac_bits, signed);
                } else if sz == 4 || (op == IrBinOp::Div && frac_bits > 0) {
                    if op == IrBinOp::Div && frac_bits > 0 {
                        self.emit_shift_reg_l("d0", "lsl", frac_bits);
                    }
                    if signed {
                        self.runtime_needs.sdiv32 = true;
                        let _ = writeln!(self.asm, "    jsr __aun_sdiv32");
                    } else {
                        self.runtime_needs.udiv32 = true;
                        let _ = writeln!(self.asm, "    jsr __aun_udiv32");
                    }
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    move.l d2, d0");
                    }
                } else {
                    let mn = if signed { "divs.w" } else { "divu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    swap d0");
                    }
                }
                self.emit_store_val_from_reg("d0", fid, dst, sz);
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let l_sz = self.val_size(fid, lhs);
                let csf = sz_suf(l_sz);
                let scc = match (op, signed) {
                    (IrBinOp::Eq, _) => "seq",
                    (IrBinOp::Ne, _) => "sne",
                    (IrBinOp::Lt, false) => "scs",
                    (IrBinOp::Le, false) => "sls",
                    (IrBinOp::Gt, false) => "shi",
                    (IrBinOp::Ge, false) => "scc",
                    (IrBinOp::Lt, true) => "slt",
                    (IrBinOp::Le, true) => "sle",
                    (IrBinOp::Gt, true) => "sgt",
                    (IrBinOp::Ge, true) => "sge",
                    _ => unreachable!(),
                };
                let l_reg = if let Some(lr) = self.val_reg(lhs)
                    && !lr.starts_with('a')
                {
                    lr
                } else {
                    let _ = writeln!(self.asm, "    move.{csf} {l_ea}, d0");
                    "d0"
                };
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    if rc == 0 {
                        let _ = writeln!(self.asm, "    tst.{csf} {l_reg}");
                    } else {
                        let _ = writeln!(self.asm, "    cmpi.{csf} #${:08X}, {l_reg}", rc as u32);
                    }
                } else {
                    let _ = writeln!(self.asm, "    cmp.{csf} {r_ea}, {l_reg}");
                }
                let _ = writeln!(
                    self.asm,
                    "    {scc} d0\n    neg.b d0\n    move.b d0, {d_ea}"
                );
            }
        }
        Ok(())
    }

    /// Emits strength-reduced constant integer division/remainder (identity, power-of-2
    /// shift/mask, or Granlund-Montgomery 32-bit magic multiplication via `aun_ir::const_div`).
    #[allow(clippy::too_many_arguments)]
    fn try_emit_const_div_rem(
        &mut self,
        is_rem: bool,
        sz: u16,
        signed: bool,
        fid: u32,
        lhs: ValueId,
        dst: ValueId,
        rc: u64,
    ) -> bool {
        let sf = sz_suf(sz);
        let l_ea = self.val_ea(fid, lhs);
        let d_ea = self.dst_ea(fid, dst);

        if !signed {
            let d = match sz {
                1 => (rc & 0xFF) as u32,
                2 => (rc & 0xFFFF) as u32,
                _ => rc as u32,
            };
            if d == 0 {
                return false;
            }
            if d == 1 {
                if is_rem {
                    let _ = writeln!(self.asm, "    clr.{sf} {d_ea}");
                } else {
                    self.emit_copy_val_to_dst(fid, dst, lhs, sz);
                }
                return true;
            }
            if d.is_power_of_two() {
                if is_rem {
                    let mask = d - 1;
                    let _ = writeln!(
                        self.asm,
                        "    move.{sf} {l_ea}, d0\n    andi.{sf} #${mask:08X}, d0\n    move.{sf} d0, {d_ea}"
                    );
                } else {
                    let sh = d.trailing_zeros() as u8;
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                    self.emit_const_shift_d0(sf, "lsr", sh, sz);
                    let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
                }
                return true;
            }
            if sz == 4 {
                let (magic, add, shift) = aun_ir::const_div::magic_u32(d);
                let _ = writeln!(self.asm, "    move.l {l_ea}, d0");
                if add || is_rem {
                    let _ = writeln!(self.asm, "    movea.l d0, a0");
                }
                self.emit_load_imm32("d1", magic);
                self.runtime_needs.mulhi_u32 = true;
                let _ = writeln!(self.asm, "    jsr __aun_mulhi_u32");
                if !add {
                    if shift > 0 {
                        self.emit_shift_reg_l("d0", "lsr", shift as u8);
                    }
                } else {
                    let _ = writeln!(
                        self.asm,
                        "    move.l a0, d1\n    sub.l d0, d1\n    lsr.l #1, d1\n    add.l d1, d0"
                    );
                    if shift > 1 {
                        self.emit_shift_reg_l("d0", "lsr", (shift - 1) as u8);
                    }
                }
                if is_rem {
                    self.emit_load_imm32("d1", d);
                    self.runtime_needs.mul32 = true;
                    let _ = writeln!(
                        self.asm,
                        "    jsr __aun_mul32\n    move.l a0, d1\n    sub.l d0, d1\n    move.l d1, {d_ea}"
                    );
                } else {
                    let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
                }
                return true;
            }
            return false;
        }

        // Signed constant divisor
        let d: i32 = match sz {
            1 => i32::from(rc as u8 as i8),
            2 => i32::from(rc as u16 as i16),
            _ => rc as u32 as i32,
        };
        if d == 0 || d == i32::MIN {
            return false;
        }
        if d == 1 {
            if is_rem {
                let _ = writeln!(self.asm, "    clr.{sf} {d_ea}");
            } else {
                self.emit_copy_val_to_dst(fid, dst, lhs, sz);
            }
            return true;
        }
        if d == -1 {
            if is_rem {
                let _ = writeln!(self.asm, "    clr.{sf} {d_ea}");
            } else {
                let _ = writeln!(
                    self.asm,
                    "    move.{sf} {l_ea}, d0\n    neg.{sf} d0\n    move.{sf} d0, {d_ea}"
                );
            }
            return true;
        }
        let abs_d = d.unsigned_abs();
        if abs_d.is_power_of_two() {
            let sh = abs_d.trailing_zeros() as u8;
            let bias = abs_d - 1;
            let pos_lbl = self.fresh_lbl("sdivp2_p");
            let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
            if is_rem {
                let _ = writeln!(self.asm, "    move.{sf} d0, d1");
            }
            let _ = writeln!(
                self.asm,
                "    tst.{sf} d0\n    bge {pos_lbl}\n    addi.{sf} #${bias:08X}, d0\n{pos_lbl}:"
            );
            self.emit_const_shift_d0(sf, "asr", sh, sz);
            if is_rem {
                self.emit_const_shift_d0(sf, "lsl", sh, sz);
                let _ = writeln!(self.asm, "    sub.{sf} d0, d1\n    move.{sf} d1, {d_ea}");
            } else {
                if d < 0 {
                    let _ = writeln!(self.asm, "    neg.{sf} d0");
                }
                let _ = writeln!(self.asm, "    move.{sf} d0, {d_ea}");
            }
            return true;
        }
        if sz == 4 {
            let (magic, shift) = aun_ir::const_div::magic_i32(d);
            let need_n = (d > 0 && magic < 0) || (d < 0 && magic > 0) || is_rem;
            let _ = writeln!(self.asm, "    move.l {l_ea}, d0");
            if need_n {
                let _ = writeln!(self.asm, "    movea.l d0, a0");
            }
            self.emit_load_imm32("d1", magic as u32);
            self.runtime_needs.mulhi_s32 = true;
            self.runtime_needs.mulhi_u32 = true;
            let _ = writeln!(self.asm, "    jsr __aun_mulhi_s32");
            if d > 0 && magic < 0 {
                let _ = writeln!(self.asm, "    move.l a0, d1\n    add.l d1, d0");
            } else if d < 0 && magic > 0 {
                let _ = writeln!(self.asm, "    move.l a0, d1\n    sub.l d1, d0");
            }
            if shift > 0 {
                self.emit_shift_reg_l("d0", "asr", shift as u8);
            }
            let qpos = self.fresh_lbl("sdivm_p");
            let _ = writeln!(
                self.asm,
                "    tst.l d0\n    bge {qpos}\n    addq.l #1, d0\n{qpos}:"
            );
            if is_rem {
                self.emit_load_imm32("d1", d as u32);
                self.runtime_needs.mul32 = true;
                let _ = writeln!(
                    self.asm,
                    "    jsr __aun_mul32\n    move.l a0, d1\n    sub.l d0, d1\n    move.l d1, {d_ea}"
                );
            } else {
                let _ = writeln!(self.asm, "    move.l d0, {d_ea}");
            }
            return true;
        }
        false
    }

    fn emit_const_shift_d0(&mut self, sf: &str, mn: &str, sh: u8, sz: u16) {
        if sh == 0 {
            return;
        }
        if sz == 4 && sh == 16 {
            self.emit_shift_reg_l("d0", mn, 16);
        } else if sh <= 8 {
            let _ = writeln!(self.asm, "    {mn}.{sf} #{sh}, d0");
        } else if sh <= 16 {
            let rem = sh - 8;
            let _ = writeln!(self.asm, "    {mn}.{sf} #8, d0\n    {mn}.{sf} #{rem}, d0");
        } else {
            let _ = writeln!(self.asm, "    moveq #{sh}, d2\n    {mn}.{sf} d2, d0");
        }
    }

    pub(super) fn emit_shift_reg_l(&mut self, reg: &str, mn: &str, bits: u8) {
        if bits == 0 {
            return;
        }
        if bits == 16 {
            match mn {
                "lsl" => {
                    let _ = writeln!(self.asm, "    swap {reg}\n    clr.w {reg}");
                }
                "asr" => {
                    let _ = writeln!(self.asm, "    swap {reg}\n    ext.l {reg}");
                }
                _ => {
                    let _ = writeln!(self.asm, "    clr.w {reg}\n    swap {reg}");
                }
            }
            return;
        }
        if bits >= 32 {
            if mn == "asr" {
                let _ = writeln!(
                    self.asm,
                    "    swap {reg}\n    ext.l {reg}\n    asr.l #8, {reg}\n    asr.l #7, {reg}"
                );
            } else {
                let _ = writeln!(self.asm, "    moveq #0, {reg}");
            }
            return;
        }
        let mut rem = bits;
        while rem > 0 {
            let step = rem.min(8);
            let _ = writeln!(self.asm, "    {mn}.l #{step}, {reg}");
            rem -= step;
        }
    }

    /// 32x32 -> 64-bit product shifted right by `frac_bits` (`1..=31`) for 32-bit `Fixed`.
    /// Inputs: `d0 = a`, `d1 = b`; output: `d0`. Uses `d0..d5` and `a0`.
    pub(super) fn emit_fixed_mul32(
        &mut self,
        frac_bits: u8,
        signed: bool,
        trunc_toward_zero: bool,
    ) {
        let fb = frac_bits.clamp(1, 31);
        if signed {
            let p0 = self.fresh_lbl("fm32_p0");
            let p1 = self.fresh_lbl("fm32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d5\n    eor.l d1, d5\n    movea.l d5, a0\n    tst.l d0\n    bge {p0}\n    neg.l d0\n{p0}:\n    tst.l d1\n    bge {p1}\n    neg.l d1\n{p1}:"
            );
        }
        // Unsigned 32x32 -> 64-bit product in (HI = d2, LO = d0).
        let c1 = self.fresh_lbl("fm32_c1");
        let c2 = self.fresh_lbl("fm32_c2");
        let _ = writeln!(
            self.asm,
            "    move.l d0, d3\n    move.l d0, d4\n    move.l d1, d2\n    mulu.w d1, d0\n    swap d3\n    move.l d3, d5\n    mulu.w d1, d3\n    swap d2\n    mulu.w d2, d4\n    mulu.w d5, d2\n    move.l d3, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d3\n    clr.w d3\n    add.l d3, d0\n    bcc {c1}\n    addq.l #1, d2\n{c1}:\n    move.l d4, d5\n    clr.w d5\n    swap d5\n    add.l d5, d2\n    swap d4\n    clr.w d4\n    add.l d4, d0\n    bcc {c2}\n    addq.l #1, d2\n{c2}:"
        );
        if signed && !trunc_toward_zero {
            // Preserve discarded low `fb` bits so negative floor shift rounds toward -inf.
            let mask = (1u32 << fb) - 1;
            let _ = writeln!(self.asm, "    move.l d0, d5\n    andi.l #${mask:08X}, d5");
        }
        if fb == 16 {
            let _ = writeln!(
                self.asm,
                "    clr.w d0\n    swap d0\n    swap d2\n    clr.w d2\n    or.l d2, d0"
            );
        } else {
            self.emit_shift_reg_l("d0", "lsr", fb);
            self.emit_shift_reg_l("d2", "lsl", 32 - fb);
            let _ = writeln!(self.asm, "    or.l d2, d0");
        }
        if signed {
            let pos = self.fresh_lbl("fm32_pos");
            let _ = writeln!(self.asm, "    move.l a0, d3\n    tst.l d3\n    bge {pos}");
            if !trunc_toward_zero {
                let nornd = self.fresh_lbl("fm32_nr");
                let _ = writeln!(
                    self.asm,
                    "    tst.l d5\n    beq {nornd}\n    addq.l #1, d0\n{nornd}:"
                );
            }
            let _ = writeln!(self.asm, "    neg.l d0\n{pos}:");
        }
    }

    /// Computes `((a << frac_bits) / b)` for 32-bit `Fixed` via `(32 + frac_bits)`-step
    /// restoring division. Inputs: `d0 = a`, `d1 = b`; output: `d0`. Uses `d0..d5`.
    pub(super) fn emit_fixed_div32(&mut self, frac_bits: u8, signed: bool) {
        let fb = frac_bits.clamp(1, 31);
        if signed {
            let p0 = self.fresh_lbl("fd32_p0");
            let p1 = self.fresh_lbl("fd32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge {p0}\n    neg.l d0\n{p0}:\n    tst.l d1\n    bge {p1}\n    neg.l d1\n{p1}:"
            );
        }
        let lp1 = self.fresh_lbl("fd32_lp1");
        let ge1 = self.fresh_lbl("fd32_ge1");
        let nm1 = self.fresh_lbl("fd32_nm1");
        let nm1b = self.fresh_lbl("fd32_nm1b");
        let ns1 = self.fresh_lbl("fd32_ns1");
        let lp2 = self.fresh_lbl("fd32_lp2");
        let ge2 = self.fresh_lbl("fd32_ge2");
        let ns2 = self.fresh_lbl("fd32_ns2");
        let fb_m1 = u32::from(fb) - 1;
        let _ = writeln!(
            self.asm,
            "    moveq #0, d2\n    moveq #0, d4\n    moveq #31, d3\n{lp1}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi {ge1}\n    lsl.l #1, d2\n    tst.l d0\n    bge {nm1}\n    addq.l #1, d2\n{nm1}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs {ns1}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra {ns1}\n{ge1}:\n    lsl.l #1, d2\n    tst.l d0\n    bge {nm1b}\n    addq.l #1, d2\n{nm1b}:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d4\n{ns1}:\n    dbra d3, {lp1}\n    moveq #{fb_m1}, d3\n{lp2}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi {ge2}\n    lsl.l #1, d2\n    cmp.l d1, d2\n    bcs {ns2}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra {ns2}\n{ge2}:\n    lsl.l #1, d2\n    sub.l d1, d2\n    addq.l #1, d4\n{ns2}:\n    dbra d3, {lp2}\n    move.l d4, d0"
        );
        if signed {
            let qp = self.fresh_lbl("fd32_qp");
            let _ = writeln!(self.asm, "    tst.l d5\n    bge {qp}\n    neg.l d0\n{qp}:");
        }
    }
}
