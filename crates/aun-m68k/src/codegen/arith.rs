//! Arithmetic, shift, cast, comparison, and fixed-point lowering for Motorola 68000.

use super::{Codegen, sz_suf};
use crate::layout::type_size;
use aun_ir::codegen_util::is_signed_ty;
use aun_ir::{IntType, IrBinOp, IrType, IrUnOp, ValueId};
use std::fmt::Write;

impl Codegen<'_> {
    pub(super) fn emit_fixed_int(
        &mut self,
        fid: u32,
        dst: ValueId,
        val: ValueId,
        base: IntType,
        frac_bits: u8,
    ) {
        let sz = base.byte_size();
        let d = self.val_addr(fid, dst);
        let v = self.val_addr(fid, val);
        let v_sz = self.val_size(fid, val);
        self.emit_load_reg("d0", v, v_sz, base.is_signed());
        if frac_bits > 0 {
            let mn = if base.is_signed() { "asr" } else { "lsr" };
            self.emit_shift_reg_l("d0", mn, frac_bits);
        }
        self.emit_store_reg("d0", d, sz);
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
        let s_ea = self.fmt_bss_ea(self.val_addr(fid, val));
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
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
        let from_sz = type_size(self.program, from_ty);
        let to_sz = type_size(self.program, to_ty);
        let s = self.val_addr(fid, val);
        let d = self.val_addr(fid, dst);
        match (from_ty, to_ty) {
            (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => {
                self.emit_load_reg("d0", s, from_sz, is_signed_ty(from_ty));
                if *frac_bits > 0 {
                    self.emit_shift_reg_l("d0", "lsl", *frac_bits);
                }
                self.emit_store_reg("d0", d, to_sz);
            }
            (IrType::Fixed { base, frac_bits }, IrType::Int(_)) => {
                self.emit_load_reg("d0", s, from_sz, base.is_signed());
                if *frac_bits > 0 {
                    let mn = if base.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, *frac_bits);
                }
                self.emit_store_reg("d0", d, to_sz);
            }
            (
                IrType::Fixed {
                    base: b1,
                    frac_bits: f1,
                },
                IrType::Fixed { frac_bits: f2, .. },
            ) => {
                self.emit_load_reg("d0", s, from_sz, b1.is_signed());
                if f2 > f1 {
                    self.emit_shift_reg_l("d0", "lsl", f2 - f1);
                } else if f1 > f2 {
                    let mn = if b1.is_signed() { "asr" } else { "lsr" };
                    self.emit_shift_reg_l("d0", mn, f1 - f2);
                }
                self.emit_store_reg("d0", d, to_sz);
            }
            (IrType::Bool, IrType::Bool) => {
                self.emit_copy_bytes(d, s, 1);
            }
            (_, IrType::Bool) => {
                let s_ea = self.fmt_bss_ea(s);
                let d_ea = self.fmt_bss_ea(d);
                let sf = sz_suf(from_sz);
                let _ = writeln!(
                    self.asm,
                    "    tst.{sf} {s_ea}\n    sne d0\n    neg.b d0\n    move.b d0, {d_ea}"
                );
            }
            _ => {
                self.emit_load_reg("d0", s, from_sz, is_signed_ty(from_ty));
                self.emit_store_reg("d0", d, to_sz);
            }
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
        let sz = type_size(self.program, ty);
        let l = self.val_addr(fid, lhs);
        let r = self.val_addr(fid, rhs);
        let d = self.val_addr(fid, dst);
        let l_ea = self.fmt_bss_ea(l);
        let r_ea = self.fmt_bss_ea(r);
        let d_ea = self.fmt_bss_ea(d);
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
                        self.emit_copy_bytes(d, l, sz);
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
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} {l_ea}, d0\n    {mn}.{sf} #{sh}, d0\n    move.{sf} d0, {d_ea}"
                        );
                    } else if sh <= 16 {
                        let rem = sh - 8;
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} {l_ea}, d0\n    {mn}.{sf} #8, d0\n    {mn}.{sf} #{rem}, d0\n    move.{sf} d0, {d_ea}"
                        );
                    } else {
                        let _ = writeln!(
                            self.asm,
                            "    move.{sf} {l_ea}, d0\n    moveq #{sh}, d1\n    {mn}.{sf} d1, d0\n    move.{sf} d0, {d_ea}"
                        );
                    }
                } else {
                    let _ = writeln!(self.asm, "    move.{sf} {l_ea}, d0");
                    let r_sz = self.val_size(fid, rhs);
                    self.emit_load_reg("d1", r, r_sz, false);
                    let _ = writeln!(self.asm, "    {mn}.{sf} d1, d0\n    move.{sf} d0, {d_ea}");
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                self.emit_load_reg("d0", l, sz, signed);
                self.emit_load_reg("d1", r, sz, signed);
                if frac_bits > 0 && sz == 4 {
                    self.emit_fixed_mul32(frac_bits, signed, op == IrBinOp::MulFixedTrunc);
                } else if sz == 4 {
                    // Full 32x32->32 wrapping multiply:
                    // (A_lo*B_lo) + (((A_hi*B_lo) + (A_lo*B_hi)) << 16)
                    let _ = writeln!(
                        self.asm,
                        "    move.l d0, d2\n    move.l d1, d3\n    move.l d0, d4\n    mulu.w d1, d0\n    swap d2\n    mulu.w d1, d2\n    swap d3\n    mulu.w d4, d3\n    add.w d3, d2\n    swap d2\n    clr.w d2\n    add.l d2, d0"
                    );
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
                self.emit_store_reg("d0", d, sz);
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                self.emit_load_reg("d0", l, sz, signed);
                self.emit_load_reg("d1", r, sz, signed);
                if op == IrBinOp::Div && frac_bits > 0 && sz == 4 {
                    self.emit_fixed_div32(frac_bits, signed);
                } else if sz == 4 || (op == IrBinOp::Div && frac_bits > 0) {
                    if op == IrBinOp::Div && frac_bits > 0 {
                        self.emit_shift_reg_l("d0", "lsl", frac_bits);
                    }
                    self.emit_div32_inline(signed, op == IrBinOp::Rem);
                } else {
                    let mn = if signed { "divs.w" } else { "divu.w" };
                    let _ = writeln!(self.asm, "    {mn} d1, d0");
                    if op == IrBinOp::Rem {
                        let _ = writeln!(self.asm, "    swap d0");
                    }
                }
                self.emit_store_reg("d0", d, sz);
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
                let _ = writeln!(self.asm, "    move.{csf} {l_ea}, d0");
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let _ = writeln!(self.asm, "    cmpi.{csf} #${:08X}, d0", rc as u32);
                } else {
                    let _ = writeln!(self.asm, "    cmp.{csf} {r_ea}, d0");
                }
                let _ = writeln!(
                    self.asm,
                    "    {scc} d0\n    neg.b d0\n    move.b d0, {d_ea}"
                );
            }
        }
        Ok(())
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
                let _ = writeln!(self.asm, "    clr.l {reg}");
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

    /// Full 32/32 software restoring division (`d0 / d1` -> `d0`, or remainder if `is_rem`).
    /// Uses `d0..d5`; safe for all 32-bit signed and unsigned dividends/divisors including
    /// divisors >= 0x8000_0000.
    pub(super) fn emit_div32_inline(&mut self, signed: bool, is_rem: bool) {
        let loop_lbl = self.fresh_lbl("div32_lp");
        let ge_lbl = self.fresh_lbl("div32_ge");
        let no_msb_lbl = self.fresh_lbl("div32_nomsb");
        let no_msb2_lbl = self.fresh_lbl("div32_nomsb2");
        let skip_sub_lbl = self.fresh_lbl("div32_nosub");
        if signed {
            let d0_pos = self.fresh_lbl("div32_p0");
            let d1_pos = self.fresh_lbl("div32_p1");
            let _ = writeln!(
                self.asm,
                "    move.l d0, d4\n    move.l d0, d5\n    eor.l d1, d5\n    tst.l d0\n    bge {d0_pos}\n    neg.l d0\n{d0_pos}:\n    tst.l d1\n    bge {d1_pos}\n    neg.l d1\n{d1_pos}:"
            );
        }
        let _ = writeln!(
            self.asm,
            "    clr.l d2\n    moveq #31, d3\n{loop_lbl}:\n    tst.l d2\n    bmi {ge_lbl}\n    lsl.l #1, d2\n    tst.l d0\n    bge {no_msb_lbl}\n    addq.l #1, d2\n{no_msb_lbl}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs {skip_sub_lbl}\n    sub.l d1, d2\n    addq.l #1, d0\n    bra {skip_sub_lbl}\n{ge_lbl}:\n    lsl.l #1, d2\n    tst.l d0\n    bge {no_msb2_lbl}\n    addq.l #1, d2\n{no_msb2_lbl}:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d0\n{skip_sub_lbl}:\n    dbra d3, {loop_lbl}"
        );
        if is_rem {
            let _ = writeln!(self.asm, "    move.l d2, d0");
            if signed {
                let rem_pos = self.fresh_lbl("div32_rpos");
                let _ = writeln!(
                    self.asm,
                    "    tst.l d4\n    bge {rem_pos}\n    neg.l d0\n{rem_pos}:"
                );
            }
        } else if signed {
            let q_pos = self.fresh_lbl("div32_qpos");
            let _ = writeln!(
                self.asm,
                "    tst.l d5\n    bge {q_pos}\n    neg.l d0\n{q_pos}:"
            );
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
            "    clr.l d2\n    clr.l d4\n    moveq #31, d3\n{lp1}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi {ge1}\n    lsl.l #1, d2\n    tst.l d0\n    bge {nm1}\n    addq.l #1, d2\n{nm1}:\n    lsl.l #1, d0\n    cmp.l d1, d2\n    bcs {ns1}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra {ns1}\n{ge1}:\n    lsl.l #1, d2\n    tst.l d0\n    bge {nm1b}\n    addq.l #1, d2\n{nm1b}:\n    lsl.l #1, d0\n    sub.l d1, d2\n    addq.l #1, d4\n{ns1}:\n    dbra d3, {lp1}\n    moveq #{fb_m1}, d3\n{lp2}:\n    lsl.l #1, d4\n    tst.l d2\n    bmi {ge2}\n    lsl.l #1, d2\n    cmp.l d1, d2\n    bcs {ns2}\n    sub.l d1, d2\n    addq.l #1, d4\n    bra {ns2}\n{ge2}:\n    lsl.l #1, d2\n    sub.l d1, d2\n    addq.l #1, d4\n{ns2}:\n    dbra d3, {lp2}\n    move.l d4, d0"
        );
        if signed {
            let qp = self.fresh_lbl("fd32_qp");
            let _ = writeln!(self.asm, "    tst.l d5\n    bge {qp}\n    neg.l d0\n{qp}:");
        }
    }
}
