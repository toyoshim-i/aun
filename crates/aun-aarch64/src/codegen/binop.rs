use super::*;

impl<'a> Codegen<'a> {
    pub(super) fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
    ) {
        let sz = type_size(self.program, ty);
        let signed = is_signed_ty(ty);

        match op {
            IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                let mn = match op {
                    IrBinOp::Add => "add",
                    IrBinOp::Sub => "sub",
                    IrBinOp::BitAnd => "and",
                    IrBinOp::BitOr => "orr",
                    IrBinOp::BitXor => "eor",
                    _ => unreachable!(),
                };
                let pfx = if sz == 8 { "x" } else { "w" };
                let is_add_sub = matches!(op, IrBinOp::Add | IrBinOp::Sub);
                if is_add_sub
                    && let Some(rc) = self.const_val_ext(rhs, sz, signed).filter(|&c| c <= 4095)
                {
                    let lr = self.read_val_reg(0, fid, lhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    {mn} {pfx}{dr}, {pfx}{lr}, #{rc}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else if op == IrBinOp::Add
                    && let Some(lc) = self.const_val_ext(lhs, sz, signed).filter(|&c| c <= 4095)
                {
                    let rr = self.read_val_reg(0, fid, rhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    {mn} {pfx}{dr}, {pfx}{rr}, #{lc}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    let lr = self.read_val_reg(0, fid, lhs, sz, signed);
                    let rr = self.read_val_reg(1, fid, rhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    {mn} {pfx}{dr}, {pfx}{lr}, {pfx}{rr}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            }
            // Formed only for `u32`; there is no left rotate, so negate the count.
            IrBinOp::RotL => {
                let lr = self.read_val_reg(0, fid, lhs, sz, false);
                let dst_t = if let Some(&(n, _)) = self.fn_consts.get(&rhs) {
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let _ = writeln!(
                        self.asm,
                        "    ror w{}, w{lr}, #{}",
                        dst_t.reg_num,
                        32 - n % 32
                    );
                    dst_t
                } else {
                    let rr = self.read_val_reg(1, fid, rhs, sz, false);
                    let _ = writeln!(self.asm, "    neg w1, w{rr}");
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let _ = writeln!(self.asm, "    ror w{}, w{lr}, w1", dst_t.reg_num);
                    dst_t
                };
                self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let r_sz = self.val_size(fid, rhs);
                let mask: u64 = match sz {
                    1 => 7,
                    2 => 15,
                    _ => 31,
                };
                let mn = if op == IrBinOp::Shl {
                    "lsl"
                } else if signed {
                    "asr"
                } else {
                    "lsr"
                };
                let lr = self.read_val_reg(0, fid, lhs, sz, signed);
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    let sh = rc & mask;
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    if sh == 0 {
                        if dr != lr {
                            let _ = writeln!(self.asm, "    mov w{dr}, w{lr}");
                        }
                    } else {
                        let _ = writeln!(self.asm, "    {mn} w{dr}, w{lr}, #{sh}");
                    }
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    let rr = self.read_val_reg(1, fid, rhs, r_sz, false);
                    let _ = writeln!(self.asm, "    and w1, w{rr}, #{mask}");
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    {mn} w{dr}, w{lr}, w1");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                if frac_bits == 0 {
                    let lr = self.read_val_reg(0, fid, lhs, sz, signed);
                    let rr = self.read_val_reg(1, fid, rhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    mul w{dr}, w{lr}, w{rr}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    self.emit_load_val(0, fid, lhs, sz, signed);
                    self.emit_load_val(1, fid, rhs, sz, signed);
                    // Use full 64-bit multiply (`smull`/`umull` via `sxtw`/`uxtw` + `mul x0, x0, x1`).
                    if signed {
                        let _ = writeln!(self.asm, "    sxtw x0, w0");
                        let _ = writeln!(self.asm, "    sxtw x1, w1");
                    }
                    let _ = writeln!(self.asm, "    mul x0, x0, x1");
                    if signed && op == IrBinOp::MulFixedTrunc {
                        let pos_lbl = self.fresh_lbl("fx_trunc_pos");
                        let dn_lbl = self.fresh_lbl("fx_trunc_dn");
                        let _ = writeln!(self.asm, "    cmp x0, #0");
                        let _ = writeln!(self.asm, "    b.ge {pos_lbl}");
                        let _ = writeln!(self.asm, "    neg x0, x0");
                        let _ = writeln!(self.asm, "    lsr x0, x0, #{frac_bits}");
                        let _ = writeln!(self.asm, "    neg x0, x0");
                        let _ = writeln!(self.asm, "    b {dn_lbl}");
                        let _ = writeln!(self.asm, "{pos_lbl}:");
                        let _ = writeln!(self.asm, "    lsr x0, x0, #{frac_bits}");
                        let _ = writeln!(self.asm, "{dn_lbl}:");
                    } else {
                        let sh = if signed { "asr" } else { "lsr" };
                        let _ = writeln!(self.asm, "    {sh} x0, x0, #{frac_bits}");
                    }
                    self.emit_store_val(0, fid, dst, sz);
                }
            }
            IrBinOp::Div | IrBinOp::Rem => {
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                let div_mn = if signed { "sdiv" } else { "udiv" };
                if op == IrBinOp::Div && frac_bits == 0 {
                    let lr = self.read_val_reg(0, fid, lhs, sz, signed);
                    let rr = self.read_val_reg(1, fid, rhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, 0);
                    let dr = dst_t.reg_num;
                    let _ = writeln!(self.asm, "    {div_mn} w{dr}, w{lr}, w{rr}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    self.emit_load_val(0, fid, lhs, sz, signed);
                    self.emit_load_val(1, fid, rhs, sz, signed);
                    if op == IrBinOp::Div {
                        if signed {
                            let _ = writeln!(self.asm, "    sxtw x0, w0");
                            let _ = writeln!(self.asm, "    sxtw x1, w1");
                        }
                        let _ = writeln!(self.asm, "    lsl x0, x0, #{frac_bits}");
                        let _ = writeln!(self.asm, "    {div_mn} x0, x0, x1");
                    } else {
                        let _ = writeln!(self.asm, "    {div_mn} w2, w0, w1");
                        let _ = writeln!(self.asm, "    msub w0, w2, w1, w0");
                    }
                    self.emit_store_val(0, fid, dst, sz);
                }
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let l_sz = self.val_size(fid, lhs);
                let pfx = if l_sz == 8 { "x" } else { "w" };
                let eff_op = if let Some(rc) =
                    self.const_val_ext(rhs, l_sz, signed).filter(|&c| c <= 4095)
                {
                    let lr = self.read_val_reg(0, fid, lhs, l_sz, signed);
                    let _ = writeln!(self.asm, "    cmp {pfx}{lr}, #{rc}");
                    op
                } else if let Some(lc) =
                    self.const_val_ext(lhs, l_sz, signed).filter(|&c| c <= 4095)
                {
                    let rr = self.read_val_reg(0, fid, rhs, l_sz, signed);
                    let _ = writeln!(self.asm, "    cmp {pfx}{rr}, #{lc}");
                    match op {
                        IrBinOp::Lt => IrBinOp::Gt,
                        IrBinOp::Le => IrBinOp::Ge,
                        IrBinOp::Gt => IrBinOp::Lt,
                        IrBinOp::Ge => IrBinOp::Le,
                        other => other,
                    }
                } else {
                    let lr = self.read_val_reg(0, fid, lhs, l_sz, signed);
                    let rr = self.read_val_reg(1, fid, rhs, l_sz, signed);
                    let _ = writeln!(self.asm, "    cmp {pfx}{lr}, {pfx}{rr}");
                    op
                };
                let cond = match (eff_op, signed) {
                    (IrBinOp::Eq, _) => "eq",
                    (IrBinOp::Ne, _) => "ne",
                    (IrBinOp::Lt, false) => "lo",
                    (IrBinOp::Le, false) => "ls",
                    (IrBinOp::Gt, false) => "hi",
                    (IrBinOp::Ge, false) => "hs",
                    (IrBinOp::Lt, true) => "lt",
                    (IrBinOp::Le, true) => "le",
                    (IrBinOp::Gt, true) => "gt",
                    (IrBinOp::Ge, true) => "ge",
                    _ => unreachable!(),
                };
                let dst_t = self.alloc_dst_reg(dst, 1, 0);
                let dr = dst_t.reg_num;
                let _ = writeln!(self.asm, "    cset w{dr}, {cond}");
                self.commit_dst_reg(dst_t, fid, dst, 1, ValExt::ZeroExt8);
            }
        }
    }
}
