use super::*;
use aun_ir::{IntType, IrFunction};

fn is_low_arm_reg_name(reg: &str) -> bool {
    matches!(reg, "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7")
}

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
                    _ => "eor",
                };
                let fits_imm = |c: u32| match op {
                    IrBinOp::Add | IrBinOp::Sub => {
                        c <= 4095 || crate::asm::encode_thumb_mod_imm(c).is_some()
                    }
                    _ => crate::asm::encode_thumb_mod_imm(c).is_some(),
                };
                let commutative = !matches!(op, IrBinOp::Sub);
                // Lower `x & 0xFFFF` -> `uxth`, `x & 0xFF` -> `uxtb`, and non-mod-imm
                // low-bit masks `x & ((1<<w)-1)` -> `ubfx` directly in 1 instruction (#316).
                if op == IrBinOp::BitAnd
                    && let Some((var_v, mask)) = self
                        .const_val_ext(rhs, sz, signed)
                        .map(|c| (lhs, c))
                        .or_else(|| self.const_val_ext(lhs, sz, signed).map(|c| (rhs, c)))
                    && (mask == 0xFFFF
                        || mask == 0xFF
                        || (mask > 0
                            && mask.checked_add(1).is_some_and(u32::is_power_of_two)
                            && crate::asm::encode_thumb_mod_imm(mask).is_none()))
                {
                    let xr = self.read_val_reg("r0", fid, var_v, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    let ext = if mask == 0xFF {
                        let _ = writeln!(self.asm, "    uxtb {dr}, {xr}");
                        ValExt::ZeroExt8
                    } else if mask == 0xFFFF {
                        let _ = writeln!(self.asm, "    uxth {dr}, {xr}");
                        ValExt::ZeroExt16
                    } else {
                        let w = (mask + 1).trailing_zeros();
                        let _ = writeln!(self.asm, "    ubfx {dr}, {xr}, #0, #{w}");
                        if w <= 8 {
                            ValExt::ZeroExt8
                        } else if w <= 16 {
                            ValExt::ZeroExt16
                        } else {
                            ValExt::Full
                        }
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else if let Some(rc) =
                    self.const_val_ext(rhs, sz, signed).filter(|&c| fits_imm(c))
                {
                    let lr = self.read_val_reg("r0", fid, lhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    {mn} {dr}, {lr}, #{rc}");
                    let ext = self.fn_val_ext.get(&dst).copied().unwrap_or(if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    });
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else if commutative
                    && let Some(lc) = self.const_val_ext(lhs, sz, signed).filter(|&c| fits_imm(c))
                {
                    let rr = self.read_val_reg("r0", fid, rhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    {mn} {dr}, {rr}, #{lc}");
                    let ext = self.fn_val_ext.get(&dst).copied().unwrap_or(if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    });
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    let lr = if sz < 4 {
                        self.read_val_reg_raw("r0", fid, lhs, sz)
                    } else {
                        self.read_val_reg("r0", fid, lhs, sz, signed)
                    };
                    let rr = if sz < 4 {
                        self.read_val_reg_raw("r1", fid, rhs, sz)
                    } else {
                        self.read_val_reg("r1", fid, rhs, sz, signed)
                    };
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    {mn} {dr}, {lr}, {rr}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                let r_sz = self.val_size(fid, rhs);
                let mask: u32 = match sz {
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
                let lr = if op == IrBinOp::Shl && sz < 4 && !self.fn_val_ext.contains_key(&dst) {
                    self.read_val_reg_raw("r0", fid, lhs, sz)
                } else {
                    self.read_val_reg("r0", fid, lhs, sz, signed)
                };
                if let Some(&(rc, _)) = self.fn_consts.get(&rhs) {
                    // Constant shift -> single-instruction Thumb-2 immediate shift (#276).
                    let sh = rc & mask;
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    if sh == 0 {
                        if dr != lr {
                            let _ = writeln!(self.asm, "    mov {dr}, {lr}");
                        }
                    } else {
                        let _ = writeln!(self.asm, "    {mn} {dr}, {lr}, #{sh}");
                    }
                    let ext = self.fn_val_ext.get(&dst).copied().unwrap_or(if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    });
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    let rr = self.read_val_reg("r1", fid, rhs, r_sz, false);
                    let _ = writeln!(self.asm, "    and r1, {rr}, #{mask}");
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    {mn} {dr}, {lr}, r1");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => {
                // Single-cycle 32-bit hardware MUL (or 64-bit SMULL/UMULL for 32-bit fixed-point) on Cortex-M33.
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                if frac_bits == 0 {
                    // Strength-reduce small constant multipliers (0, 1, 2^k, 3, 5, 9) to single
                    // Thumb-2 shift / shifted-add instructions (#281).
                    let const_pair = self
                        .const_val_ext(rhs, sz, signed)
                        .map(|c| (lhs, c))
                        .or_else(|| self.const_val_ext(lhs, sz, signed).map(|c| (rhs, c)));
                    let reduced = const_pair.filter(|&(_, c)| {
                        c == 0 || c == 1 || c.is_power_of_two() || matches!(c, 3 | 5 | 9)
                    });
                    if let Some((var_v, c)) = reduced {
                        let dst_t = if c == 0 {
                            let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                            let dr = dst_t.reg;
                            if is_low_arm_reg_name(dr) {
                                let _ = writeln!(self.asm, "    movs {dr}, #0");
                            } else {
                                let _ = writeln!(self.asm, "    movw {dr}, #0");
                            }
                            dst_t
                        } else {
                            let vr = self.read_val_reg("r0", fid, var_v, sz, signed);
                            let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                            let dr = dst_t.reg;
                            if c == 1 {
                                if dr != vr {
                                    let _ = writeln!(self.asm, "    mov {dr}, {vr}");
                                }
                            } else if c.is_power_of_two() {
                                let k = c.trailing_zeros();
                                let _ = writeln!(self.asm, "    lsl {dr}, {vr}, #{k}");
                            } else {
                                let k = match c {
                                    3 => 1,
                                    5 => 2,
                                    9 => 3,
                                    _ => unreachable!(),
                                };
                                let _ = writeln!(self.asm, "    add {dr}, {vr}, {vr}, lsl #{k}");
                            }
                            dst_t
                        };
                        let ext = if sz >= 4 {
                            ValExt::Full
                        } else {
                            ValExt::Unknown
                        };
                        self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                    } else {
                        let lr = self.read_val_reg("r0", fid, lhs, sz, signed);
                        let rr = self.read_val_reg("r1", fid, rhs, sz, signed);
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let dr = dst_t.reg;
                        let _ = writeln!(self.asm, "    mul {dr}, {lr}, {rr}");
                        let ext = if sz >= 4 {
                            ValExt::Full
                        } else {
                            ValExt::Unknown
                        };
                        self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                    }
                } else if sz == 4
                    && signed
                    && frac_bits == 16
                    && op == IrBinOp::Mul
                    && (self.fn_proven_i16.contains(&rhs) || self.fn_proven_i16.contains(&lhs))
                {
                    // Cortex-M33 1-cycle `smulwb Rd, Rn, Rm` = (SInt(Rn) * SInt(Rm[15:0])) >> 16 (#298).
                    let (word_v, half_v) = if self.fn_proven_i16.contains(&rhs) {
                        (lhs, rhs)
                    } else {
                        (rhs, lhs)
                    };
                    let wr = self.read_val_reg("r0", fid, word_v, 4, true);
                    let hr = self.read_val_reg("r1", fid, half_v, 4, true);
                    let dst_t = self.alloc_dst_reg(dst, 4, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    smulwb {dr}, {wr}, {hr}");
                    self.commit_dst_reg(dst_t, fid, dst, 4, ValExt::Full);
                } else if op == IrBinOp::Mul
                    && signed
                    && sz == 4
                    && (1..=31).contains(&frac_bits)
                    && let Some((var_v, scaled_i32)) = [
                        self.const_val_ext(rhs, 4, true).map(|c| (lhs, c as i32)),
                        self.const_val_ext(lhs, 4, true).map(|c| (rhs, c as i32)),
                    ]
                    .into_iter()
                    .flatten()
                    .find_map(|(v, c)| {
                        let sh = 32u32 - u32::from(frac_bits);
                        let sc = i64::from(c) << sh;
                        i32::try_from(sc).ok().map(|s| (v, s))
                    })
                {
                    // #618: For signed 32-bit fixed-point multiply by a constant `c` where
                    // `c << (32 - frac_bits)` fits in signed `i32`, `smmul Rd, Rn, Rm` computes
                    // `(SInt(Rn) * SInt(c)) >> frac_bits` exactly (and fuses with a following
                    // wrapping `add` into 1-cycle `smmla Rd, Rn, Rm, Ra`).
                    let xr = self.read_val_reg("r0", fid, var_v, 4, true);
                    self.emit_mov32("r1", scaled_i32 as u32);
                    let dst_t = self.alloc_dst_reg(dst, 4, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    smmul {dr}, {xr}, r1");
                    self.commit_dst_reg(dst_t, fid, dst, 4, ValExt::Full);
                } else {
                    if sz <= 2 {
                        self.emit_load_val("r0", fid, lhs, sz, signed);
                        self.emit_load_val("r1", fid, rhs, sz, signed);
                        let _ = writeln!(self.asm, "    mul r0, r0, r1");
                        if signed && op == IrBinOp::MulFixedTrunc {
                            let pos_lbl = self.fresh_lbl("fx_trunc_pos");
                            let done_lbl = self.fresh_lbl("fx_trunc_dn");
                            let _ = writeln!(self.asm, "    cmp r0, #0");
                            let _ = writeln!(self.asm, "    bge {pos_lbl}");
                            let _ = writeln!(self.asm, "    rsb r0, r0, #0");
                            let _ = writeln!(self.asm, "    lsr r0, r0, #{frac_bits}");
                            let _ = writeln!(self.asm, "    rsb r0, r0, #0");
                            let _ = writeln!(self.asm, "    b {done_lbl}");
                            let _ = writeln!(self.asm, "{pos_lbl}:");
                            let _ = writeln!(self.asm, "    lsr r0, r0, #{frac_bits}");
                            let _ = writeln!(self.asm, "{done_lbl}:");
                        } else {
                            let sh = if signed { "asr" } else { "lsr" };
                            let _ = writeln!(self.asm, "    {sh} r0, r0, #{frac_bits}");
                        }
                    } else {
                        // 32-bit fixed-point: 64-bit product in (r1:r0), shift right by frac_bits.
                        // Read operands directly from regs (`smull r0, r1, r6, r3`, #376).
                        let lr = self.read_val_reg("r0", fid, lhs, sz, signed);
                        let rr = self.read_val_reg("r1", fid, rhs, sz, signed);
                        let mul_mn = if signed { "smull" } else { "umull" };
                        let _ = writeln!(self.asm, "    {mul_mn} r0, r1, {lr}, {rr}");
                        let hi_sh = 32u8.saturating_sub(frac_bits);
                        if signed && op == IrBinOp::MulFixedTrunc {
                            let pos_lbl = self.fresh_lbl("fx32_trunc_pos");
                            let neg_dn = self.fresh_lbl("fx32_trunc_ndn");
                            let done_lbl = self.fresh_lbl("fx32_trunc_dn");
                            let _ = writeln!(self.asm, "    cmp r1, #0");
                            let _ = writeln!(self.asm, "    bge {pos_lbl}");
                            let _ = writeln!(self.asm, "    rsb r0, r0, #0");
                            let _ = writeln!(self.asm, "    mvn r1, r1");
                            let _ = writeln!(self.asm, "    cmp r0, #0");
                            let _ = writeln!(self.asm, "    bne {neg_dn}");
                            let _ = writeln!(self.asm, "    add r1, r1, #1");
                            let _ = writeln!(self.asm, "{neg_dn}:");
                            let _ = writeln!(self.asm, "    lsr r0, r0, #{frac_bits}");
                            if hi_sh > 0 {
                                let _ = writeln!(self.asm, "    orr r0, r0, r1, lsl #{hi_sh}");
                            } else {
                                let _ = writeln!(self.asm, "    orr r0, r0, r1");
                            }
                            let _ = writeln!(self.asm, "    rsb r0, r0, #0");
                            let _ = writeln!(self.asm, "    b {done_lbl}");
                            let _ = writeln!(self.asm, "{pos_lbl}:");
                            let _ = writeln!(self.asm, "    lsr r0, r0, #{frac_bits}");
                            if hi_sh > 0 {
                                let _ = writeln!(self.asm, "    orr r0, r0, r1, lsl #{hi_sh}");
                            } else {
                                let _ = writeln!(self.asm, "    orr r0, r0, r1");
                            }
                            let _ = writeln!(self.asm, "{done_lbl}:");
                        } else {
                            let _ = writeln!(self.asm, "    lsr r0, r0, #{frac_bits}");
                            if hi_sh > 0 {
                                let _ = writeln!(self.asm, "    orr r0, r0, r1, lsl #{hi_sh}");
                            } else {
                                let _ = writeln!(self.asm, "    orr r0, r0, r1");
                            }
                        }
                    }
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    if dst_t.reg != "r0" {
                        let _ = writeln!(self.asm, "    mov {}, r0", dst_t.reg);
                    }
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            }
            IrBinOp::Div | IrBinOp::Rem => {
                // Hardware SDIV/UDIV + MLS for remainder on Cortex-M33; 64-by-32 helper for 32-bit fixed Div.
                let frac_bits = match ty {
                    IrType::Fixed { frac_bits, .. } => *frac_bits,
                    _ => 0,
                };
                let div_mn = if signed { "sdiv" } else { "udiv" };
                if frac_bits == 0
                    && sz <= 4
                    && self.program.fn_opt_goal(fid) == aun_ir::OptGoal::Speed
                    && let Some(d_raw) = self.const_val_ext(rhs, sz, signed)
                    && if signed {
                        let ad = (d_raw as i32).unsigned_abs();
                        ad >= 3 && !ad.is_power_of_two()
                    } else {
                        d_raw >= 3 && !d_raw.is_power_of_two()
                    }
                    && self.try_emit_const_div_rem(fid, dst, op, lhs, sz, signed, d_raw)
                {
                    // #737, #741: Handled by Granlund–Montgomery strength reduction.
                } else if op == IrBinOp::Div && frac_bits == 0 {
                    let lr = self.read_val_reg("r0", fid, lhs, sz, signed);
                    let rr = self.read_val_reg("r1", fid, rhs, sz, signed);
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let dr = dst_t.reg;
                    let _ = writeln!(self.asm, "    {div_mn} {dr}, {lr}, {rr}");
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else if op == IrBinOp::Div
                    && frac_bits > 0
                    && frac_bits < 32
                    && sz == 4
                    && !signed
                    && let Some(d) = self.const_val_ext(rhs, sz, false)
                    && d > 0
                    && {
                        let tz = d.trailing_zeros().min(u32::from(frac_bits));
                        let k = u32::from(frac_bits) - tz;
                        let m = d >> tz;
                        k == 0 || (k < 32 && (u64::from(m - 1) << k) <= u64::from(u32::MAX))
                    }
                {
                    // #614: Specialize unsigned 32-bit fixed-point division by a known nonzero
                    // constant `d` using hardware UDIV/MLS instead of the 64-iteration software
                    // helper: floor((n << frac_bits) / d) == floor((n << k) / m), where
                    // `tz = min(ctz(d), frac_bits)`, `k = frac_bits - tz`, `m = d >> tz`.
                    let tz = d.trailing_zeros().min(u32::from(frac_bits));
                    let k = u32::from(frac_bits) - tz;
                    let m = d >> tz;
                    if let Some(n) = self.const_val_ext(lhs, sz, false) {
                        let q = ((u64::from(n) << frac_bits) / u64::from(d)) as u32;
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        self.emit_mov32(dst_t.reg, q);
                        self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
                    } else if k == 0 {
                        let lr = self.read_val_reg("r0", fid, lhs, sz, false);
                        if m == 1 {
                            let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                            if dst_t.reg != lr {
                                let _ = writeln!(self.asm, "    mov {}, {lr}", dst_t.reg);
                            }
                            self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
                        } else if m.is_power_of_two() {
                            let sh = m.trailing_zeros();
                            let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                            let _ = writeln!(self.asm, "    lsr {}, {lr}, #{sh}", dst_t.reg);
                            self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
                        } else {
                            self.emit_mov32("r1", m);
                            let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                            let _ = writeln!(self.asm, "    udiv {}, {lr}, r1", dst_t.reg);
                            self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
                        }
                    } else if m == 1 {
                        let lr = self.read_val_reg("r0", fid, lhs, sz, false);
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let _ = writeln!(self.asm, "    lsl {}, {lr}, #{k}", dst_t.reg);
                        self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
                    } else {
                        // q = n / m; r = n - q * m; res = (q << k) +% ((r << k) / m).
                        // Since (m - 1) << k <= u32::MAX, (r << k) never overflows u32.
                        let lr = self.read_val_reg("r0", fid, lhs, sz, false);
                        let nr = if lr == "r2" {
                            let _ = writeln!(self.asm, "    mov r0, r2");
                            "r0"
                        } else {
                            lr
                        };
                        self.reg.flush_pending_frees();
                        self.evict_reg_if_live(fid, ARM_R2_IDX, None);
                        self.emit_mov32("r1", m);
                        let _ = writeln!(self.asm, "    udiv r2, {nr}, r1");
                        let _ = writeln!(self.asm, "    mls r0, r2, r1, {nr}");
                        let _ = writeln!(self.asm, "    lsl r0, r0, #{k}");
                        let _ = writeln!(self.asm, "    udiv r0, r0, r1");
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let _ = writeln!(self.asm, "    add {}, r0, r2, lsl #{k}", dst_t.reg);
                        self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Full);
                    }
                } else {
                    self.emit_load_val("r0", fid, lhs, sz, signed);
                    self.emit_load_val("r1", fid, rhs, sz, signed);
                    if op == IrBinOp::Div {
                        if frac_bits > 0 && sz == 4 {
                            self.flush_caller_saved_regs(fid);
                            let caller_space = self.layout.fn_code_space[fid as usize];
                            let _ = writeln!(self.asm, "    movw r2, #{frac_bits}");
                            if signed {
                                self.needs_div_fixed_s32 = true;
                                self.emit_call_xip_helper(caller_space, "__aun_div_fixed_s32");
                            } else {
                                self.needs_div_fixed_u32 = true;
                                self.emit_call_xip_helper(caller_space, "__aun_div_fixed_u32");
                            }
                        } else {
                            if frac_bits > 0 {
                                let _ = writeln!(self.asm, "    lsl r0, r0, #{frac_bits}");
                            }
                            let _ = writeln!(self.asm, "    {div_mn} r0, r0, r1");
                        }
                    } else {
                        self.evict_reg_if_live(fid, ARM_R2_IDX, None);
                        let _ = writeln!(self.asm, "    {div_mn} r2, r0, r1");
                        let _ = writeln!(self.asm, "    mls r0, r2, r1, r0");
                    }
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    if dst_t.reg != "r0" {
                        let _ = writeln!(self.asm, "    mov {}, r0", dst_t.reg);
                    }
                    let ext = if sz >= 4 {
                        ValExt::Full
                    } else {
                        ValExt::Unknown
                    };
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            }
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {
                let l_sz = self.val_size(fid, lhs);
                let eff_op = if let Some(rc) = self
                    .const_val_ext(rhs, l_sz, signed)
                    .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
                {
                    let lr = self.read_val_reg("r0", fid, lhs, l_sz, signed);
                    let _ = writeln!(self.asm, "    cmp {lr}, #{rc}");
                    op
                } else if let Some(lc) = self
                    .const_val_ext(lhs, l_sz, signed)
                    .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
                {
                    let rr = self.read_val_reg("r0", fid, rhs, l_sz, signed);
                    let _ = writeln!(self.asm, "    cmp {rr}, #{lc}");
                    match op {
                        IrBinOp::Lt => IrBinOp::Gt,
                        IrBinOp::Le => IrBinOp::Ge,
                        IrBinOp::Gt => IrBinOp::Lt,
                        IrBinOp::Ge => IrBinOp::Le,
                        other => other,
                    }
                } else {
                    let lr = self.read_val_reg("r0", fid, lhs, l_sz, signed);
                    let rr = self.read_val_reg("r1", fid, rhs, l_sz, signed);
                    let _ = writeln!(self.asm, "    cmp {lr}, {rr}");
                    op
                };
                let (cond, inv_cond) = match (eff_op, signed) {
                    (IrBinOp::Eq, _) => ("eq", "ne"),
                    (IrBinOp::Ne, _) => ("ne", "eq"),
                    (IrBinOp::Lt, false) => ("lo", "hs"),
                    (IrBinOp::Le, false) => ("ls", "hi"),
                    (IrBinOp::Gt, false) => ("hi", "ls"),
                    (IrBinOp::Ge, false) => ("hs", "lo"),
                    (IrBinOp::Lt, true) => ("lt", "ge"),
                    (IrBinOp::Le, true) => ("le", "gt"),
                    (IrBinOp::Gt, true) => ("gt", "le"),
                    (IrBinOp::Ge, true) => ("ge", "lt"),
                    _ => unreachable!(),
                };
                let dst_t = self.alloc_dst_reg(dst, 1, "r0");
                let dr = dst_t.reg;
                let _ = writeln!(self.asm, "    ite {cond}");
                let _ = writeln!(self.asm, "    mov{cond} {dr}, #1");
                let _ = writeln!(self.asm, "    mov{inv_cond} {dr}, #0");
                self.commit_dst_reg(dst_t, fid, dst, 1, ValExt::ZeroExt8);
            }
        }
    }

    /// Identifies SSA values guaranteed to lie in signed 16-bit range (`-32768..=32767`)
    /// so `fixed<i32, 16>` multiplies can lower to 1-cycle `smulwb` / `smlawb` (#298).
    pub(super) fn compute_proven_i16(func: &IrFunction) -> std::collections::HashSet<ValueId> {
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut addr_taken: std::collections::HashSet<SlotId> = std::collections::HashSet::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::AddrLocal { slot, .. } => {
                        addr_taken.insert(*slot);
                    }
                    _ => {}
                }
            }
        }

        let is_narrow_signed_i16_ty = |ty: &IrType| {
            matches!(
                ty,
                IrType::Int(IntType::I16 | IntType::I8 | IntType::U8)
                    | IrType::Fixed {
                        base: IntType::I16 | IntType::I8 | IntType::U8,
                        ..
                    }
            )
        };

        let mut proven: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
        let mut slot_proven: Vec<bool> = func
            .locals
            .iter()
            .map(|l| !addr_taken.contains(&l.id) && is_narrow_signed_i16_ty(&l.ty))
            .collect();
        // Track whether each non-escaping non-param slot has at least one store and all stores are proven i16.
        let mut slot_has_store = vec![false; func.locals.len()];
        let mut slot_all_stores_i16 = vec![true; func.locals.len()];

        for _ in 0..4 {
            let mut changed = false;
            slot_has_store.fill(false);
            slot_all_stores_i16.fill(true);

            for blk in &func.blocks {
                for inst in &blk.insts {
                    match inst {
                        IrInst::ConstInt { dst, val, .. } => {
                            if (-32768..=32767).contains(val) && proven.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::LoadLocal { dst, slot, ty } => {
                            if (is_narrow_signed_i16_ty(ty)
                                || slot_proven.get(*slot as usize).copied().unwrap_or(false))
                                && proven.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        IrInst::LoadPtr { dst, ty, .. } => {
                            if is_narrow_signed_i16_ty(ty) && proven.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::StoreLocal { slot, val, .. } => {
                            let si = *slot as usize;
                            if si < slot_has_store.len() {
                                slot_has_store[si] = true;
                                if !proven.contains(val) {
                                    slot_all_stores_i16[si] = false;
                                }
                            }
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } => {
                            let from_ok = is_narrow_signed_i16_ty(from_ty);
                            let same_32 = matches!(
                                (from_ty, to_ty),
                                (
                                    IrType::Int(IntType::I32 | IntType::U32)
                                        | IrType::Fixed {
                                            base: IntType::I32 | IntType::U32,
                                            ..
                                        },
                                    IrType::Int(IntType::I32 | IntType::U32)
                                        | IrType::Fixed {
                                            base: IntType::I32 | IntType::U32,
                                            ..
                                        }
                                )
                            ) && proven.contains(val);
                            if (from_ok || same_32) && proven.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::FixedInt {
                            dst,
                            val,
                            base,
                            frac_bits,
                        } => {
                            let ok = matches!(base, IntType::I16 | IntType::I8 | IntType::U8)
                                || (*frac_bits == 0 && proven.contains(val))
                                || (*frac_bits >= 16 && *base == IntType::I32)
                                || (*frac_bits >= 17 && *base == IntType::U32);
                            if ok && proven.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::BitAnd,
                            lhs,
                            rhs,
                            ..
                        } => {
                            let masked = consts
                                .get(lhs)
                                .or_else(|| consts.get(rhs))
                                .is_some_and(|&c| (0..=32767).contains(&c));
                            if masked && proven.insert(*dst) {
                                changed = true;
                            }
                        }
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Shr,
                            ty,
                            rhs,
                            ..
                        } => {
                            if let Some(&sh) = consts.get(rhs) {
                                let signed_i32 = matches!(
                                    ty,
                                    IrType::Int(IntType::I32)
                                        | IrType::Fixed {
                                            base: IntType::I32,
                                            ..
                                        }
                                );
                                let unsigned_u32 = matches!(
                                    ty,
                                    IrType::Int(IntType::U32)
                                        | IrType::Fixed {
                                            base: IntType::U32,
                                            ..
                                        }
                                );
                                if ((signed_i32 && sh >= 16) || (unsigned_u32 && sh >= 17))
                                    && proven.insert(*dst)
                                {
                                    changed = true;
                                }
                            }
                        }
                        IrInst::Phi { dst, incoming, .. } => {
                            if !incoming.is_empty()
                                && incoming.iter().all(|&(_, v)| proven.contains(&v))
                                && proven.insert(*dst)
                            {
                                changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }

            for si in func.param_count..func.locals.len() {
                if !slot_proven[si]
                    && !addr_taken.contains(&(si as u32))
                    && slot_has_store[si]
                    && slot_all_stores_i16[si]
                {
                    slot_proven[si] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        proven
    }

    pub(super) fn try_pick_unpinned_scratch(&self, avoid: &[&str]) -> Option<&'static str> {
        let is_ok = |r: &str| -> bool {
            if avoid.contains(&r) {
                return false;
            }
            if let Some(pidx) = ARM_REG_POOL.iter().position(|&p| p == r) {
                if (self.reg.cluster_pin_mask & (1 << pidx)) != 0
                    || (self.reg.inst_read_mask & (1 << pidx)) != 0
                {
                    return false;
                }
                if r == "r12"
                    && (!self.reg.r12_intra_avail
                        || (self.reg.bb_cb_any_mask & (1 << ARM_R12_IDX)) != 0)
                {
                    return false;
                }
            }
            true
        };
        let is_free = |r: &str| -> bool {
            match ARM_REG_POOL.iter().position(|&p| p == r) {
                Some(pidx) => self.reg.reg_owner[pidx].is_none(),
                None => true,
            }
        };
        // Prefer dedicated scratch regs (`r0`/`r1`) and free unpinned pool regs first so we
        // never clobber a shared-pointer cluster base (`cluster_pin_mask`, #645, #741) or
        // needlessly evict a live intra-block register. Actual eviction happens inside
        // `prepare_scratch_reg`.
        let candidates = ["r0", "r1", "r2", "r3", "r12"];
        candidates
            .into_iter()
            .find(|&r| is_ok(r) && is_free(r))
            .or_else(|| candidates.into_iter().find(|&r| is_ok(r)))
    }

    pub(super) fn pick_unpinned_scratch(&self, avoid: &[&str]) -> &'static str {
        self.try_pick_unpinned_scratch(avoid).unwrap_or("r0")
    }

    #[allow(clippy::too_many_arguments)]
    fn try_emit_const_div_rem(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        lhs: ValueId,
        sz: u16,
        signed: bool,
        d_raw: u32,
    ) -> bool {
        // #737, #741: Strength-reduce constant-divisor integer Div/Rem to Granlund–Montgomery
        // reciprocal multiply while respecting `cluster_pin_mask` and `r0_r1_intra_avail`.
        let lr_hint = self.pick_unpinned_scratch(&[]);
        // Check scratch register availability BEFORE emitting any instructions so we can
        // cleanly fall back to hardware sdiv/udiv if all scratch registers are cluster-pinned.
        let need_two_scratch = !signed || op == IrBinOp::Rem;
        let lr_existing = self
            .reg
            .val_to_reg
            .get(&lhs)
            .map(|c| ARM_REG_POOL[c.reg_idx as usize]);
        let est_lr = lr_existing.unwrap_or(lr_hint);
        let Some(s1_cand) = self.try_pick_unpinned_scratch(&[est_lr]) else {
            return false;
        };
        if need_two_scratch && self.try_pick_unpinned_scratch(&[est_lr, s1_cand]).is_none() {
            return false;
        }

        let lr = self.read_val_reg(lr_hint, fid, lhs, sz, signed);
        let Some(s1_pick) = self.try_pick_unpinned_scratch(&[lr]) else {
            return false;
        };
        if need_two_scratch && self.try_pick_unpinned_scratch(&[lr, s1_pick]).is_none() {
            return false;
        }
        let ext = if sz >= 4 {
            ValExt::Full
        } else {
            ValExt::Unknown
        };

        if signed {
            let d = d_raw as i32;
            let (m, shift) = crate::const_div::magic_signed_32(d);
            let m_reg = self.prepare_scratch_reg(fid, s1_pick);
            self.emit_mov32(m_reg, m as u32);
            if d > 0 && m < 0 {
                let _ = writeln!(self.asm, "    smmla {m_reg}, {lr}, {m_reg}, {lr}");
            } else if d < 0 && m > 0 {
                let _ = writeln!(self.asm, "    smmul {m_reg}, {lr}, {m_reg}");
                let _ = writeln!(self.asm, "    sub {m_reg}, {m_reg}, {lr}");
            } else {
                let _ = writeln!(self.asm, "    smmul {m_reg}, {lr}, {m_reg}");
            }
            if shift > 0 {
                let _ = writeln!(self.asm, "    asr {m_reg}, {m_reg}, #{shift}");
            }
            if op == IrBinOp::Div {
                let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                let _ = writeln!(self.asm, "    add {}, {m_reg}, {m_reg}, lsr #31", dst_t.reg);
                self.commit_dst_reg(dst_t, fid, dst, sz, ext);
            } else {
                let _ = writeln!(self.asm, "    add {m_reg}, {m_reg}, {m_reg}, lsr #31");
                let d_pick = self
                    .try_pick_unpinned_scratch(&[lr, m_reg])
                    .expect("verified two unpinned scratch regs");
                let d_reg = self.prepare_scratch_reg(fid, d_pick);
                self.emit_mov32(d_reg, d as u32);
                let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                let _ = writeln!(self.asm, "    mls {}, {m_reg}, {d_reg}, {lr}", dst_t.reg);
                self.commit_dst_reg(dst_t, fid, dst, sz, ext);
            }
        } else {
            let (m, add_ind, shift) = crate::const_div::magic_unsigned_32(d_raw);
            let hi_reg = self.prepare_scratch_reg(fid, s1_pick);
            let lo_pick = self
                .try_pick_unpinned_scratch(&[lr, hi_reg])
                .expect("verified two unpinned scratch regs");
            let lo_reg = self.prepare_scratch_reg(fid, lo_pick);
            self.emit_mov32(hi_reg, m);
            let _ = writeln!(self.asm, "    umull {lo_reg}, {hi_reg}, {lr}, {hi_reg}");
            if !add_ind {
                if op == IrBinOp::Div {
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    if shift > 0 {
                        let _ = writeln!(self.asm, "    lsr {}, {hi_reg}, #{shift}", dst_t.reg);
                    } else if dst_t.reg != hi_reg {
                        let _ = writeln!(self.asm, "    mov {}, {hi_reg}", dst_t.reg);
                    }
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                } else {
                    if shift > 0 {
                        let _ = writeln!(self.asm, "    lsr {hi_reg}, {hi_reg}, #{shift}");
                    }
                    self.emit_mov32(lo_reg, d_raw);
                    let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                    let _ = writeln!(self.asm, "    mls {}, {hi_reg}, {lo_reg}, {lr}", dst_t.reg);
                    self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                }
            } else {
                let _ = writeln!(self.asm, "    sub {lo_reg}, {lr}, {hi_reg}");
                if shift == 1 {
                    if op == IrBinOp::Div {
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let _ = writeln!(
                            self.asm,
                            "    add {}, {hi_reg}, {lo_reg}, lsr #1",
                            dst_t.reg
                        );
                        self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                    } else {
                        let _ = writeln!(self.asm, "    add {hi_reg}, {hi_reg}, {lo_reg}, lsr #1");
                        self.emit_mov32(lo_reg, d_raw);
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let _ =
                            writeln!(self.asm, "    mls {}, {hi_reg}, {lo_reg}, {lr}", dst_t.reg);
                        self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                    }
                } else {
                    let _ = writeln!(self.asm, "    add {hi_reg}, {hi_reg}, {lo_reg}, lsr #1");
                    if op == IrBinOp::Div {
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let _ =
                            writeln!(self.asm, "    lsr {}, {hi_reg}, #{}", dst_t.reg, shift - 1);
                        self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                    } else {
                        let _ = writeln!(self.asm, "    lsr {hi_reg}, {hi_reg}, #{}", shift - 1);
                        self.emit_mov32(lo_reg, d_raw);
                        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
                        let _ =
                            writeln!(self.asm, "    mls {}, {hi_reg}, {lo_reg}, {lr}", dst_t.reg);
                        self.commit_dst_reg(dst_t, fid, dst, sz, ext);
                    }
                }
            }
        }
        true
    }

    pub(super) fn emit_select(
        &mut self,
        fid: u32,
        dst: ValueId,
        ty: &IrType,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
    ) {
        let sz = type_size(self.program, ty);
        let signed = is_signed_ty(ty);
        let cr = self.read_val_reg("r0", fid, cond, 1, false);
        let tr_scr = self.pick_unpinned_scratch(&[cr]);
        let tr = self.read_val_reg(tr_scr, fid, true_val, sz, signed);
        let fr_scr = self.pick_unpinned_scratch(&[cr, tr]);
        let fr = self.read_val_reg(fr_scr, fid, false_val, sz, signed);
        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
        let dr = dst_t.reg;
        let _ = writeln!(self.asm, "    cmp {cr}, #0");
        if dr == tr {
            if dr != fr {
                let _ = writeln!(self.asm, "    it eq");
                let _ = writeln!(self.asm, "    moveq {dr}, {fr}");
            }
        } else if dr == fr {
            let _ = writeln!(self.asm, "    it ne");
            let _ = writeln!(self.asm, "    movne {dr}, {tr}");
        } else {
            let _ = writeln!(self.asm, "    ite ne");
            let _ = writeln!(self.asm, "    movne {dr}, {tr}");
            let _ = writeln!(self.asm, "    moveq {dr}, {fr}");
        }
        self.commit_dst_reg(dst_t, fid, dst, sz, ValExt::Unknown);
    }

    pub(super) fn try_emit_fused_select(
        &mut self,
        fid: u32,
        inst: &IrInst,
        fused: Option<&(IrBinOp, IrType, ValueId, ValueId)>,
    ) -> bool {
        let Some((op, cty, lhs, rhs)) = fused else {
            return false;
        };
        let IrInst::Select {
            dst,
            ty,
            true_val,
            false_val,
            ..
        } = inst
        else {
            return false;
        };
        self.emit_select_cmp(fid, *dst, ty, *op, cty, *lhs, *rhs, *true_val, *false_val);
        true
    }

    /// Lowers `Select(BinOp(cmp_op, cmp_ty, lhs, rhs), true_val, false_val)` directly to
    /// `cmp` + `it`/`ite` without materializing a 0/1 boolean (#634).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_select_cmp(
        &mut self,
        fid: u32,
        dst: ValueId,
        ty: &IrType,
        cmp_op: IrBinOp,
        cmp_ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        true_val: ValueId,
        false_val: ValueId,
    ) {
        let sz = type_size(self.program, ty);
        let v_signed = is_signed_ty(ty);
        let c_signed = is_signed_ty(cmp_ty);
        let l_sz = self.val_size(fid, lhs);

        enum CmpRhs {
            Reg(&'static str),
            Imm(u32),
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SelOp {
            Reg(&'static str),
            Imm(u32),
        }

        let (lr, cmp_rhs, eff_op) = if let Some(rc) = self
            .const_val_ext(rhs, l_sz, c_signed)
            .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
        {
            let lr = self.read_val_reg("r0", fid, lhs, l_sz, c_signed);
            (lr, CmpRhs::Imm(rc), cmp_op)
        } else if let Some(lc) = self
            .const_val_ext(lhs, l_sz, c_signed)
            .filter(|&c| crate::asm::encode_thumb_mod_imm(c).is_some())
        {
            let rr = self.read_val_reg("r0", fid, rhs, l_sz, c_signed);
            let flipped = match cmp_op {
                IrBinOp::Lt => IrBinOp::Gt,
                IrBinOp::Le => IrBinOp::Ge,
                IrBinOp::Gt => IrBinOp::Lt,
                IrBinOp::Ge => IrBinOp::Le,
                other => other,
            };
            (rr, CmpRhs::Imm(lc), flipped)
        } else {
            let lr = self.read_val_reg("r0", fid, lhs, l_sz, c_signed);
            let rr = self.read_val_reg("r1", fid, rhs, l_sz, c_signed);
            (lr, CmpRhs::Reg(rr), cmp_op)
        };

        let mut avoid: Vec<&str> = vec![lr];
        if let CmpRhs::Reg(rr) = cmp_rhs {
            avoid.push(rr);
        }

        let t_op = if let Some(c) = self
            .const_val_ext(true_val, sz, v_signed)
            .filter(|&c| c <= 0xFFFF)
        {
            SelOp::Imm(c)
        } else {
            let scr = self.pick_unpinned_scratch(&avoid);
            let tr = self.read_val_reg(scr, fid, true_val, sz, v_signed);
            avoid.push(tr);
            SelOp::Reg(tr)
        };
        let f_op = if let Some(c) = self
            .const_val_ext(false_val, sz, v_signed)
            .filter(|&c| c <= 0xFFFF)
        {
            SelOp::Imm(c)
        } else {
            let scr = self.pick_unpinned_scratch(&avoid);
            let fr = self.read_val_reg(scr, fid, false_val, sz, v_signed);
            SelOp::Reg(fr)
        };

        let dst_t = self.alloc_dst_reg(dst, sz, "r0");
        let dr = dst_t.reg;

        let res_ext = ValExt::from_load(sz, v_signed);
        if t_op == f_op {
            match t_op {
                SelOp::Reg(r) if r != dr => {
                    let _ = writeln!(self.asm, "    mov {dr}, {r}");
                }
                SelOp::Imm(c) => self.emit_mov32(dr, c),
                SelOp::Reg(_) => {}
            }
            self.commit_dst_reg(dst_t, fid, dst, sz, res_ext);
            return;
        }

        match cmp_rhs {
            CmpRhs::Imm(c) => {
                let _ = writeln!(self.asm, "    cmp {lr}, #{c}");
            }
            CmpRhs::Reg(rr) => {
                let _ = writeln!(self.asm, "    cmp {lr}, {rr}");
            }
        }
        let (cc_true, cc_false) = match (eff_op, c_signed) {
            (IrBinOp::Eq, _) => ("eq", "ne"),
            (IrBinOp::Ne, _) => ("ne", "eq"),
            (IrBinOp::Lt, true) => ("lt", "ge"),
            (IrBinOp::Le, true) => ("le", "gt"),
            (IrBinOp::Gt, true) => ("gt", "le"),
            (IrBinOp::Ge, true) => ("ge", "lt"),
            (IrBinOp::Lt, false) => ("lo", "hs"),
            (IrBinOp::Le, false) => ("ls", "hi"),
            (IrBinOp::Gt, false) => ("hi", "ls"),
            _ => ("hs", "lo"),
        };
        let fmt_op = |op: SelOp| match op {
            SelOp::Reg(r) => r.to_string(),
            SelOp::Imm(c) => format!("#{c}"),
        };
        if t_op == SelOp::Reg(dr) {
            let _ = writeln!(self.asm, "    it {cc_false}");
            let _ = writeln!(self.asm, "    mov{cc_false} {dr}, {}", fmt_op(f_op));
        } else if f_op == SelOp::Reg(dr) {
            let _ = writeln!(self.asm, "    it {cc_true}");
            let _ = writeln!(self.asm, "    mov{cc_true} {dr}, {}", fmt_op(t_op));
        } else {
            let _ = writeln!(self.asm, "    ite {cc_true}");
            let _ = writeln!(self.asm, "    mov{cc_true} {dr}, {}", fmt_op(t_op));
            let _ = writeln!(self.asm, "    mov{cc_false} {dr}, {}", fmt_op(f_op));
        }
        self.commit_dst_reg(dst_t, fid, dst, sz, res_ext);
    }
}
