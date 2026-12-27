use super::*;
use crate::layout::{PtrSpace, SlotRegion};
use aun_ir::*;
use std::fmt::Write;

impl<'a> Codegen<'a> {
    pub(super) fn val_size_or(&self, fid: u32, v: ValueId, default_sz: u16) -> u16 {
        let f = &self.program.functions[fid as usize];
        for bb in &f.blocks {
            for inst in &bb.insts {
                if inst.dst() == Some(v) {
                    let s = match inst {
                        IrInst::ConstInt { ty, .. }
                        | IrInst::LoadLocal { ty, .. }
                        | IrInst::LoadPtr { ty, .. }
                        | IrInst::BinOp { ty, .. }
                        | IrInst::UnOp { ty, .. } => self.program.type_size(ty),
                        IrInst::Cast { to_ty, .. } => self.program.type_size(to_ty),
                        IrInst::AddrLocal { .. }
                        | IrInst::AddrGlobal { .. }
                        | IrInst::FieldAddr { .. }
                        | IrInst::IndexAddr { .. } => 2,
                        _ => default_sz,
                    };
                    return s;
                }
            }
        }
        default_sz
    }

    pub(super) fn emit_cmp_u16_r2r3_const(&mut self, c: u16) {
        // Leaves CY = 1 iff R3:R2 < c (unsigned)
        writeln!(self.asm, "    clr c").unwrap();
        writeln!(self.asm, "    mov a, r2").unwrap();
        writeln!(self.asm, "    subb a, #0x{:02X}", (c & 0xFF) as u8).unwrap();
        writeln!(self.asm, "    mov a, r3").unwrap();
        writeln!(self.asm, "    subb a, #0x{:02X}", (c >> 8) as u8).unwrap();
    }

    pub(super) fn emit_read_u8_from_ptr_to_a(&mut self, sp: PtrSpace, tl: Option<SlotRegion>) {
        match sp {
            PtrSpace::Data | PtrSpace::IData => {
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                writeln!(self.asm, "    mov a, @r0").unwrap();
            }
            PtrSpace::Code => {
                writeln!(self.asm, "    mov dpl, r2").unwrap();
                writeln!(self.asm, "    mov dph, r3").unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "    movc a, @a+dptr").unwrap();
            }
            PtrSpace::XData => {
                writeln!(self.asm, "    mov dpl, r2").unwrap();
                writeln!(self.asm, "    mov dph, r3").unwrap();
                writeln!(self.asm, "    movx a, @dptr").unwrap();
            }
            PtrSpace::Mixed => {
                let l_xd = self.fresh_lbl("ru_xd");
                let l_cd = self.fresh_lbl("ru_cd");
                let l_dn = self.fresh_lbl("ru_dn");
                self.emit_load_region_byte_a(tl.unwrap(), 0);
                writeln!(self.asm, "    cjne a, #1, {l_xd}").unwrap();
                self.emit_read_u8_from_ptr_to_a(PtrSpace::Data, None);
                writeln!(self.asm, "    sjmp {l_dn}").unwrap();
                writeln!(self.asm, "{l_xd}:").unwrap();
                writeln!(self.asm, "    cjne a, #2, {l_cd}").unwrap();
                self.emit_read_u8_from_ptr_to_a(PtrSpace::XData, None);
                writeln!(self.asm, "    sjmp {l_dn}").unwrap();
                writeln!(self.asm, "{l_cd}:").unwrap();
                self.emit_read_u8_from_ptr_to_a(PtrSpace::Code, None);
                writeln!(self.asm, "{l_dn}:").unwrap();
            }
        }
    }

    pub(super) fn emit_write_a_to_ptr(&mut self, sp: PtrSpace, tl: Option<SlotRegion>) {
        match sp {
            PtrSpace::Data | PtrSpace::IData => {
                writeln!(self.asm, "    mov b, a").unwrap();
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                writeln!(self.asm, "    mov a, b").unwrap();
                writeln!(self.asm, "    mov @r0, a").unwrap();
            }
            PtrSpace::XData => {
                writeln!(self.asm, "    mov dpl, r2").unwrap();
                writeln!(self.asm, "    mov dph, r3").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
            PtrSpace::Mixed => {
                let l_xd = self.fresh_lbl("wu_xd");
                let l_dn = self.fresh_lbl("wu_dn");
                writeln!(self.asm, "    push acc").unwrap();
                self.emit_load_region_byte_a(tl.unwrap(), 0);
                writeln!(self.asm, "    cjne a, #1, {l_xd}").unwrap();
                writeln!(self.asm, "    pop acc").unwrap();
                self.emit_write_a_to_ptr(PtrSpace::Data, None);
                writeln!(self.asm, "    sjmp {l_dn}").unwrap();
                writeln!(self.asm, "{l_xd}:").unwrap();
                writeln!(self.asm, "    pop acc").unwrap();
                self.emit_write_a_to_ptr(PtrSpace::XData, None);
                writeln!(self.asm, "{l_dn}:").unwrap();
            }
            PtrSpace::Code => unreachable!("cannot write to Code space"),
        }
    }

    /// Copies `len` bytes from pointer `R2:R3` (`src_sp`/`src_tl`) to `R4:R5` (`dst_sp`/`dst_tl`).
    pub(super) fn emit_copy_ptr_bytes(
        &mut self,
        src_sp: PtrSpace,
        src_tl: Option<SlotRegion>,
        dst_sp: PtrSpace,
        dst_tl: Option<SlotRegion>,
        len: u16,
    ) {
        if len == 0 {
            return;
        }
        match (src_sp, dst_sp) {
            (PtrSpace::Code, PtrSpace::XData) => {
                writeln!(self.asm, "    mov r6, #0x{:02X}", (len & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", (len >> 8) as u8).unwrap();
                self.used_helpers.insert("__aun_memcpy_cx");
                writeln!(self.asm, "    lcall __aun_memcpy_cx").unwrap();
            }
            (PtrSpace::XData, PtrSpace::XData) => {
                writeln!(self.asm, "    mov r6, #0x{:02X}", (len & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", (len >> 8) as u8).unwrap();
                self.used_helpers.insert("__aun_memcpy_xx");
                writeln!(self.asm, "    lcall __aun_memcpy_xx").unwrap();
            }
            _ => {
                // Keep R4:R5 = src and R6:R7 = dst while R2:R3 acts as scratch for byte ops.
                writeln!(self.asm, "    mov a, r4").unwrap();
                writeln!(self.asm, "    mov r6, a").unwrap();
                writeln!(self.asm, "    mov a, r5").unwrap();
                writeln!(self.asm, "    mov r7, a").unwrap();
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    mov r4, a").unwrap();
                writeln!(self.asm, "    mov a, r3").unwrap();
                writeln!(self.asm, "    mov r5, a").unwrap();
                let mut rem = len;
                while rem > 0 {
                    let chunk = rem.min(255);
                    rem -= chunk;
                    let lp = self.fresh_lbl("cp_lp");
                    let inc_s = self.fresh_lbl("cp_is");
                    let inc_d = self.fresh_lbl("cp_id");
                    let step = self.fresh_lbl("cp_st");
                    let done = self.fresh_lbl("cp_dn");
                    writeln!(self.asm, "    mov r1, #0x{:02X}", chunk as u8).unwrap();
                    writeln!(self.asm, "{lp}:").unwrap();
                    writeln!(self.asm, "    mov a, r4").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r5").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    self.emit_read_u8_from_ptr_to_a(src_sp, src_tl);
                    writeln!(self.asm, "    push acc").unwrap();
                    writeln!(self.asm, "    mov a, r6").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r7").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    writeln!(self.asm, "    pop acc").unwrap();
                    self.emit_write_a_to_ptr(dst_sp, dst_tl);
                    writeln!(self.asm, "    inc r4").unwrap();
                    writeln!(self.asm, "    mov a, r4").unwrap();
                    writeln!(self.asm, "    jnz {inc_s}").unwrap();
                    writeln!(self.asm, "    inc r5").unwrap();
                    writeln!(self.asm, "{inc_s}:").unwrap();
                    writeln!(self.asm, "    inc r6").unwrap();
                    writeln!(self.asm, "    mov a, r6").unwrap();
                    writeln!(self.asm, "    jnz {inc_d}").unwrap();
                    writeln!(self.asm, "    inc r7").unwrap();
                    writeln!(self.asm, "{inc_d}:").unwrap();
                    writeln!(self.asm, "    djnz r1, {step}").unwrap();
                    writeln!(self.asm, "    sjmp {done}").unwrap();
                    writeln!(self.asm, "{step}:").unwrap();
                    writeln!(self.asm, "    ljmp {lp}").unwrap();
                    writeln!(self.asm, "{done}:").unwrap();
                }
            }
        }
    }

    pub(super) fn emit_store_const_to_ptr_u16(
        &mut self,
        sp: PtrSpace,
        tl: Option<SlotRegion>,
        v: u16,
    ) {
        let sreg = SlotRegion::Data(0x06); // temporarily hold R6:R7 only inside direct stores? Better use push/store directly!
        let _ = sreg;
        writeln!(self.asm, "    mov a, #0x{:02X}", (v & 0xFF) as u8).unwrap();
        self.emit_write_a_to_ptr(sp, tl);
        self.emit_add_r2r3_const(1);
        writeln!(self.asm, "    mov a, #0x{:02X}", (v >> 8) as u8).unwrap();
        self.emit_write_a_to_ptr(sp, tl);
    }

    /// Clamps the 32-bit value in `R2:R3:R4:R5` to `sz` bytes (`sz` in 1..=2),
    /// signed or unsigned, leaving the clamped `sz`-byte result in `R2..`.
    pub(super) fn emit_clamp_r2r5(&mut self, sz: u16, signed: bool) {
        let l_ok = self.fresh_lbl("sat_ok");
        if !signed {
            if sz == 1 {
                writeln!(self.asm, "    mov a, r3").unwrap();
                writeln!(self.asm, "    orl a, r4").unwrap();
                writeln!(self.asm, "    orl a, r5").unwrap();
                writeln!(self.asm, "    jz {l_ok}").unwrap();
                writeln!(self.asm, "    mov r2, #0xFF").unwrap();
            } else {
                writeln!(self.asm, "    mov a, r4").unwrap();
                writeln!(self.asm, "    orl a, r5").unwrap();
                writeln!(self.asm, "    jz {l_ok}").unwrap();
                writeln!(self.asm, "    mov r2, #0xFF").unwrap();
                writeln!(self.asm, "    mov r3, #0xFF").unwrap();
            }
            writeln!(self.asm, "{l_ok}:").unwrap();
            return;
        }
        let l_pos = self.fresh_lbl("sat_sx");
        let l_neg = self.fresh_lbl("sat_neg");
        let msb_reg = if sz == 1 { "r2" } else { "r3" };
        writeln!(self.asm, "    mov a, {msb_reg}").unwrap();
        writeln!(self.asm, "    rlc a").unwrap();
        writeln!(self.asm, "    clr a").unwrap();
        writeln!(self.asm, "    jnc {l_pos}").unwrap();
        writeln!(self.asm, "    mov a, #0xFF").unwrap();
        writeln!(self.asm, "{l_pos}:").unwrap();
        writeln!(self.asm, "    mov r6, a").unwrap();
        if sz == 1 {
            writeln!(self.asm, "    mov a, r3").unwrap();
            writeln!(self.asm, "    xrl a, r6").unwrap();
            writeln!(self.asm, "    mov r7, a").unwrap();
            writeln!(self.asm, "    mov a, r4").unwrap();
            writeln!(self.asm, "    xrl a, r6").unwrap();
            writeln!(self.asm, "    orl a, r7").unwrap();
            writeln!(self.asm, "    mov r7, a").unwrap();
            writeln!(self.asm, "    mov a, r5").unwrap();
            writeln!(self.asm, "    xrl a, r6").unwrap();
            writeln!(self.asm, "    orl a, r7").unwrap();
            writeln!(self.asm, "    jz {l_ok}").unwrap();
            writeln!(self.asm, "    mov a, r5").unwrap();
            writeln!(self.asm, "    jb ACC.7, {l_neg}").unwrap();
            writeln!(self.asm, "    mov r2, #0x7F").unwrap();
            writeln!(self.asm, "    sjmp {l_ok}").unwrap();
            writeln!(self.asm, "{l_neg}:").unwrap();
            writeln!(self.asm, "    mov r2, #0x80").unwrap();
        } else {
            writeln!(self.asm, "    mov a, r4").unwrap();
            writeln!(self.asm, "    xrl a, r6").unwrap();
            writeln!(self.asm, "    mov r7, a").unwrap();
            writeln!(self.asm, "    mov a, r5").unwrap();
            writeln!(self.asm, "    xrl a, r6").unwrap();
            writeln!(self.asm, "    orl a, r7").unwrap();
            writeln!(self.asm, "    jz {l_ok}").unwrap();
            writeln!(self.asm, "    mov a, r5").unwrap();
            writeln!(self.asm, "    jb ACC.7, {l_neg}").unwrap();
            writeln!(self.asm, "    mov r2, #0xFF").unwrap();
            writeln!(self.asm, "    mov r3, #0x7F").unwrap();
            writeln!(self.asm, "    sjmp {l_ok}").unwrap();
            writeln!(self.asm, "{l_neg}:").unwrap();
            writeln!(self.asm, "    mov r2, #0x00").unwrap();
            writeln!(self.asm, "    mov r3, #0x80").unwrap();
        }
        writeln!(self.asm, "{l_ok}:").unwrap();
    }

    /// Emits signed overflow saturation for `dloc` (`sz` bytes) right after an `addc` or `subb`
    /// loop, where `OV` reflects MSB signed overflow and `A` holds the wrapped MSB byte.
    pub(super) fn emit_sat_signed_addsub(&mut self, dloc: SlotRegion, sz: u16) {
        let l_ok = self.fresh_lbl("sat_ok");
        let l_max = self.fresh_lbl("sat_max");
        writeln!(self.asm, "    jnb OV, {l_ok}").unwrap();
        writeln!(self.asm, "    jb ACC.7, {l_max}").unwrap();
        if sz > 1 {
            writeln!(self.asm, "    clr a").unwrap();
            for i in 0..(sz - 1) {
                self.emit_store_region_byte_a(dloc, i);
            }
        }
        writeln!(self.asm, "    mov a, #0x80").unwrap();
        self.emit_store_region_byte_a(dloc, sz - 1);
        writeln!(self.asm, "    sjmp {l_ok}").unwrap();
        writeln!(self.asm, "{l_max}:").unwrap();
        if sz > 1 {
            writeln!(self.asm, "    mov a, #0xFF").unwrap();
            for i in 0..(sz - 1) {
                self.emit_store_region_byte_a(dloc, i);
            }
        }
        writeln!(self.asm, "    mov a, #0x7F").unwrap();
        self.emit_store_region_byte_a(dloc, sz - 1);
        writeln!(self.asm, "{l_ok}:").unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_binop(
        &mut self,
        fid: u32,
        dst: ValueId,
        op: IrBinOp,
        mode: aun_ir::ArithMode,
        ty: &IrType,
        lhs: ValueId,
        rhs: ValueId,
        const_vals: &HashMap<ValueId, i64>,
        u32_zext_vals: &std::collections::HashSet<ValueId>,
    ) -> Result<(), String> {
        let sz = self.program.type_size(ty);
        let signed = is_signed_ty(ty);
        let frac_bits = match ty {
            IrType::Fixed { frac_bits, .. } => *frac_bits,
            _ => 0,
        };
        let lconst = const_vals.get(&lhs).copied();
        let rconst = const_vals.get(&rhs).copied();
        let lloc = if lconst.is_some() {
            self.layout
                .val_locs
                .get(&(fid, lhs))
                .copied()
                .unwrap_or(SlotRegion::Data(0))
        } else {
            self.val_loc(fid, lhs)
        };
        let rloc = if rconst.is_some() {
            self.layout
                .val_locs
                .get(&(fid, rhs))
                .copied()
                .unwrap_or(SlotRegion::Data(0))
        } else {
            self.val_loc(fid, rhs)
        };
        let dloc = self.val_loc(fid, dst);

        if matches!(
            op,
            IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) {
            if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                // Fast path for 1-byte compare against immediate using `jz`/`jnz`/`cjne`.
                if sz == 1
                    && let Some((vloc, imm)) = rconst
                        .map(|c| (lloc, c as u8))
                        .or_else(|| lconst.map(|c| (rloc, c as u8)))
                {
                    let l_done = self.fresh_lbl("eq_d");
                    self.emit_load_region_byte_a(vloc, 0);
                    if imm == 0 && op == IrBinOp::Ne {
                        writeln!(self.asm, "    jz {l_done}").unwrap();
                        writeln!(self.asm, "    mov a, #0x01").unwrap();
                        writeln!(self.asm, "{l_done}:").unwrap();
                    } else {
                        let l_ne = self.fresh_lbl("eq_ne");
                        if imm == 0 {
                            writeln!(self.asm, "    jnz {l_ne}").unwrap();
                        } else {
                            writeln!(self.asm, "    cjne a, #0x{imm:02X}, {l_ne}").unwrap();
                        }
                        writeln!(
                            self.asm,
                            "    mov a, #0x{:02X}",
                            u8::from(op == IrBinOp::Eq)
                        )
                        .unwrap();
                        writeln!(self.asm, "    sjmp {l_done}").unwrap();
                        writeln!(self.asm, "{l_ne}:").unwrap();
                        writeln!(
                            self.asm,
                            "    mov a, #0x{:02X}",
                            u8::from(op == IrBinOp::Ne)
                        )
                        .unwrap();
                        writeln!(self.asm, "{l_done}:").unwrap();
                    }
                    self.emit_store_region_byte_a(dloc, 0);
                    return Ok(());
                }
                let imm_pair = rconst
                    .map(|c| (lloc, c as u64))
                    .or_else(|| lconst.map(|c| (rloc, c as u64)));
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "    mov r7, a").unwrap();
                for i in 0..sz {
                    if let Some((vloc, imm)) = imm_pair {
                        let b = ((imm >> (i * 8)) & 0xFF) as u8;
                        self.emit_load_region_byte_a(vloc, i);
                        if b != 0 {
                            writeln!(self.asm, "    xrl a, #0x{b:02X}").unwrap();
                        }
                    } else {
                        self.emit_load_region_byte_rn(lloc, i, R2);
                        self.emit_load_region_byte_a(rloc, i);
                        writeln!(self.asm, "    xrl a, r2").unwrap();
                    }
                    writeln!(self.asm, "    orl a, r7").unwrap();
                    writeln!(self.asm, "    mov r7, a").unwrap();
                }
                let l_true = self.fresh_lbl("eq_t");
                let l_done = self.fresh_lbl("eq_d");
                writeln!(self.asm, "    mov a, r7").unwrap();
                if op == IrBinOp::Eq {
                    writeln!(self.asm, "    jz {l_true}").unwrap();
                } else {
                    writeln!(self.asm, "    jnz {l_true}").unwrap();
                }
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "    sjmp {l_done}").unwrap();
                writeln!(self.asm, "{l_true}:").unwrap();
                writeln!(self.asm, "    mov a, #0x01").unwrap();
                writeln!(self.asm, "{l_done}:").unwrap();
                self.emit_store_region_byte_a(dloc, 0);
                return Ok(());
            }

            // Ordered compares: swap (a, b) for Gt/Le so test reduces cleanly to `CY` (borrow).
            let (sa, sa_c, sb, sb_c, invert) = match op {
                IrBinOp::Lt => (lloc, lconst, rloc, rconst, false),
                IrBinOp::Ge => (lloc, lconst, rloc, rconst, true),
                IrBinOp::Gt => (rloc, rconst, lloc, lconst, false),
                IrBinOp::Le => (rloc, rconst, lloc, lconst, true),
                _ => unreachable!(),
            };
            writeln!(self.asm, "    clr c").unwrap();
            for i in 0..sz {
                let is_msb = i + 1 == sz;
                if let Some(bc) = sb_c {
                    let mut b_byte = (((bc as u64) >> (i * 8)) & 0xFF) as u8;
                    if signed && is_msb {
                        b_byte ^= 0x80;
                    }
                    if let Some(ac) = sa_c {
                        let mut a_byte = (((ac as u64) >> (i * 8)) & 0xFF) as u8;
                        if signed && is_msb {
                            a_byte ^= 0x80;
                        }
                        writeln!(self.asm, "    mov a, #0x{a_byte:02X}").unwrap();
                    } else {
                        self.emit_load_region_byte_a(sa, i);
                        if signed && is_msb {
                            writeln!(self.asm, "    xrl a, #0x80").unwrap();
                        }
                    }
                    writeln!(self.asm, "    subb a, #0x{b_byte:02X}").unwrap();
                } else {
                    self.emit_load_region_byte_rn(sb, i, R2);
                    if let Some(ac) = sa_c {
                        let mut a_byte = (((ac as u64) >> (i * 8)) & 0xFF) as u8;
                        if signed && is_msb {
                            a_byte ^= 0x80;
                        }
                        if signed && is_msb {
                            writeln!(self.asm, "    mov a, r2").unwrap();
                            writeln!(self.asm, "    xrl a, #0x80").unwrap();
                            writeln!(self.asm, "    mov r2, a").unwrap();
                        }
                        writeln!(self.asm, "    mov a, #0x{a_byte:02X}").unwrap();
                    } else {
                        self.emit_load_region_byte_a(sa, i);
                        if signed && is_msb {
                            writeln!(self.asm, "    xrl a, #0x80").unwrap();
                            writeln!(self.asm, "    mov r3, a").unwrap();
                            writeln!(self.asm, "    mov a, r2").unwrap();
                            writeln!(self.asm, "    xrl a, #0x80").unwrap();
                            writeln!(self.asm, "    mov r2, a").unwrap();
                            writeln!(self.asm, "    mov a, r3").unwrap();
                        }
                    }
                    writeln!(self.asm, "    subb a, r2").unwrap();
                }
            }
            if invert {
                writeln!(self.asm, "    cpl c").unwrap();
            }
            writeln!(self.asm, "    clr a").unwrap();
            writeln!(self.asm, "    rlc a").unwrap();
            self.emit_store_region_byte_a(dloc, 0);
            return Ok(());
        }

        match op {
            IrBinOp::Add => {
                if let Some((vloc, imm)) = rconst
                    .map(|c| (lloc, c as u64))
                    .or_else(|| lconst.map(|c| (rloc, c as u64)))
                {
                    for i in 0..sz {
                        let b = ((imm >> (i * 8)) & 0xFF) as u8;
                        self.emit_load_region_byte_a(vloc, i);
                        if i == 0 {
                            writeln!(self.asm, "    add a, #0x{b:02X}").unwrap();
                        } else {
                            writeln!(self.asm, "    addc a, #0x{b:02X}").unwrap();
                        }
                        self.emit_store_region_byte_a(dloc, i);
                    }
                } else {
                    writeln!(self.asm, "    clr c").unwrap();
                    for i in 0..sz {
                        self.emit_load_region_byte_rn(rloc, i, R2);
                        self.emit_load_region_byte_a(lloc, i);
                        writeln!(self.asm, "    addc a, r2").unwrap();
                        self.emit_store_region_byte_a(dloc, i);
                    }
                }
                if mode == aun_ir::ArithMode::Saturating {
                    if signed {
                        self.emit_sat_signed_addsub(dloc, sz);
                    } else {
                        let l_ok = self.fresh_lbl("sat_ok");
                        writeln!(self.asm, "    jnc {l_ok}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        for i in 0..sz {
                            self.emit_store_region_byte_a(dloc, i);
                        }
                        writeln!(self.asm, "{l_ok}:").unwrap();
                    }
                }
            }
            IrBinOp::Sub => {
                if let Some(rc) = rconst {
                    let imm = rc as u64;
                    writeln!(self.asm, "    clr c").unwrap();
                    for i in 0..sz {
                        let b = ((imm >> (i * 8)) & 0xFF) as u8;
                        self.emit_load_region_byte_a(lloc, i);
                        writeln!(self.asm, "    subb a, #0x{b:02X}").unwrap();
                        self.emit_store_region_byte_a(dloc, i);
                    }
                } else {
                    writeln!(self.asm, "    clr c").unwrap();
                    for i in 0..sz {
                        self.emit_load_region_byte_rn(rloc, i, R2);
                        self.emit_load_region_byte_a(lloc, i);
                        writeln!(self.asm, "    subb a, r2").unwrap();
                        self.emit_store_region_byte_a(dloc, i);
                    }
                }
                if mode == aun_ir::ArithMode::Saturating {
                    if signed {
                        self.emit_sat_signed_addsub(dloc, sz);
                    } else {
                        let l_ok = self.fresh_lbl("sat_ok");
                        writeln!(self.asm, "    jnc {l_ok}").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        for i in 0..sz {
                            self.emit_store_region_byte_a(dloc, i);
                        }
                        writeln!(self.asm, "{l_ok}:").unwrap();
                    }
                }
            }
            IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                let mnem = match op {
                    IrBinOp::BitAnd => "anl",
                    IrBinOp::BitOr => "orl",
                    IrBinOp::BitXor => "xrl",
                    _ => unreachable!(),
                };
                if let Some((vloc, imm)) = rconst
                    .map(|c| (lloc, c as u64))
                    .or_else(|| lconst.map(|c| (rloc, c as u64)))
                {
                    for i in 0..sz {
                        let b = ((imm >> (i * 8)) & 0xFF) as u8;
                        if op == IrBinOp::BitAnd && b == 0 {
                            self.emit_store_region_imm_byte(dloc, i, 0);
                        } else if op == IrBinOp::BitOr && b == 0xFF {
                            self.emit_store_region_imm_byte(dloc, i, 0xFF);
                        } else if (op == IrBinOp::BitAnd && b == 0xFF)
                            || (matches!(op, IrBinOp::BitOr | IrBinOp::BitXor) && b == 0)
                        {
                            self.emit_load_region_byte_a(vloc, i);
                            self.emit_store_region_byte_a(dloc, i);
                        } else {
                            self.emit_load_region_byte_a(vloc, i);
                            writeln!(self.asm, "    {mnem} a, #0x{b:02X}").unwrap();
                            self.emit_store_region_byte_a(dloc, i);
                        }
                    }
                } else {
                    for i in 0..sz {
                        self.emit_load_region_byte_rn(rloc, i, R2);
                        self.emit_load_region_byte_a(lloc, i);
                        writeln!(self.asm, "    {mnem} a, r2").unwrap();
                        self.emit_store_region_byte_a(dloc, i);
                    }
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc if frac_bits > 0 && (sz == 1 || sz == 2) => {
                if sz == 1 {
                    self.emit_load_region_byte_rn(lloc, 0, R2);
                    if signed {
                        let p = self.fresh_lbl("fm_sx1");
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p}:").unwrap();
                        writeln!(self.asm, "    mov r3, a").unwrap();
                    } else {
                        writeln!(self.asm, "    mov r3, #0x00").unwrap();
                    }
                    self.emit_load_region_byte_rn(rloc, 0, R4);
                    if signed {
                        let p = self.fresh_lbl("fm_sx2");
                        writeln!(self.asm, "    mov a, r4").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p}:").unwrap();
                        writeln!(self.asm, "    mov r5, a").unwrap();
                    } else {
                        writeln!(self.asm, "    mov r5, #0x00").unwrap();
                    }
                } else {
                    self.emit_load_region_u16(lloc, R2, R3);
                    self.emit_load_region_u16(rloc, R4, R5);
                }
                if signed {
                    self.used_helpers.insert("__aun_muls16_32");
                    self.used_helpers.insert("__aun_mulu16_32");
                    writeln!(self.asm, "    lcall __aun_muls16_32").unwrap();
                } else {
                    self.used_helpers.insert("__aun_mulu16_32");
                    writeln!(self.asm, "    lcall __aun_mulu16_32").unwrap();
                }
                if signed && op == IrBinOp::MulFixedTrunc {
                    let pos_lbl = self.fresh_lbl("fmul_tpos");
                    let bias = (1u32 << frac_bits) - 1;
                    let b0 = (bias & 0xFF) as u8;
                    let b1 = ((bias >> 8) & 0xFF) as u8;
                    writeln!(self.asm, "    mov a, r5").unwrap();
                    writeln!(self.asm, "    jnb acc.7, {pos_lbl}").unwrap();
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    add a, #0x{b0:02X}").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r3").unwrap();
                    writeln!(self.asm, "    addc a, #0x{b1:02X}").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    writeln!(self.asm, "    mov a, r4").unwrap();
                    writeln!(self.asm, "    addc a, #0x00").unwrap();
                    writeln!(self.asm, "    mov r4, a").unwrap();
                    writeln!(self.asm, "    mov a, r5").unwrap();
                    writeln!(self.asm, "    addc a, #0x00").unwrap();
                    writeln!(self.asm, "    mov r5, a").unwrap();
                    writeln!(self.asm, "{pos_lbl}:").unwrap();
                }
                let lp = self.fresh_lbl("fmul_sr");
                writeln!(self.asm, "    mov r6, #0x{frac_bits:02X}").unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                if signed {
                    writeln!(self.asm, "    mov a, r5").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                } else {
                    writeln!(self.asm, "    clr c").unwrap();
                }
                writeln!(self.asm, "    mov a, r5").unwrap();
                writeln!(self.asm, "    rrc a").unwrap();
                writeln!(self.asm, "    mov r5, a").unwrap();
                writeln!(self.asm, "    mov a, r4").unwrap();
                writeln!(self.asm, "    rrc a").unwrap();
                writeln!(self.asm, "    mov r4, a").unwrap();
                writeln!(self.asm, "    mov a, r3").unwrap();
                writeln!(self.asm, "    rrc a").unwrap();
                writeln!(self.asm, "    mov r3, a").unwrap();
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    rrc a").unwrap();
                writeln!(self.asm, "    mov r2, a").unwrap();
                writeln!(self.asm, "    djnz r6, {lp}").unwrap();
                if mode == aun_ir::ArithMode::Saturating {
                    self.emit_clamp_r2r5(sz, signed);
                }
                self.emit_store_region_n_from_regs(dloc, sz, R2);
            }
            IrBinOp::Div if frac_bits > 0 && (sz == 1 || sz == 2) => {
                if sz == 1 {
                    self.emit_load_region_byte_rn(lloc, 0, R2);
                    if signed {
                        let p = self.fresh_lbl("fd_sx1");
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p}:").unwrap();
                        writeln!(self.asm, "    mov r3, a").unwrap();
                    } else {
                        writeln!(self.asm, "    mov r3, #0x00").unwrap();
                    }
                    let lp = self.fresh_lbl("fd_sl8");
                    writeln!(self.asm, "    mov r6, #0x{frac_bits:02X}").unwrap();
                    writeln!(self.asm, "{lp}:").unwrap();
                    writeln!(self.asm, "    clr c").unwrap();
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r3").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    writeln!(self.asm, "    djnz r6, {lp}").unwrap();
                    self.emit_load_region_byte_rn(rloc, 0, R4);
                    if signed {
                        let p = self.fresh_lbl("fd_sx2");
                        writeln!(self.asm, "    mov a, r4").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p}:").unwrap();
                        writeln!(self.asm, "    mov r5, a").unwrap();
                        self.used_helpers.insert("__aun_sdiv16");
                        writeln!(self.asm, "    lcall __aun_sdiv16").unwrap();
                    } else {
                        writeln!(self.asm, "    mov r5, #0x00").unwrap();
                        self.used_helpers.insert("__aun_udiv16");
                        writeln!(self.asm, "    lcall __aun_udiv16").unwrap();
                    }
                    self.emit_store_region_byte_rn(dloc, 0, R2);
                } else {
                    self.emit_load_region_u16(lloc, R2, R3);
                    if signed {
                        let p = self.fresh_lbl("fd_sx32");
                        writeln!(self.asm, "    mov a, r3").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p}:").unwrap();
                        writeln!(self.asm, "    mov r4, a").unwrap();
                        writeln!(self.asm, "    mov r5, a").unwrap();
                    } else {
                        writeln!(self.asm, "    mov r4, #0x00").unwrap();
                        writeln!(self.asm, "    mov r5, #0x00").unwrap();
                    }
                    let lp = self.fresh_lbl("fd_sl32");
                    writeln!(self.asm, "    mov r6, #0x{frac_bits:02X}").unwrap();
                    writeln!(self.asm, "{lp}:").unwrap();
                    writeln!(self.asm, "    clr c").unwrap();
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r2, a").unwrap();
                    writeln!(self.asm, "    mov a, r3").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r3, a").unwrap();
                    writeln!(self.asm, "    mov a, r4").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r4, a").unwrap();
                    writeln!(self.asm, "    mov a, r5").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r5, a").unwrap();
                    writeln!(self.asm, "    djnz r6, {lp}").unwrap();
                    self.emit_load_region_u16(rloc, R6, R7);
                    writeln!(self.asm, "    mov dpl, r6").unwrap();
                    writeln!(self.asm, "    mov dph, r7").unwrap();
                    if signed {
                        self.used_helpers.insert("__aun_sdiv32_16");
                        self.used_helpers.insert("__aun_udiv32_16");
                        writeln!(self.asm, "    lcall __aun_sdiv32_16").unwrap();
                    } else {
                        self.used_helpers.insert("__aun_udiv32_16");
                        writeln!(self.asm, "    lcall __aun_udiv32_16").unwrap();
                    }
                    self.emit_store_region_u16(dloc, R2, R3);
                }
            }
            IrBinOp::Mul | IrBinOp::MulFixedTrunc => match sz {
                1 => {
                    if mode == aun_ir::ArithMode::Saturating && signed {
                        self.emit_load_region_byte_rn(lloc, 0, R2);
                        let p1 = self.fresh_lbl("sm_sx1");
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p1}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p1}:").unwrap();
                        writeln!(self.asm, "    mov r3, a").unwrap();
                        self.emit_load_region_byte_rn(rloc, 0, R4);
                        let p2 = self.fresh_lbl("sm_sx2");
                        writeln!(self.asm, "    mov a, r4").unwrap();
                        writeln!(self.asm, "    rlc a").unwrap();
                        writeln!(self.asm, "    clr a").unwrap();
                        writeln!(self.asm, "    jnc {p2}").unwrap();
                        writeln!(self.asm, "    mov a, #0xFF").unwrap();
                        writeln!(self.asm, "{p2}:").unwrap();
                        writeln!(self.asm, "    mov r5, a").unwrap();
                        self.used_helpers.insert("__aun_muls16_32");
                        self.used_helpers.insert("__aun_mulu16_32");
                        writeln!(self.asm, "    lcall __aun_muls16_32").unwrap();
                        self.emit_clamp_r2r5(1, true);
                        self.emit_store_region_byte_rn(dloc, 0, R2);
                    } else {
                        self.emit_load_region_byte_rn(rloc, 0, R2);
                        self.emit_load_region_byte_a(lloc, 0);
                        writeln!(self.asm, "    mov b, r2").unwrap();
                        writeln!(self.asm, "    mul ab").unwrap();
                        if mode == aun_ir::ArithMode::Saturating {
                            let l_ok = self.fresh_lbl("sat_ok");
                            writeln!(self.asm, "    mov r2, a").unwrap();
                            writeln!(self.asm, "    mov a, b").unwrap();
                            writeln!(self.asm, "    jz {l_ok}").unwrap();
                            writeln!(self.asm, "    mov r2, #0xFF").unwrap();
                            writeln!(self.asm, "{l_ok}:").unwrap();
                            self.emit_store_region_byte_rn(dloc, 0, R2);
                        } else {
                            self.emit_store_region_byte_a(dloc, 0);
                        }
                    }
                }
                2 => {
                    if mode == aun_ir::ArithMode::Saturating {
                        self.emit_load_region_u16(lloc, R2, R3);
                        self.emit_load_region_u16(rloc, R4, R5);
                        if signed {
                            self.used_helpers.insert("__aun_muls16_32");
                            self.used_helpers.insert("__aun_mulu16_32");
                            writeln!(self.asm, "    lcall __aun_muls16_32").unwrap();
                        } else {
                            self.used_helpers.insert("__aun_mulu16_32");
                            writeln!(self.asm, "    lcall __aun_mulu16_32").unwrap();
                        }
                        self.emit_clamp_r2r5(2, signed);
                        self.emit_store_region_u16(dloc, R2, R3);
                    } else if let Some((vloc, c)) = rconst
                        .filter(|&c| {
                            (0..=256).contains(&c) && (c == 0 || (c as u16).is_power_of_two())
                        })
                        .map(|c| (lloc, c as u16))
                        .or_else(|| {
                            lconst
                                .filter(|&c| {
                                    (0..=256).contains(&c)
                                        && (c == 0 || (c as u16).is_power_of_two())
                                })
                                .map(|c| (rloc, c as u16))
                        })
                    {
                        self.emit_load_region_u16(vloc, R2, R3);
                        self.emit_mul_r2r3_const(c);
                        self.emit_store_region_u16(dloc, R2, R3);
                    } else {
                        self.emit_load_region_u16(lloc, R2, R3);
                        self.emit_load_region_u16(rloc, R4, R5);
                        self.used_helpers.insert("__aun_mul16");
                        writeln!(self.asm, "    lcall __aun_mul16").unwrap();
                        self.emit_store_region_u16(dloc, R2, R3);
                    }
                }
                4 => {
                    let l_fits_u16 = u32_zext_vals.contains(&lhs)
                        || lconst.is_some_and(|c| (0..=0xFFFF).contains(&c));
                    let r_fits_u16 = u32_zext_vals.contains(&rhs)
                        || rconst.is_some_and(|c| (0..=0xFFFF).contains(&c));
                    if l_fits_u16 && r_fits_u16 {
                        // Fast 16x16->32 widening multiply via 4 hardware `MUL AB` partial products
                        // with operands in R2:R3 and R4:R5 (no stack pushes) (#967).
                        if let Some(c) = lconst {
                            writeln!(self.asm, "    mov r2, #0x{:02X}", (c & 0xFF) as u8).unwrap();
                            writeln!(self.asm, "    mov r3, #0x{:02X}", ((c >> 8) & 0xFF) as u8)
                                .unwrap();
                        } else {
                            self.emit_load_region_u16(lloc, R2, R3);
                        }
                        if let Some(c) = rconst {
                            writeln!(self.asm, "    mov r4, #0x{:02X}", (c & 0xFF) as u8).unwrap();
                            writeln!(self.asm, "    mov r5, #0x{:02X}", ((c >> 8) & 0xFF) as u8)
                                .unwrap();
                        } else {
                            self.emit_load_region_u16(rloc, R4, R5);
                        }
                        self.used_helpers.insert("__aun_mul16x16_u32");
                        writeln!(self.asm, "    lcall __aun_mul16x16_u32").unwrap();
                        self.emit_store_region_n_from_regs(dloc, 4, R2);
                    } else {
                        self.emit_load_region_n_to_regs(lloc, 4, R2);
                        for i in 0..4 {
                            self.emit_load_region_byte_a(rloc, i);
                            writeln!(self.asm, "    push acc").unwrap();
                        }
                        self.used_helpers.insert("__aun_mul32");
                        writeln!(self.asm, "    lcall __aun_mul32").unwrap();
                        self.emit_store_region_n_from_regs(dloc, 4, R2);
                    }
                }
                _ => return Err(format!("unsupported mul width {sz}")),
            },
            IrBinOp::Div | IrBinOp::Rem => {
                let is_rem = op == IrBinOp::Rem;
                match sz {
                    1 => {
                        self.emit_load_region_byte_rn(rloc, 0, R2);
                        self.emit_load_region_byte_a(lloc, 0);
                        writeln!(self.asm, "    mov b, r2").unwrap();
                        if !signed {
                            writeln!(self.asm, "    div ab").unwrap();
                            if is_rem {
                                writeln!(self.asm, "    mov a, b").unwrap();
                            }
                        } else {
                            self.used_helpers.insert("__aun_sdiv8");
                            writeln!(self.asm, "    lcall __aun_sdiv8").unwrap();
                            if is_rem {
                                writeln!(self.asm, "    mov a, b").unwrap();
                            }
                        }
                        self.emit_store_region_byte_a(dloc, 0);
                    }
                    2 => {
                        self.emit_load_region_u16(lloc, R2, R3);
                        self.emit_load_region_u16(rloc, R4, R5);
                        if !signed {
                            self.used_helpers.insert("__aun_udiv16");
                            writeln!(self.asm, "    lcall __aun_udiv16").unwrap();
                        } else {
                            self.used_helpers.insert("__aun_sdiv16");
                            writeln!(self.asm, "    lcall __aun_sdiv16").unwrap();
                        }
                        if is_rem {
                            self.emit_store_region_u16(dloc, R4, R5);
                        } else {
                            self.emit_store_region_u16(dloc, R2, R3);
                        }
                    }
                    4 => {
                        self.emit_load_region_n_to_regs(lloc, 4, R2);
                        for i in 0..4 {
                            self.emit_load_region_byte_a(rloc, i);
                            writeln!(self.asm, "    push acc").unwrap();
                        }
                        let helper = match (signed, is_rem) {
                            (false, false) => "__aun_udiv32",
                            (false, true) => "__aun_urem32",
                            (true, false) => "__aun_sdiv32",
                            (true, true) => "__aun_srem32",
                        };
                        self.used_helpers.insert(helper);
                        writeln!(self.asm, "    lcall {helper}").unwrap();
                        self.emit_store_region_n_from_regs(dloc, 4, R2);
                    }
                    _ => return Err(format!("unsupported div width {sz}")),
                }
            }
            IrBinOp::Shl | IrBinOp::Shr => {
                if let Some(rc) = rconst {
                    let amt = (rc as u8) & 0x1F;
                    if amt == 0 {
                        self.emit_copy_region(dloc, lloc, sz);
                    } else if sz == 2 && amt == 8 && !signed {
                        if op == IrBinOp::Shl {
                            self.emit_load_region_byte_a(lloc, 0);
                            self.emit_store_region_byte_a(dloc, 1);
                            self.emit_store_region_imm_byte(dloc, 0, 0);
                        } else {
                            self.emit_load_region_byte_a(lloc, 1);
                            self.emit_store_region_byte_a(dloc, 0);
                            self.emit_store_region_imm_byte(dloc, 1, 0);
                        }
                    } else {
                        self.emit_shift_const(lloc, dloc, sz, op, signed, amt);
                    }
                } else {
                    self.emit_load_region_n_to_regs(lloc, sz, R2);
                    self.emit_load_region_byte_rn(rloc, 0, R6);
                    let l_dn = self.fresh_lbl("sh_dn");
                    let l_lp = self.fresh_lbl("sh_lp");
                    writeln!(self.asm, "    mov a, r6").unwrap();
                    writeln!(self.asm, "    anl a, #0x1F").unwrap();
                    writeln!(self.asm, "    jz {l_dn}").unwrap();
                    writeln!(self.asm, "    mov r6, a").unwrap();
                    writeln!(self.asm, "{l_lp}:").unwrap();
                    if op == IrBinOp::Shl {
                        writeln!(self.asm, "    clr c").unwrap();
                        for i in 0..sz as u8 {
                            writeln!(self.asm, "    mov a, r{}", 2 + i).unwrap();
                            writeln!(self.asm, "    rlc a").unwrap();
                            writeln!(self.asm, "    mov r{}, a", 2 + i).unwrap();
                        }
                    } else {
                        if signed {
                            writeln!(self.asm, "    mov a, r{}", 2 + (sz as u8) - 1).unwrap();
                            writeln!(self.asm, "    mov c, ACC.7").unwrap();
                        } else {
                            writeln!(self.asm, "    clr c").unwrap();
                        }
                        for i in (0..sz as u8).rev() {
                            writeln!(self.asm, "    mov a, r{}", 2 + i).unwrap();
                            writeln!(self.asm, "    rrc a").unwrap();
                            writeln!(self.asm, "    mov r{}, a", 2 + i).unwrap();
                        }
                    }
                    writeln!(self.asm, "    djnz r6, {l_lp}").unwrap();
                    writeln!(self.asm, "{l_dn}:").unwrap();
                    self.emit_store_region_n_from_regs(dloc, sz, R2);
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    pub(super) fn emit_shift_const_into(
        &mut self,
        (src, src_sz): (SlotRegion, u16),
        (dst, dst_sz): (SlotRegion, u16),
        op: IrBinOp,
        signed: bool,
        amount: u8,
    ) {
        self.emit_load_region_n_to_regs(src, src_sz, R2);
        if amount > 0 {
            let l_lp = self.fresh_lbl("shc_lp");
            writeln!(self.asm, "    mov r6, #0x{amount:02X}").unwrap();
            writeln!(self.asm, "{l_lp}:").unwrap();
            if op == IrBinOp::Shl {
                writeln!(self.asm, "    clr c").unwrap();
                for i in 0..src_sz as u8 {
                    writeln!(self.asm, "    mov a, r{}", 2 + i).unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    mov r{}, a", 2 + i).unwrap();
                }
            } else {
                if signed {
                    writeln!(self.asm, "    mov a, r{}", 2 + (src_sz as u8) - 1).unwrap();
                    writeln!(self.asm, "    mov c, ACC.7").unwrap();
                } else {
                    writeln!(self.asm, "    clr c").unwrap();
                }
                for i in (0..src_sz as u8).rev() {
                    writeln!(self.asm, "    mov a, r{}", 2 + i).unwrap();
                    writeln!(self.asm, "    rrc a").unwrap();
                    writeln!(self.asm, "    mov r{}, a", 2 + i).unwrap();
                }
            }
            writeln!(self.asm, "    djnz r6, {l_lp}").unwrap();
        }
        let store_sz = src_sz.min(dst_sz);
        self.emit_store_region_n_from_regs(dst, store_sz, R2);
        if dst_sz > src_sz {
            if signed {
                let pos = self.fresh_lbl("shc_p");
                let dn = self.fresh_lbl("shc_d");
                writeln!(self.asm, "    mov a, r{}", 2 + (src_sz as u8) - 1).unwrap();
                writeln!(self.asm, "    jnb ACC.7, {pos}").unwrap();
                writeln!(self.asm, "    mov a, #0xFF").unwrap();
                writeln!(self.asm, "    sjmp {dn}").unwrap();
                writeln!(self.asm, "{pos}:").unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "{dn}:").unwrap();
                for i in src_sz..dst_sz {
                    self.emit_store_region_byte_a(dst, i);
                }
            } else {
                for i in src_sz..dst_sz {
                    self.emit_store_region_imm_byte(dst, i, 0);
                }
            }
        }
    }

    pub(super) fn emit_shift_const(
        &mut self,
        src: SlotRegion,
        dst: SlotRegion,
        sz: u16,
        op: IrBinOp,
        signed: bool,
        amount: u8,
    ) {
        self.emit_shift_const_into((src, sz), (dst, sz), op, signed, amount);
    }

    pub(super) fn emit_helpers(&mut self) {
        if self.used_helpers.contains("__aun_memcpy_cx") {
            // CH559 XBUS_AUX dual-DPTR fast Code -> XData copy (DPTR0 = Code src, DPTR1 = XData dst).
            writeln!(
                self.asm,
                "\n__aun_memcpy_cx:\n\
                 mov a, r6\n\
                 orl a, r7\n\
                 jz __aun_mcx_dn\n\
                 push XBUS_AUX\n\
                 orl XBUS_AUX, #0x01\n\
                 mov dpl, r4\n\
                 mov dph, r5\n\
                 anl XBUS_AUX, #0xFE\n\
                 mov dpl, r2\n\
                 mov dph, r3\n\
                 orl XBUS_AUX, #0x10\n\
                 __aun_mcx_lp:\n\
                 clr a\n\
                 movc a, @a+dptr\n\
                 inc dptr\n\
                 movx @dptr1++, a\n\
                 dec r6\n\
                 cjne r6, #0xFF, __aun_mcx_chk\n\
                 dec r7\n\
                 __aun_mcx_chk:\n\
                 mov a, r6\n\
                 orl a, r7\n\
                 jnz __aun_mcx_lp\n\
                 pop XBUS_AUX\n\
                 __aun_mcx_dn:\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_memcpy_xx") {
            // CH559 XBUS_AUX dual-DPTR auto-increment fast copy (DPTR0 = src, DPTR1 = dst).
            // Saves and restores XBUS_AUX (0xA2) so bDPS / bDPTR_AUTO_INC never leak.
            writeln!(
                self.asm,
                "\n__aun_memcpy_xx:\n\
                 mov a, r6\n\
                 orl a, r7\n\
                 jz __aun_mxx_dn\n\
                 push XBUS_AUX\n\
                 orl XBUS_AUX, #0x01\n\
                 mov dpl, r4\n\
                 mov dph, r5\n\
                 anl XBUS_AUX, #0xFE\n\
                 mov dpl, r2\n\
                 mov dph, r3\n\
                 orl XBUS_AUX, #0x10\n\
                 __aun_mxx_lp:\n\
                 movx a, @dptr\n\
                 inc dptr\n\
                 movx @dptr1++, a\n\
                 dec r6\n\
                 cjne r6, #0xFF, __aun_mxx_chk\n\
                 dec r7\n\
                 __aun_mxx_chk:\n\
                 mov a, r6\n\
                 orl a, r7\n\
                 jnz __aun_mxx_lp\n\
                 pop XBUS_AUX\n\
                 __aun_mxx_dn:\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_memset_x") {
            // R2:R3 = XData dst, R4 = fill byte, R6:R7 = count
            writeln!(
                self.asm,
                "\n__aun_memset_x:\n\
                 mov dpl, r2\n\
                 mov dph, r3\n\
                 __aun_msx_lp:\n\
                 mov a, r6\n\
                 orl a, r7\n\
                 jz __aun_msx_dn\n\
                 mov a, r4\n\
                 movx @dptr, a\n\
                 inc dptr\n\
                 dec r6\n\
                 cjne r6, #0xFF, __aun_msx_lp\n\
                 dec r7\n\
                 sjmp __aun_msx_lp\n\
                 __aun_msx_dn:\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_mul16") {
            // R2:R3 * R4:R5 -> R2:R3 (truncated 16-bit product via 8-bit MUL AB partial products)
            writeln!(
                self.asm,
                "\n__aun_mul16:\n\
                 mov a, r2\n\
                 mov b, r4\n\
                 mul ab\n\
                 mov r6, a\n\
                 mov r7, b\n\
                 mov a, r2\n\
                 mov b, r5\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 mov a, r3\n\
                 mov b, r4\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r3, a\n\
                 mov a, r6\n\
                 mov r2, a\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_sdiv8") {
            // A = A / B (signed), B = A % B (sign of dividend)
            writeln!(
                self.asm,
                "\n__aun_sdiv8:\n\
                 mov r2, a\n\
                 xrl a, b\n\
                 anl a, #0x80\n\
                 mov r3, a\n\
                 mov a, r2\n\
                 mov r4, a\n\
                 jnb ACC.7, __sd8_p1\n\
                 cpl a\n\
                 inc a\n\
                 __sd8_p1:\n\
                 xch a, b\n\
                 jnb ACC.7, __sd8_p2\n\
                 cpl a\n\
                 inc a\n\
                 __sd8_p2:\n\
                 xch a, b\n\
                 div ab\n\
                 mov r5, b\n\
                 mov r6, a\n\
                 mov a, r3\n\
                 jz __sd8_qp\n\
                 mov a, r6\n\
                 cpl a\n\
                 inc a\n\
                 mov r6, a\n\
                 __sd8_qp:\n\
                 mov a, r4\n\
                 jnb ACC.7, __sd8_rp\n\
                 mov a, r5\n\
                 cpl a\n\
                 inc a\n\
                 mov b, a\n\
                 sjmp __sd8_dn\n\
                 __sd8_rp:\n\
                 mov b, r5\n\
                 __sd8_dn:\n\
                 mov a, r6\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_udiv16") || self.used_helpers.contains("__aun_sdiv16")
        {
            // R2:R3 / R4:R5 -> R2:R3 = quotient, R4:R5 = remainder
            // Uses restoring 16-iteration shift-subtract with divisor in R0:R1? No, push R4/R5 or put divisor in B/SP?
            // Safe bank-independent scratch: save dividend in R2:R3, divisor on stack (`push r4; push r5`), use B? Better:
            // push ACC bytes onto stack or put quotient/dividend in R2:R3, rem in R6:R7, count on stack!
            writeln!(
                self.asm,
                "\n__aun_udiv16:\n\
                 mov r6, #0x00\n\
                 mov r7, #0x00\n\
                 mov r0, #0x10\n\
                 __ud16_lp:\n\
                 clr c\n\
                 mov a, r2\n\
                 rlc a\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 rlc a\n\
                 mov r3, a\n\
                 mov a, r6\n\
                 rlc a\n\
                 mov r6, a\n\
                 mov a, r7\n\
                 rlc a\n\
                 mov r7, a\n\
                 clr c\n\
                 mov a, r6\n\
                 subb a, r4\n\
                 mov r1, a\n\
                 mov a, r7\n\
                 subb a, r5\n\
                 jc __ud16_sk\n\
                 mov r7, a\n\
                 mov a, r1\n\
                 mov r6, a\n\
                 inc r2\n\
                 __ud16_sk:\n\
                 djnz r0, __ud16_lp\n\
                 mov a, r6\n\
                 mov r4, a\n\
                 mov a, r7\n\
                 mov r5, a\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_sdiv16") {
            //Wait: R0:R1/R6:R7 are clobbered in `__aun_udiv16`, so preserve sign flags on stack cleanly!
            writeln!(
                self.asm,
                "\n__aun_sdiv16:\n\
                 mov a, r3\n\
                 xrl a, r5\n\
                 anl a, #0x80\n\
                 push acc\n\
                 mov a, r3\n\
                 anl a, #0x80\n\
                 push acc\n\
                 mov a, r3\n\
                 jnb ACC.7, __sd16_a\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 __sd16_a:\n\
                 mov a, r5\n\
                 jnb ACC.7, __sd16_b\n\
                 setb c\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __sd16_b:\n\
                 lcall __aun_udiv16\n\
                 pop acc\n\
                 jz __sd16_rp\n\
                 setb c\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __sd16_rp:\n\
                 pop acc\n\
                 jz __sd16_qp\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 __sd16_qp:\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_mulu16_32")
            || self.used_helpers.contains("__aun_muls16_32")
        {
            // Unsigned R2:R3 * R4:R5 -> R2:R3:R4:R5 (little-endian)
            writeln!(
                self.asm,
                "\n__aun_mulu16_32:\n\
                 mov a, r2\n\
                 mov b, r4\n\
                 mul ab\n\
                 mov r6, a\n\
                 mov r7, b\n\
                 mov a, r2\n\
                 mov b, r5\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 mov a, b\n\
                 addc a, #0x00\n\
                 mov r0, a\n\
                 mov r1, #0x00\n\
                 mov a, r3\n\
                 mov b, r4\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 mov a, r0\n\
                 addc a, b\n\
                 mov r0, a\n\
                 jnc __mu16_32_nc\n\
                 inc r1\n\
                 __mu16_32_nc:\n\
                 mov a, r3\n\
                 mov b, r5\n\
                 mul ab\n\
                 add a, r0\n\
                 mov r4, a\n\
                 mov a, r1\n\
                 addc a, b\n\
                 mov r5, a\n\
                 mov a, r6\n\
                 mov r2, a\n\
                 mov a, r7\n\
                 mov r3, a\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_muls16_32") {
            // Signed R2:R3 * R4:R5 -> R2:R3:R4:R5
            writeln!(
                self.asm,
                "\n__aun_muls16_32:\n\
                 mov a, r3\n\
                 xrl a, r5\n\
                 anl a, #0x80\n\
                 push acc\n\
                 mov a, r3\n\
                 jnb ACC.7, __ms16_32_p1\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 __ms16_32_p1:\n\
                 mov a, r5\n\
                 jnb ACC.7, __ms16_32_p2\n\
                 setb c\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __ms16_32_p2:\n\
                 lcall __aun_mulu16_32\n\
                 pop acc\n\
                 jz __ms16_32_dn\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __ms16_32_dn:\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_udiv32_16")
            || self.used_helpers.contains("__aun_sdiv32_16")
        {
            // Unsigned R2:R3:R4:R5 / DPTR -> quotient R2:R3:R4:R5, rem R6:R7
            writeln!(
                self.asm,
                "\n__aun_udiv32_16:\n\
                 mov r6, #0x00\n\
                 mov r7, #0x00\n\
                 mov r0, #0x20\n\
                 __ud32_16_lp:\n\
                 clr c\n\
                 mov a, r2\n\
                 rlc a\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 rlc a\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 rlc a\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 rlc a\n\
                 mov r5, a\n\
                 mov a, r6\n\
                 rlc a\n\
                 mov r6, a\n\
                 mov a, r7\n\
                 rlc a\n\
                 mov r7, a\n\
                 jc __ud32_16_sub\n\
                 clr c\n\
                 mov a, r6\n\
                 subb a, dpl\n\
                 mov r1, a\n\
                 mov a, r7\n\
                 subb a, dph\n\
                 jc __ud32_16_sk\n\
                 mov r7, a\n\
                 mov a, r1\n\
                 mov r6, a\n\
                 inc r2\n\
                 sjmp __ud32_16_sk\n\
                 __ud32_16_sub:\n\
                 clr c\n\
                 mov a, r6\n\
                 subb a, dpl\n\
                 mov r6, a\n\
                 mov a, r7\n\
                 subb a, dph\n\
                 mov r7, a\n\
                 inc r2\n\
                 __ud32_16_sk:\n\
                 djnz r0, __ud32_16_lp\n\
                 ret"
            )
            .unwrap();
        }
        if self.used_helpers.contains("__aun_sdiv32_16") {
            // Signed R2:R3:R4:R5 / DPTR -> quotient R2:R3:R4:R5
            writeln!(
                self.asm,
                "\n__aun_sdiv32_16:\n\
                 mov a, r5\n\
                 xrl a, dph\n\
                 anl a, #0x80\n\
                 push acc\n\
                 mov a, r5\n\
                 jnb ACC.7, __sd32_16_p1\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __sd32_16_p1:\n\
                 mov a, dph\n\
                 jnb ACC.7, __sd32_16_p2\n\
                 setb c\n\
                 mov a, dpl\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov dpl, a\n\
                 mov a, dph\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov dph, a\n\
                 __sd32_16_p2:\n\
                 lcall __aun_udiv32_16\n\
                 pop acc\n\
                 jz __sd32_16_dn\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __sd32_16_dn:\n\
                 ret"
            )
            .unwrap();
        }
        // Bank-independent 16x16->32 widening multiply via 4 hardware `MUL AB` instructions (#967).
        // Calling convention: lhs u16 in R2:R3, rhs u16 in R4:R5; returns u32 in R2:R3:R4:R5.
        if self.used_helpers.contains("__aun_mul16x16_u32") {
            writeln!(
                self.asm,
                "\n__aun_mul16x16_u32:\n\
                 mov a, r2\n\
                 mov b, r4\n\
                 mul ab\n\
                 mov r6, a\n\
                 mov r7, b\n\
                 mov a, r3\n\
                 mov b, r4\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 clr a\n\
                 addc a, b\n\
                 mov r0, a\n\
                 mov a, r2\n\
                 mov b, r5\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 mov a, r0\n\
                 addc a, b\n\
                 mov r0, a\n\
                 clr a\n\
                 rlc a\n\
                 mov r1, a\n\
                 mov a, r3\n\
                 mov b, r5\n\
                 mul ab\n\
                 add a, r0\n\
                 mov r4, a\n\
                 mov a, r1\n\
                 addc a, b\n\
                 mov r5, a\n\
                 mov a, r6\n\
                 mov r2, a\n\
                 mov a, r7\n\
                 mov r3, a\n\
                 ret"
            )
            .unwrap();
        }
        // Bank-independent 32-bit multiply/divide/remainder helpers.
        // Calling convention: lhs in R2:R3:R4:R5 (LSB..MSB), rhs pushed onto IStack (rhs0..rhs3).
        // Callee pops the 4 rhs bytes and returns result in R2:R3:R4:R5.
        // Uses 10 hardware `MUL AB` partial products instead of a 32-bit shift-and-add loop (#967).
        if self.used_helpers.contains("__aun_mul32") {
            writeln!(
                self.asm,
                "\n__aun_mul32:\n\
                 mov a, sp\n\
                 add a, #0xFB\n\
                 mov r0, a\n\
                 mov a, @r0\n\
                 mov r1, a\n\
                 mov b, r2\n\
                 mul ab\n\
                 mov r6, a\n\
                 mov r7, b\n\
                 mov a, r3\n\
                 mov b, r1\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 clr a\n\
                 addc a, b\n\
                 mov dpl, a\n\
                 mov a, r4\n\
                 mov b, r1\n\
                 mul ab\n\
                 add a, dpl\n\
                 mov dpl, a\n\
                 clr a\n\
                 addc a, b\n\
                 mov dph, a\n\
                 mov a, r5\n\
                 mov b, r1\n\
                 mul ab\n\
                 add a, dph\n\
                 mov dph, a\n\
                 inc r0\n\
                 mov a, @r0\n\
                 mov r1, a\n\
                 mov b, r2\n\
                 mul ab\n\
                 add a, r7\n\
                 mov r7, a\n\
                 mov a, dpl\n\
                 addc a, b\n\
                 mov dpl, a\n\
                 clr a\n\
                 addc a, dph\n\
                 mov dph, a\n\
                 mov a, r3\n\
                 mov b, r1\n\
                 mul ab\n\
                 add a, dpl\n\
                 mov dpl, a\n\
                 mov a, dph\n\
                 addc a, b\n\
                 mov dph, a\n\
                 mov a, r4\n\
                 mov b, r1\n\
                 mul ab\n\
                 add a, dph\n\
                 mov dph, a\n\
                 inc r0\n\
                 mov a, @r0\n\
                 mov r1, a\n\
                 mov b, r2\n\
                 mul ab\n\
                 add a, dpl\n\
                 mov dpl, a\n\
                 mov a, dph\n\
                 addc a, b\n\
                 mov dph, a\n\
                 mov a, r3\n\
                 mov b, r1\n\
                 mul ab\n\
                 add a, dph\n\
                 mov dph, a\n\
                 inc r0\n\
                 mov a, @r0\n\
                 mov b, r2\n\
                 mul ab\n\
                 add a, dph\n\
                 mov dph, a\n\
                 mov a, r6\n\
                 mov r2, a\n\
                 mov a, r7\n\
                 mov r3, a\n\
                 mov r4, dpl\n\
                 mov r5, dph\n\
                 pop dph\n\
                 pop dpl\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 push dpl\n\
                 push dph\n\
                 ret"
            )
            .unwrap();
        }
        let need_udiv32 = self.used_helpers.contains("__aun_udiv32")
            || self.used_helpers.contains("__aun_urem32")
            || self.used_helpers.contains("__aun_sdiv32")
            || self.used_helpers.contains("__aun_srem32");
        if need_udiv32 {
            // Unsigned 32/32 division & remainder (bank-independent).
            // __aun_udiv32 returns quotient in R2:R3:R4:R5; __aun_urem32 returns remainder in R2:R3:R4:R5.
            writeln!(
                self.asm,
                "\n__aun_udiv32:\n\
                 mov b, #0x00\n\
                 sjmp __aun_udiv32_common\n\
                 __aun_urem32:\n\
                 mov b, #0x01\n\
                 __aun_udiv32_common:\n\
                 clr a\n\
                 push acc\n\
                 push acc\n\
                 push acc\n\
                 push acc\n\
                 mov r6, #0x20\n\
                 __ud32_lp:\n\
                 mov a, sp\n\
                 add a, #0xFD\n\
                 mov r0, a\n\
                 clr c\n\
                 mov a, r2\n\
                 rlc a\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 rlc a\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 rlc a\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 rlc a\n\
                 mov r5, a\n\
                 mov a, @r0\n\
                 rlc a\n\
                 mov @r0, a\n\
                 inc r0\n\
                 mov a, @r0\n\
                 rlc a\n\
                 mov @r0, a\n\
                 inc r0\n\
                 mov a, @r0\n\
                 rlc a\n\
                 mov @r0, a\n\
                 inc r0\n\
                 mov a, @r0\n\
                 rlc a\n\
                 mov @r0, a\n\
                 jc __ud32_sub\n\
                 mov a, sp\n\
                 add a, #0xFD\n\
                 mov r0, a\n\
                 mov a, sp\n\
                 add a, #0xF7\n\
                 mov r1, a\n\
                 clr c\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 inc r0\n\
                 inc r1\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 inc r0\n\
                 inc r1\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 inc r0\n\
                 inc r1\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 jc __ud32_sk\n\
                 __ud32_sub:\n\
                 mov a, sp\n\
                 add a, #0xFD\n\
                 mov r0, a\n\
                 mov a, sp\n\
                 add a, #0xF7\n\
                 mov r1, a\n\
                 clr c\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 mov @r0, a\n\
                 inc r0\n\
                 inc r1\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 mov @r0, a\n\
                 inc r0\n\
                 inc r1\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 mov @r0, a\n\
                 inc r0\n\
                 inc r1\n\
                 mov a, @r0\n\
                 subb a, @r1\n\
                 mov @r0, a\n\
                 inc r2\n\
                 __ud32_sk:\n\
                 djnz r6, __ud32_lp\n\
                 mov a, b\n\
                 jz __ud32_ret_q\n\
                 pop acc\n\
                 mov r5, a\n\
                 pop acc\n\
                 mov r4, a\n\
                 pop acc\n\
                 mov r3, a\n\
                 pop acc\n\
                 mov r2, a\n\
                 sjmp __ud32_fin\n\
                 __ud32_ret_q:\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 __ud32_fin:\n\
                 pop dph\n\
                 pop dpl\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 push dpl\n\
                 push dph\n\
                 ret"
            )
            .unwrap();
        }
        let need_sdiv32 = self.used_helpers.contains("__aun_sdiv32")
            || self.used_helpers.contains("__aun_srem32");
        if need_sdiv32 {
            // Signed 32/32 division & remainder (bank-independent).
            // Quotient sign = sign(lhs) ^ sign(rhs); remainder sign = sign(lhs).
            writeln!(
                self.asm,
                "\n__aun_sdiv32:\n\
                 mov b, #0x00\n\
                 sjmp __aun_sdiv32_common\n\
                 __aun_srem32:\n\
                 mov b, #0x01\n\
                 __aun_sdiv32_common:\n\
                 mov a, sp\n\
                 add a, #0xFE\n\
                 mov r0, a\n\
                 mov a, b\n\
                 jnz __sd32_rem_sgn\n\
                 mov a, r5\n\
                 xrl a, @r0\n\
                 sjmp __sd32_save_sgn\n\
                 __sd32_rem_sgn:\n\
                 mov a, r5\n\
                 __sd32_save_sgn:\n\
                 anl a, #0x80\n\
                 push b\n\
                 push acc\n\
                 mov a, r5\n\
                 jnb ACC.7, __sd32_p1\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __sd32_p1:\n\
                 mov a, sp\n\
                 add a, #0xFC\n\
                 mov r1, a\n\
                 mov a, sp\n\
                 add a, #0xF9\n\
                 mov r0, a\n\
                 mov a, @r1\n\
                 jnb ACC.7, __sd32_push_pos\n\
                 setb c\n\
                 mov a, @r0\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 push acc\n\
                 inc r0\n\
                 mov a, @r0\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 push acc\n\
                 inc r0\n\
                 mov a, @r0\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 push acc\n\
                 inc r0\n\
                 mov a, @r0\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 push acc\n\
                 sjmp __sd32_call\n\
                 __sd32_push_pos:\n\
                 mov a, @r0\n\
                 push acc\n\
                 inc r0\n\
                 mov a, @r0\n\
                 push acc\n\
                 inc r0\n\
                 mov a, @r0\n\
                 push acc\n\
                 inc r0\n\
                 mov a, @r0\n\
                 push acc\n\
                 __sd32_call:\n\
                 mov a, b\n\
                 jnz __sd32_do_rem\n\
                 lcall __aun_udiv32\n\
                 sjmp __sd32_after\n\
                 __sd32_do_rem:\n\
                 lcall __aun_urem32\n\
                 __sd32_after:\n\
                 pop acc\n\
                 pop b\n\
                 jz __sd32_dn\n\
                 setb c\n\
                 mov a, r2\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r2, a\n\
                 mov a, r3\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r3, a\n\
                 mov a, r4\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r4, a\n\
                 mov a, r5\n\
                 cpl a\n\
                 addc a, #0x00\n\
                 mov r5, a\n\
                 __sd32_dn:\n\
                 pop dph\n\
                 pop dpl\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 dec sp\n\
                 push dpl\n\
                 push dph\n\
                 ret"
            )
            .unwrap();
        }
        // Outlined Queue<T, N>::push helpers (#227).
        let qpush_keys: Vec<(bool, u16, u16)> = self.outlined_qpush.iter().copied().collect();
        for (is_xdata, esz, capacity) in qpush_keys {
            let head_off = esz * capacity;
            let mask = (capacity as u8).wrapping_sub(1);
            if is_xdata {
                let lbl = format!("__aun_qpush_x_{esz}_{capacity}");
                let ok = format!("{lbl}_ok");
                writeln!(
                    self.asm,
                    "\n{lbl}:\n\
                     mov a, r2\n\
                     add a, #0x{:02X}\n\
                     mov dpl, a\n\
                     mov a, r3\n\
                     addc a, #0x{:02X}\n\
                     mov dph, a\n\
                     movx a, @dptr\n\
                     mov b, a\n\
                     inc dptr\n\
                     movx a, @dptr\n\
                     mov r0, a\n\
                     inc a\n\
                     anl a, #0x{mask:02X}\n\
                     mov r1, a\n\
                     xrl a, b\n\
                     jnz {ok}\n\
                     clr a\n\
                     ret\n\
                     {ok}:\n\
                     push dpl\n\
                     push dph",
                    (head_off & 0xFF) as u8,
                    (head_off >> 8) as u8
                )
                .unwrap();
                if esz == 1 {
                    writeln!(
                        self.asm,
                        "    mov a, r0\n\
                         add a, r2\n\
                         mov dpl, a\n\
                         clr a\n\
                         addc a, r3\n\
                         mov dph, a"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        self.asm,
                        "    mov a, r0\n\
                         mov b, #0x{:02X}\n\
                         mul ab\n\
                         add a, r2\n\
                         mov dpl, a\n\
                         mov a, b\n\
                         addc a, r3\n\
                         mov dph, a",
                        esz as u8
                    )
                    .unwrap();
                }
                for i in 0..esz {
                    if i > 0 {
                        writeln!(self.asm, "    inc dptr").unwrap();
                    }
                    writeln!(self.asm, "    mov a, r{}", 4 + i as u8).unwrap();
                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                }
                writeln!(
                    self.asm,
                    "    pop dph\n\
                     pop dpl\n\
                     mov a, r1\n\
                     movx @dptr, a\n\
                     mov a, #0x01\n\
                     ret"
                )
                .unwrap();
            } else {
                let lbl = format!("__aun_qpush_i_{esz}_{capacity}");
                let ok = format!("{lbl}_ok");
                writeln!(
                    self.asm,
                    "\n{lbl}:\n\
                     mov a, r2\n\
                     add a, #0x{:02X}\n\
                     mov r0, a\n\
                     mov a, @r0\n\
                     mov b, a\n\
                     inc r0\n\
                     mov a, @r0\n\
                     mov r3, a\n\
                     inc a\n\
                     anl a, #0x{mask:02X}\n\
                     mov r1, a\n\
                     xrl a, b\n\
                     jnz {ok}\n\
                     clr a\n\
                     ret\n\
                     {ok}:\n\
                     mov a, r0\n\
                     push acc\n\
                     mov a, r3",
                    head_off as u8
                )
                .unwrap();
                if esz > 1 {
                    writeln!(
                        self.asm,
                        "    mov b, #0x{:02X}\n\
                         mul ab",
                        esz as u8
                    )
                    .unwrap();
                }
                writeln!(
                    self.asm,
                    "    add a, r2\n\
                     mov r0, a"
                )
                .unwrap();
                for i in 0..esz {
                    if i > 0 {
                        writeln!(self.asm, "    inc r0").unwrap();
                    }
                    writeln!(self.asm, "    mov a, r{}", 4 + i as u8).unwrap();
                    writeln!(self.asm, "    mov @r0, a").unwrap();
                }
                writeln!(
                    self.asm,
                    "    pop acc\n\
                     mov r0, a\n\
                     mov a, r1\n\
                     mov @r0, a\n\
                     mov a, #0x01\n\
                     ret"
                )
                .unwrap();
            }
        }
        // Outlined Queue<T, N>::pop helpers (#227).
        let qpop_keys: Vec<(u16, u16)> = self.outlined_qpop.iter().copied().collect();
        for (elem_size, capacity) in qpop_keys {
            let head_off = elem_size * capacity;
            let mask = (capacity as u8).wrapping_sub(1);
            let lbl = format!("__aun_qpop_xx_{elem_size}_{capacity}");
            let ok = format!("{lbl}_ok");
            writeln!(
                self.asm,
                "\n{lbl}:\n\
                 mov a, r2\n\
                 add a, #0x{:02X}\n\
                 mov dpl, a\n\
                 mov a, r3\n\
                 addc a, #0x{:02X}\n\
                 mov dph, a\n\
                 movx a, @dptr\n\
                 mov r0, a\n\
                 inc dptr\n\
                 movx a, @dptr\n\
                 xrl a, r0\n\
                 jnz {ok}\n\
                 clr a\n\
                 ret\n\
                 {ok}:\n\
                 mov a, r2\n\
                 push acc\n\
                 mov a, r3\n\
                 push acc\n\
                 mov a, r0\n\
                 inc a\n\
                 anl a, #0x{mask:02X}\n\
                 push acc",
                (head_off & 0xFF) as u8,
                (head_off >> 8) as u8
            )
            .unwrap();
            if elem_size == 1 {
                writeln!(
                    self.asm,
                    "    mov a, r0\n\
                     add a, r2\n\
                     mov r2, a\n\
                     clr a\n\
                     addc a, r3\n\
                     mov r3, a"
                )
                .unwrap();
            } else {
                writeln!(
                    self.asm,
                    "    mov a, r0\n\
                     mov b, #0x{:02X}\n\
                     mul ab\n\
                     add a, r2\n\
                     mov r2, a\n\
                     mov a, b\n\
                     addc a, r3\n\
                     mov r3, a",
                    elem_size as u8
                )
                .unwrap();
            }
            writeln!(
                self.asm,
                "    mov r6, #0x{:02X}\n\
                 mov r7, #0x{:02X}\n\
                 lcall __aun_memcpy_xx\n\
                 pop acc\n\
                 mov b, a\n\
                 pop acc\n\
                 mov r3, a\n\
                 pop acc\n\
                 add a, #0x{:02X}\n\
                 mov dpl, a\n\
                 mov a, r3\n\
                 addc a, #0x{:02X}\n\
                 mov dph, a\n\
                 mov a, b\n\
                 movx @dptr, a\n\
                 mov a, #0x01\n\
                 ret",
                (elem_size & 0xFF) as u8,
                (elem_size >> 8) as u8,
                (head_off & 0xFF) as u8,
                (head_off >> 8) as u8
            )
            .unwrap();
        }
    }
}
