//! MCS-51 / WCH CH559 code generation lowering from `aun-ir`.

mod arith;
mod inst;

use crate::asm::assemble_mcs51;
use crate::layout::{Mcs51Layout, PtrSpace, SlotRegion, compute_layout};
use crate::{CompileOptions, Mcs51Output};
use aun_ir::opt::OptConfig;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

pub(super) const R2: u8 = 2;
pub(super) const R3: u8 = 3;
pub(super) const R4: u8 = 4;
pub(super) const R5: u8 = 5;
pub(super) const R6: u8 = 6;
pub(super) const R7: u8 = 7;

pub(super) fn sanitize_sym(name: &str) -> String {
    name.replace("::", "__")
}

pub(super) fn is_signed_ty(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::Int(i) | IrType::Fixed { base: i, .. } if i.is_signed()
    )
}

pub(crate) fn fn_label(program: &IrProgram, fid: u32) -> String {
    let f = &program.functions[fid as usize];
    if f.name == "main" {
        "main".to_string()
    } else if let Some(ref exp) = f.export_name {
        exp.clone()
    } else {
        format!("__fn_{}", sanitize_sym(&f.name))
    }
}

pub(super) struct Codegen<'a> {
    pub(super) program: &'a IrProgram,
    pub(super) layout: &'a Mcs51Layout,
    pub(super) opts: &'a CompileOptions,
    pub(super) asm: String,
    pub(super) lbl_counter: u32,
    pub(super) used_helpers: BTreeSet<&'static str>,
    pub(super) outlined_qpush: BTreeSet<(bool, u16, u16)>,
    pub(super) outlined_qpop: BTreeSet<(u16, u16)>,
}

impl<'a> Codegen<'a> {
    pub(super) fn new(
        program: &'a IrProgram,
        layout: &'a Mcs51Layout,
        opts: &'a CompileOptions,
    ) -> Self {
        Self {
            program,
            layout,
            opts,
            asm: String::new(),
            lbl_counter: 0,
            used_helpers: BTreeSet::new(),
            outlined_qpush: BTreeSet::new(),
            outlined_qpop: BTreeSet::new(),
        }
    }

    pub(super) fn fresh_lbl(&mut self, prefix: &str) -> String {
        let id = self.lbl_counter;
        self.lbl_counter += 1;
        format!("__{prefix}_{id}")
    }

    pub(super) fn val_loc(&self, fid: u32, v: ValueId) -> SlotRegion {
        self.layout.val_locs[&(fid, v)]
    }

    pub(super) fn slot_loc(&self, fid: u32, s: SlotId) -> SlotRegion {
        self.layout.slot_locs[&(fid, s)]
    }

    pub(super) fn val_ptr_space(&self, fid: u32, v: ValueId) -> PtrSpace {
        self.layout
            .val_ptr_spaces
            .get(&(fid, v))
            .copied()
            .unwrap_or(PtrSpace::XData)
    }

    pub(super) fn slot_ptr_space(&self, fid: u32, s: SlotId) -> PtrSpace {
        self.layout
            .slot_ptr_spaces
            .get(&(fid, s))
            .copied()
            .unwrap_or(PtrSpace::XData)
    }

    pub(super) fn emit_load_region_byte_a(&mut self, reg: SlotRegion, off: u16) {
        match reg {
            SlotRegion::Data(a) => {
                writeln!(self.asm, "    mov a, 0x{:02X}", (a as u16 + off) as u8).unwrap();
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{:02X}", (a as u16 + off) as u8).unwrap();
                writeln!(self.asm, "    mov a, @r0").unwrap();
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov dptr, #0x{:04X}", a.wrapping_add(off)).unwrap();
                writeln!(self.asm, "    movx a, @dptr").unwrap();
            }
        }
    }

    pub(super) fn emit_store_region_byte_a(&mut self, reg: SlotRegion, off: u16) {
        match reg {
            SlotRegion::Data(a) => {
                writeln!(self.asm, "    mov 0x{:02X}, a", (a as u16 + off) as u8).unwrap();
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{:02X}", (a as u16 + off) as u8).unwrap();
                writeln!(self.asm, "    mov @r0, a").unwrap();
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov dptr, #0x{:04X}", a.wrapping_add(off)).unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
        }
    }

    pub(super) fn emit_load_region_byte_rn(&mut self, reg: SlotRegion, off: u16, rn: u8) {
        match reg {
            SlotRegion::Data(a) => {
                writeln!(self.asm, "    mov r{rn}, 0x{:02X}", (a as u16 + off) as u8).unwrap();
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{:02X}", (a as u16 + off) as u8).unwrap();
                writeln!(self.asm, "    mov a, @r0").unwrap();
                writeln!(self.asm, "    mov r{rn}, a").unwrap();
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov dptr, #0x{:04X}", a.wrapping_add(off)).unwrap();
                writeln!(self.asm, "    movx a, @dptr").unwrap();
                writeln!(self.asm, "    mov r{rn}, a").unwrap();
            }
        }
    }

    pub(super) fn emit_store_region_byte_rn(&mut self, reg: SlotRegion, off: u16, rn: u8) {
        match reg {
            SlotRegion::Data(a) => {
                writeln!(self.asm, "    mov 0x{:02X}, r{rn}", (a as u16 + off) as u8).unwrap();
            }
            SlotRegion::IData(a) => {
                if rn == 0 {
                    writeln!(self.asm, "    mov a, r0").unwrap();
                    writeln!(self.asm, "    mov r1, #0x{:02X}", (a as u16 + off) as u8).unwrap();
                    writeln!(self.asm, "    mov @r1, a").unwrap();
                } else {
                    writeln!(self.asm, "    mov r0, #0x{:02X}", (a as u16 + off) as u8).unwrap();
                    writeln!(self.asm, "    mov a, r{rn}").unwrap();
                    writeln!(self.asm, "    mov @r0, a").unwrap();
                }
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov a, r{rn}").unwrap();
                writeln!(self.asm, "    mov dptr, #0x{:04X}", a.wrapping_add(off)).unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
        }
    }

    pub(super) fn emit_store_region_imm_byte(&mut self, reg: SlotRegion, off: u16, imm: u8) {
        match reg {
            SlotRegion::Data(a) => {
                writeln!(
                    self.asm,
                    "    mov 0x{:02X}, #0x{imm:02X}",
                    (a as u16 + off) as u8
                )
                .unwrap();
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{:02X}", (a as u16 + off) as u8).unwrap();
                writeln!(self.asm, "    mov @r0, #0x{imm:02X}").unwrap();
            }
            SlotRegion::XData(a) => {
                if imm == 0 {
                    writeln!(self.asm, "    clr a").unwrap();
                } else {
                    writeln!(self.asm, "    mov a, #0x{imm:02X}").unwrap();
                }
                writeln!(self.asm, "    mov dptr, #0x{:04X}", a.wrapping_add(off)).unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
        }
    }

    /// Writes `sz` little-endian immediate bytes of `val` directly into `reg`, reusing
    /// `r0` (IData) or `dptr` (XData) across consecutive bytes (#228).
    pub(super) fn emit_store_region_imm_u64(&mut self, reg: SlotRegion, mut val: u64, sz: u16) {
        if sz == 0 {
            return;
        }
        match reg {
            SlotRegion::Data(a) => {
                for i in 0..sz {
                    writeln!(
                        self.asm,
                        "    mov 0x{:02X}, #0x{:02X}",
                        (a as u16 + i) as u8,
                        (val & 0xFF) as u8
                    )
                    .unwrap();
                    val >>= 8;
                }
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{a:02X}").unwrap();
                for i in 0..sz {
                    if i > 0 {
                        writeln!(self.asm, "    inc r0").unwrap();
                    }
                    writeln!(self.asm, "    mov @r0, #0x{:02X}", (val & 0xFF) as u8).unwrap();
                    val >>= 8;
                }
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov dptr, #0x{a:04X}").unwrap();
                for i in 0..sz {
                    if i > 0 {
                        writeln!(self.asm, "    inc dptr").unwrap();
                    }
                    let b = (val & 0xFF) as u8;
                    if b == 0 {
                        writeln!(self.asm, "    clr a").unwrap();
                    } else {
                        writeln!(self.asm, "    mov a, #0x{b:02X}").unwrap();
                    }
                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                    val >>= 8;
                }
            }
        }
    }

    /// Writes a 2-byte ROM symbol address (`#lo(lbl)`, `#hi(lbl)`) directly into `reg` (#228).
    pub(super) fn emit_store_region_sym_u16(&mut self, reg: SlotRegion, lbl: &str) {
        match reg {
            SlotRegion::Data(a) => {
                writeln!(self.asm, "    mov 0x{a:02X}, #lo({lbl})").unwrap();
                writeln!(self.asm, "    mov 0x{:02X}, #hi({lbl})", a.wrapping_add(1)).unwrap();
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{a:02X}").unwrap();
                writeln!(self.asm, "    mov @r0, #lo({lbl})").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    mov @r0, #hi({lbl})").unwrap();
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov dptr, #0x{a:04X}").unwrap();
                writeln!(self.asm, "    mov a, #lo({lbl})").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                writeln!(self.asm, "    mov a, #hi({lbl})").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
        }
    }

    /// Writes a 4-byte constant ROM slice `(#lo(lbl), #hi(lbl), lo(len), hi(len))` directly
    /// into `reg`, reusing `r0` / `dptr` across all 4 bytes (#228).
    pub(super) fn emit_store_region_sym_slice(&mut self, reg: SlotRegion, lbl: &str, len: u16) {
        let len_lo = (len & 0xFF) as u8;
        let len_hi = (len >> 8) as u8;
        match reg {
            SlotRegion::Data(a) => {
                writeln!(self.asm, "    mov 0x{a:02X}, #lo({lbl})").unwrap();
                writeln!(self.asm, "    mov 0x{:02X}, #hi({lbl})", a.wrapping_add(1)).unwrap();
                writeln!(
                    self.asm,
                    "    mov 0x{:02X}, #0x{len_lo:02X}",
                    a.wrapping_add(2)
                )
                .unwrap();
                writeln!(
                    self.asm,
                    "    mov 0x{:02X}, #0x{len_hi:02X}",
                    a.wrapping_add(3)
                )
                .unwrap();
            }
            SlotRegion::IData(a) => {
                writeln!(self.asm, "    mov r0, #0x{a:02X}").unwrap();
                writeln!(self.asm, "    mov @r0, #lo({lbl})").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    mov @r0, #hi({lbl})").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    mov @r0, #0x{len_lo:02X}").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    mov @r0, #0x{len_hi:02X}").unwrap();
            }
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov dptr, #0x{a:04X}").unwrap();
                writeln!(self.asm, "    mov a, #lo({lbl})").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                writeln!(self.asm, "    mov a, #hi({lbl})").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                if len_lo == 0 {
                    writeln!(self.asm, "    clr a").unwrap();
                } else {
                    writeln!(self.asm, "    mov a, #0x{len_lo:02X}").unwrap();
                }
                writeln!(self.asm, "    movx @dptr, a").unwrap();
                writeln!(self.asm, "    inc dptr").unwrap();
                if len_hi == 0 {
                    writeln!(self.asm, "    clr a").unwrap();
                } else {
                    writeln!(self.asm, "    mov a, #0x{len_hi:02X}").unwrap();
                }
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
        }
    }

    pub(super) fn emit_push_imm_u16(&mut self, val: u16) {
        let lo = (val & 0xFF) as u8;
        let hi = (val >> 8) as u8;
        if lo == 0 {
            writeln!(self.asm, "    clr a").unwrap();
        } else {
            writeln!(self.asm, "    mov a, #0x{lo:02X}").unwrap();
        }
        writeln!(self.asm, "    push acc").unwrap();
        if hi == 0 {
            writeln!(self.asm, "    clr a").unwrap();
        } else {
            writeln!(self.asm, "    mov a, #0x{hi:02X}").unwrap();
        }
        writeln!(self.asm, "    push acc").unwrap();
    }

    /// Loads `r_lo, r_hi` with the 16-bit value stored in `reg`.
    pub(super) fn emit_load_region_u16(&mut self, reg: SlotRegion, r_lo: u8, r_hi: u8) {
        self.emit_load_region_byte_rn(reg, 0, r_lo);
        self.emit_load_region_byte_rn(reg, 1, r_hi);
    }

    pub(super) fn emit_store_region_u16(&mut self, reg: SlotRegion, r_lo: u8, r_hi: u8) {
        self.emit_store_region_byte_rn(reg, 0, r_lo);
        self.emit_store_region_byte_rn(reg, 1, r_hi);
    }

    pub(super) fn emit_load_region_n_to_regs(&mut self, reg: SlotRegion, sz: u16, start_r: u8) {
        for i in 0..sz {
            self.emit_load_region_byte_rn(reg, i, start_r + i as u8);
        }
    }

    pub(super) fn emit_store_region_n_from_regs(&mut self, reg: SlotRegion, sz: u16, start_r: u8) {
        for i in 0..sz {
            self.emit_store_region_byte_rn(reg, i, start_r + i as u8);
        }
    }

    pub(super) fn emit_copy_region(&mut self, dst: SlotRegion, src: SlotRegion, sz: u16) {
        if sz == 0 || dst == src {
            return;
        }
        if let (SlotRegion::Data(da), SlotRegion::Data(sa)) = (dst, src) {
            if da > sa && (da as u16) < (sa as u16) + sz {
                for i in (0..sz).rev() {
                    writeln!(
                        self.asm,
                        "    mov 0x{:02X}, 0x{:02X}",
                        da.wrapping_add(i as u8),
                        sa.wrapping_add(i as u8)
                    )
                    .unwrap();
                }
            } else {
                for i in 0..sz {
                    writeln!(
                        self.asm,
                        "    mov 0x{:02X}, 0x{:02X}",
                        da.wrapping_add(i as u8),
                        sa.wrapping_add(i as u8)
                    )
                    .unwrap();
                }
            }
            return;
        }
        if sz <= 4 {
            for i in 0..sz {
                self.emit_load_region_byte_a(src, i);
                self.emit_store_region_byte_a(dst, i);
            }
            return;
        }
        match (src, dst) {
            (SlotRegion::XData(sa), SlotRegion::XData(da)) => {
                self.used_helpers.insert("__aun_memcpy_xx");
                writeln!(self.asm, "    mov r2, #0x{:02X}", (sa & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r3, #0x{:02X}", (sa >> 8) as u8).unwrap();
                writeln!(self.asm, "    mov r4, #0x{:02X}", (da & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r5, #0x{:02X}", (da >> 8) as u8).unwrap();
                writeln!(self.asm, "    mov r6, #0x{:02X}", (sz & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", (sz >> 8) as u8).unwrap();
                writeln!(self.asm, "    lcall __aun_memcpy_xx").unwrap();
            }
            _ => {
                for i in 0..sz {
                    self.emit_load_region_byte_a(src, i);
                    self.emit_store_region_byte_a(dst, i);
                }
            }
        }
    }

    /// Emits `r3:r2 = r3:r2 * stride`, strength-reducing power-of-2 strides to inline
    /// shifts so 2/4/8-byte array and Queue indexing never pull in `__aun_mul16` (#225).
    pub(super) fn emit_mul_r2r3_const(&mut self, stride: u16) {
        if stride == 1 {
            return;
        }
        if stride == 0 {
            writeln!(self.asm, "    mov r2, #0x00").unwrap();
            writeln!(self.asm, "    mov r3, #0x00").unwrap();
            return;
        }
        if stride == 256 {
            writeln!(self.asm, "    mov a, r2").unwrap();
            writeln!(self.asm, "    mov r3, a").unwrap();
            writeln!(self.asm, "    mov r2, #0x00").unwrap();
            return;
        }
        if stride.is_power_of_two() && stride < 256 {
            let shift = stride.trailing_zeros() as u8;
            writeln!(self.asm, "    mov a, r2").unwrap();
            if shift <= 2 {
                for _ in 0..shift {
                    writeln!(self.asm, "    clr c").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    xch a, r3").unwrap();
                    writeln!(self.asm, "    rlc a").unwrap();
                    writeln!(self.asm, "    xch a, r3").unwrap();
                }
            } else {
                let lp = self.fresh_lbl("shl16");
                writeln!(self.asm, "    mov r4, #0x{shift:02X}").unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                writeln!(self.asm, "    clr c").unwrap();
                writeln!(self.asm, "    rlc a").unwrap();
                writeln!(self.asm, "    xch a, r3").unwrap();
                writeln!(self.asm, "    rlc a").unwrap();
                writeln!(self.asm, "    xch a, r3").unwrap();
                writeln!(self.asm, "    djnz r4, {lp}").unwrap();
            }
            writeln!(self.asm, "    mov r2, a").unwrap();
            return;
        }
        writeln!(self.asm, "    mov r4, #0x{:02X}", (stride & 0xFF) as u8).unwrap();
        writeln!(self.asm, "    mov r5, #0x{:02X}", (stride >> 8) as u8).unwrap();
        self.used_helpers.insert("__aun_mul16");
        writeln!(self.asm, "    lcall __aun_mul16").unwrap();
    }

    /// Emits `r3:r2` = `r3:r2 + imm16` (does not clobber `r4..r7`).
    pub(super) fn emit_add_r2r3_const(&mut self, c: u16) {
        if c == 0 {
            return;
        }
        writeln!(self.asm, "    mov a, r2").unwrap();
        writeln!(self.asm, "    add a, #0x{:02X}", (c & 0xFF) as u8).unwrap();
        writeln!(self.asm, "    mov r2, a").unwrap();
        writeln!(self.asm, "    mov a, r3").unwrap();
        writeln!(self.asm, "    addc a, #0x{:02X}", (c >> 8) as u8).unwrap();
        writeln!(self.asm, "    mov r3, a").unwrap();
    }

    /// Reads `sz` bytes from runtime pointer (`R2:R3` + optional tag in `A` if `Mixed`) into `dst`.
    /// When `sz <= 4`, can also target `regs` (`R2..`), else stores directly into `dst`.
    pub(super) fn emit_load_from_ptr(
        &mut self,
        sp: PtrSpace,
        tag_loc: Option<SlotRegion>,
        dst: SlotRegion,
        sz: u16,
        volatile: bool,
    ) {
        match sp {
            PtrSpace::Code => {
                self.emit_copy_code_r2r3_to_region(dst, sz);
            }
            PtrSpace::Data | PtrSpace::IData => {
                if sz <= 4 {
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    mov r0, a").unwrap();
                    for i in 0..sz {
                        writeln!(self.asm, "    mov a, @r0").unwrap();
                        writeln!(self.asm, "    mov r{}, a", 4 + i as u8).unwrap();
                        if i + 1 < sz {
                            writeln!(self.asm, "    inc r0").unwrap();
                        }
                    }
                    self.emit_store_region_n_from_regs(dst, sz, 4);
                } else {
                    for i in 0..sz {
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    add a, #0x{:02X}", i as u8).unwrap();
                        writeln!(self.asm, "    mov r0, a").unwrap();
                        writeln!(self.asm, "    mov a, @r0").unwrap();
                        self.emit_store_region_byte_a(dst, i);
                    }
                }
            }
            PtrSpace::XData => {
                if sz <= 4 {
                    writeln!(self.asm, "    mov dpl, r2").unwrap();
                    writeln!(self.asm, "    mov dph, r3").unwrap();
                    for i in 0..sz {
                        if volatile {
                            writeln!(self.asm, "    movx a, @dptr ; volatile").unwrap();
                        } else {
                            writeln!(self.asm, "    movx a, @dptr").unwrap();
                        }
                        writeln!(self.asm, "    mov r{}, a", 4 + i as u8).unwrap();
                        if i + 1 < sz {
                            writeln!(self.asm, "    inc dptr").unwrap();
                        }
                    }
                    self.emit_store_region_n_from_regs(dst, sz, 4);
                } else {
                    match dst {
                        SlotRegion::XData(da) => {
                            self.used_helpers.insert("__aun_memcpy_xx");
                            writeln!(self.asm, "    mov r4, #0x{:02X}", (da & 0xFF) as u8).unwrap();
                            writeln!(self.asm, "    mov r5, #0x{:02X}", (da >> 8) as u8).unwrap();
                            writeln!(self.asm, "    mov r6, #0x{:02X}", (sz & 0xFF) as u8).unwrap();
                            writeln!(self.asm, "    mov r7, #0x{:02X}", (sz >> 8) as u8).unwrap();
                            writeln!(self.asm, "    lcall __aun_memcpy_xx").unwrap();
                        }
                        SlotRegion::Data(da) | SlotRegion::IData(da) => {
                            writeln!(self.asm, "    mov dpl, r2").unwrap();
                            writeln!(self.asm, "    mov dph, r3").unwrap();
                            writeln!(self.asm, "    mov r0, #0x{da:02X}").unwrap();
                            for i in 0..sz {
                                writeln!(self.asm, "    movx a, @dptr").unwrap();
                                writeln!(self.asm, "    mov @r0, a").unwrap();
                                if i + 1 < sz {
                                    writeln!(self.asm, "    inc dptr").unwrap();
                                    writeln!(self.asm, "    inc r0").unwrap();
                                }
                            }
                        }
                    }
                }
            }
            PtrSpace::Sfr => {
                let is_end = self.fresh_lbl("sfr_end");
                let _ = is_end;
                unreachable!("SFR load handled directly via constant SFR addr");
            }
            PtrSpace::Bit => unreachable!("Bit load handled directly via constant Bit addr"),
            PtrSpace::Mixed => {
                let lbl_xdata = self.fresh_lbl("mix_xd");
                let lbl_code = self.fresh_lbl("mix_cd");
                let lbl_done = self.fresh_lbl("mix_dn");
                let tl = tag_loc.expect("Mixed PtrSpace must have tag_loc");
                self.emit_load_region_byte_a(tl, 0);
                writeln!(self.asm, "    cjne a, #1, {lbl_xdata}").unwrap();
                self.emit_load_from_ptr(PtrSpace::Data, None, dst, sz, volatile);
                writeln!(self.asm, "    ljmp {lbl_done}").unwrap();
                writeln!(self.asm, "{lbl_xdata}:").unwrap();
                writeln!(self.asm, "    cjne a, #2, {lbl_code}").unwrap();
                self.emit_load_from_ptr(PtrSpace::XData, None, dst, sz, volatile);
                writeln!(self.asm, "    ljmp {lbl_done}").unwrap();
                writeln!(self.asm, "{lbl_code}:").unwrap();
                self.emit_load_from_ptr(PtrSpace::Code, None, dst, sz, volatile);
                writeln!(self.asm, "{lbl_done}:").unwrap();
            }
        }
    }

    pub(super) fn emit_copy_code_r2r3_to_region(&mut self, dst: SlotRegion, sz: u16) {
        if sz <= 4 {
            writeln!(self.asm, "    mov dpl, r2").unwrap();
            writeln!(self.asm, "    mov dph, r3").unwrap();
            for i in 0..sz {
                writeln!(self.asm, "    mov a, #0x{:02X}", i as u8).unwrap();
                writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                writeln!(self.asm, "    mov r{}, a", 4 + i as u8).unwrap();
            }
            self.emit_store_region_n_from_regs(dst, sz, 4);
        } else {
            match dst {
                SlotRegion::XData(da) => {
                    self.used_helpers.insert("__aun_memcpy_cx");
                    writeln!(self.asm, "    mov r4, #0x{:02X}", (da & 0xFF) as u8).unwrap();
                    writeln!(self.asm, "    mov r5, #0x{:02X}", (da >> 8) as u8).unwrap();
                    writeln!(self.asm, "    mov r6, #0x{:02X}", (sz & 0xFF) as u8).unwrap();
                    writeln!(self.asm, "    mov r7, #0x{:02X}", (sz >> 8) as u8).unwrap();
                    writeln!(self.asm, "    lcall __aun_memcpy_cx").unwrap();
                }
                SlotRegion::Data(da) | SlotRegion::IData(da) => {
                    writeln!(self.asm, "    mov dpl, r2").unwrap();
                    writeln!(self.asm, "    mov dph, r3").unwrap();
                    writeln!(self.asm, "    mov r0, #0x{da:02X}").unwrap();
                    for i in 0..sz {
                        writeln!(self.asm, "    mov a, #0x{:02X}", i as u8).unwrap();
                        writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                        writeln!(self.asm, "    mov @r0, a").unwrap();
                        if i + 1 < sz {
                            writeln!(self.asm, "    inc r0").unwrap();
                        }
                    }
                }
            }
        }
    }

    /// Stores `src` (`sz` bytes) through pointer in `R2:R3` (dst address space `sp`).
    pub(super) fn emit_store_to_ptr(
        &mut self,
        sp: PtrSpace,
        tag_loc: Option<SlotRegion>,
        src: SlotRegion,
        sz: u16,
    ) {
        match sp {
            PtrSpace::Data | PtrSpace::IData => {
                if sz <= 4 {
                    self.emit_load_region_n_to_regs(src, sz, 4);
                    writeln!(self.asm, "    mov a, r2").unwrap();
                    writeln!(self.asm, "    mov r0, a").unwrap();
                    for i in 0..sz {
                        writeln!(self.asm, "    mov a, r{}", 4 + i as u8).unwrap();
                        writeln!(self.asm, "    mov @r0, a").unwrap();
                        if i + 1 < sz {
                            writeln!(self.asm, "    inc r0").unwrap();
                        }
                    }
                } else {
                    for i in 0..sz {
                        self.emit_load_region_byte_a(src, i);
                        writeln!(self.asm, "    mov b, a").unwrap();
                        writeln!(self.asm, "    mov a, r2").unwrap();
                        writeln!(self.asm, "    add a, #0x{:02X}", i as u8).unwrap();
                        writeln!(self.asm, "    mov r0, a").unwrap();
                        writeln!(self.asm, "    mov a, b").unwrap();
                        writeln!(self.asm, "    mov @r0, a").unwrap();
                    }
                }
            }
            PtrSpace::XData => {
                if sz <= 4 {
                    self.emit_load_region_n_to_regs(src, sz, 4);
                    writeln!(self.asm, "    mov dpl, r2").unwrap();
                    writeln!(self.asm, "    mov dph, r3").unwrap();
                    for i in 0..sz {
                        writeln!(self.asm, "    mov a, r{}", 4 + i as u8).unwrap();
                        writeln!(self.asm, "    movx @dptr, a").unwrap();
                        if i + 1 < sz {
                            writeln!(self.asm, "    inc dptr").unwrap();
                        }
                    }
                } else {
                    match src {
                        SlotRegion::XData(sa) => {
                            self.used_helpers.insert("__aun_memcpy_xx");
                            writeln!(self.asm, "    mov a, r2").unwrap();
                            writeln!(self.asm, "    mov r4, a").unwrap();
                            writeln!(self.asm, "    mov a, r3").unwrap();
                            writeln!(self.asm, "    mov r5, a").unwrap();
                            writeln!(self.asm, "    mov r2, #0x{:02X}", (sa & 0xFF) as u8).unwrap();
                            writeln!(self.asm, "    mov r3, #0x{:02X}", (sa >> 8) as u8).unwrap();
                            writeln!(self.asm, "    mov r6, #0x{:02X}", (sz & 0xFF) as u8).unwrap();
                            writeln!(self.asm, "    mov r7, #0x{:02X}", (sz >> 8) as u8).unwrap();
                            writeln!(self.asm, "    lcall __aun_memcpy_xx").unwrap();
                        }
                        SlotRegion::Data(sa) | SlotRegion::IData(sa) => {
                            writeln!(self.asm, "    mov dpl, r2").unwrap();
                            writeln!(self.asm, "    mov dph, r3").unwrap();
                            writeln!(self.asm, "    mov r0, #0x{sa:02X}").unwrap();
                            for i in 0..sz {
                                writeln!(self.asm, "    mov a, @r0").unwrap();
                                writeln!(self.asm, "    movx @dptr, a").unwrap();
                                if i + 1 < sz {
                                    writeln!(self.asm, "    inc r0").unwrap();
                                    writeln!(self.asm, "    inc dptr").unwrap();
                                }
                            }
                        }
                    }
                }
            }
            PtrSpace::Mixed => {
                let lbl_xdata = self.fresh_lbl("smix_xd");
                let lbl_done = self.fresh_lbl("smix_dn");
                let tl = tag_loc.expect("Mixed PtrSpace must have tag_loc");
                self.emit_load_region_byte_a(tl, 0);
                writeln!(self.asm, "    cjne a, #1, {lbl_xdata}").unwrap();
                self.emit_store_to_ptr(PtrSpace::Data, None, src, sz);
                writeln!(self.asm, "    ljmp {lbl_done}").unwrap();
                writeln!(self.asm, "{lbl_xdata}:").unwrap();
                self.emit_store_to_ptr(PtrSpace::XData, None, src, sz);
                writeln!(self.asm, "{lbl_done}:").unwrap();
            }
            other => unreachable!("cannot store into {other:?}"),
        }
    }

    pub(super) fn copy_val_ptr_tag(
        &mut self,
        fid: u32,
        dst_v: ValueId,
        src_sp: PtrSpace,
        src_tag: Option<SlotRegion>,
    ) {
        if let Some(&dst_tl) = self.layout.val_ptr_tags.get(&(fid, dst_v)) {
            if let Some(tl) = src_tag {
                self.emit_copy_region(dst_tl, tl, 1);
            } else {
                self.emit_store_region_imm_byte(dst_tl, 0, src_sp.tag_id());
            }
        }
    }

    pub(super) fn copy_slot_ptr_tag(
        &mut self,
        dst_fid: u32,
        dst_s: SlotId,
        src_sp: PtrSpace,
        src_tag: Option<SlotRegion>,
    ) {
        if let Some(&dst_tl) = self.layout.slot_ptr_tags.get(&(dst_fid, dst_s)) {
            if let Some(tl) = src_tag {
                self.emit_copy_region(dst_tl, tl, 1);
            } else {
                self.emit_store_region_imm_byte(dst_tl, 0, src_sp.tag_id());
            }
        }
    }

    pub(super) fn emit_program(&mut self) -> Result<(), String> {
        let origin = self.layout.code_start;
        writeln!(self.asm, "; Aun MCS-51 / WCH CH559 generated assembly").unwrap();
        writeln!(self.asm, ".org 0x{origin:04X}").unwrap();
        writeln!(self.asm, "    ljmp __aun_start").unwrap();

        // Interrupt vectors from target interrupt_controllers
        if let Some(t) = &self.program.target {
            for f in &self.program.functions {
                if let Some(ref src_name) = f.interrupt_source {
                    let mut vec_addr = None;
                    for ic in &t.interrupt_controllers {
                        for src in &ic.sources {
                            if &src.name == src_name {
                                let addr = if src.mode.eq_ignore_ascii_case("irq") {
                                    0x0003u16 + src.vector_addr.wrapping_mul(8)
                                } else {
                                    src.vector_addr
                                };
                                vec_addr = Some(addr);
                            }
                        }
                    }
                    let va = vec_addr.ok_or_else(|| {
                        format!("unknown interrupt source `{src_name}` for ISR `{}`", f.name)
                    })?;
                    writeln!(self.asm, ".org 0x{va:04X}").unwrap();
                    writeln!(self.asm, "    ljmp {}", fn_label(self.program, f.id)).unwrap();
                }
            }
        }

        // Start code body past CH559 vector table (0x0000..=0x007F).
        let body_start = origin.max(0x0080);
        writeln!(self.asm, ".org 0x{body_start:04X}").unwrap();

        // Startup initialization: SP, non-zero Data/XData initializers, call main, halt loop.
        writeln!(self.asm, "__aun_start:").unwrap();
        writeln!(self.asm, "    mov sp, #0x{:02X}", self.layout.sp_init).unwrap();

        for (idx, span) in self.layout.data_inits.iter().enumerate() {
            let lbl = format!("__aun_init_d{idx}");
            let lp = self.fresh_lbl("initd");
            let n = span.bytes.len();
            writeln!(self.asm, "    mov r0, #0x{:02X}", span.dst_addr as u8).unwrap();
            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
            writeln!(self.asm, "    mov r7, #0x{:02X}", n as u8).unwrap();
            writeln!(self.asm, "{lp}:").unwrap();
            writeln!(self.asm, "    clr a").unwrap();
            writeln!(self.asm, "    movc a, @a+dptr").unwrap();
            writeln!(self.asm, "    mov @r0, a").unwrap();
            writeln!(self.asm, "    inc r0").unwrap();
            writeln!(self.asm, "    inc dptr").unwrap();
            writeln!(self.asm, "    djnz r7, {lp}").unwrap();
        }
        for (idx, span) in self.layout.xdata_inits.iter().enumerate() {
            let lbl = format!("__aun_init_x{idx}");
            let lp = self.fresh_lbl("initx");
            let n = span.bytes.len() as u16;
            writeln!(self.asm, "    mov r2, #lo({lbl})").unwrap();
            writeln!(self.asm, "    mov r3, #hi({lbl})").unwrap();
            writeln!(
                self.asm,
                "    mov r4, #0x{:02X}",
                (span.dst_addr & 0xFF) as u8
            )
            .unwrap();
            writeln!(
                self.asm,
                "    mov r5, #0x{:02X}",
                (span.dst_addr >> 8) as u8
            )
            .unwrap();
            writeln!(self.asm, "    mov r6, #0x{:02X}", (n & 0xFF) as u8).unwrap();
            writeln!(self.asm, "    mov r7, #0x{:02X}", (n >> 8) as u8).unwrap();
            self.used_helpers.insert("__aun_memcpy_cx");
            writeln!(self.asm, "    lcall __aun_memcpy_cx").unwrap();
            let _ = lp;
        }

        let has_main = self
            .program
            .functions
            .iter()
            .any(|f| !f.is_test && !f.blocks.is_empty() && f.name == "main");
        if has_main {
            writeln!(self.asm, "    lcall main").unwrap();
        }
        writeln!(self.asm, "__aun_halt:").unwrap();
        writeln!(self.asm, "    sjmp __aun_halt").unwrap();

        // Collect QueuePush/QueuePop signatures with >= 2 call sites in release builds
        // so they can be outlined into shared `__aun_qpush_*` / `__aun_qpop_*` helpers (#227).
        if self.opts.release {
            let mut push_counts: HashMap<(bool, u16, u16), usize> = HashMap::new();
            let mut pop_counts: HashMap<(u16, u16), usize> = HashMap::new();
            for f in &self.program.functions {
                if f.is_test || f.blocks.is_empty() {
                    continue;
                }
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        match inst {
                            IrInst::QueuePush {
                                queue_addr,
                                elem_ty,
                                capacity,
                                ..
                            } => {
                                let esz = self.program.type_size(elem_ty);
                                let qsp = self.val_ptr_space(f.id, *queue_addr);
                                if (1..=4).contains(&esz) && *capacity > 0 {
                                    match qsp {
                                        PtrSpace::XData => {
                                            *push_counts
                                                .entry((true, esz, *capacity))
                                                .or_insert(0) += 1;
                                        }
                                        PtrSpace::Data | PtrSpace::IData
                                            if esz.saturating_mul(*capacity).saturating_add(1)
                                                <= 255 =>
                                        {
                                            *push_counts
                                                .entry((false, esz, *capacity))
                                                .or_insert(0) += 1;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            IrInst::QueuePop {
                                queue_addr,
                                out_addr,
                                elem_size,
                                capacity,
                                ..
                            } => {
                                let qsp = self.val_ptr_space(f.id, *queue_addr);
                                let osp = self.val_ptr_space(f.id, *out_addr);
                                if qsp == PtrSpace::XData
                                    && osp == PtrSpace::XData
                                    && (1..=255).contains(elem_size)
                                    && *capacity > 0
                                {
                                    *pop_counts.entry((*elem_size, *capacity)).or_insert(0) += 1;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            for (k, cnt) in push_counts {
                if cnt >= 2 {
                    self.outlined_qpush.insert(k);
                }
            }
            for (k, cnt) in pop_counts {
                if cnt >= 2 {
                    self.outlined_qpop.insert(k);
                    self.used_helpers.insert("__aun_memcpy_xx");
                }
            }
        }

        // Emit functions.
        for f in &self.program.functions {
            if f.is_test || f.blocks.is_empty() {
                continue;
            }
            self.emit_function(f)?;
        }

        // Emit `#[naked]` inline-assembly function bodies.
        let mut naked_ids: Vec<u32> = self.program.naked_bodies.keys().copied().collect();
        naked_ids.sort_unstable();
        for ext_id in naked_ids {
            let body = &self.program.naked_bodies[&ext_id];
            let lbl = body
                .export_name
                .clone()
                .unwrap_or_else(|| format!("_{}", self.program.externs[ext_id as usize].name));
            writeln!(self.asm, "\n{lbl}:").unwrap();
            for line in body.template.lines() {
                let t = line.trim();
                if !t.is_empty() {
                    if t.ends_with(':') {
                        writeln!(self.asm, "{t}").unwrap();
                    } else {
                        writeln!(self.asm, "    {t}").unwrap();
                    }
                }
            }
        }

        // Emit runtime helpers on demand.
        self.emit_helpers();

        // Emit ROM constant globals & startup initializer tables.
        for galloc in &self.layout.globals {
            if let Some(ref lbl) = galloc.rom_label {
                let g = &self.program.globals[galloc.global_id as usize];
                writeln!(self.asm, "{lbl}:").unwrap();
                self.emit_db_bytes(&g.init, galloc.size as usize);
            }
        }
        for (idx, span) in self.layout.data_inits.iter().enumerate() {
            writeln!(self.asm, "__aun_init_d{idx}:").unwrap();
            self.emit_db_bytes(&span.bytes, span.bytes.len());
        }
        for (idx, span) in self.layout.xdata_inits.iter().enumerate() {
            writeln!(self.asm, "__aun_init_x{idx}:").unwrap();
            self.emit_db_bytes(&span.bytes, span.bytes.len());
        }
        Ok(())
    }

    pub(super) fn emit_db_bytes(&mut self, bytes: &[u8], total_len: usize) {
        let mut padded = bytes.to_vec();
        if padded.len() < total_len {
            padded.resize(total_len, 0);
        }
        for chunk in padded.chunks(16) {
            write!(self.asm, "    .db ").unwrap();
            for (i, b) in chunk.iter().enumerate() {
                if i > 0 {
                    write!(self.asm, ", ").unwrap();
                }
                write!(self.asm, "0x{b:02X}").unwrap();
            }
            writeln!(self.asm).unwrap();
        }
    }

    pub(super) fn reentrant_param_bytes(&self, callee: &IrFunction) -> u16 {
        let mut total = 0u16;
        for i in 0..callee.param_count {
            total += self.program.type_size(&callee.locals[i].ty);
            if self
                .layout
                .slot_ptr_tags
                .contains_key(&(callee.id, i as SlotId))
            {
                total += 1;
            }
        }
        total
    }

    pub(super) fn emit_reentrant_prologue_with(
        &mut self,
        func: &IrFunction,
        rf: &crate::layout::ReentrantFrame,
    ) {
        let fid = func.id;
        if rf.data_size > 0 {
            let lp = self.fresh_lbl("reent_sd");
            writeln!(self.asm, "    mov r0, #0x{:02X}", rf.data_base).unwrap();
            writeln!(self.asm, "    mov r7, #0x{:02X}", rf.data_size as u8).unwrap();
            writeln!(self.asm, "{lp}:").unwrap();
            writeln!(self.asm, "    mov a, @r0").unwrap();
            writeln!(self.asm, "    push acc").unwrap();
            writeln!(self.asm, "    inc r0").unwrap();
            writeln!(self.asm, "    djnz r7, {lp}").unwrap();
        }
        if rf.xdata_size > 0 {
            let lp = self.fresh_lbl("reent_sx");
            writeln!(self.asm, "    mov dptr, #0x{:04X}", rf.xdata_base).unwrap();
            writeln!(self.asm, "    mov r7, #0x{:02X}", rf.xdata_size as u8).unwrap();
            writeln!(self.asm, "{lp}:").unwrap();
            writeln!(self.asm, "    movx a, @dptr").unwrap();
            writeln!(self.asm, "    push acc").unwrap();
            writeln!(self.asm, "    inc dptr").unwrap();
            writeln!(self.asm, "    djnz r7, {lp}").unwrap();
        }
        for &tloc in &rf.extra_tags {
            self.emit_load_region_byte_a(tloc, 0);
            writeln!(self.asm, "    push acc").unwrap();
        }
        let param_bytes = self.reentrant_param_bytes(func);
        if param_bytes > 0 {
            let saved = rf.total_bytes();
            let off = ((256i32 - (saved + param_bytes + 1) as i32) & 0xFF) as u8;
            writeln!(self.asm, "    mov a, sp").unwrap();
            writeln!(self.asm, "    add a, #0x{off:02X}").unwrap();
            writeln!(self.asm, "    mov r1, a").unwrap();
            for i in 0..func.param_count {
                let sz = self.program.type_size(&func.locals[i].ty);
                let ploc = self.slot_loc(fid, i as SlotId);
                for b in 0..sz {
                    writeln!(self.asm, "    mov a, @r1").unwrap();
                    writeln!(self.asm, "    inc r1").unwrap();
                    self.emit_store_region_byte_a(ploc, b);
                }
                if let Some(&tloc) = self.layout.slot_ptr_tags.get(&(fid, i as SlotId)) {
                    writeln!(self.asm, "    mov a, @r1").unwrap();
                    writeln!(self.asm, "    inc r1").unwrap();
                    self.emit_store_region_byte_a(tloc, 0);
                }
            }
        }
    }

    pub(super) fn emit_reentrant_epilogue_with(
        &mut self,
        func: &IrFunction,
        rf: &crate::layout::ReentrantFrame,
    ) {
        // Return value is in R2..R5; only R0, R6, R7, A, DPTR are clobbered here.
        for &tloc in rf.extra_tags.iter().rev() {
            writeln!(self.asm, "    pop acc").unwrap();
            self.emit_store_region_byte_a(tloc, 0);
        }
        if rf.xdata_size > 0 {
            let lp = self.fresh_lbl("reent_rx");
            let end_addr = rf.xdata_base + rf.xdata_size - 1;
            writeln!(self.asm, "    mov r6, #0x{:02X}", (end_addr & 0xFF) as u8).unwrap();
            writeln!(self.asm, "    mov r7, #0x{:02X}", (end_addr >> 8) as u8).unwrap();
            writeln!(self.asm, "    mov r0, #0x{:02X}", rf.xdata_size as u8).unwrap();
            writeln!(self.asm, "{lp}:").unwrap();
            writeln!(self.asm, "    pop acc").unwrap();
            writeln!(self.asm, "    mov dpl, r6").unwrap();
            writeln!(self.asm, "    mov dph, r7").unwrap();
            writeln!(self.asm, "    movx @dptr, a").unwrap();
            writeln!(self.asm, "    mov a, r6").unwrap();
            writeln!(self.asm, "    add a, #0xFF").unwrap();
            writeln!(self.asm, "    mov r6, a").unwrap();
            writeln!(self.asm, "    mov a, r7").unwrap();
            writeln!(self.asm, "    addc a, #0xFF").unwrap();
            writeln!(self.asm, "    mov r7, a").unwrap();
            writeln!(self.asm, "    djnz r0, {lp}").unwrap();
        }
        if rf.data_size > 0 {
            let lp = self.fresh_lbl("reent_rd");
            let end_addr = rf.data_base + (rf.data_size - 1) as u8;
            writeln!(self.asm, "    mov r0, #0x{end_addr:02X}").unwrap();
            writeln!(self.asm, "    mov r7, #0x{:02X}", rf.data_size as u8).unwrap();
            writeln!(self.asm, "{lp}:").unwrap();
            writeln!(self.asm, "    pop acc").unwrap();
            writeln!(self.asm, "    mov @r0, a").unwrap();
            writeln!(self.asm, "    dec r0").unwrap();
            writeln!(self.asm, "    djnz r7, {lp}").unwrap();
        }
        let param_bytes = self.reentrant_param_bytes(func);
        if param_bytes > 0 {
            let neg_p = ((256i32 - param_bytes as i32) & 0xFF) as u8;
            writeln!(self.asm, "    pop dph").unwrap();
            writeln!(self.asm, "    pop dpl").unwrap();
            writeln!(self.asm, "    mov a, sp").unwrap();
            writeln!(self.asm, "    add a, #0x{neg_p:02X}").unwrap();
            writeln!(self.asm, "    mov sp, a").unwrap();
            writeln!(self.asm, "    push dpl").unwrap();
            writeln!(self.asm, "    push dph").unwrap();
        }
    }

    pub(super) fn emit_function(&mut self, func: &IrFunction) -> Result<(), String> {
        let fid = func.id;
        let fname = fn_label(self.program, fid);
        let is_isr = self.program.is_isr_root(func);
        writeln!(self.asm, "\n{fname}:").unwrap();

        if is_isr {
            writeln!(self.asm, "    push psw").unwrap();
            writeln!(self.asm, "    push acc").unwrap();
            writeln!(self.asm, "    push b").unwrap();
            writeln!(self.asm, "    push dpl").unwrap();
            writeln!(self.asm, "    push dph").unwrap();
            if let Some(bank) = func.isr_using {
                let psw_bits = (bank & 0x03) << 3;
                writeln!(self.asm, "    mov psw, #0x{psw_bits:02X}").unwrap();
            } else {
                for r in 0..8u8 {
                    writeln!(self.asm, "    push 0x{r:02X}").unwrap();
                }
            }
        }
        // For `#[reentrant]` functions, buffer the body so we can inspect which frame bytes
        // are actually touched before emitting the save/restore prologue/epilogue (#218).
        let reent_saved_asm = if func.is_reentrant {
            Some(std::mem::take(&mut self.asm))
        } else {
            None
        };

        // Map constants observed per-function for immediate folding and direct Sfr/Bit access.
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut const_global: HashMap<ValueId, u32> = HashMap::new();
        let mut local_ptr_slot: HashMap<ValueId, SlotId> = HashMap::new();
        let mut use_counts: HashMap<ValueId, u32> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_vals.insert(*dst, *val);
                    }
                    IrInst::ConstBool { dst, val } => {
                        const_vals.insert(*dst, i64::from(*val));
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        const_global.insert(*dst, *global);
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        local_ptr_slot.insert(*dst, *slot);
                    }
                    _ => {}
                }
                inst.for_each_use(|u| {
                    *use_counts.entry(u).or_insert(0) += 1;
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *use_counts.entry(v).or_insert(0) += 1;
                }
                _ => {}
            }
        }

        // Determine which ConstInt/ConstBool, AddrGlobal/AddrLocal, and constant MakeSlice
        // values actually need to be materialized in RAM (#211, #213, #228).
        let mut const_slices: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::MakeSlice { dst, ptr, len, ty } = inst
                    && self.program.type_size(ty) == 4
                    && (const_global.contains_key(ptr) || local_ptr_slot.contains_key(ptr))
                    && const_vals.contains_key(len)
                {
                    const_slices.insert(*dst, (*ptr, *len));
                }
            }
        }
        let mut const_mem_needed: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut addr_mem_needed: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut slice_mem_needed: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut direct_ptr_vals: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        let mut numeric_addr_vals: std::collections::HashSet<ValueId> =
            std::collections::HashSet::new();
        for (&v, &gid) in &const_global {
            let ga = self.layout.global(gid);
            if ga.rom_label.is_none() {
                numeric_addr_vals.insert(v);
                if matches!(
                    ga.space,
                    PtrSpace::Sfr | PtrSpace::Bit | PtrSpace::Data | PtrSpace::XData
                ) {
                    direct_ptr_vals.insert(v);
                }
            }
        }
        for &v in local_ptr_slot.keys() {
            direct_ptr_vals.insert(v);
            numeric_addr_vals.insert(v);
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadPtr { addr, .. } => {
                        const_mem_needed.insert(*addr);
                        slice_mem_needed.insert(*addr);
                        if !direct_ptr_vals.contains(addr) {
                            addr_mem_needed.insert(*addr);
                        }
                    }
                    IrInst::FieldAddr { base, .. } => {
                        const_mem_needed.insert(*base);
                        slice_mem_needed.insert(*base);
                        if !numeric_addr_vals.contains(base) {
                            addr_mem_needed.insert(*base);
                        }
                    }
                    IrInst::IndexAddr { base, index, .. } => {
                        const_mem_needed.insert(*base);
                        const_mem_needed.insert(*index);
                        slice_mem_needed.insert(*base);
                        slice_mem_needed.insert(*index);
                        addr_mem_needed.insert(*index);
                        if !numeric_addr_vals.contains(base) {
                            addr_mem_needed.insert(*base);
                        }
                    }
                    IrInst::StoreLocal { val, .. } => {
                        addr_mem_needed.insert(*val);
                        slice_mem_needed.insert(*val);
                    }
                    IrInst::StorePtr { addr, val, .. } => {
                        let is_direct = direct_ptr_vals.contains(addr);
                        if !is_direct {
                            const_mem_needed.insert(*addr);
                            const_mem_needed.insert(*val);
                            addr_mem_needed.insert(*addr);
                        }
                        addr_mem_needed.insert(*val);
                        slice_mem_needed.insert(*addr);
                        slice_mem_needed.insert(*val);
                    }
                    IrInst::MakeSlice { dst, ptr, len, .. } => {
                        if !const_slices.contains_key(dst) {
                            const_mem_needed.insert(*ptr);
                            const_mem_needed.insert(*len);
                            addr_mem_needed.insert(*ptr);
                            addr_mem_needed.insert(*len);
                            slice_mem_needed.insert(*ptr);
                            slice_mem_needed.insert(*len);
                        }
                    }
                    IrInst::Call {
                        func: cid, args, ..
                    } => {
                        let callee = &self.program.functions[*cid as usize];
                        for (i, &av) in args.iter().enumerate() {
                            let sz = self.program.type_size(&callee.locals[i].ty);
                            let direct_arg = const_vals.contains_key(&av)
                                || (sz == 2
                                    && (const_global.contains_key(&av)
                                        || local_ptr_slot.contains_key(&av)))
                                || (sz == 4 && const_slices.contains_key(&av));
                            if !direct_arg {
                                const_mem_needed.insert(av);
                                addr_mem_needed.insert(av);
                                slice_mem_needed.insert(av);
                            }
                        }
                    }
                    IrInst::BinOp { op, lhs, rhs, .. } => {
                        addr_mem_needed.insert(*lhs);
                        addr_mem_needed.insert(*rhs);
                        slice_mem_needed.insert(*lhs);
                        slice_mem_needed.insert(*rhs);
                        match op {
                            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge => {}
                            IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Add
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor => {
                                if const_vals.contains_key(rhs) {
                                    if const_vals.contains_key(lhs) {
                                        const_mem_needed.insert(*lhs);
                                    }
                                } else if !const_vals.contains_key(lhs) {
                                    const_mem_needed.insert(*lhs);
                                    const_mem_needed.insert(*rhs);
                                }
                            }
                            IrBinOp::Sub | IrBinOp::Shl | IrBinOp::Shr => {
                                const_mem_needed.insert(*lhs);
                                if !const_vals.contains_key(rhs) {
                                    const_mem_needed.insert(*rhs);
                                }
                            }
                            _ => {
                                const_mem_needed.insert(*lhs);
                                const_mem_needed.insert(*rhs);
                            }
                        }
                    }
                    _ => {
                        inst.for_each_use(|u| {
                            const_mem_needed.insert(u);
                            addr_mem_needed.insert(u);
                            slice_mem_needed.insert(u);
                        });
                    }
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    const_mem_needed.insert(v);
                    addr_mem_needed.insert(v);
                    slice_mem_needed.insert(v);
                }
                _ => {}
            }
        }
        for (&sdst, &(ptr_v, len_v)) in &const_slices {
            if slice_mem_needed.contains(&sdst) {
                addr_mem_needed.insert(ptr_v);
                const_mem_needed.insert(len_v);
            }
        }

        let is_side_effect = |inst: &IrInst| {
            matches!(
                inst,
                IrInst::StorePtr { .. }
                    | IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::CriticalEnter
                    | IrInst::CriticalExit
            )
        };

        let cfg = aun_ir::cfg::Cfg::build(func);
        let order = cfg.rpo_indices();
        let bid_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
        for b in &func.blocks {
            for &s in cfg.succs(b.id) {
                *pred_counts.entry(s).or_insert(0) += 1;
            }
        }
        let mut skip_in_other_block: std::collections::HashSet<(BlockId, usize)> =
            std::collections::HashSet::new();

        // Pre-scan CFG for dense u8 match/switch chains (>= 6 arms, span <= 85, density >= 50%)
        // to lower directly into O(1) `jmp @a+dptr` jump tables (#219).
        struct JumpTable {
            cond_idx: usize,
            scrutinee_loc: SlotRegion,
            min_v: u8,
            default_bb: BlockId,
            targets: Vec<BlockId>,
        }
        let mut val_load_slot: HashMap<ValueId, SlotId> = HashMap::new();
        let mut val_store_slot: HashMap<ValueId, SlotId> = HashMap::new();
        for b in &func.blocks {
            for inst in &b.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        val_load_slot.insert(*dst, *slot);
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        val_store_slot.insert(*val, *slot);
                    }
                    _ => {}
                }
            }
        }
        let mut jump_table_at: HashMap<BlockId, JumpTable> = HashMap::new();
        let mut skip_blocks: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
        for &bb_idx in order {
            let bb0 = &func.blocks[bb_idx];
            if skip_blocks.contains(&bb0.id) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb0.term
            else {
                continue;
            };
            if use_counts.get(&cond).copied().unwrap_or(0) != 1 {
                continue;
            }
            let mut cond_idx = None;
            let mut clean = true;
            for i in (0..bb0.insts.len()).rev() {
                if bb0.insts[i].dst() == Some(cond) {
                    cond_idx = Some(i);
                    break;
                }
                if is_side_effect(&bb0.insts[i]) {
                    clean = false;
                    break;
                }
            }
            let Some(ci0) = cond_idx else { continue };
            if !clean {
                continue;
            }
            let IrInst::BinOp {
                op: op0 @ (IrBinOp::Eq | IrBinOp::Ne),
                lhs: lhs0,
                rhs: rhs0,
                ty: ty0,
                ..
            } = &bb0.insts[ci0]
            else {
                continue;
            };
            if self.program.type_size(ty0) != 1 {
                continue;
            }
            let Some((scrut_val, k0)) = (match (const_vals.get(lhs0), const_vals.get(rhs0)) {
                (None, Some(&c)) if (0..=255).contains(&c) => Some((*lhs0, c as u8)),
                (Some(&c), None) if (0..=255).contains(&c) => Some((*rhs0, c as u8)),
                _ => None,
            }) else {
                continue;
            };
            let scrut_loc = self.val_loc(fid, scrut_val);
            let scrut_clobbered = bb0.insts[ci0 + 1..].iter().any(|inst| {
                inst.dst().is_some_and(|d| {
                    let Some(&dloc) = self.layout.val_locs.get(&(fid, d)) else {
                        return false;
                    };
                    let dsz = self.val_size_or(fid, d, 1);
                    match (scrut_loc, dloc) {
                        (SlotRegion::Data(va), SlotRegion::Data(da))
                        | (SlotRegion::IData(va), SlotRegion::IData(da)) => {
                            (va as u16) >= (da as u16) && (va as u16) < (da as u16) + dsz
                        }
                        (SlotRegion::XData(va), SlotRegion::XData(da)) => va >= da && va < da + dsz,
                        _ => false,
                    }
                })
            });
            if scrut_clobbered {
                continue;
            }
            let scrut_slot = val_load_slot
                .get(&scrut_val)
                .or_else(|| val_store_slot.get(&scrut_val))
                .copied();
            let (arm0, mut cur_next) = if *op0 == IrBinOp::Eq {
                (then_bb, else_bb)
            } else {
                (else_bb, then_bb)
            };
            let mut arms: Vec<(u8, BlockId)> = vec![(k0, arm0)];
            let mut absorbed: Vec<BlockId> = Vec::new();
            let mut visited: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
            visited.insert(bb0.id);

            while pred_counts.get(&cur_next).copied().unwrap_or(0) == 1
                && !visited.contains(&cur_next)
                && let Some(&cidx) = bid_to_idx.get(&cur_next)
            {
                let cbb = &func.blocks[cidx];
                let Terminator::Branch {
                    cond: c_cond,
                    then_bb: c_then,
                    else_bb: c_else,
                } = cbb.term
                else {
                    break;
                };
                if use_counts.get(&c_cond).copied().unwrap_or(0) != 1 {
                    break;
                }
                let mut c_cmp: Option<(IrBinOp, ValueId, ValueId)> = None;
                let mut c_ok = true;
                for inst in &cbb.insts {
                    match inst {
                        IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                            if const_mem_needed.contains(dst)
                                && use_counts.get(dst).copied().unwrap_or(0) > 1
                            {
                                c_ok = false;
                                break;
                            }
                        }
                        IrInst::LoadLocal { dst, slot, .. } => {
                            if scrut_slot != Some(*slot)
                                || use_counts.get(dst).copied().unwrap_or(0) != 1
                            {
                                c_ok = false;
                                break;
                            }
                        }
                        IrInst::BinOp {
                            dst,
                            op: op @ (IrBinOp::Eq | IrBinOp::Ne),
                            lhs,
                            rhs,
                            ty,
                            ..
                        } if *dst == c_cond && self.program.type_size(ty) == 1 => {
                            c_cmp = Some((*op, *lhs, *rhs));
                        }
                        _ => {
                            c_ok = false;
                            break;
                        }
                    }
                }
                let Some((cop, clhs, crhs)) = c_cmp else {
                    break;
                };
                if !c_ok {
                    break;
                }
                let Some((c_scrut, ck)) = (match (const_vals.get(&clhs), const_vals.get(&crhs)) {
                    (None, Some(&c)) if (0..=255).contains(&c) => Some((clhs, c as u8)),
                    (Some(&c), None) if (0..=255).contains(&c) => Some((crhs, c as u8)),
                    _ => None,
                }) else {
                    break;
                };
                let same_scrut = c_scrut == scrut_val
                    || (scrut_slot.is_some() && val_load_slot.get(&c_scrut).copied() == scrut_slot);
                if !same_scrut {
                    break;
                }
                let (c_arm, next_after) = if cop == IrBinOp::Eq {
                    (c_then, c_else)
                } else {
                    (c_else, c_then)
                };
                visited.insert(cur_next);
                absorbed.push(cur_next);
                arms.push((ck, c_arm));
                cur_next = next_after;
            }

            let mut dedup: Vec<(u8, BlockId)> = Vec::new();
            let mut seen_vals = [false; 256];
            for (v, arm) in arms {
                if !seen_vals[v as usize] {
                    seen_vals[v as usize] = true;
                    dedup.push((v, arm));
                }
            }
            if dedup.len() >= 6 {
                let min_v = dedup.iter().map(|&(v, _)| v).min().unwrap();
                let max_v = dedup.iter().map(|&(v, _)| v).max().unwrap();
                let span = (max_v as usize - min_v as usize) + 1;
                if span <= 85 && dedup.len() * 2 >= span {
                    let mut targets = vec![cur_next; span];
                    for (v, arm) in dedup {
                        targets[(v - min_v) as usize] = arm;
                    }
                    for b_id in absorbed {
                        skip_blocks.insert(b_id);
                    }
                    jump_table_at.insert(
                        bb0.id,
                        JumpTable {
                            cond_idx: ci0,
                            scrutinee_loc: scrut_loc,
                            min_v,
                            default_bb: cur_next,
                            targets,
                        },
                    );
                }
            }
        }

        let shared_isr_exit = is_isr
            && order
                .iter()
                .filter(|&&idx| {
                    !skip_blocks.contains(&func.blocks[idx].id)
                        && matches!(func.blocks[idx].term, Terminator::Return(_))
                })
                .count()
                >= 2;

        for (pos, &bb_idx) in order.iter().enumerate() {
            let bb = &func.blocks[bb_idx];
            if skip_blocks.contains(&bb.id) {
                continue;
            }
            let next_bb = order[pos + 1..]
                .iter()
                .find(|&&idx| !skip_blocks.contains(&func.blocks[idx].id))
                .map(|&idx| func.blocks[idx].id);
            writeln!(self.asm, "{fname}_bb{}:", bb.id).unwrap();

            // Pre-scan basic block for 8051-native instruction selection patterns:
            // 1. SFR read-modify-write: `SFR |= imm` / `SFR &= imm` / `SFR ^= imm` -> `orl`/`anl`/`xrl direct, #imm`
            // 2. Bit-space branch condition: `if BIT { ... }` / `if !BIT { ... }` -> `jb`/`jnb bit, label`
            // 3. Countdown loop latch: `i = i - 1; if i != 0` (u8 in Data) -> `djnz direct, label`
            enum DirectRmw {
                BitOp(&'static str, u8, u8),
                AddConst { addr: u8, sz: u16, imm: u16 },
            }
            enum EqBranchRhs {
                Imm(u8),
                Direct(u8),
                IData(u8),
                XData(u16),
            }
            struct EqBranch {
                lhs_loc: SlotRegion,
                rhs: EqBranchRhs,
                eq_bb: BlockId,
                ne_bb: BlockId,
            }
            enum CmpOp {
                Imm(u8),
                Reg(SlotRegion),
            }
            struct U8CmpBranch {
                a: CmpOp,
                b: CmpOp,
                lt_bb: BlockId, // taken when C == 1 (a < b)
                ge_bb: BlockId, // taken when C == 0 (a >= b)
            }
            let mut skip_insts = vec![false; bb.insts.len()];
            let mut direct_rmw_at: HashMap<usize, DirectRmw> = HashMap::new();
            let mut bit_branch: Option<(u8, bool)> = None;
            let mut djnz_branch: Option<(u8, BlockId, BlockId)> = None;
            let mut eq_branch: Option<EqBranch> = None;
            let mut u8_cmp_branch: Option<U8CmpBranch> = None;
            let jt_here = jump_table_at.get(&bb.id);
            if let Some(jt) = jt_here {
                skip_insts[jt.cond_idx] = true;
            }

            // Pattern 1: Direct SFR/Data RMW (`orl`/`anl`/`xrl direct, #imm`,
            // and 1-byte/2-byte Data `inc`/`dec`/`add` constant RMW).
            for i in 0..bb.insts.len() {
                if let IrInst::StorePtr {
                    addr: store_addr,
                    val: store_val,
                    ty,
                    ..
                } = &bb.insts[i]
                    && let sz = self.program.type_size(ty)
                    && (sz == 1 || sz == 2)
                    && let Some(&gid) = const_global.get(store_addr)
                    && let ga = self.layout.global(gid)
                    && matches!(ga.space, PtrSpace::Sfr | PtrSpace::Data)
                    && use_counts.get(store_val).copied().unwrap_or(0) == 1
                {
                    let direct_addr = ga.addr as u8;
                    let target_space = ga.space;
                    let mut bin_idx = None;
                    let mut clean = true;
                    for j in (0..i).rev() {
                        if bb.insts[j].dst() == Some(*store_val) {
                            bin_idx = Some(j);
                            break;
                        }
                        if is_side_effect(&bb.insts[j]) {
                            clean = false;
                            break;
                        }
                    }
                    if clean
                        && let Some(bj) = bin_idx
                        && let IrInst::BinOp { op, lhs, rhs, .. } = &bb.insts[bj]
                    {
                        let matched_op: Option<(ValueId, DirectRmw)> = match op {
                            IrBinOp::BitOr | IrBinOp::BitAnd | IrBinOp::BitXor if sz == 1 => {
                                let imm_and_src = if let Some(&c) = const_vals.get(rhs) {
                                    Some((*lhs, c as u8))
                                } else {
                                    const_vals.get(lhs).map(|&c| (*rhs, c as u8))
                                };
                                imm_and_src.map(|(src_v, imm8)| {
                                    let mnem = match op {
                                        IrBinOp::BitOr => "orl",
                                        IrBinOp::BitAnd => "anl",
                                        IrBinOp::BitXor => "xrl",
                                        _ => unreachable!(),
                                    };
                                    (src_v, DirectRmw::BitOp(mnem, direct_addr, imm8))
                                })
                            }
                            IrBinOp::Add if target_space == PtrSpace::Data => {
                                let imm_and_src = if let Some(&c) = const_vals.get(rhs) {
                                    Some((*lhs, c as u16))
                                } else {
                                    const_vals.get(lhs).map(|&c| (*rhs, c as u16))
                                };
                                imm_and_src.map(|(src_v, imm)| {
                                    (
                                        src_v,
                                        DirectRmw::AddConst {
                                            addr: direct_addr,
                                            sz,
                                            imm,
                                        },
                                    )
                                })
                            }
                            IrBinOp::Sub if target_space == PtrSpace::Data => {
                                const_vals.get(rhs).map(|&c| {
                                    (
                                        *lhs,
                                        DirectRmw::AddConst {
                                            addr: direct_addr,
                                            sz,
                                            imm: 0u16.wrapping_sub(c as u16),
                                        },
                                    )
                                })
                            }
                            _ => None,
                        };
                        if let Some((src_v, rmw)) = matched_op
                            && use_counts.get(&src_v).copied().unwrap_or(0) == 1
                        {
                            let mut load_idx = None;
                            let mut clean2 = true;
                            for k in (0..bj).rev() {
                                if bb.insts[k].dst() == Some(src_v) {
                                    load_idx = Some(k);
                                    break;
                                }
                                if is_side_effect(&bb.insts[k]) {
                                    clean2 = false;
                                    break;
                                }
                            }
                            if clean2
                                && let Some(lk) = load_idx
                                && let IrInst::LoadPtr {
                                    addr: load_addr, ..
                                } = &bb.insts[lk]
                                && let Some(&lgid) = const_global.get(load_addr)
                                && self.layout.global(lgid).space == target_space
                                && self.layout.global(lgid).addr as u8 == direct_addr
                            {
                                skip_insts[lk] = true;
                                skip_insts[bj] = true;
                                direct_rmw_at.insert(i, rmw);
                            }
                        }
                    }
                }
            }

            // Pattern 2 & 3: Bit-space branch (`jb`/`jnb`) and countdown loop (`djnz`)
            if jt_here.is_none()
                && let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } = bb.term
                && use_counts.get(&cond).copied().unwrap_or(0) == 1
            {
                let mut cond_idx = None;
                let mut clean = true;
                for i in (0..bb.insts.len()).rev() {
                    if bb.insts[i].dst() == Some(cond) {
                        cond_idx = Some(i);
                        break;
                    }
                    if is_side_effect(&bb.insts[i]) {
                        clean = false;
                        break;
                    }
                }
                if clean && let Some(ci) = cond_idx {
                    if let IrInst::LoadPtr { addr, .. } = &bb.insts[ci]
                        && let Some(&gid) = const_global.get(addr)
                        && self.layout.global(gid).space == PtrSpace::Bit
                    {
                        skip_insts[ci] = true;
                        bit_branch = Some((self.layout.global(gid).addr as u8, false));
                    } else if let IrInst::UnOp {
                        op: IrUnOp::Not,
                        val: inner,
                        ..
                    } = &bb.insts[ci]
                        && use_counts.get(inner).copied().unwrap_or(0) == 1
                    {
                        let mut load_idx = None;
                        let mut clean2 = true;
                        for j in (0..ci).rev() {
                            if bb.insts[j].dst() == Some(*inner) {
                                load_idx = Some(j);
                                break;
                            }
                            if is_side_effect(&bb.insts[j]) {
                                clean2 = false;
                                break;
                            }
                        }
                        if clean2
                            && let Some(lj) = load_idx
                            && let IrInst::LoadPtr { addr, .. } = &bb.insts[lj]
                            && let Some(&gid) = const_global.get(addr)
                            && self.layout.global(gid).space == PtrSpace::Bit
                        {
                            skip_insts[lj] = true;
                            skip_insts[ci] = true;
                            bit_branch = Some((self.layout.global(gid).addr as u8, true));
                        }
                    } else if let IrInst::BinOp {
                        op: cmp_op @ (IrBinOp::Ne | IrBinOp::Gt | IrBinOp::Eq),
                        ty: cmp_ty,
                        lhs,
                        rhs,
                        ..
                    } = &bb.insts[ci]
                        && self.program.type_size(cmp_ty) == 1
                        && !is_signed_ty(cmp_ty)
                    {
                        let v2_opt = if const_vals.get(rhs) == Some(&0) {
                            Some(*lhs)
                        } else if matches!(cmp_op, IrBinOp::Ne | IrBinOp::Eq)
                            && const_vals.get(lhs) == Some(&0)
                        {
                            Some(*rhs)
                        } else {
                            None
                        };
                        if let Some(v2) = v2_opt
                            && use_counts.get(&v2).copied().unwrap_or(0) == 2
                        {
                            let (nz_bb, z_bb) = if *cmp_op == IrBinOp::Eq {
                                (else_bb, then_bb)
                            } else {
                                (then_bb, else_bb)
                            };
                            // Find `v2 = Sub(v1, 1)` in this block, and `StoreLocal(slot, v2)` either
                            // in this block or in single-predecessor `nz_bb` (SSA-destructed back-edge).
                            let mut store_in_same: Option<(usize, SlotId)> = None;
                            let mut store_in_nz: Option<(usize, SlotId)> = None;
                            let mut sub_idx = None;
                            for j in (0..ci).rev() {
                                if store_in_same.is_none()
                                    && let IrInst::StoreLocal { slot, val, ty } = &bb.insts[j]
                                    && *val == v2
                                    && self.program.type_size(ty) == 1
                                {
                                    store_in_same = Some((j, *slot));
                                }
                                if bb.insts[j].dst() == Some(v2) {
                                    sub_idx = Some(j);
                                    break;
                                }
                            }
                            if store_in_same.is_none()
                                && pred_counts.get(&nz_bb).copied().unwrap_or(0) == 1
                                && let Some(&nz_idx) = bid_to_idx.get(&nz_bb)
                            {
                                let nz_block = &func.blocks[nz_idx];
                                for (j, ninst) in nz_block.insts.iter().enumerate() {
                                    if let IrInst::StoreLocal { slot, val, ty } = ninst
                                        && *val == v2
                                        && self.program.type_size(ty) == 1
                                    {
                                        store_in_nz = Some((j, *slot));
                                        break;
                                    }
                                }
                            }
                            let target_slot = store_in_same
                                .map(|(_, s)| s)
                                .or_else(|| store_in_nz.map(|(_, s)| s));
                            if let (Some(sbi), Some(slot)) = (sub_idx, target_slot)
                                && let SlotRegion::Data(direct_addr) = self.slot_loc(fid, slot)
                                && let IrInst::BinOp {
                                    op: IrBinOp::Sub,
                                    mode: aun_ir::ArithMode::Wrapping,
                                    lhs: sub_lhs,
                                    rhs: sub_rhs,
                                    ..
                                } = &bb.insts[sbi]
                                && const_vals.get(sub_rhs) == Some(&1)
                            {
                                let mut load_idx = None;
                                for k in (0..sbi).rev() {
                                    if bb.insts[k].dst() == Some(*sub_lhs) {
                                        load_idx = Some(k);
                                        break;
                                    }
                                }
                                if let Some(li) = load_idx
                                    && let IrInst::LoadLocal { slot: lslot, .. } = &bb.insts[li]
                                    && *lslot == slot
                                {
                                    let same_si = store_in_same.map(|(idx, _)| idx);
                                    let slot_clean = ((li + 1)..bb.insts.len()).all(|idx| {
                                        same_si == Some(idx)
                                            || !matches!(
                                                &bb.insts[idx],
                                                IrInst::StoreLocal { slot: s, .. }
                                                    | IrInst::AddrLocal { slot: s, .. }
                                                    if *s == slot
                                            )
                                    });
                                    // Also ensure no LoadLocal of `slot` after `same_si` if stored in same block.
                                    let no_late_load = same_si.is_none_or(|si| {
                                        ((si + 1)..bb.insts.len()).all(|idx| {
                                            !matches!(
                                                &bb.insts[idx],
                                                IrInst::LoadLocal { slot: s, .. } if *s == slot
                                            )
                                        })
                                    });
                                    if slot_clean && no_late_load {
                                        if use_counts.get(sub_lhs).copied().unwrap_or(0) == 1 {
                                            skip_insts[li] = true;
                                        }
                                        skip_insts[sbi] = true;
                                        if let Some(si) = same_si {
                                            skip_insts[si] = true;
                                        } else if let Some((ni, _)) = store_in_nz {
                                            skip_in_other_block.insert((nz_bb, ni));
                                        }
                                        skip_insts[ci] = true;
                                        djnz_branch = Some((direct_addr, nz_bb, z_bb));
                                    }
                                }
                            }
                        }
                    }

                    // Pattern 3b (#214, #224): Fuse 1-byte Eq/Ne and unsigned Lt/Ge/Gt/Le + Branch
                    // directly into `cjne`/`xrl+jz`/`subb+jc/jnc` without bool materialization.
                    if bit_branch.is_none()
                        && djnz_branch.is_none()
                        && let IrInst::BinOp {
                            op:
                                op @ (IrBinOp::Eq
                                | IrBinOp::Ne
                                | IrBinOp::Lt
                                | IrBinOp::Ge
                                | IrBinOp::Gt
                                | IrBinOp::Le),
                            lhs,
                            rhs,
                            ty,
                            ..
                        } = &bb.insts[ci]
                        && self.program.type_size(ty) == 1
                    {
                        let val_clobbered_after = |v: ValueId| -> bool {
                            let Some(&vloc) = self.layout.val_locs.get(&(fid, v)) else {
                                return false;
                            };
                            for (k, &skipped) in skip_insts.iter().enumerate().skip(ci + 1) {
                                if skipped {
                                    continue;
                                }
                                if let Some(d) = bb.insts[k].dst()
                                    && let Some(&dloc) = self.layout.val_locs.get(&(fid, d))
                                {
                                    let dsz = self.val_size_or(fid, d, 1);
                                    match (vloc, dloc) {
                                        (SlotRegion::Data(va), SlotRegion::Data(da))
                                        | (SlotRegion::IData(va), SlotRegion::IData(da)) => {
                                            let a0 = va as u16;
                                            let d0 = da as u16;
                                            if a0 >= d0 && a0 < d0 + dsz {
                                                return true;
                                            }
                                        }
                                        (SlotRegion::XData(va), SlotRegion::XData(da)) => {
                                            if va >= da && va < da + dsz {
                                                return true;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            false
                        };
                        if matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
                            let matched_eq = match (const_vals.get(lhs), const_vals.get(rhs)) {
                                (None, Some(&c)) if !val_clobbered_after(*lhs) => {
                                    Some((self.val_loc(fid, *lhs), EqBranchRhs::Imm(c as u8)))
                                }
                                (Some(&c), None) if !val_clobbered_after(*rhs) => {
                                    Some((self.val_loc(fid, *rhs), EqBranchRhs::Imm(c as u8)))
                                }
                                (None, None)
                                    if !val_clobbered_after(*lhs) && !val_clobbered_after(*rhs) =>
                                {
                                    let lloc = self.val_loc(fid, *lhs);
                                    let rloc = self.val_loc(fid, *rhs);
                                    match (lloc, rloc) {
                                        (_, SlotRegion::Data(da)) => {
                                            Some((lloc, EqBranchRhs::Direct(da)))
                                        }
                                        (SlotRegion::Data(da), _) => {
                                            Some((rloc, EqBranchRhs::Direct(da)))
                                        }
                                        (_, SlotRegion::IData(ia)) => {
                                            Some((lloc, EqBranchRhs::IData(ia)))
                                        }
                                        (SlotRegion::IData(ia), _) => {
                                            Some((rloc, EqBranchRhs::IData(ia)))
                                        }
                                        (_, SlotRegion::XData(xa)) => {
                                            Some((lloc, EqBranchRhs::XData(xa)))
                                        }
                                    }
                                }
                                _ => None,
                            };
                            if let Some((lhs_loc, rhs_op)) = matched_eq {
                                skip_insts[ci] = true;
                                let (eq_bb, ne_bb) = if *op == IrBinOp::Eq {
                                    (then_bb, else_bb)
                                } else {
                                    (else_bb, then_bb)
                                };
                                eq_branch = Some(EqBranch {
                                    lhs_loc,
                                    rhs: rhs_op,
                                    eq_bb,
                                    ne_bb,
                                });
                            }
                        } else if matches!(
                            ty,
                            IrType::Int(IntType::U8)
                                | IrType::Bool
                                | IrType::Enum {
                                    repr: IntType::U8,
                                    ..
                                }
                        ) && !val_clobbered_after(*lhs)
                            && !val_clobbered_after(*rhs)
                        {
                            let op_of = |v: ValueId| -> CmpOp {
                                if let Some(&c) = const_vals.get(&v) {
                                    CmpOp::Imm(c as u8)
                                } else {
                                    CmpOp::Reg(self.val_loc(fid, v))
                                }
                            };
                            let (a, b, lt_bb, ge_bb) = match op {
                                IrBinOp::Lt => (op_of(*lhs), op_of(*rhs), then_bb, else_bb),
                                IrBinOp::Ge => (op_of(*lhs), op_of(*rhs), else_bb, then_bb),
                                IrBinOp::Gt => (op_of(*rhs), op_of(*lhs), then_bb, else_bb),
                                IrBinOp::Le => (op_of(*rhs), op_of(*lhs), else_bb, then_bb),
                                _ => unreachable!(),
                            };
                            skip_insts[ci] = true;
                            u8_cmp_branch = Some(U8CmpBranch { a, b, lt_bb, ge_bb });
                        }
                    }
                }
            }

            // Pattern 4 (#211): Zero-copy SlicePtr (load only 2-byte ptr instead of 4-byte fat
            // pointer) and direct DPTR fusion for 1-byte FieldAddr/IndexAddr/SlicePtr LoadPtr/StorePtr.
            let mut slice_ptr_src: HashMap<usize, (SlotRegion, PtrSpace, Option<SlotRegion>)> =
                HashMap::new();
            let mut direct_ptr_alias: HashMap<ValueId, (usize, SlotRegion, PtrSpace)> =
                HashMap::new();
            for i in 0..bb.insts.len() {
                if skip_insts[i] {
                    continue;
                }
                if let IrInst::SlicePtr { dst, slice, .. } = &bb.insts[i] {
                    let mut aliased = false;
                    if use_counts.get(slice).copied().unwrap_or(0) == 1 {
                        let mut load_idx = None;
                        let mut clean = true;
                        for j in (0..i).rev() {
                            if bb.insts[j].dst() == Some(*slice) {
                                load_idx = Some(j);
                                break;
                            }
                            if is_side_effect(&bb.insts[j])
                                || matches!(bb.insts[j], IrInst::StoreLocal { .. })
                            {
                                clean = false;
                                break;
                            }
                        }
                        if clean
                            && let Some(lj) = load_idx
                            && !skip_insts[lj]
                        {
                            let src_info = match &bb.insts[lj] {
                                IrInst::LoadLocal { slot, .. } => Some((
                                    self.slot_loc(fid, *slot),
                                    self.slot_ptr_space(fid, *slot),
                                    self.layout.slot_ptr_tags.get(&(fid, *slot)).copied(),
                                )),
                                IrInst::LoadPtr { addr, .. } => {
                                    if let Some(&slot) = local_ptr_slot.get(addr) {
                                        Some((
                                            self.slot_loc(fid, slot),
                                            self.slot_ptr_space(fid, slot),
                                            self.layout.slot_ptr_tags.get(&(fid, slot)).copied(),
                                        ))
                                    } else if let Some(&gid) = const_global.get(addr)
                                        && matches!(
                                            self.layout.global(gid).space,
                                            PtrSpace::Data | PtrSpace::XData
                                        )
                                        && self.layout.global(gid).rom_label.is_none()
                                    {
                                        let ga = self.layout.global(gid);
                                        let reg = if ga.space == PtrSpace::Data {
                                            SlotRegion::Data(ga.addr as u8)
                                        } else {
                                            SlotRegion::XData(ga.addr)
                                        };
                                        Some((
                                            reg,
                                            self.val_ptr_space(fid, *slice),
                                            self.layout.val_ptr_tags.get(&(fid, *slice)).copied(),
                                        ))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some((s_reg, s_sp, s_tag)) = src_info {
                                skip_insts[lj] = true;
                                slice_ptr_src.insert(i, (s_reg, s_sp, s_tag));
                                if s_tag.is_none() {
                                    direct_ptr_alias.insert(*dst, (i, s_reg, s_sp));
                                }
                                aliased = true;
                            }
                        }
                    }
                    if !aliased {
                        let sloc = self.val_loc(fid, *slice);
                        let st = self.layout.val_ptr_tags.get(&(fid, *slice)).copied();
                        if st.is_none() {
                            direct_ptr_alias
                                .insert(*dst, (i, sloc, self.val_ptr_space(fid, *slice)));
                        }
                    }
                }
            }

            #[derive(Clone)]
            enum DptrAddrSpec {
                ConstAddr(u16),
                ConstBaseIndex {
                    base_addr: u16,
                    idx_reg: SlotRegion,
                    idx_sz: u16,
                    elem_size: u16,
                },
                Field {
                    base_reg: SlotRegion,
                    offset: u16,
                },
                Index {
                    base_reg: SlotRegion,
                    idx_reg: SlotRegion,
                    idx_sz: u16,
                },
                RomTableU8 {
                    lbl: String,
                    idx_imm: Option<u8>,
                    idx_reg: SlotRegion,
                },
            }
            enum FusedDptrOp {
                Load {
                    spec: DptrAddrSpec,
                    sp: PtrSpace,
                    dst: SlotRegion,
                    sz: u16,
                    volatile: bool,
                },
                Store {
                    spec: DptrAddrSpec,
                    val_imm: Option<u64>,
                    val_loc: SlotRegion,
                    sz: u16,
                },
            }
            let resolve_const_addr = |v: ValueId| -> Option<u16> {
                if let Some(&gid) = const_global.get(&v) {
                    let ga = self.layout.global(gid);
                    if ga.rom_label.is_none() {
                        return Some(ga.addr);
                    }
                }
                if let Some(&lslot) = local_ptr_slot.get(&v) {
                    return Some(match self.slot_loc(fid, lslot) {
                        SlotRegion::Data(a) | SlotRegion::IData(a) => a as u16,
                        SlotRegion::XData(a) => a,
                    });
                }
                None
            };
            let mut fused_dptr_at: HashMap<usize, FusedDptrOp> = HashMap::new();
            for i in 0..bb.insts.len() {
                if skip_insts[i] || direct_rmw_at.contains_key(&i) {
                    continue;
                }
                let (is_store, addr_v, ty_ref, dst_v_opt, val_v_opt, is_vol) = match &bb.insts[i] {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile,
                    } => (false, *addr, ty, Some(*dst), None, *volatile),
                    IrInst::StorePtr { addr, val, ty, .. } => {
                        (true, *addr, ty, None, Some(*val), false)
                    }
                    _ => continue,
                };
                let op_sz = self.program.type_size(ty_ref);
                if !(1..=4).contains(&op_sz) || direct_ptr_vals.contains(&addr_v) {
                    continue;
                }
                if op_sz > 1 {
                    if is_store {
                        let vv = val_v_opt.unwrap();
                        if !const_vals.contains_key(&vv)
                            && matches!(self.val_loc(fid, vv), SlotRegion::XData(_))
                        {
                            continue;
                        }
                    } else if matches!(self.val_loc(fid, dst_v_opt.unwrap()), SlotRegion::XData(_))
                    {
                        continue;
                    }
                }
                let sp = self.val_ptr_space(fid, addr_v);
                if is_store && sp != PtrSpace::XData {
                    continue;
                }
                if !is_store && !matches!(sp, PtrSpace::XData | PtrSpace::Code) {
                    continue;
                }
                if self.layout.val_ptr_tags.contains_key(&(fid, addr_v))
                    || use_counts.get(&addr_v).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                let mut def_idx = None;
                let mut clean = true;
                for j in (0..i).rev() {
                    if bb.insts[j].dst() == Some(addr_v) {
                        def_idx = Some(j);
                        break;
                    }
                    if is_side_effect(&bb.insts[j])
                        || matches!(bb.insts[j], IrInst::StoreLocal { .. })
                    {
                        clean = false;
                        break;
                    }
                }
                let Some(dj) = def_idx else { continue };
                if !clean || skip_insts[dj] {
                    continue;
                }
                let region_range_clobbered =
                    |from_excl: usize, to_excl: usize, reg: SlotRegion, sz: u16| -> bool {
                        for (k, &skipped) in skip_insts
                            .iter()
                            .enumerate()
                            .take(to_excl)
                            .skip(from_excl + 1)
                        {
                            if skipped {
                                continue;
                            }
                            if let Some(d) = bb.insts[k].dst()
                                && let Some(&dloc) = self.layout.val_locs.get(&(fid, d))
                            {
                                let dsz = self.val_size_or(fid, d, 1);
                                match (reg, dloc) {
                                    (SlotRegion::Data(a), SlotRegion::Data(da))
                                    | (SlotRegion::IData(a), SlotRegion::IData(da)) => {
                                        let a0 = a as u16;
                                        let d0 = da as u16;
                                        if a0 < d0 + dsz && d0 < a0 + sz {
                                            return true;
                                        }
                                    }
                                    (SlotRegion::XData(a), SlotRegion::XData(da)) => {
                                        if a < da + dsz && da < a + sz {
                                            return true;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        false
                    };
                let resolve_base = |base_v: ValueId| -> Option<(Option<usize>, SlotRegion)> {
                    if let Some(&(sp_idx, breg, _)) = direct_ptr_alias.get(&base_v)
                        && use_counts.get(&base_v).copied().unwrap_or(0) == 1
                        && !skip_insts[sp_idx]
                    {
                        let sp_clean = (sp_idx + 1..dj).all(|k| {
                            !is_side_effect(&bb.insts[k])
                                && !matches!(bb.insts[k], IrInst::StoreLocal { .. })
                        }) && !region_range_clobbered(sp_idx, i, breg, 2);
                        if sp_clean {
                            return Some((Some(sp_idx), breg));
                        }
                    }
                    if let Some(&breg) = self.layout.val_locs.get(&(fid, base_v))
                        && !region_range_clobbered(dj, i, breg, 2)
                    {
                        return Some((None, breg));
                    }
                    None
                };

                let matched: Option<(Option<usize>, DptrAddrSpec)> = match &bb.insts[dj] {
                    IrInst::FieldAddr {
                        base, byte_offset, ..
                    } => {
                        if let Some(base_addr) = resolve_const_addr(*base) {
                            Some((
                                None,
                                DptrAddrSpec::ConstAddr(base_addr.wrapping_add(*byte_offset)),
                            ))
                        } else {
                            resolve_base(*base).map(|(opt_sp, breg)| {
                                (
                                    opt_sp,
                                    DptrAddrSpec::Field {
                                        base_reg: breg,
                                        offset: *byte_offset,
                                    },
                                )
                            })
                        }
                    }
                    IrInst::SlicePtr { .. } => {
                        if let Some(&(sp_idx, breg, _)) = direct_ptr_alias.get(&addr_v)
                            && sp_idx == dj
                            && !region_range_clobbered(dj, i, breg, 2)
                        {
                            Some((
                                None,
                                DptrAddrSpec::Field {
                                    base_reg: breg,
                                    offset: 0,
                                },
                            ))
                        } else {
                            None
                        }
                    }
                    IrInst::IndexAddr {
                        base,
                        index,
                        elem_size,
                        len,
                        ..
                    } if !(self.opts.check_bounds && *len > 0) => {
                        let rom_table = if op_sz == 1
                            && *elem_size == 1
                            && !is_store
                            && sp == PtrSpace::Code
                            && let Some(&gid) = const_global.get(base)
                            && let Some(ref lbl) = self.layout.global(gid).rom_label
                        {
                            if let Some(&c) = const_vals.get(index)
                                && (0..=255).contains(&c)
                            {
                                Some((
                                    None,
                                    DptrAddrSpec::RomTableU8 {
                                        lbl: lbl.clone(),
                                        idx_imm: Some(c as u8),
                                        idx_reg: SlotRegion::Data(0),
                                    },
                                ))
                            } else if self.val_size_or(fid, *index, 1) == 1
                                && let Some(&ireg) = self.layout.val_locs.get(&(fid, *index))
                                && !region_range_clobbered(dj, i, ireg, 1)
                            {
                                Some((
                                    None,
                                    DptrAddrSpec::RomTableU8 {
                                        lbl: lbl.clone(),
                                        idx_imm: None,
                                        idx_reg: ireg,
                                    },
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        rom_table.or_else(|| {
                            if let Some(base_addr) = resolve_const_addr(*base) {
                                if let Some(&c) = const_vals.get(index) {
                                    let off = (c as u16).wrapping_mul(*elem_size);
                                    return Some((
                                        None,
                                        DptrAddrSpec::ConstAddr(base_addr.wrapping_add(off)),
                                    ));
                                }
                                if matches!(*elem_size, 1 | 2 | 4 | 8)
                                    && let Some(&ireg) = self.layout.val_locs.get(&(fid, *index))
                                {
                                    let isz = self.val_size_or(fid, *index, 1);
                                    if (isz == 1 || isz == 2)
                                        && !region_range_clobbered(dj, i, ireg, isz)
                                    {
                                        return Some((
                                            None,
                                            DptrAddrSpec::ConstBaseIndex {
                                                base_addr,
                                                idx_reg: ireg,
                                                idx_sz: isz,
                                                elem_size: *elem_size,
                                            },
                                        ));
                                    }
                                }
                                return None;
                            }
                            if *elem_size != 1 {
                                return None;
                            }
                            let (opt_sp, breg) = resolve_base(*base)?;
                            if let Some(&c) = const_vals.get(index) {
                                Some((
                                    opt_sp,
                                    DptrAddrSpec::Field {
                                        base_reg: breg,
                                        offset: c as u16,
                                    },
                                ))
                            } else if let Some(&ireg) = self.layout.val_locs.get(&(fid, *index)) {
                                let isz = self.val_size_or(fid, *index, 1);
                                if (isz == 1 || isz == 2)
                                    && !region_range_clobbered(dj, i, ireg, isz)
                                {
                                    Some((
                                        opt_sp,
                                        DptrAddrSpec::Index {
                                            base_reg: breg,
                                            idx_reg: ireg,
                                            idx_sz: isz,
                                        },
                                    ))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                    }
                    _ => None,
                };

                if let Some((opt_sp, spec)) = matched {
                    skip_insts[dj] = true;
                    if let Some(si) = opt_sp {
                        skip_insts[si] = true;
                    }
                    if is_store {
                        let vv = val_v_opt.unwrap();
                        let val_imm = const_vals.get(&vv).map(|&c| c as u64);
                        let val_loc = if val_imm.is_some() {
                            self.layout
                                .val_locs
                                .get(&(fid, vv))
                                .copied()
                                .unwrap_or(SlotRegion::Data(0))
                        } else {
                            self.val_loc(fid, vv)
                        };
                        fused_dptr_at.insert(
                            i,
                            FusedDptrOp::Store {
                                spec,
                                val_imm,
                                val_loc,
                                sz: op_sz,
                            },
                        );
                    } else {
                        let dv = dst_v_opt.unwrap();
                        fused_dptr_at.insert(
                            i,
                            FusedDptrOp::Load {
                                spec,
                                sp,
                                dst: self.val_loc(fid, dv),
                                sz: op_sz,
                                volatile: is_vol,
                            },
                        );
                    }
                }
            }

            for (idx, inst) in bb.insts.iter().enumerate() {
                if skip_insts[idx] || skip_in_other_block.contains(&(bb.id, idx)) {
                    continue;
                }
                if let Some(&(s_reg, s_sp, s_tag)) = slice_ptr_src.get(&idx)
                    && let IrInst::SlicePtr { dst, .. } = inst
                {
                    let dloc = self.val_loc(fid, *dst);
                    self.emit_copy_region(dloc, s_reg, 2);
                    self.copy_val_ptr_tag(fid, *dst, s_sp, s_tag);
                    continue;
                }
                if let Some(fop) = fused_dptr_at.get(&idx) {
                    let emit_set_dptr = |asm: &mut String, spec: &DptrAddrSpec| match spec {
                        DptrAddrSpec::ConstAddr(addr) => {
                            writeln!(asm, "    mov dptr, #0x{addr:04X}").unwrap();
                        }
                        DptrAddrSpec::ConstBaseIndex {
                            base_addr,
                            idx_reg,
                            idx_sz,
                            elem_size,
                        } => {
                            let lo = (*base_addr & 0xFF) as u8;
                            let hi = (*base_addr >> 8) as u8;
                            if *elem_size == 1 {
                                match (*idx_reg, *idx_sz) {
                                    (SlotRegion::Data(ia), 1) => {
                                        writeln!(asm, "    mov a, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    clr a").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::Data(ia), _) => {
                                        writeln!(asm, "    mov a, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    mov a, 0x{:02X}", ia.wrapping_add(1))
                                            .unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::IData(ia), 1) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    clr a").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::IData(ia), _) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    inc r0").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::XData(xa), 1) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    clr a").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    (SlotRegion::XData(xa), _) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc dptr").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                        writeln!(asm, "    mov dpl, r2").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                }
                            } else {
                                // elem_size in {2, 4, 8}: load idx -> r2:r3, shift left, add base_addr -> dptr.
                                match (*idx_reg, *idx_sz) {
                                    (SlotRegion::Data(ia), 1) => {
                                        writeln!(asm, "    mov r2, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov r3, #0x00").unwrap();
                                    }
                                    (SlotRegion::Data(ia), _) => {
                                        writeln!(asm, "    mov r2, 0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov r3, 0x{:02X}", ia.wrapping_add(1))
                                            .unwrap();
                                    }
                                    (SlotRegion::IData(ia), 1) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    mov r3, #0x00").unwrap();
                                    }
                                    (SlotRegion::IData(ia), _) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc r0").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r3, a").unwrap();
                                    }
                                    (SlotRegion::XData(xa), 1) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    mov r3, #0x00").unwrap();
                                    }
                                    (SlotRegion::XData(xa), _) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc dptr").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r3, a").unwrap();
                                    }
                                }
                                for _ in 0..elem_size.trailing_zeros() {
                                    writeln!(asm, "    mov a, r2").unwrap();
                                    writeln!(asm, "    add a, acc").unwrap();
                                    writeln!(asm, "    mov r2, a").unwrap();
                                    writeln!(asm, "    mov a, r3").unwrap();
                                    writeln!(asm, "    rlc a").unwrap();
                                    writeln!(asm, "    mov r3, a").unwrap();
                                }
                                writeln!(asm, "    mov a, r2").unwrap();
                                writeln!(asm, "    add a, #0x{lo:02X}").unwrap();
                                writeln!(asm, "    mov dpl, a").unwrap();
                                writeln!(asm, "    mov a, r3").unwrap();
                                writeln!(asm, "    addc a, #0x{hi:02X}").unwrap();
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                        }
                        DptrAddrSpec::Field { base_reg, offset } => match *base_reg {
                            SlotRegion::Data(base_data) => {
                                let hi_a = base_data.wrapping_add(1);
                                if *offset == 0 {
                                    writeln!(asm, "    mov dpl, 0x{base_data:02X}").unwrap();
                                    writeln!(asm, "    mov dph, 0x{hi_a:02X}").unwrap();
                                } else {
                                    writeln!(asm, "    mov a, 0x{base_data:02X}").unwrap();
                                    writeln!(asm, "    add a, #0x{:02X}", (*offset & 0xFF) as u8)
                                        .unwrap();
                                    writeln!(asm, "    mov dpl, a").unwrap();
                                    writeln!(asm, "    mov a, 0x{hi_a:02X}").unwrap();
                                    writeln!(asm, "    addc a, #0x{:02X}", (*offset >> 8) as u8)
                                        .unwrap();
                                    writeln!(asm, "    mov dph, a").unwrap();
                                }
                            }
                            SlotRegion::IData(ia) => {
                                writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                writeln!(asm, "    mov a, @r0").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    add a, #0x{:02X}", (*offset & 0xFF) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov dpl, a").unwrap();
                                writeln!(asm, "    inc r0").unwrap();
                                writeln!(asm, "    mov a, @r0").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    addc a, #0x{:02X}", (*offset >> 8) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                            SlotRegion::XData(xa) => {
                                writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                writeln!(asm, "    movx a, @dptr").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    add a, #0x{:02X}", (*offset & 0xFF) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov r2, a").unwrap();
                                writeln!(asm, "    inc dptr").unwrap();
                                writeln!(asm, "    movx a, @dptr").unwrap();
                                if *offset != 0 {
                                    writeln!(asm, "    addc a, #0x{:02X}", (*offset >> 8) as u8)
                                        .unwrap();
                                }
                                writeln!(asm, "    mov dpl, r2").unwrap();
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                        },
                        DptrAddrSpec::Index {
                            base_reg,
                            idx_reg,
                            idx_sz,
                        } => match (*base_reg, *idx_reg) {
                            (SlotRegion::Data(base_data), SlotRegion::Data(idx_data)) => {
                                let hi_a = base_data.wrapping_add(1);
                                writeln!(asm, "    mov a, 0x{base_data:02X}").unwrap();
                                writeln!(asm, "    add a, 0x{idx_data:02X}").unwrap();
                                writeln!(asm, "    mov dpl, a").unwrap();
                                writeln!(asm, "    mov a, 0x{hi_a:02X}").unwrap();
                                if *idx_sz >= 2 {
                                    writeln!(asm, "    addc a, 0x{:02X}", idx_data.wrapping_add(1))
                                        .unwrap();
                                } else {
                                    writeln!(asm, "    addc a, #0x00").unwrap();
                                }
                                writeln!(asm, "    mov dph, a").unwrap();
                            }
                            (breg, ireg) => {
                                match ireg {
                                    SlotRegion::Data(ia) => {
                                        writeln!(asm, "    mov r2, 0x{ia:02X}").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(
                                                asm,
                                                "    mov r3, 0x{:02X}",
                                                ia.wrapping_add(1)
                                            )
                                            .unwrap();
                                        }
                                    }
                                    SlotRegion::IData(ia) => {
                                        writeln!(asm, "    mov r0, #0x{ia:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    inc r0").unwrap();
                                            writeln!(asm, "    mov a, @r0").unwrap();
                                            writeln!(asm, "    mov r3, a").unwrap();
                                        }
                                    }
                                    SlotRegion::XData(ia) => {
                                        writeln!(asm, "    mov dptr, #0x{ia:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    inc dptr").unwrap();
                                            writeln!(asm, "    movx a, @dptr").unwrap();
                                            writeln!(asm, "    mov r3, a").unwrap();
                                        }
                                    }
                                }
                                match breg {
                                    SlotRegion::Data(ba) => {
                                        writeln!(asm, "    mov a, 0x{ba:02X}").unwrap();
                                        writeln!(asm, "    add a, r2").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    mov a, 0x{:02X}", ba.wrapping_add(1))
                                            .unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    addc a, r3").unwrap();
                                        } else {
                                            writeln!(asm, "    addc a, #0x00").unwrap();
                                        }
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    SlotRegion::IData(ba) => {
                                        writeln!(asm, "    mov r0, #0x{ba:02X}").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        writeln!(asm, "    add a, r2").unwrap();
                                        writeln!(asm, "    mov dpl, a").unwrap();
                                        writeln!(asm, "    inc r0").unwrap();
                                        writeln!(asm, "    mov a, @r0").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    addc a, r3").unwrap();
                                        } else {
                                            writeln!(asm, "    addc a, #0x00").unwrap();
                                        }
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                    SlotRegion::XData(xa) => {
                                        writeln!(asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        writeln!(asm, "    add a, r2").unwrap();
                                        writeln!(asm, "    mov r2, a").unwrap();
                                        writeln!(asm, "    inc dptr").unwrap();
                                        writeln!(asm, "    movx a, @dptr").unwrap();
                                        if *idx_sz >= 2 {
                                            writeln!(asm, "    addc a, r3").unwrap();
                                        } else {
                                            writeln!(asm, "    addc a, #0x00").unwrap();
                                        }
                                        writeln!(asm, "    mov dpl, r2").unwrap();
                                        writeln!(asm, "    mov dph, a").unwrap();
                                    }
                                }
                            }
                        },
                        DptrAddrSpec::RomTableU8 { .. } => unreachable!(),
                    };
                    match fop {
                        FusedDptrOp::Load {
                            spec,
                            sp,
                            dst,
                            sz,
                            volatile,
                        } => {
                            if let DptrAddrSpec::RomTableU8 {
                                lbl,
                                idx_imm,
                                idx_reg,
                            } = spec
                            {
                                if let Some(imm) = idx_imm {
                                    writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                    writeln!(self.asm, "    mov a, #0x{imm:02X}").unwrap();
                                } else {
                                    match *idx_reg {
                                        SlotRegion::Data(ia) => {
                                            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                            writeln!(self.asm, "    mov a, 0x{ia:02X}").unwrap();
                                        }
                                        SlotRegion::IData(ia) => {
                                            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                            writeln!(self.asm, "    mov r0, #0x{ia:02X}").unwrap();
                                            writeln!(self.asm, "    mov a, @r0").unwrap();
                                        }
                                        SlotRegion::XData(ia) => {
                                            writeln!(self.asm, "    mov dptr, #0x{ia:04X}")
                                                .unwrap();
                                            writeln!(self.asm, "    movx a, @dptr").unwrap();
                                            writeln!(self.asm, "    mov dptr, #{lbl}").unwrap();
                                        }
                                    }
                                }
                                writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                                self.emit_store_region_byte_a(*dst, 0);
                            } else {
                                emit_set_dptr(&mut self.asm, spec);
                                for b in 0..*sz {
                                    if b > 0 {
                                        writeln!(self.asm, "    inc dptr").unwrap();
                                    }
                                    if *sp == PtrSpace::Code {
                                        writeln!(self.asm, "    clr a").unwrap();
                                        writeln!(self.asm, "    movc a, @a+dptr").unwrap();
                                    } else if *volatile {
                                        writeln!(self.asm, "    movx a, @dptr ; volatile").unwrap();
                                    } else {
                                        writeln!(self.asm, "    movx a, @dptr").unwrap();
                                    }
                                    self.emit_store_region_byte_a(*dst, b);
                                }
                            }
                        }
                        FusedDptrOp::Store {
                            spec,
                            val_imm,
                            val_loc,
                            sz,
                        } => {
                            if *sz == 1
                                && val_imm.is_none()
                                && matches!(val_loc, SlotRegion::XData(_))
                            {
                                self.emit_load_region_byte_rn(*val_loc, 0, R4);
                                emit_set_dptr(&mut self.asm, spec);
                                writeln!(self.asm, "    mov a, r4").unwrap();
                                writeln!(self.asm, "    movx @dptr, a").unwrap();
                            } else {
                                emit_set_dptr(&mut self.asm, spec);
                                for b in 0..*sz {
                                    if b > 0 {
                                        writeln!(self.asm, "    inc dptr").unwrap();
                                    }
                                    if let Some(imm) = val_imm {
                                        let byte = ((imm >> (8 * b)) & 0xFF) as u8;
                                        if byte == 0 {
                                            writeln!(self.asm, "    clr a").unwrap();
                                        } else {
                                            writeln!(self.asm, "    mov a, #0x{byte:02X}").unwrap();
                                        }
                                    } else {
                                        self.emit_load_region_byte_a(*val_loc, b);
                                    }
                                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                                }
                            }
                        }
                    }
                    continue;
                }
                if let Some(rmw) = direct_rmw_at.get(&idx) {
                    match *rmw {
                        DirectRmw::BitOp(mnem, addr, imm8) => {
                            writeln!(self.asm, "    {mnem} 0x{addr:02X}, #0x{imm8:02X}").unwrap();
                        }
                        DirectRmw::AddConst { addr, sz: 1, imm } => {
                            let imm8 = imm as u8;
                            if imm8 == 1 {
                                writeln!(self.asm, "    inc 0x{addr:02X}").unwrap();
                            } else if imm8 == 0xFF {
                                writeln!(self.asm, "    dec 0x{addr:02X}").unwrap();
                            } else if imm8 != 0 {
                                writeln!(self.asm, "    mov a, 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    add a, #0x{imm8:02X}").unwrap();
                                writeln!(self.asm, "    mov 0x{addr:02X}, a").unwrap();
                            }
                        }
                        DirectRmw::AddConst { addr, sz: 2, imm } => {
                            let hi = addr.wrapping_add(1);
                            if imm == 1 {
                                let done = self.fresh_lbl("inc16");
                                writeln!(self.asm, "    inc 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    mov a, 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    jnz {done}").unwrap();
                                writeln!(self.asm, "    inc 0x{hi:02X}").unwrap();
                                writeln!(self.asm, "{done}:").unwrap();
                            } else if imm != 0 {
                                writeln!(self.asm, "    mov a, 0x{addr:02X}").unwrap();
                                writeln!(self.asm, "    add a, #0x{:02X}", (imm & 0xFF) as u8)
                                    .unwrap();
                                writeln!(self.asm, "    mov 0x{addr:02X}, a").unwrap();
                                writeln!(self.asm, "    mov a, 0x{hi:02X}").unwrap();
                                writeln!(self.asm, "    addc a, #0x{:02X}", (imm >> 8) as u8)
                                    .unwrap();
                                writeln!(self.asm, "    mov 0x{hi:02X}, a").unwrap();
                            }
                        }
                        DirectRmw::AddConst { .. } => unreachable!(),
                    }
                    continue;
                }
                self.emit_inst(
                    func,
                    is_isr,
                    inst,
                    &const_vals,
                    &const_mem_needed,
                    &addr_mem_needed,
                    &slice_mem_needed,
                    &const_global,
                    &local_ptr_slot,
                    &const_slices,
                )?;
            }

            match bb.term {
                Terminator::Unreachable => {
                    writeln!(self.asm, "    sjmp $").unwrap();
                }
                Terminator::Return(val_opt) => {
                    let ret_sz = if let Some(rv) = val_opt {
                        let sz = self.program.type_size(&func.ret_ty);
                        if sz > 0 && sz <= 4 {
                            let src = self.val_loc(fid, rv);
                            self.emit_load_region_n_to_regs(src, sz, 2);
                        }
                        sz
                    } else {
                        0
                    };
                    if func.is_reentrant {
                        writeln!(self.asm, "    ; __REENT_EPILOGUE__").unwrap();
                    }
                    if ret_sz == 1 {
                        writeln!(self.asm, "    mov a, r2").unwrap();
                    }
                    if is_isr {
                        if shared_isr_exit {
                            writeln!(self.asm, "    ljmp {fname}_isr_exit").unwrap();
                        } else {
                            if func.isr_using.is_none() {
                                for r in (0..8u8).rev() {
                                    writeln!(self.asm, "    pop 0x{r:02X}").unwrap();
                                }
                            }
                            writeln!(self.asm, "    pop dph").unwrap();
                            writeln!(self.asm, "    pop dpl").unwrap();
                            writeln!(self.asm, "    pop b").unwrap();
                            writeln!(self.asm, "    pop acc").unwrap();
                            writeln!(self.asm, "    pop psw").unwrap();
                            writeln!(self.asm, "    reti").unwrap();
                        }
                    } else {
                        writeln!(self.asm, "    ret").unwrap();
                    }
                }
                Terminator::Goto(target) => {
                    if next_bb != Some(target) {
                        writeln!(self.asm, "    ljmp {fname}_bb{target}").unwrap();
                    }
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    if let Some(jt) = jt_here {
                        let def_lbl = self.fresh_lbl("jtab_def");
                        let chk_lbl = self.fresh_lbl("jtab_chk");
                        let tab_lbl = self.fresh_lbl("jtab");
                        self.emit_load_region_byte_a(jt.scrutinee_loc, 0);
                        if jt.min_v != 0 {
                            writeln!(self.asm, "    clr c").unwrap();
                            writeln!(self.asm, "    subb a, #0x{:02X}", jt.min_v).unwrap();
                            writeln!(self.asm, "    jc {def_lbl}").unwrap();
                        }
                        let span = jt.targets.len() as u8;
                        writeln!(self.asm, "    cjne a, #0x{span:02X}, {chk_lbl}").unwrap();
                        writeln!(self.asm, "{chk_lbl}:").unwrap();
                        writeln!(self.asm, "    jnc {def_lbl}").unwrap();
                        writeln!(self.asm, "    mov r2, a").unwrap();
                        writeln!(self.asm, "    add a, r2").unwrap();
                        writeln!(self.asm, "    add a, r2").unwrap();
                        writeln!(self.asm, "    mov dptr, #{tab_lbl}").unwrap();
                        writeln!(self.asm, "    jmp @a+dptr").unwrap();
                        writeln!(self.asm, "{def_lbl}:").unwrap();
                        writeln!(self.asm, "    ljmp {fname}_bb{}", jt.default_bb).unwrap();
                        writeln!(self.asm, "{tab_lbl}:").unwrap();
                        for &t_bb in &jt.targets {
                            writeln!(self.asm, "    ljmp {fname}_bb{t_bb}").unwrap();
                        }
                    } else if let Some((direct_addr, nz_bb, z_bb)) = djnz_branch {
                        let go_nz = self.fresh_lbl("djnz_nz");
                        let done = self.fresh_lbl("djnz_dn");
                        writeln!(self.asm, "    djnz 0x{direct_addr:02X}, {go_nz}").unwrap();
                        if next_bb == Some(z_bb) {
                            writeln!(self.asm, "    sjmp {done}").unwrap();
                        } else {
                            writeln!(self.asm, "    ljmp {fname}_bb{z_bb}").unwrap();
                        }
                        writeln!(self.asm, "{go_nz}:").unwrap();
                        writeln!(self.asm, "    ljmp {fname}_bb{nz_bb}").unwrap();
                        if next_bb == Some(z_bb) {
                            writeln!(self.asm, "{done}:").unwrap();
                        }
                    } else if let Some((bit_addr, inverted)) = bit_branch {
                        let skip = self.fresh_lbl("br_bit");
                        if inverted {
                            writeln!(self.asm, "    jb 0x{bit_addr:02X}, {skip}").unwrap();
                        } else {
                            writeln!(self.asm, "    jnb 0x{bit_addr:02X}, {skip}").unwrap();
                        }
                        writeln!(self.asm, "    ljmp {fname}_bb{then_bb}").unwrap();
                        writeln!(self.asm, "{skip}:").unwrap();
                        if next_bb != Some(else_bb) {
                            writeln!(self.asm, "    ljmp {fname}_bb{else_bb}").unwrap();
                        }
                    } else if let Some(eb) = eq_branch {
                        self.emit_load_region_byte_a(eb.lhs_loc, 0);
                        match eb.rhs {
                            EqBranchRhs::Imm(0) => {
                                if next_bb == Some(eb.eq_bb) {
                                    let skip = self.fresh_lbl("eq0_eq");
                                    writeln!(self.asm, "    jz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                } else {
                                    let skip = self.fresh_lbl("eq0_ne");
                                    writeln!(self.asm, "    jnz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::Imm(imm) => {
                                if next_bb == Some(eb.eq_bb) {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    let done = self.fresh_lbl("cjne_eq");
                                    writeln!(self.asm, "    cjne a, #0x{imm:02X}, {go_ne}")
                                        .unwrap();
                                    writeln!(self.asm, "    sjmp {done}").unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{done}:").unwrap();
                                } else {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    writeln!(self.asm, "    cjne a, #0x{imm:02X}, {go_ne}")
                                        .unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::Direct(da) => {
                                if next_bb == Some(eb.eq_bb) {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    let done = self.fresh_lbl("cjne_eq");
                                    writeln!(self.asm, "    cjne a, 0x{da:02X}, {go_ne}").unwrap();
                                    writeln!(self.asm, "    sjmp {done}").unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{done}:").unwrap();
                                } else {
                                    let go_ne = self.fresh_lbl("cjne_ne");
                                    writeln!(self.asm, "    cjne a, 0x{da:02X}, {go_ne}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{go_ne}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::IData(ia) => {
                                writeln!(self.asm, "    mov r0, #0x{ia:02X}").unwrap();
                                writeln!(self.asm, "    xrl a, @r0").unwrap();
                                if next_bb == Some(eb.eq_bb) {
                                    let skip = self.fresh_lbl("eq0_eq");
                                    writeln!(self.asm, "    jz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                } else {
                                    let skip = self.fresh_lbl("eq0_ne");
                                    writeln!(self.asm, "    jnz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                            EqBranchRhs::XData(xa) => {
                                writeln!(self.asm, "    mov r2, a").unwrap();
                                writeln!(self.asm, "    mov dptr, #0x{xa:04X}").unwrap();
                                writeln!(self.asm, "    movx a, @dptr").unwrap();
                                writeln!(self.asm, "    xrl a, r2").unwrap();
                                if next_bb == Some(eb.eq_bb) {
                                    let skip = self.fresh_lbl("eq0_eq");
                                    writeln!(self.asm, "    jz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                } else {
                                    let skip = self.fresh_lbl("eq0_ne");
                                    writeln!(self.asm, "    jnz {skip}").unwrap();
                                    writeln!(self.asm, "    ljmp {fname}_bb{}", eb.eq_bb).unwrap();
                                    writeln!(self.asm, "{skip}:").unwrap();
                                    if next_bb != Some(eb.ne_bb) {
                                        writeln!(self.asm, "    ljmp {fname}_bb{}", eb.ne_bb)
                                            .unwrap();
                                    }
                                }
                            }
                        }
                    } else if let Some(cb) = u8_cmp_branch {
                        // Load `b` into R2 first only if `b` is XData (so DPTR isn't clobbered after loading `a`).
                        let b_in_r2 = matches!(cb.b, CmpOp::Reg(SlotRegion::XData(_)));
                        if let CmpOp::Reg(SlotRegion::XData(xa)) = cb.b {
                            writeln!(self.asm, "    mov dptr, #0x{xa:04X}").unwrap();
                            writeln!(self.asm, "    movx a, @dptr").unwrap();
                            writeln!(self.asm, "    mov r2, a").unwrap();
                        }
                        match cb.a {
                            CmpOp::Imm(c) => writeln!(self.asm, "    mov a, #0x{c:02X}").unwrap(),
                            CmpOp::Reg(r) => self.emit_load_region_byte_a(r, 0),
                        }
                        writeln!(self.asm, "    clr c").unwrap();
                        if b_in_r2 {
                            writeln!(self.asm, "    subb a, r2").unwrap();
                        } else {
                            match cb.b {
                                CmpOp::Imm(c) => {
                                    writeln!(self.asm, "    subb a, #0x{c:02X}").unwrap()
                                }
                                CmpOp::Reg(SlotRegion::Data(da)) => {
                                    writeln!(self.asm, "    subb a, 0x{da:02X}").unwrap()
                                }
                                CmpOp::Reg(SlotRegion::IData(ia)) => {
                                    writeln!(self.asm, "    mov r0, #0x{ia:02X}").unwrap();
                                    writeln!(self.asm, "    subb a, @r0").unwrap();
                                }
                                CmpOp::Reg(SlotRegion::XData(_)) => unreachable!(),
                            }
                        }
                        // C == 1 iff a < b (lt_bb), C == 0 iff a >= b (ge_bb).
                        if next_bb == Some(cb.lt_bb) {
                            let skip = self.fresh_lbl("cmp_lt");
                            writeln!(self.asm, "    jc {skip}").unwrap();
                            writeln!(self.asm, "    ljmp {fname}_bb{}", cb.ge_bb).unwrap();
                            writeln!(self.asm, "{skip}:").unwrap();
                        } else {
                            let skip = self.fresh_lbl("cmp_ge");
                            writeln!(self.asm, "    jnc {skip}").unwrap();
                            writeln!(self.asm, "    ljmp {fname}_bb{}", cb.lt_bb).unwrap();
                            writeln!(self.asm, "{skip}:").unwrap();
                            if next_bb != Some(cb.ge_bb) {
                                writeln!(self.asm, "    ljmp {fname}_bb{}", cb.ge_bb).unwrap();
                            }
                        }
                    } else {
                        let cloc = self.val_loc(fid, cond);
                        self.emit_load_region_byte_a(cloc, 0);
                        let skip = self.fresh_lbl("br_else");
                        writeln!(self.asm, "    jz {skip}").unwrap();
                        writeln!(self.asm, "    ljmp {fname}_bb{then_bb}").unwrap();
                        writeln!(self.asm, "{skip}:").unwrap();
                        if next_bb != Some(else_bb) {
                            writeln!(self.asm, "    ljmp {fname}_bb{else_bb}").unwrap();
                        }
                    }
                }
            }
        }
        if shared_isr_exit {
            writeln!(self.asm, "{fname}_isr_exit:").unwrap();
            if func.isr_using.is_none() {
                for r in (0..8u8).rev() {
                    writeln!(self.asm, "    pop 0x{r:02X}").unwrap();
                }
            }
            writeln!(self.asm, "    pop dph").unwrap();
            writeln!(self.asm, "    pop dpl").unwrap();
            writeln!(self.asm, "    pop b").unwrap();
            writeln!(self.asm, "    pop acc").unwrap();
            writeln!(self.asm, "    pop psw").unwrap();
            writeln!(self.asm, "    reti").unwrap();
        }
        if let Some(saved_asm) = reent_saved_asm {
            let body_asm = std::mem::replace(&mut self.asm, saved_asm);
            if let Some(mut eff_rf) = self.layout.reentrant_frames.get(&fid).cloned() {
                if self.reentrant_param_bytes(func) == 0 {
                    let body_items = crate::lir::parse_lir(&body_asm);
                    let mut touches_data = false;
                    let mut touches_xdata = false;
                    let d_lo = eff_rf.data_base as u16;
                    let d_hi = d_lo + eff_rf.data_size;
                    for item in &body_items {
                        if let crate::lir::Mcs51Item::Inst(inst) = item {
                            match inst {
                                crate::lir::Mcs51Inst::MovADirect(a)
                                | crate::lir::Mcs51Inst::MovDirectA(a)
                                | crate::lir::Mcs51Inst::MovRnDirect(_, a)
                                | crate::lir::Mcs51Inst::MovDirectRn(a, _)
                                | crate::lir::Mcs51Inst::MovDirectImm(a, _)
                                | crate::lir::Mcs51Inst::DjnzDirect { direct: a, .. } => {
                                    let v = *a as u16;
                                    if v >= d_lo && v < d_hi {
                                        touches_data = true;
                                    }
                                }
                                crate::lir::Mcs51Inst::MovDirectDirect(d, s) => {
                                    let dv = *d as u16;
                                    let sv = *s as u16;
                                    if (dv >= d_lo && dv < d_hi) || (sv >= d_lo && sv < d_hi) {
                                        touches_data = true;
                                    }
                                }
                                crate::lir::Mcs51Inst::MovxADptr
                                | crate::lir::Mcs51Inst::MovxDptrA
                                | crate::lir::Mcs51Inst::MovxDptr1IncA => {
                                    touches_xdata = true;
                                }
                                crate::lir::Mcs51Inst::Raw { mnem, ops } => {
                                    if mnem == "movx" {
                                        touches_xdata = true;
                                    }
                                    for op in ops {
                                        let u = op.trim().to_ascii_uppercase();
                                        if u.contains("@R0") || u.contains("@R1") {
                                            touches_data = true;
                                        }
                                        if let Some(hex) = u.strip_prefix("0X")
                                            && let Ok(v) = u16::from_str_radix(hex, 16)
                                            && v >= d_lo
                                            && v < d_hi
                                        {
                                            touches_data = true;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if !touches_data {
                        eff_rf.data_size = 0;
                    }
                    if !touches_xdata {
                        eff_rf.xdata_size = 0;
                    }
                }
                self.emit_reentrant_prologue_with(func, &eff_rf);
                for line in body_asm.lines() {
                    if line.trim() == "; __REENT_EPILOGUE__" {
                        self.emit_reentrant_epilogue_with(func, &eff_rf);
                    } else {
                        writeln!(self.asm, "{line}").unwrap();
                    }
                }
            } else {
                self.asm.push_str(&body_asm);
            }
        }
        Ok(())
    }
}

/// Returns the MCS-51 backend's MIR optimization policy supplied to `aun-ir`.
pub const fn mcs51_opt_config() -> OptConfig {
    OptConfig::mcs51()
}

/// Shared MCS-51 MIR preparation pipeline:
/// check retention -> portable BCD lowering -> common MIR optimization (with MCS-51 policy)
/// -> disabled assertion stripping -> debug MIR verification.
fn prepare_mcs51_mir(program: &IrProgram, opts: &CompileOptions) -> IrProgram {
    let mut prog = program.clone();
    aun_ir::bcd::retain_checks(&mut prog, |k| match k {
        CheckKind::Overflow => opts.check_overflow,
        CheckKind::Bounds => opts.check_bounds,
        CheckKind::Transition => opts.check_transitions,
        CheckKind::Bank => opts.check_bank,
    });
    aun_ir::bcd::lower_portable(&mut prog);
    let mut opt_config = mcs51_opt_config();
    opt_config.assertions_enabled = true;
    if !opts.release {
        // Keep debug builds faithful to source function boundaries and fast to compile.
        opt_config.inline_policy.max_inline_rounds = 0;
    }
    aun_ir::opt::optimize_program_with_config(&mut prog, &opt_config);
    aun_ir::opt::strip_disabled_asserts(&mut prog, &opt_config, |k| match k {
        aun_ir::AssertKind::User => opts.check_asserts,
        aun_ir::AssertKind::Range => opts.check_range,
        aun_ir::AssertKind::Bounds => opts.check_bounds,
    });
    if cfg!(debug_assertions)
        && let Err(errs) = aun_ir::verify::verify_program(&prog)
    {
        panic!("MIR verification failed:\n{}", errs.join("\n"));
    }
    prog
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<Mcs51Output, String> {
    let mut prog = prepare_mcs51_mir(program, &opts);
    // Eliminate unreachable functions (including unspecialized `#[specialize]` originals
    // and fully-inlined helpers) and unreferenced globals before layout and codegen (#212).
    let empty_syms = std::collections::HashSet::new();
    aun_ir::opt::eliminate_dead_whole_program_bin(&mut prog, &empty_syms, None);
    let layout = compute_layout(&prog, opts.code_origin)?;
    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_program()?;
    let mut lir_items = crate::lir::parse_lir(&cg.asm);
    if opts.release {
        crate::lir::peephole_optimize(&mut lir_items);
        crate::lir::prune_unused_isr_saves(&prog, &mut lir_items);
        crate::lir::relax_branches(&mut lir_items);
    }
    let (fn_cycles, fn_wcet_cycles) = crate::timing::estimate_program_cycles(&prog, &lir_items);
    let final_asm = if opts.release {
        crate::lir::format_lir(&lir_items)
    } else {
        cg.asm
    };
    let assembled = assemble_mcs51(&final_asm, layout.code_end)?;
    Ok(Mcs51Output {
        resident_bin: assembled.bin,
        intel_hex: assembled.intel_hex,
        asm_listing: final_asm,
        symbols: assembled.symbols,
        data_bytes: layout.data_end.saturating_sub(layout.data_start) as u16,
        idata_stack_bytes: layout.max_stack_bytes,
        xdata_bytes: layout.xdata_end.saturating_sub(layout.xdata_start),
        sp_init: layout.sp_init,
        fn_cycles,
        fn_wcet_cycles,
    })
}
