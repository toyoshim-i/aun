//! MCS-51 / WCH CH559 code generation lowering from `aun-ir`.

mod add_carry;
mod arith;
mod func;
mod inst;
mod rotate;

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
    carry_steps: aun_ir::add_carry::Steps,
}

impl<'a> Codegen<'a> {
    pub(super) fn new(
        program: &'a aun_ir::pipeline::PreparedIr,
        layout: &'a Mcs51Layout,
        opts: &'a CompileOptions,
    ) -> Self {
        Self {
            program: program.as_program(),
            layout,
            opts,
            asm: String::new(),
            lbl_counter: 0,
            used_helpers: BTreeSet::new(),
            outlined_qpush: BTreeSet::new(),
            outlined_qpop: BTreeSet::new(),
            carry_steps: Default::default(),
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

    /// Frame bytes that lowering `inst` overwrites: its result or the stored local.
    pub(super) fn written_region(&self, fid: u32, inst: &IrInst) -> Option<(SlotRegion, u16)> {
        if let IrInst::StoreLocal { slot, ty, .. } = inst {
            return Some((self.slot_loc(fid, *slot), self.program.type_size(ty)));
        }
        let d = inst.dst()?;
        if self.layout.load_aliases.contains(&(fid, d)) {
            return None;
        }
        let loc = *self.layout.val_locs.get(&(fid, d))?;
        Some((loc, self.val_size_or(fid, d, 1)))
    }

    /// Whether lowering `inst` overwrites any of the `sz` bytes at `reg`.
    pub(super) fn clobbers_region(
        &self,
        fid: u32,
        inst: &IrInst,
        reg: SlotRegion,
        sz: u16,
    ) -> bool {
        self.written_region(fid, inst)
            .is_some_and(|(loc, len)| loc.overlaps(len, reg, sz))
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

    pub(super) fn emit_store_imm_to_ptr(
        &mut self,
        sp: PtrSpace,
        tag_loc: Option<SlotRegion>,
        imm: u64,
        sz: u16,
    ) {
        match sp {
            PtrSpace::Data | PtrSpace::IData => {
                writeln!(self.asm, "    mov a, r2").unwrap();
                writeln!(self.asm, "    mov r0, a").unwrap();
                for i in 0..sz {
                    let b = ((imm >> (i * 8)) & 0xFF) as u8;
                    writeln!(self.asm, "    mov @r0, #0x{b:02X}").unwrap();
                    if i + 1 < sz {
                        writeln!(self.asm, "    inc r0").unwrap();
                    }
                }
            }
            PtrSpace::XData => {
                writeln!(self.asm, "    mov dpl, r2").unwrap();
                writeln!(self.asm, "    mov dph, r3").unwrap();
                for i in 0..sz {
                    let b = ((imm >> (i * 8)) & 0xFF) as u8;
                    if b == 0 {
                        writeln!(self.asm, "    clr a").unwrap();
                    } else {
                        writeln!(self.asm, "    mov a, #0x{b:02X}").unwrap();
                    }
                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                    if i + 1 < sz {
                        writeln!(self.asm, "    inc dptr").unwrap();
                    }
                }
            }
            PtrSpace::Mixed => {
                let lbl_xdata = self.fresh_lbl("smix_xd");
                let lbl_done = self.fresh_lbl("smix_dn");
                let tl = tag_loc.expect("Mixed PtrSpace must have tag_loc");
                self.emit_load_region_byte_a(tl, 0);
                writeln!(self.asm, "    cjne a, #1, {lbl_xdata}").unwrap();
                self.emit_store_imm_to_ptr(PtrSpace::Data, None, imm, sz);
                writeln!(self.asm, "    ljmp {lbl_done}").unwrap();
                writeln!(self.asm, "{lbl_xdata}:").unwrap();
                self.emit_store_imm_to_ptr(PtrSpace::XData, None, imm, sz);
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

        // Start code body past the entry jump and the CH559 vector table (0x0000..=0x007F).
        let body_start = origin.saturating_add(3).max(0x0080);
        writeln!(self.asm, ".org 0x{body_start:04X}").unwrap();

        // Startup initialization: SP, Data/XData BSS zero-fill, non-zero Data/XData initializers,
        // call main, halt loop (#965).
        writeln!(self.asm, "__aun_start:").unwrap();
        writeln!(self.asm, "    mov sp, #0x{:02X}", self.layout.sp_init).unwrap();

        for span in &self.layout.data_zeros {
            if span.len <= 3 {
                for off in 0..span.len {
                    writeln!(
                        self.asm,
                        "    mov 0x{:02X}, #0x00",
                        span.dst_addr.wrapping_add(off) as u8
                    )
                    .unwrap();
                }
            } else {
                let lp = self.fresh_lbl("zdata");
                writeln!(self.asm, "    mov r0, #0x{:02X}", span.dst_addr as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", span.len as u8).unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "{lp}:").unwrap();
                writeln!(self.asm, "    mov @r0, a").unwrap();
                writeln!(self.asm, "    inc r0").unwrap();
                writeln!(self.asm, "    djnz r7, {lp}").unwrap();
            }
        }
        for span in &self.layout.xdata_zeros {
            if span.len <= 2 {
                writeln!(self.asm, "    mov dptr, #0x{:04X}", span.dst_addr).unwrap();
                writeln!(self.asm, "    clr a").unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
                if span.len == 2 {
                    writeln!(self.asm, "    inc dptr").unwrap();
                    writeln!(self.asm, "    movx @dptr, a").unwrap();
                }
            } else {
                writeln!(
                    self.asm,
                    "    mov r2, #0x{:02X}",
                    (span.dst_addr & 0xFF) as u8
                )
                .unwrap();
                writeln!(
                    self.asm,
                    "    mov r3, #0x{:02X}",
                    (span.dst_addr >> 8) as u8
                )
                .unwrap();
                writeln!(self.asm, "    mov r4, #0x00").unwrap();
                writeln!(self.asm, "    mov r6, #0x{:02X}", (span.len & 0xFF) as u8).unwrap();
                writeln!(self.asm, "    mov r7, #0x{:02X}", (span.len >> 8) as u8).unwrap();
                self.used_helpers.insert("__aun_memset_x");
                writeln!(self.asm, "    lcall __aun_memset_x").unwrap();
            }
        }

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
}

/// Returns the MCS-51 backend's MIR optimization policy supplied to `aun-ir`.
pub const fn mcs51_opt_config() -> OptConfig {
    OptConfig::mcs51()
}

/// Shared MCS-51 MIR preparation pipeline:
/// check retention -> portable BCD lowering -> common MIR optimization (with MCS-51 policy)
/// -> disabled assertion stripping -> debug MIR verification.
fn prepare_mcs51_mir(program: &IrProgram, opts: &CompileOptions) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, TargetArch::Mcs51, &prep)
}

/// Computes `(private_iram, known_fn_labels)` for LIR dead frame-store elimination (#1065):
/// each non-reentrant function maps to the bitmask of direct IRAM bytes (`0x08..0x7F`) belonging
/// strictly to its own non-escaped *Uchiguri* frame (disjoint from globals, escaped locals, and
/// callee frames/parameter slots).
fn compute_private_iram_masks(
    program: &IrProgram,
    layout: &Mcs51Layout,
) -> (HashMap<String, u128>, std::collections::HashSet<String>) {
    let mut known_fn_labels: std::collections::HashSet<String> = std::collections::HashSet::new();
    for f in &program.functions {
        if !f.is_test && !f.blocks.is_empty() {
            known_fn_labels.insert(fn_label(program, f.id));
        }
    }
    for (&ext_id, body) in &program.naked_bodies {
        let lbl = body
            .export_name
            .clone()
            .unwrap_or_else(|| format!("_{}", program.externs[ext_id as usize].name));
        known_fn_labels.insert(lbl);
    }

    let span_mask = |reg: SlotRegion, sz: u16| -> u128 {
        let SlotRegion::Data(a) = reg else {
            return 0;
        };
        let mut m = 0u128;
        for off in 0..sz {
            let addr = u16::from(a) + off;
            if (0x08..0x80).contains(&addr) {
                m |= 1u128 << addr;
            }
        }
        m
    };

    let mut global_data_mask = 0u128;
    for ga in &layout.globals {
        if ga.space == PtrSpace::Data && ga.rom_label.is_none() {
            for off in 0..ga.size {
                let addr = ga.addr.wrapping_add(off);
                if (0x08..0x80).contains(&addr) {
                    global_data_mask |= 1u128 << addr;
                }
            }
        }
    }

    let mut fn_all_data_masks: Vec<u128> = vec![0u128; program.functions.len()];
    let mut fn_escaped_masks: Vec<u128> = vec![0u128; program.functions.len()];
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let fid = f.id;
        let escaped = f.escaped_locals();
        // Exclude every slot whose address is taken via `AddrLocal` (even when `escaped_locals()`
        // treats direct `LoadPtr`/`StorePtr` as non-escaping), matching `layout/coloring.rs`.
        let mut addr_taken: std::collections::HashSet<SlotId> = std::collections::HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrLocal { slot, .. } = inst {
                    addr_taken.insert(*slot);
                }
            }
        }
        let vsizes = crate::layout::val_byte_sizes(program, f);
        let mut all_m = 0u128;
        let mut esc_m = 0u128;
        for (si, sl) in f.locals.iter().enumerate() {
            let sz = program.type_size(&sl.ty).max(1);
            let m = layout
                .slot_locs
                .get(&(fid, sl.id))
                .map_or(0, |&loc| span_mask(loc, sz))
                | layout
                    .slot_ptr_tags
                    .get(&(fid, sl.id))
                    .map_or(0, |&loc| span_mask(loc, 1));
            all_m |= m;
            if escaped.get(si).copied().unwrap_or(false) || addr_taken.contains(&sl.id) {
                esc_m |= m;
            }
        }
        for v in 0..f.next_val {
            let sz = vsizes.get(v as usize).copied().unwrap_or(1).max(1);
            all_m |= layout
                .val_locs
                .get(&(fid, v))
                .map_or(0, |&loc| span_mask(loc, sz))
                | layout
                    .val_ptr_tags
                    .get(&(fid, v))
                    .map_or(0, |&loc| span_mask(loc, 1));
        }
        fn_all_data_masks[fid as usize] = all_m;
        fn_escaped_masks[fid as usize] = esc_m;
    }

    let mut private_iram: HashMap<String, u128> = HashMap::new();
    for f in &program.functions {
        if f.is_test || f.blocks.is_empty() || f.is_reentrant {
            continue;
        }
        let fid = f.id as usize;
        let mut mask = fn_all_data_masks[fid];
        mask &= !fn_escaped_masks[fid];
        mask &= !global_data_mask;
        // Defensive exclusion of every direct callee's frame (including parameter slots).
        if let Some(callees) = layout.fn_callees.get(fid) {
            for &cid in callees {
                if cid != fid {
                    mask &= !fn_all_data_masks[cid];
                }
            }
        }
        if mask != 0 {
            private_iram.insert(fn_label(program, f.id), mask);
        }
    }

    (private_iram, known_fn_labels)
}

pub fn compile(program: &IrProgram, opts: CompileOptions) -> Result<Mcs51Output, String> {
    let prog = prepare_mcs51_mir(program, &opts);
    let layout = compute_layout(&prog, opts.code_origin, opts.allow_budget_overflow)?;
    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_program()?;
    let mut lir_items = crate::lir::parse_lir(&cg.asm);
    if opts.release {
        let (private_iram, known_fn_labels) = compute_private_iram_masks(&prog, &layout);
        crate::lir::peephole_optimize_with_frames(&mut lir_items, &private_iram, &known_fn_labels);
        crate::lir::prune_unused_isr_saves(&prog, &mut lir_items);
        crate::lir::relax_branches(&mut lir_items);
    }
    let (fn_cycles, fn_wcet_cycles) = crate::timing::estimate_program_cycles(&prog, &lir_items);
    let final_asm = if opts.release {
        crate::lir::format_lir(&lir_items)
    } else {
        cg.asm
    };
    let code_limit = if opts.allow_budget_overflow {
        u16::MAX
    } else {
        layout.code_end
    };
    let assembled = assemble_mcs51(&final_asm, code_limit)?;
    let memory_report = crate::mem_report::MemoryReport::new(
        &prog,
        &layout,
        &assembled.symbols,
        assembled.bin.len(),
    );
    Ok(Mcs51Output {
        resident_bin: assembled.bin,
        intel_hex: assembled.intel_hex,
        elf_bytes: assembled.elf_bytes,
        asm_listing: final_asm,
        symbols: assembled.symbols,
        data_bytes: layout.data_end.saturating_sub(layout.data_start) as u16,
        idata_stack_bytes: layout.max_stack_bytes,
        xdata_bytes: layout.xdata_end.saturating_sub(layout.xdata_start),
        sp_init: layout.sp_init,
        fn_cycles,
        fn_wcet_cycles,
        memory_report,
    })
}
