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

pub(super) fn fn_label(program: &IrProgram, fid: u32) -> String {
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
            SlotRegion::XData(a) => {
                writeln!(self.asm, "    mov a, #0x{imm:02X}").unwrap();
                writeln!(self.asm, "    mov dptr, #0x{:04X}", a.wrapping_add(off)).unwrap();
                writeln!(self.asm, "    movx @dptr, a").unwrap();
            }
        }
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
                        writeln!(self.asm, "    movx a, @dptr").unwrap();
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
                        SlotRegion::Data(da) => {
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
                self.emit_load_from_ptr(PtrSpace::Data, None, dst, sz);
                writeln!(self.asm, "    ljmp {lbl_done}").unwrap();
                writeln!(self.asm, "{lbl_xdata}:").unwrap();
                writeln!(self.asm, "    cjne a, #2, {lbl_code}").unwrap();
                self.emit_load_from_ptr(PtrSpace::XData, None, dst, sz);
                writeln!(self.asm, "    ljmp {lbl_done}").unwrap();
                writeln!(self.asm, "{lbl_code}:").unwrap();
                self.emit_load_from_ptr(PtrSpace::Code, None, dst, sz);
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
                SlotRegion::Data(da) => {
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
                        SlotRegion::Data(sa) => {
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
            .any(|f| !f.is_test && f.name == "main");
        if has_main {
            writeln!(self.asm, "    lcall main").unwrap();
        }
        writeln!(self.asm, "__aun_halt:").unwrap();
        writeln!(self.asm, "    sjmp __aun_halt").unwrap();

        // Emit functions.
        for f in &self.program.functions {
            if f.is_test {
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

    pub(super) fn emit_reentrant_prologue(&mut self, func: &IrFunction) {
        let fid = func.id;
        let Some(rf) = self.layout.reentrant_frames.get(&fid).cloned() else {
            return;
        };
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

    pub(super) fn emit_reentrant_epilogue(&mut self, func: &IrFunction) {
        let fid = func.id;
        let Some(rf) = self.layout.reentrant_frames.get(&fid).cloned() else {
            return;
        };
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
        if func.is_reentrant {
            self.emit_reentrant_prologue(func);
        }

        // Map constants observed per-function for direct Sfr/Bit access.
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut const_global: HashMap<ValueId, u32> = HashMap::new();
        let mut local_ptr_slot: HashMap<ValueId, SlotId> = HashMap::new();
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
            }
        }

        let cfg = aun_ir::cfg::Cfg::build(func);
        let order = cfg.rpo_indices();
        for (pos, &bb_idx) in order.iter().enumerate() {
            let bb = &func.blocks[bb_idx];
            let next_bb = order.get(pos + 1).map(|&idx| func.blocks[idx].id);
            writeln!(self.asm, "{fname}_bb{}:", bb.id).unwrap();

            for inst in &bb.insts {
                self.emit_inst(
                    func,
                    is_isr,
                    inst,
                    &const_vals,
                    &const_global,
                    &local_ptr_slot,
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
                        self.emit_reentrant_epilogue(func);
                    }
                    if ret_sz == 1 {
                        writeln!(self.asm, "    mov a, r2").unwrap();
                    }
                    if is_isr {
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
    let prog = prepare_mcs51_mir(program, &opts);
    let layout = compute_layout(&prog, opts.code_origin)?;
    let mut cg = Codegen::new(&prog, &layout, &opts);
    cg.emit_program()?;
    let assembled = assemble_mcs51(&cg.asm, layout.code_end)?;
    Ok(Mcs51Output {
        resident_bin: assembled.bin,
        intel_hex: assembled.intel_hex,
        asm_listing: cg.asm,
        symbols: assembled.symbols,
        data_bytes: layout.data_end.saturating_sub(layout.data_start) as u16,
        idata_stack_bytes: layout.max_stack_bytes,
        xdata_bytes: layout.xdata_end.saturating_sub(layout.xdata_start),
        sp_init: layout.sp_init,
    })
}
