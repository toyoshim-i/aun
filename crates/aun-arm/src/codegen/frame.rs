//! Frame memory-location abstraction (`r9`-relative static Uchiguri frames vs
//! hardware `sp`-relative frames for `#[reentrant]` functions, #533).

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemLoc {
    /// Absolute SRAM address (global, static Uchiguri frame slot/val, or static return buffer).
    Abs(u32),
    /// Byte offset inside the current `#[reentrant]` function's SP frame
    /// (automatically shifted by `Codegen::sp_temp_delta` during temporary pushes/outgoing args).
    Sp(u32),
    /// Exact byte offset from the current hardware `sp` (ignores `sp_temp_delta`),
    /// used when writing outgoing stack arguments immediately after `sub sp, sp, #N`.
    SpRaw(u32),
}

impl MemLoc {
    pub(super) fn offset(self, delta: u32) -> Self {
        match self {
            Self::Abs(a) => Self::Abs(a + delta),
            Self::Sp(o) => Self::Sp(o + delta),
            Self::SpRaw(o) => Self::SpRaw(o + delta),
        }
    }
}

impl Codegen<'_> {
    pub(super) fn val_loc(&self, fid: u32, v: ValueId) -> MemLoc {
        if let Some(&slot) = self.reg.aliased_spilled_loads.get(&v) {
            return self.slot_loc(fid, slot);
        }
        let raw = self.layout.val_addrs[&(fid, v)];
        if self.layout.fn_sp_frame_size[fid as usize].is_some() {
            MemLoc::Sp(raw)
        } else {
            MemLoc::Abs(raw)
        }
    }

    pub(super) fn slot_loc(&self, fid: u32, slot: SlotId) -> MemLoc {
        let raw = self.layout.slot_addrs[fid as usize][slot as usize];
        if self.layout.fn_sp_frame_size[fid as usize].is_some() {
            MemLoc::Sp(raw)
        } else {
            MemLoc::Abs(raw)
        }
    }

    pub(super) fn emit_sp_sub(&mut self, bytes: u32) {
        if bytes == 0 {
            return;
        }
        if bytes <= 4095 || crate::asm::encode_thumb_mod_imm(bytes).is_some() {
            let _ = writeln!(self.asm, "    sub sp, sp, #{bytes}");
        } else {
            self.r12_global_base = None;
            self.emit_mov32("r12", bytes);
            let _ = writeln!(self.asm, "    sub sp, sp, r12");
        }
    }

    pub(super) fn emit_sp_add(&mut self, bytes: u32) {
        if bytes == 0 {
            return;
        }
        if bytes <= 4095 || crate::asm::encode_thumb_mod_imm(bytes).is_some() {
            let _ = writeln!(self.asm, "    add sp, sp, #{bytes}");
        } else {
            self.r12_global_base = None;
            self.emit_mov32("r12", bytes);
            let _ = writeln!(self.asm, "    add sp, sp, r12");
        }
    }

    pub(super) fn format_fn_epilogue(&self, sp_frame_sz: u32, pop_str: &str) -> String {
        if sp_frame_sz == 0 {
            return format!("    pop {{{pop_str}}}");
        }
        if sp_frame_sz <= 4095 || crate::asm::encode_thumb_mod_imm(sp_frame_sz).is_some() {
            format!("    add sp, sp, #{sp_frame_sz}\n    pop {{{pop_str}}}")
        } else {
            let lo = sp_frame_sz & 0xFFFF;
            let hi = (sp_frame_sz >> 16) & 0xFFFF;
            if hi != 0 {
                format!(
                    "    movw r12, #0x{lo:04X}\n    movt r12, #0x{hi:04X}\n    add sp, sp, r12\n    pop {{{pop_str}}}"
                )
            } else {
                format!("    movw r12, #0x{lo:04X}\n    add sp, sp, r12\n    pop {{{pop_str}}}")
            }
        }
    }

    pub(super) fn emit_addr_loc(&mut self, dst_reg: &str, loc: MemLoc) {
        match loc {
            MemLoc::Abs(a) => self.emit_mov32(dst_reg, a),
            MemLoc::Sp(off) | MemLoc::SpRaw(off) => {
                let eff = match loc {
                    MemLoc::Sp(_) => off + self.sp_temp_delta,
                    _ => off,
                };
                if eff == 0 {
                    let _ = writeln!(self.asm, "    mov {dst_reg}, sp");
                } else if eff <= 4095 || crate::asm::encode_thumb_mod_imm(eff).is_some() {
                    let _ = writeln!(self.asm, "    add {dst_reg}, sp, #{eff}");
                } else {
                    self.r12_global_base = None;
                    self.emit_mov32("r12", eff);
                    let _ = writeln!(self.asm, "    add {dst_reg}, sp, r12");
                }
            }
        }
    }

    pub(super) fn emit_load_reg(&mut self, reg: &str, loc: MemLoc, sz: u16, signed: bool) {
        let mn = match (sz, signed) {
            (1, true) => "ldrsb",
            (1, false) => "ldrb",
            (2, true) => "ldrsh",
            (2, false) => "ldrh",
            _ => "ldr",
        };
        match loc {
            MemLoc::Abs(addr) => {
                if let Some(off) = self.frame_offset(addr) {
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r9, #{off}]");
                } else if let Some(base) = self.r12_global_base
                    && addr >= base
                    && addr - base <= 4095
                {
                    let off = addr - base;
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r12, #{off}]");
                } else {
                    self.r12_global_base = None;
                    self.emit_mov32("r12", addr);
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r12, #0]");
                }
            }
            MemLoc::Sp(off) | MemLoc::SpRaw(off) => {
                let eff = match loc {
                    MemLoc::Sp(_) => off + self.sp_temp_delta,
                    _ => off,
                };
                if eff <= 4095 {
                    let _ = writeln!(self.asm, "    {mn} {reg}, [sp, #{eff}]");
                } else {
                    self.r12_global_base = None;
                    self.emit_mov32("r12", eff);
                    let _ = writeln!(self.asm, "    add r12, sp, r12");
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r12, #0]");
                }
            }
        }
    }

    pub(super) fn emit_store_reg(&mut self, reg: &str, loc: MemLoc, sz: u16) {
        let mn = match sz {
            1 => "strb",
            2 => "strh",
            _ => "str",
        };
        match loc {
            MemLoc::Abs(addr) => {
                if let Some(off) = self.frame_offset(addr) {
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r9, #{off}]");
                } else if let Some(base) = self.r12_global_base
                    && addr >= base
                    && addr - base <= 4095
                {
                    let off = addr - base;
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r12, #{off}]");
                } else {
                    self.r12_global_base = None;
                    self.emit_mov32("r12", addr);
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r12, #0]");
                }
            }
            MemLoc::Sp(off) | MemLoc::SpRaw(off) => {
                let eff = match loc {
                    MemLoc::Sp(_) => off + self.sp_temp_delta,
                    _ => off,
                };
                if eff <= 4095 {
                    let _ = writeln!(self.asm, "    {mn} {reg}, [sp, #{eff}]");
                } else {
                    self.r12_global_base = None;
                    self.emit_mov32("r12", eff);
                    let _ = writeln!(self.asm, "    add r12, sp, r12");
                    let _ = writeln!(self.asm, "    {mn} {reg}, [r12, #0]");
                }
            }
        }
    }

    pub(super) fn emit_copy_bytes(&mut self, dst: MemLoc, src: MemLoc, sz: u16) {
        if sz == 0 || dst == src {
            return;
        }
        let mut off = 0u32;
        let total = sz as u32;
        while off + 4 <= total {
            self.emit_load_reg("r0", src.offset(off), 4, false);
            self.emit_store_reg("r0", dst.offset(off), 4);
            off += 4;
        }
        while off + 2 <= total {
            self.emit_load_reg("r0", src.offset(off), 2, false);
            self.emit_store_reg("r0", dst.offset(off), 2);
            off += 2;
        }
        while off < total {
            self.emit_load_reg("r0", src.offset(off), 1, false);
            self.emit_store_reg("r0", dst.offset(off), 1);
            off += 1;
        }
    }

    /// Emits `__aun_start`: optional `#[pre_init]` hook (before SRAM code copy / `.bss` clear),
    /// burst `ldmia`/`stmia` SRAM code copy, burst `stmia` `.bss` zero-fill, RAM initializer copy,
    /// `r9 = frame_base`, and jump to `#[entry]` / `main` (#929).
    pub(super) fn emit_startup_entry(&mut self, any_sram_code: bool, has_sram_space: &[bool]) {
        let _ = writeln!(self.asm, "\n.align 4");
        let _ = writeln!(self.asm, "__aun_start:");

        // Optional XIP-resident `#[pre_init]` hook (e.g. PLL/clock bringup) runs before
        // SRAM code copy, `.bss` zero-fill, and `.data` copy (#929).
        if let Some(pid) = self.program.pre_init_fn.filter(|&id| {
            self.program
                .functions
                .get(id as usize)
                .is_some_and(|f| !f.blocks.is_empty())
        }) {
            self.emit_mov32("r9", self.layout.frame_base);
            self.emit_call_fn(CodeSpace::Xip, pid);
        }

        if any_sram_code {
            for image in &self.layout.overlays.images {
                self.emit_mov_sym("r1", &format!("{}_vma", image.name));
                self.emit_mov32("r0", 0);
                let _ = writeln!(self.asm, "    str r0, [r1, #0]");
            }
            for (idx, &active) in has_sram_space.iter().enumerate() {
                if !active {
                    continue;
                }
                let sym = if idx == 0 {
                    "__aun_sram_code".to_string()
                } else {
                    format!("__aun_sram_code_{idx}")
                };
                let copy_32 = self.fresh_lbl("sram_code_cp32");
                let copy_w = self.fresh_lbl("sram_code_cpw");
                let copy_dn = self.fresh_lbl("sram_code_dn");
                self.emit_mov_sym("r0", &format!("{sym}_lma"));
                self.emit_mov_sym("r1", &format!("{sym}_vma"));
                self.emit_mov_sym("r2", &format!("{sym}_end"));
                let _ = writeln!(self.asm, "    sub r12, r2, r1");
                let _ = writeln!(self.asm, "    cmp r12, #32");
                let _ = writeln!(self.asm, "    blo {copy_w}");
                let _ = writeln!(self.asm, "    sub r12, r2, #31");
                let _ = writeln!(self.asm, "{copy_32}:");
                let _ = writeln!(self.asm, "    ldmia r0!, {{r3-r10}}");
                let _ = writeln!(self.asm, "    stmia r1!, {{r3-r10}}");
                let _ = writeln!(self.asm, "    cmp r1, r12");
                let _ = writeln!(self.asm, "    blo {copy_32}");
                let _ = writeln!(self.asm, "{copy_w}:");
                let _ = writeln!(self.asm, "    cmp r1, r2");
                let _ = writeln!(self.asm, "    bhs {copy_dn}");
                let _ = writeln!(self.asm, "    ldr r3, [r0, #0]");
                let _ = writeln!(self.asm, "    str r3, [r1, #0]");
                let _ = writeln!(self.asm, "    add r0, r0, #4");
                let _ = writeln!(self.asm, "    add r1, r1, #4");
                let _ = writeln!(self.asm, "    b {copy_w}");
                let _ = writeln!(self.asm, "{copy_dn}:");
            }
            let _ = writeln!(self.asm, "    dsb");
            let _ = writeln!(self.asm, "    isb");
        }

        // Zero-fill `.bss` (all allocated non-fixed RAM globals) with 32-byte `stmia` bursts
        // before copying non-zero initializers (#929).
        if self.layout.ram_bss_end > self.layout.ram_start {
            let mut cur = self.layout.ram_start;
            let end = self.layout.ram_bss_end;
            self.emit_mov32("r0", cur);
            self.emit_mov32("r2", 0);
            while (cur & 3) != 0 && cur < end {
                let _ = writeln!(self.asm, "    strb r2, [r0, #0]");
                let _ = writeln!(self.asm, "    add r0, r0, #1");
                cur += 1;
            }
            let rem = end - cur;
            let bulk32_end = cur + (rem & !31);
            if bulk32_end > cur {
                for r in ["r3", "r4", "r5", "r6", "r7", "r8", "r9"] {
                    let _ = writeln!(self.asm, "    mov {r}, #0");
                }
                let bss_32 = self.fresh_lbl("bss_zero_32");
                self.emit_mov32("r1", bulk32_end);
                let _ = writeln!(self.asm, "{bss_32}:");
                let _ = writeln!(self.asm, "    stmia r0!, {{r2-r9}}");
                let _ = writeln!(self.asm, "    cmp r0, r1");
                let _ = writeln!(self.asm, "    blo {bss_32}");
                cur = bulk32_end;
            }
            let words_rem = (end - cur) / 4;
            for _ in 0..words_rem {
                let _ = writeln!(self.asm, "    str r2, [r0, #0]");
                let _ = writeln!(self.asm, "    add r0, r0, #4");
                cur += 4;
            }
            for k in 0..(end - cur) {
                let _ = writeln!(self.asm, "    strb r2, [r0, #{k}]");
            }
        }

        // Copy non-zero RAM global initializers from Flash to SRAM (using `ldmia`/`stmia`
        // when both LMA `.align 4` and VMA are 4-byte aligned, #929).
        for (idx, (ram_addr, bytes)) in self.layout.ram_inits.clone().iter().enumerate() {
            let len = bytes.len() as u32;
            if len == 0 {
                continue;
            }
            self.emit_mov_sym("r0", &format!("__aun_init_{idx}"));
            self.emit_mov32("r1", *ram_addr);
            if (*ram_addr & 3) == 0 && len >= 4 {
                let bulk32 = len & !31;
                let words = (len - bulk32) / 4;
                let tail = len & 3;
                if bulk32 > 0 {
                    let lp32 = self.fresh_lbl("ram_init_32");
                    self.emit_mov32("r2", *ram_addr + bulk32);
                    let _ = writeln!(self.asm, "{lp32}:");
                    let _ = writeln!(self.asm, "    ldmia r0!, {{r3-r10}}");
                    let _ = writeln!(self.asm, "    stmia r1!, {{r3-r10}}");
                    let _ = writeln!(self.asm, "    cmp r1, r2");
                    let _ = writeln!(self.asm, "    blo {lp32}");
                }
                if words > 0 {
                    let lpw = self.fresh_lbl("ram_init_w");
                    self.emit_mov32("r2", *ram_addr + bulk32 + words * 4);
                    let _ = writeln!(self.asm, "{lpw}:");
                    let _ = writeln!(self.asm, "    ldr r3, [r0, #0]");
                    let _ = writeln!(self.asm, "    str r3, [r1, #0]");
                    let _ = writeln!(self.asm, "    add r0, r0, #4");
                    let _ = writeln!(self.asm, "    add r1, r1, #4");
                    let _ = writeln!(self.asm, "    cmp r1, r2");
                    let _ = writeln!(self.asm, "    blo {lpw}");
                }
                for k in 0..tail {
                    let _ = writeln!(self.asm, "    ldrb r3, [r0, #{k}]");
                    let _ = writeln!(self.asm, "    strb r3, [r1, #{k}]");
                }
            } else {
                let lp = self.fresh_lbl("ram_init_lp");
                let dn = self.fresh_lbl("ram_init_dn");
                self.emit_mov32("r2", len);
                let _ = writeln!(self.asm, "{lp}:");
                let _ = writeln!(self.asm, "    cmp r2, #0");
                let _ = writeln!(self.asm, "    beq {dn}");
                let _ = writeln!(self.asm, "    ldrb r3, [r0, #0]");
                let _ = writeln!(self.asm, "    strb r3, [r1, #0]");
                let _ = writeln!(self.asm, "    add r0, r0, #1");
                let _ = writeln!(self.asm, "    add r1, r1, #1");
                let _ = writeln!(self.asm, "    sub r2, r2, #1");
                let _ = writeln!(self.asm, "    b {lp}");
                let _ = writeln!(self.asm, "{dn}:");
            }
        }

        // Pin `r9` to the Uchiguri static state-frame base address.
        self.emit_mov32("r9", self.layout.frame_base);

        let entry_id = self
            .program
            .entry_fn
            .filter(|&id| {
                self.program
                    .functions
                    .get(id as usize)
                    .is_some_and(|f| !f.blocks.is_empty())
            })
            .or_else(|| {
                self.program
                    .functions
                    .iter()
                    .find(|f| f.name == "main" && !f.is_test && !f.blocks.is_empty())
                    .map(|f| f.id)
            });
        if let Some(eid) = entry_id {
            self.emit_call_fn(CodeSpace::Xip, eid);
        }

        let _ = writeln!(self.asm, "__aun_halt:");
        let _ = writeln!(self.asm, "    b __aun_halt");
        let _ = writeln!(self.asm, "__aun_default_isr:");
        let _ = writeln!(self.asm, "    bx lr");
    }
}
