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
}
