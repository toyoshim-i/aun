//! Addresses of globals and frame slots, relative to `a5` where its window reaches them.

use super::Codegen;
use super::regalloc::RematAddr;
use crate::layout::GlobalLoc;
use aun_ir::ValueId;
use std::fmt::Write;

/// How to form a static address.
enum StaticBase {
    /// `d16(a5)`.
    A5(i16),
    /// An immediate operand.
    Imm(String),
    /// A PC-relative label.
    Pc(String),
}

impl Codegen<'_> {
    /// Points `a5` 32 KiB past the start of its window: the end of `.data` and `.bss` in a `.X`
    /// file, main RAM otherwise.
    pub(super) fn emit_load_a5_base(&mut self) {
        if self.layout.x68k_exec {
            let off = 0x8000 - self.layout.a5_data_bytes();
            let _ = writeln!(self.asm, "    lea __aun_bss_base+${off:08X}, a5");
        } else {
            let base = self.layout.ram_start.wrapping_add(0x8000);
            let _ = writeln!(self.asm, "    lea ${base:08X}.L, a5");
        }
    }

    /// Displacement from `a5` to a RAM address, or to a `.bss` offset in a `.X` file.
    pub(super) fn bss_a5_disp(&self, addr: u32) -> Option<i16> {
        let rel = if self.layout.x68k_exec {
            addr.checked_add(self.layout.a5_data_bytes())?
        } else {
            addr.checked_sub(self.layout.ram_start)?
        };
        (rel < 0x1_0000).then(|| (rel as i32 - 0x8000) as i16)
    }

    pub(super) fn global_a5_disp(&self, global: u32) -> Option<i16> {
        match self.layout.global_locs[&(global as usize)] {
            GlobalLoc::Bss(off) => self.bss_a5_disp(off),
            GlobalLoc::Data(off) => {
                let skipped = self.layout.data_bytes.len() as u32 - self.layout.a5_data_bytes();
                let rel = off.checked_sub(skipped)?;
                Some((rel as i32 - 0x8000) as i16)
            }
            GlobalLoc::Ram(addr) if !self.layout.x68k_exec => self.bss_a5_disp(addr),
            GlobalLoc::Ram(_) | GlobalLoc::Rom(_) => None,
        }
    }

    fn static_base(&self, fid: u32, addr: RematAddr) -> StaticBase {
        let (disp, imm) = match addr {
            RematAddr::Global(global) => {
                let imm = match self.layout.global_locs[&(global as usize)] {
                    GlobalLoc::Rom(gid) => return StaticBase::Pc(format!("__aun_rom_g{gid}(pc)")),
                    GlobalLoc::Ram(a) => format!("#${a:08X}"),
                    GlobalLoc::Data(0) => "#__aun_data_base".to_string(),
                    GlobalLoc::Data(off) => format!("#__aun_data_base+${off:08X}"),
                    GlobalLoc::Bss(off) => self.fmt_bss_imm(off),
                };
                (self.global_a5_disp(global), imm)
            }
            RematAddr::Local(slot) => {
                let off = self.slot_addr(fid, slot);
                (self.bss_a5_disp(off), self.fmt_bss_imm(off))
            }
        };
        disp.map_or(StaticBase::Imm(imm), StaticBase::A5)
    }

    /// Materializes `addr` into `An` or `Dn`; the latter may clobber `a0`.
    pub(super) fn emit_remat_addr(&mut self, reg: &str, fid: u32, addr: RematAddr) {
        let is_a = reg.starts_with('a') || reg.starts_with('A');
        let mov = if is_a { "movea.l" } else { "move.l" };
        let ea = match self.static_base(fid, addr) {
            StaticBase::A5(0) => {
                let _ = writeln!(self.asm, "    {mov} a5, {reg}");
                return;
            }
            StaticBase::Imm(imm) => {
                if !is_a && let Some(v) = imm.strip_prefix("#$") {
                    let v = u32::from_str_radix(v, 16).expect("hexadecimal address");
                    self.emit_load_imm32(reg, v);
                } else {
                    let _ = writeln!(self.asm, "    {mov} {imm}, {reg}");
                }
                return;
            }
            StaticBase::A5(disp) => format!("{disp}(a5)"),
            StaticBase::Pc(ea) => ea,
        };
        if is_a {
            let _ = writeln!(self.asm, "    lea {ea}, {reg}");
        } else {
            let _ = writeln!(self.asm, "    lea {ea}, a0\n    move.l a0, {reg}");
        }
    }

    /// Lowers `AddrGlobal`/`AddrLocal`, unless uses of `dst` rematerialize it.
    pub(super) fn emit_static_addr(&mut self, fid: u32, dst: ValueId, addr: RematAddr) {
        if let Some(reg) = self.dst_reg(dst) {
            self.emit_remat_addr(reg, fid, addr);
            return;
        }
        if self.fn_remat_addrs.contains_key(&dst) {
            return;
        }
        let d_ea = self.fmt_bss_ea(self.val_addr(fid, dst));
        let src = match self.static_base(fid, addr) {
            StaticBase::A5(0) => "a5".to_string(),
            StaticBase::Imm(imm) => imm,
            StaticBase::A5(disp) => {
                let _ = writeln!(self.asm, "    lea {disp}(a5), a0");
                "a0".to_string()
            }
            StaticBase::Pc(ea) => {
                let _ = writeln!(self.asm, "    lea {ea}, a0");
                "a0".to_string()
            }
        };
        let _ = writeln!(self.asm, "    move.l {src}, {d_ea}");
    }
}
