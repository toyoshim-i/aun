//! Target image converters from [`LinkedImage`] (flat `.bin`, Intel HEX `.ihx`,
//! iNES / NES 2.0 `.nes`, and `.sym`).

use crate::obj::{LinkedImage, SectionKind};
use std::fmt::Write;

/// Produces a contiguous flat binary starting at `origin`, filling gaps with `fill`.
/// Only non-overlay `ProgBits` sections at `lma >= origin` are included.
pub fn to_flat_bin(img: &LinkedImage, origin: u32, fill: u8) -> Vec<u8> {
    let mut max_end = origin;
    for sec in &img.sections {
        if sec.kind == SectionKind::ProgBits && sec.overlay.is_none() && !sec.data.is_empty() {
            let end = sec.lma + sec.data.len() as u32;
            if sec.lma >= origin && end > max_end {
                max_end = end;
            }
        }
    }
    let mut out = vec![fill; (max_end - origin) as usize];
    for sec in &img.sections {
        if sec.kind == SectionKind::ProgBits
            && sec.overlay.is_none()
            && !sec.data.is_empty()
            && sec.lma >= origin
        {
            let start = (sec.lma - origin) as usize;
            out[start..start + sec.data.len()].copy_from_slice(&sec.data);
        }
    }
    out
}

/// Formats all non-overlay `ProgBits` sections as standard Intel HEX (`.ihx`).
pub fn to_intel_hex(img: &LinkedImage) -> String {
    let mut out = String::new();
    let mut sections: Vec<_> = img
        .sections
        .iter()
        .filter(|s| s.kind == SectionKind::ProgBits && s.overlay.is_none() && !s.data.is_empty())
        .collect();
    sections.sort_by_key(|s| s.lma);

    for sec in sections {
        let mut off = 0usize;
        while off < sec.data.len() {
            let chunk_len = (sec.data.len() - off).min(16);
            let addr = (sec.lma as usize + off) as u16;
            let hi = (addr >> 8) as u8;
            let lo = (addr & 0xFF) as u8;
            let mut sum: u8 = (chunk_len as u8).wrapping_add(hi).wrapping_add(lo);
            let _ = write!(out, ":{chunk_len:02X}{addr:04X}00");
            for &b in &sec.data[off..off + chunk_len] {
                sum = sum.wrapping_add(b);
                let _ = write!(out, "{b:02X}");
            }
            let cksum = (!sum).wrapping_add(1);
            let _ = writeln!(out, "{cksum:02X}");
            off += chunk_len;
        }
    }
    out.push_str(":00000001FF\n");
    out
}

/// Nametable mirroring mode for iNES / NES 2.0 headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NesMirroring {
    Horizontal,
    Vertical,
    FourScreen,
}

/// Configuration for [`to_nes_rom`].
#[derive(Debug, Clone)]
pub struct NesHeaderConfig {
    /// iNES / NES 2.0 mapper number (e.g. 0 = NROM, 1 = MMC1, 2 = UxROM, 4 = MMC3).
    pub mapper: u16,
    /// Number of 16 KB PRG-ROM banks (e.g. 1 = 16 KB, 2 = 32 KB).
    pub prg_rom_16k_banks: u16,
    /// Number of 8 KB CHR-ROM banks (0 = CHR-RAM, 1 = 8 KB CHR-ROM).
    pub chr_rom_8k_banks: u16,
    pub mirroring: NesMirroring,
    pub battery: bool,
    /// Emit NES 2.0 header bits when true, classic iNES 1.0 when false.
    pub nes2: bool,
    /// Base LMA of PRG-ROM in `LinkedImage` (e.g. `0x8000` for 32 KB NROM, `0xC000` for 16 KB NROM).
    pub prg_base_lma: u32,
}

impl NesHeaderConfig {
    pub fn nrom_32k(chr_8k_banks: u16) -> Self {
        Self {
            mapper: 0,
            prg_rom_16k_banks: 2,
            chr_rom_8k_banks: chr_8k_banks,
            mirroring: NesMirroring::Horizontal,
            battery: false,
            nes2: false,
            prg_base_lma: 0x8000,
        }
    }

    pub fn nrom_16k(chr_8k_banks: u16) -> Self {
        Self {
            mapper: 0,
            prg_rom_16k_banks: 1,
            chr_rom_8k_banks: chr_8k_banks,
            mirroring: NesMirroring::Horizontal,
            battery: false,
            nes2: false,
            prg_base_lma: 0xC000,
        }
    }
}

/// Packages a [`LinkedImage`] into an iNES / NES 2.0 `.nes` ROM image.
///
/// Sections with `space == Some("ChrRom")` or name `".chr"` are placed into the CHR-ROM
/// area; all other `ProgBits` sections with `lma >= cfg.prg_base_lma` are placed into
/// PRG-ROM at offset `lma - cfg.prg_base_lma`.
pub fn to_nes_rom(img: &LinkedImage, cfg: &NesHeaderConfig) -> Result<Vec<u8>, String> {
    if cfg.prg_rom_16k_banks == 0 {
        return Err("NES ROM requires at least 1 PRG-ROM 16KB bank".to_string());
    }
    let prg_size = (cfg.prg_rom_16k_banks as usize) * 16384;
    let chr_size = (cfg.chr_rom_8k_banks as usize) * 8192;

    let mut header = [0u8; 16];
    header[0..4].copy_from_slice(b"NES\x1A");
    header[4] = (cfg.prg_rom_16k_banks & 0xFF) as u8;
    header[5] = (cfg.chr_rom_8k_banks & 0xFF) as u8;

    let mut flags6 = ((cfg.mapper & 0x0F) as u8) << 4;
    match cfg.mirroring {
        NesMirroring::Horizontal => {}
        NesMirroring::Vertical => flags6 |= 0x01,
        NesMirroring::FourScreen => flags6 |= 0x08,
    }
    if cfg.battery {
        flags6 |= 0x02;
    }
    header[6] = flags6;

    let mut flags7 = (cfg.mapper & 0xF0) as u8;
    if cfg.nes2 {
        flags7 |= 0x08; // NES 2.0 identifier (bits 3..2 == 10)
        header[8] = ((cfg.mapper >> 8) & 0x0F) as u8;
        header[9] = (((cfg.chr_rom_8k_banks >> 8) & 0x0F) as u8) << 4
            | ((cfg.prg_rom_16k_banks >> 8) & 0x0F) as u8;
    }
    header[7] = flags7;

    let mut prg = vec![0xFFu8; prg_size];
    let mut chr = vec![0x00u8; chr_size];

    for sec in &img.sections {
        if sec.kind != SectionKind::ProgBits || sec.data.is_empty() {
            continue;
        }
        let is_chr = sec.space.as_deref() == Some("ChrRom") || sec.name == ".chr";
        if is_chr {
            if chr_size == 0 {
                return Err(format!(
                    "section `{}` targets ChrRom, but chr_rom_8k_banks == 0",
                    sec.name
                ));
            }
            let start = sec.lma as usize;
            if start + sec.data.len() > chr_size {
                return Err(format!(
                    "CHR section `{}` (0x{start:X}..0x{:X}) exceeds CHR-ROM size ({chr_size} bytes)",
                    sec.name,
                    start + sec.data.len()
                ));
            }
            chr[start..start + sec.data.len()].copy_from_slice(&sec.data);
        } else {
            if sec.lma < cfg.prg_base_lma {
                return Err(format!(
                    "PRG section `{}` at LMA 0x{:04X} is below prg_base_lma 0x{:04X}",
                    sec.name, sec.lma, cfg.prg_base_lma
                ));
            }
            let start = (sec.lma - cfg.prg_base_lma) as usize;
            if start + sec.data.len() > prg_size {
                return Err(format!(
                    "PRG section `{}` (offset 0x{start:X}..0x{:X}) exceeds PRG-ROM size ({prg_size} bytes)",
                    sec.name,
                    start + sec.data.len()
                ));
            }
            prg[start..start + sec.data.len()].copy_from_slice(&sec.data);
        }
    }

    let mut rom = Vec::with_capacity(16 + prg_size + chr_size);
    rom.extend_from_slice(&header);
    rom.extend_from_slice(&prg);
    rom.extend_from_slice(&chr);
    Ok(rom)
}

/// Formats a sorted symbol table (`.sym`) from a [`LinkedImage`].
pub fn to_sym_file(img: &LinkedImage) -> String {
    let mut syms: Vec<(&String, &u32)> = img.symbols.iter().collect();
    syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    let mut out = String::new();
    for (name, addr) in syms {
        let _ = writeln!(out, "{addr:04X} {name}");
    }
    out
}
