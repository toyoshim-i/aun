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

    let mut cur_hi: Option<u16> = None;
    for sec in sections {
        let mut off = 0usize;
        while off < sec.data.len() {
            let abs = (sec.lma as u64) + (off as u64);
            let hi16 = ((abs >> 16) & 0xFFFF) as u16;
            let lo16 = (abs & 0xFFFF) as u16;
            if (hi16 != 0 || cur_hi.is_some()) && cur_hi != Some(hi16) {
                let h_hi = (hi16 >> 8) as u8;
                let h_lo = (hi16 & 0xFF) as u8;
                let sum = 0x02u8
                    .wrapping_add(0x04)
                    .wrapping_add(h_hi)
                    .wrapping_add(h_lo);
                let cksum = (!sum).wrapping_add(1);
                let _ = writeln!(out, ":02000004{hi16:04X}{cksum:02X}");
                cur_hi = Some(hi16);
            }
            let rem_in_seg = 0x10000usize - (lo16 as usize);
            let chunk_len = (sec.data.len() - off).min(16).min(rem_in_seg);
            let hi = (lo16 >> 8) as u8;
            let lo = (lo16 & 0xFF) as u8;
            let mut sum: u8 = (chunk_len as u8).wrapping_add(hi).wrapping_add(lo);
            let _ = write!(out, ":{chunk_len:02X}{lo16:04X}00");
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

/// Configuration for headerless Super Famicom / SNES LoROM (`.sfc`) packaging.
#[derive(Debug, Clone)]
pub struct SfcHeaderConfig {
    /// Up to 21-character ASCII internal ROM title (padded with spaces).
    pub title: String,
    /// Total ROM size in KiB (power of two, >= 32; e.g. 32, 64, 128, 256).
    pub rom_size_kb: u32,
    /// Map mode byte at `$FFD5` (`0x20` = LoROM SlowROM, `0x30` = LoROM FastROM).
    pub map_mode: u8,
    /// Cartridge hardware type at `$FFD6` (`0x00` = ROM only).
    pub rom_type: u8,
    /// Region code at `$FFD9` (`0x00` = Japan, `0x01` = North America).
    pub region: u8,
    /// Base LMA of LoROM bank 0 (default `0x8000`).
    pub rom_base_lma: u32,
}

impl SfcHeaderConfig {
    pub fn lorom_32k(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            rom_size_kb: 32,
            map_mode: 0x20,
            rom_type: 0x00,
            region: 0x00,
            rom_base_lma: 0x8000,
        }
    }
}

/// Packages a [`LinkedImage`] into a headerless Super Famicom / SNES LoROM `.sfc` image,
/// populating the internal header at `$FFC0..=$FFDF` (file offset `0x7FC0..=0x7FDF`) and
/// computing the 16-bit ROM checksum and complement at `$FFDC..=$FFDF`.
pub fn to_sfc_rom(img: &LinkedImage, cfg: &SfcHeaderConfig) -> Result<Vec<u8>, String> {
    if cfg.rom_size_kb < 32 || !cfg.rom_size_kb.is_power_of_two() {
        return Err(format!(
            "SFC LoROM size must be a power-of-two >= 32 KiB (got {} KiB)",
            cfg.rom_size_kb
        ));
    }
    let rom_size = (cfg.rom_size_kb as usize) * 1024;
    let mut rom = vec![0x00u8; rom_size];

    for sec in &img.sections {
        if sec.kind != SectionKind::ProgBits || sec.data.is_empty() {
            continue;
        }
        if sec.lma < cfg.rom_base_lma {
            return Err(format!(
                "SFC ROM section `{}` at LMA 0x{:04X} is below rom_base_lma 0x{:04X}",
                sec.name, sec.lma, cfg.rom_base_lma
            ));
        }
        let start = (sec.lma - cfg.rom_base_lma) as usize;
        if start + sec.data.len() > rom_size {
            return Err(format!(
                "SFC ROM section `{}` (0x{start:X}..0x{:X}) exceeds ROM size ({rom_size} bytes)",
                sec.name,
                start + sec.data.len()
            ));
        }
        rom[start..start + sec.data.len()].copy_from_slice(&sec.data);
    }

    // Internal SNES LoROM header at file offset 0x7FC0..=0x7FDF ($FFC0..=$FFDF).
    let hdr = 0x7FC0usize;
    let title_bytes = cfg.title.as_bytes();
    for i in 0..21 {
        rom[hdr + i] = title_bytes.get(i).copied().unwrap_or(b' ');
    }
    rom[hdr + 21] = cfg.map_mode;
    rom[hdr + 22] = cfg.rom_type;
    rom[hdr + 23] = cfg.rom_size_kb.trailing_zeros() as u8; // log2(KB): 32KB -> 5, 64KB -> 6
    rom[hdr + 24] = 0x00; // SRAM size = 0
    rom[hdr + 25] = cfg.region;
    rom[hdr + 26] = 0x00; // developer ID
    rom[hdr + 27] = 0x00; // version

    // Pre-fill checksum & complement bytes so (complement + checksum) contributes 0x01FE.
    rom[hdr + 28] = 0xFF;
    rom[hdr + 29] = 0xFF;
    rom[hdr + 30] = 0x00;
    rom[hdr + 31] = 0x00;

    let mut sum: u16 = 0;
    for &b in &rom {
        sum = sum.wrapping_add(b as u16);
    }
    let comp = sum ^ 0xFFFF;
    rom[hdr + 28] = (comp & 0xFF) as u8;
    rom[hdr + 29] = (comp >> 8) as u8;
    rom[hdr + 30] = (sum & 0xFF) as u8;
    rom[hdr + 31] = (sum >> 8) as u8;

    Ok(rom)
}

/// Configuration for `.spc` (SNES-SPC700 Sound File Data v0.30) packaging.
#[derive(Debug, Clone)]
pub struct SpcHeaderConfig {
    pub title: String,
    pub game: String,
    pub artist: String,
    pub entry_pc: u16,
}

impl SpcHeaderConfig {
    pub fn new(title: impl Into<String>, entry_pc: u16) -> Self {
        Self {
            title: title.into(),
            game: "Aun SPC700".to_string(),
            artist: "Aun".to_string(),
            entry_pc,
        }
    }
}

/// Packages a [`LinkedImage`] into a standard 66,048-byte `.spc` audio file
/// (`SNES-SPC700 Sound File Data v0.30`): 256-byte header + 64 KiB ARAM + 128-byte DSP + 128-byte extra.
pub fn to_spc_file(img: &LinkedImage, cfg: &SpcHeaderConfig) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; 256 + 65536 + 128 + 128];
    out[0..33].copy_from_slice(b"SNES-SPC700 Sound File Data v0.30");
    out[33] = 26;
    out[34] = 26;
    out[35] = 26; // ID666 tag present
    out[36] = 30; // Version minor = 30

    let pc = img.entry.unwrap_or(cfg.entry_pc as u32) as u16;
    out[37] = (pc & 0xFF) as u8;
    out[38] = (pc >> 8) as u8;
    out[39] = 0x00; // A
    out[40] = 0x00; // X
    out[41] = 0x00; // Y
    out[42] = 0x02; // PSW (Z=1, P=0)
    out[43] = 0xEF; // SP

    // ID666 text fields (song title @ 0x2E, game title @ 0x4E, artist @ 0xB1)
    for (dst_off, text, max_len) in [
        (0x2Eusize, cfg.title.as_str(), 32usize),
        (0x4Eusize, cfg.game.as_str(), 32usize),
        (0xB1usize, cfg.artist.as_str(), 32usize),
    ] {
        let bytes = text.as_bytes();
        let n = bytes.len().min(max_len);
        out[dst_off..dst_off + n].copy_from_slice(&bytes[..n]);
    }
    // Play length: "180" seconds @ 0xA9, fade: "5000" ms @ 0xAC
    out[0xA9..0xAC].copy_from_slice(b"180");
    out[0xAC..0xB0].copy_from_slice(b"5000");

    // Initialize S-SMP hardware registers in the 64 KiB RAM image:
    // $00F0 (TEST) power-on default is 0x0A (RAM writes enabled + timers enabled).
    // Strict SPC players load $00F0 from the RAM dump; leaving it 0x00 disables
    // all RAM writes and timers!
    out[256 + 0x00F0] = 0x0A;
    // Initialize S-DSP FLG ($6C) in the 128-byte DSP register dump to 0x60
    // (mute + echo buffer writes disabled) so S-DSP cannot clobber $0000 Direct
    // Page before user code configures ESA/EDL/FLG.
    out[256 + 65536 + 0x6C] = 0x60;

    // Populate 64 KiB ARAM at offset 256..256+65536.
    for sec in &img.sections {
        if sec.kind != SectionKind::ProgBits || sec.data.is_empty() {
            continue;
        }
        let start = sec.lma as usize;
        if start + sec.data.len() > 65536 {
            return Err(format!(
                "SPC700 section `{}` (0x{start:04X}..0x{:04X}) exceeds 64 KiB ARAM",
                sec.name,
                start + sec.data.len()
            ));
        }
        out[256 + start..256 + start + sec.data.len()].copy_from_slice(&sec.data);
    }

    Ok(out)
}

/// Configuration for headerless PC Engine / TurboGrafx-16 HuCard (`.pce`) packaging.
#[derive(Debug, Clone)]
pub struct PceHeaderConfig {
    /// Total HuCard ROM size in KiB (multiple of 8, default 32).
    pub rom_size_kb: u16,
}

impl Default for PceHeaderConfig {
    fn default() -> Self {
        Self { rom_size_kb: 32 }
    }
}

/// Packages a [`LinkedImage`] into a headerless PC Engine HuCard `.pce` ROM.
///
/// On HuC6280 reset, MPR7 (`$E000..=$FFFF`) maps to ROM bank `$00` (file offset `0x0000..0x1FFF`).
/// The boot trampoline maps MPR4..6 (`$8000..=$DFFF`) to ROM banks `$01..=$03`, so logical addresses
/// map into the 32 KiB HuCard image as:
/// - `$E000..=$FFFF` -> bank 0 (`0x0000..0x1FFF`)
/// - `$8000..=$9FFF` -> bank 1 (`0x2000..0x3FFF`)
/// - `$A000..=$BFFF` -> bank 2 (`0x4000..0x5FFF`)
/// - `$C000..=$DFFF` -> bank 3 (`0x6000..0x7FFF`)
pub fn to_pce_rom(img: &LinkedImage, cfg: &PceHeaderConfig) -> Result<Vec<u8>, String> {
    if cfg.rom_size_kb < 8 || !cfg.rom_size_kb.is_multiple_of(8) {
        return Err(format!(
            "PCE HuCard size must be a multiple of 8 KiB (got {} KiB)",
            cfg.rom_size_kb
        ));
    }
    let rom_size = (cfg.rom_size_kb as usize) * 1024;
    let mut rom = vec![0xFFu8; rom_size];

    for sec in &img.sections {
        if sec.kind != SectionKind::ProgBits || sec.data.is_empty() {
            continue;
        }
        for (i, &b) in sec.data.iter().enumerate() {
            let addr = sec.lma as usize + i;
            if !(0x8000..=0xFFFF).contains(&addr) {
                return Err(format!(
                    "PCE ROM section `{}` byte at 0x{addr:04X} is outside $8000..=$FFFF",
                    sec.name
                ));
            }
            let file_off = if addr >= 0xE000 {
                addr - 0xE000
            } else {
                0x2000 + (addr - 0x8000)
            };
            if file_off >= rom_size {
                return Err(format!(
                    "PCE ROM section `{}` offset 0x{file_off:X} exceeds ROM size ({rom_size} bytes)",
                    sec.name
                ));
            }
            rom[file_off] = b;
        }
    }

    Ok(rom)
}

/// Configuration for Sega Mega Drive / Genesis (`.md`) ROM packaging.
#[derive(Debug, Clone)]
pub struct MdHeaderConfig {
    pub title: String,
    pub product_code: String,
    pub regions: String,
}

impl MdHeaderConfig {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            product_code: "GM 00000000-00".to_string(),
            regions: "JUE".to_string(),
        }
    }
}

/// Packages a [`LinkedImage`] into a Sega Mega Drive / Genesis `.md` ROM image:
/// - Places all ProgBits sections starting at `$000000` (68000 vector table at `$000000..$0000FF`,
///   code/data at `$000200..`).
/// - Populates the standard SEGA ROM header at `$000100..=$0001FF`.
/// - Pads ROM size to a 64 KiB boundary (minimum 64 KiB) and writes the big-endian
///   16-bit ROM checksum over `$000200..EOF` at `$00018E..=$00018F`.
pub fn to_md_rom(img: &LinkedImage, cfg: &MdHeaderConfig) -> Result<Vec<u8>, String> {
    let mut max_end: usize = 0x10000; // minimum 64 KiB
    for sec in &img.sections {
        if sec.kind == SectionKind::ProgBits && !sec.data.is_empty() {
            let end = sec.lma as usize + sec.data.len();
            if end > max_end {
                max_end = end;
            }
        }
    }
    let rom_size = (max_end + 0xFFFF) & !0xFFFF;
    let mut rom = vec![0x00u8; rom_size];

    for sec in &img.sections {
        if sec.kind != SectionKind::ProgBits || sec.data.is_empty() {
            continue;
        }
        let start = sec.lma as usize;
        rom[start..start + sec.data.len()].copy_from_slice(&sec.data);
    }

    // Populate SEGA Mega Drive header at $000100..=$0001FF.
    let write_padded = |buf: &mut [u8], off: usize, len: usize, text: &str| {
        let bytes = text.as_bytes();
        for i in 0..len {
            buf[off + i] = bytes.get(i).copied().unwrap_or(b' ');
        }
    };
    write_padded(&mut rom, 0x100, 16, "SEGA MEGA DRIVE ");
    write_padded(&mut rom, 0x110, 16, "(C)AUN  2026.DEC");
    write_padded(&mut rom, 0x120, 48, &cfg.title);
    write_padded(&mut rom, 0x150, 48, &cfg.title);
    write_padded(&mut rom, 0x180, 14, &cfg.product_code);
    write_padded(&mut rom, 0x190, 16, "J               ");
    // ROM start ($00000000) and ROM end (rom_size - 1), big-endian u32.
    let rom_end = (rom_size - 1) as u32;
    rom[0x1A0..0x1A4].copy_from_slice(&0u32.to_be_bytes());
    rom[0x1A4..0x1A8].copy_from_slice(&rom_end.to_be_bytes());
    // RAM start ($00FF0000) and RAM end ($00FFFFFF), big-endian u32.
    rom[0x1A8..0x1AC].copy_from_slice(&0x00FF_0000u32.to_be_bytes());
    rom[0x1AC..0x1B0].copy_from_slice(&0x00FF_FFFFu32.to_be_bytes());
    write_padded(&mut rom, 0x1B0, 12, "");
    write_padded(&mut rom, 0x1BC, 12, "");
    write_padded(&mut rom, 0x1C8, 40, "BUILT WITH AUN M68K");
    write_padded(&mut rom, 0x1F0, 16, &cfg.regions);

    // Big-endian 16-bit word sum over $000200..EOF -> $00018E..=$00018F.
    let mut sum: u16 = 0;
    let mut i = 0x200usize;
    while i + 1 < rom.len() {
        let w = u16::from_be_bytes([rom[i], rom[i + 1]]);
        sum = sum.wrapping_add(w);
        i += 2;
    }
    rom[0x18E..0x190].copy_from_slice(&sum.to_be_bytes());

    Ok(rom)
}

/// Input segments and 32-bit relocation offsets for Sharp X68000 / Human68k `.X` packaging.
#[derive(Debug, Clone, Copy)]
pub struct X68kExecInput<'a> {
    /// Link base address (typically `0x0000_0000` for relocatable `.X` executables).
    pub base_addr: u32,
    /// Execution entry address relative to `base_addr` (typically `0x0000_0000`).
    pub entry_addr: u32,
    /// `.text` segment bytes (must be even-aligned when `data` is non-empty).
    pub text: &'a [u8],
    /// `.data` segment bytes (loaded immediately after `.text`).
    pub data: &'a [u8],
    /// `.bss` size in bytes (allocated and zeroed by Human68k; not stored in the `.X` file).
    pub bss_size: u32,
    /// Byte offsets within `.text` + `.data` of 32-bit big-endian relocatable addresses.
    pub reloc_offsets: &'a [u32],
}

/// Packages relocatable M68k `.text`, `.data`, `.bss` size, and 32-bit relocation offsets
/// into a standard Sharp X68000 Human68k `.X` (`HU`) executable:
/// - 64-byte (`0x40`) big-endian `HU` header (`0x4855`, `base_addr`, `entry_addr`,
///   `text_size`, `data_size`, `bss_size`, `reloc_size`, `sym_size = 0`).
/// - Contiguous `.text` + `.data` payload (`.bss` is NOT stored in the file).
/// - Human68k delta-encoded relocation table:
///   - 16-bit even delta (`0x0000..=0xFFFE`) for 32-bit relocations within 64 KiB.
///   - `0x0001` escape word followed by a 32-bit big-endian even delta for larger gaps.
pub fn to_x68k_x(input: &X68kExecInput<'_>) -> Result<Vec<u8>, String> {
    if !input.data.is_empty() && (input.text.len() & 1) != 0 {
        return Err(format!(
            "Human68k .X `.text` size ({}) must be even when `.data` is non-empty",
            input.text.len()
        ));
    }
    let text_len = (input.text.len() + 1) & !1;
    let data_len = (input.data.len() + 1) & !1;
    let bss_len = input
        .bss_size
        .checked_add(1)
        .map(|v| v & !1)
        .ok_or_else(|| "Human68k .X `.bss` size overflow".to_string())?;
    let image_len = text_len
        .checked_add(data_len)
        .ok_or_else(|| "Human68k .X image size overflow".to_string())?;
    let image_len_u32 = u32::try_from(image_len)
        .map_err(|_| "Human68k .X image exceeds 32-bit size".to_string())?;

    let mut offsets: Vec<u32> = input.reloc_offsets.to_vec();
    offsets.sort_unstable();
    let mut reloc_bytes = Vec::with_capacity(offsets.len() * 2);
    let mut cur: u32 = 0;
    for (idx, &off) in offsets.iter().enumerate() {
        if (off & 1) != 0 {
            return Err(format!(
                "Human68k .X 32-bit relocation at odd offset 0x{off:08X} is invalid on 68000"
            ));
        }
        if off.checked_add(4).is_none_or(|end| end > image_len_u32) {
            return Err(format!(
                "Human68k .X relocation offset 0x{off:08X} out of bounds (image size 0x{image_len_u32:08X})"
            ));
        }
        if idx > 0 && off == cur {
            return Err(format!(
                "Human68k .X duplicate relocation entry at offset 0x{off:08X}"
            ));
        }
        let delta = off - cur;
        if delta <= 0xFFFE {
            reloc_bytes.extend_from_slice(&(delta as u16).to_be_bytes());
        } else {
            reloc_bytes.extend_from_slice(&0x0001u16.to_be_bytes());
            reloc_bytes.extend_from_slice(&delta.to_be_bytes());
        }
        cur = off;
    }

    let text_size_u32 = u32::try_from(text_len)
        .map_err(|_| "Human68k .X `.text` exceeds 32-bit size".to_string())?;
    let data_size_u32 = u32::try_from(data_len)
        .map_err(|_| "Human68k .X `.data` exceeds 32-bit size".to_string())?;
    let reloc_size_u32 = u32::try_from(reloc_bytes.len())
        .map_err(|_| "Human68k .X relocation table exceeds 32-bit size".to_string())?;

    let mut header = [0u8; 64];
    header[0x00..0x02].copy_from_slice(b"HU");
    header[0x02] = 0x00; // reserved
    header[0x03] = 0x00; // load mode: normal
    header[0x04..0x08].copy_from_slice(&input.base_addr.to_be_bytes());
    header[0x08..0x0C].copy_from_slice(&input.entry_addr.to_be_bytes());
    header[0x0C..0x10].copy_from_slice(&text_size_u32.to_be_bytes());
    header[0x10..0x14].copy_from_slice(&data_size_u32.to_be_bytes());
    header[0x14..0x18].copy_from_slice(&bss_len.to_be_bytes());
    header[0x18..0x1C].copy_from_slice(&reloc_size_u32.to_be_bytes());
    // 0x1C..0x40: sym_size (0), SCD debug sizes (0), reserved (0), bind_list (0).

    let mut out = Vec::with_capacity(64 + text_len + data_len + reloc_bytes.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(input.text);
    if text_len > input.text.len() {
        out.push(0);
    }
    out.extend_from_slice(input.data);
    if data_len > input.data.len() {
        out.push(0);
    }
    out.extend_from_slice(&reloc_bytes);
    Ok(out)
}

/// Packages a [`LinkedImage`] into a headerless DOS `.COM` image loaded at `ORG 0x0100`
/// (Tiny model: `CS = DS = ES = SS`, maximum 65,280 bytes).
pub fn to_dos_com(img: &LinkedImage) -> Result<Vec<u8>, String> {
    let bin = to_flat_bin(img, 0x0100, 0x00);
    if bin.len() > 65280 {
        return Err(format!(
            "DOS .COM image ({} bytes) exceeds 65,280-byte Tiny model limit",
            bin.len()
        ));
    }
    Ok(bin)
}

/// Configuration for Microsoft UF2 (USB Flashing Format) firmware packaging.
#[derive(Debug, Clone, Copy)]
pub struct Uf2Config {
    /// Target UF2 family ID (e.g. `0xE48BFF59` for RP2350 ARM-S, `0xE48BFF56` for RP2040).
    pub family_id: u32,
}

impl Uf2Config {
    /// RP2350 (Raspberry Pi Pico 2) ARM Secure family ID (`0xE48BFF59`).
    pub const RP2350_ARM_S: Self = Self {
        family_id: 0xE48B_FF59,
    };

    /// RP2040 (Raspberry Pi Pico 1) family ID (`0xE48BFF56`).
    pub const RP2040: Self = Self {
        family_id: 0xE48B_FF56,
    };
}

/// Packages a [`LinkedImage`] into a standard 512-byte-block UF2 firmware image using each
/// `ProgBits` section's load address (`lma`) so XIP Flash images carrying SRAM-resident code
/// and data flash cleanly onto RP2350 / RP2040 bootloaders.
pub fn to_uf2(img: &LinkedImage, cfg: Uf2Config) -> Vec<u8> {
    const UF2_MAGIC0: u32 = 0x0A32_4655; // "UF2\n"
    const UF2_MAGIC1: u32 = 0x9E5D_5157;
    const UF2_MAGIC_END: u32 = 0x0AB1_6F30;
    const UF2_FLAG_FAMILY_ID_PRESENT: u32 = 0x0000_2000;
    const PAYLOAD_PER_BLOCK: usize = 256;

    // Collect contiguous 256-byte pages keyed by aligned LMA page address.
    let mut pages: std::collections::BTreeMap<u32, [u8; PAYLOAD_PER_BLOCK]> =
        std::collections::BTreeMap::new();
    for sec in &img.sections {
        if sec.kind != SectionKind::ProgBits || sec.data.is_empty() {
            continue;
        }
        for (i, &byte) in sec.data.iter().enumerate() {
            let addr = sec.lma.wrapping_add(i as u32);
            let page_base = addr & !(PAYLOAD_PER_BLOCK as u32 - 1);
            let off = (addr - page_base) as usize;
            pages.entry(page_base).or_insert([0u8; PAYLOAD_PER_BLOCK])[off] = byte;
        }
    }

    let num_blocks = pages.len() as u32;
    let mut out = Vec::with_capacity(pages.len() * 512);
    for (block_no, (page_base, payload)) in pages.into_iter().enumerate() {
        let mut blk = [0u8; 512];
        blk[0..4].copy_from_slice(&UF2_MAGIC0.to_le_bytes());
        blk[4..8].copy_from_slice(&UF2_MAGIC1.to_le_bytes());
        blk[8..12].copy_from_slice(&UF2_FLAG_FAMILY_ID_PRESENT.to_le_bytes());
        blk[12..16].copy_from_slice(&page_base.to_le_bytes());
        blk[16..20].copy_from_slice(&(PAYLOAD_PER_BLOCK as u32).to_le_bytes());
        blk[20..24].copy_from_slice(&(block_no as u32).to_le_bytes());
        blk[24..28].copy_from_slice(&num_blocks.to_le_bytes());
        blk[28..32].copy_from_slice(&cfg.family_id.to_le_bytes());
        blk[32..32 + PAYLOAD_PER_BLOCK].copy_from_slice(&payload);
        blk[508..512].copy_from_slice(&UF2_MAGIC_END.to_le_bytes());
        out.extend_from_slice(&blk);
    }
    out
}

/// Formats a sorted symbol table (`.sym`) from a [`LinkedImage`], using the target's
/// canonical hex address width from [`aun_ir::TargetArch::spec`].
pub fn to_sym_file(img: &LinkedImage) -> String {
    aun_ir::backend::format_plain_sym_table(
        img.symbols
            .iter()
            .map(|(name, &addr)| (name.as_str(), addr)),
        img.arch.spec().sym_addr_hex_width,
    )
}
