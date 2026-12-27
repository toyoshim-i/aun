//! ISA-agnostic relocatable object and linked image data model.

use std::collections::BTreeMap;

/// Target CPU architecture for ELF32 `e_machine` and relocation validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    Z80,
    Mcs51,
    Mos6502,
    Wdc65816,
    Spc700,
    M68k,
    I8086,
    Arm,
}

impl Arch {
    /// ELF32 `e_machine` value (`EM_Z80 = 220`, `EM_8051 = 165`, `EM_6502 = 257`, `EM_65816 = 258`, `EM_SPC700 = 259`, `EM_68K = 4`, `EM_386 = 3`, `EM_ARM = 40`).
    pub const fn elf_machine(self) -> u16 {
        match self {
            Self::Z80 => 220,
            Self::Mcs51 => 165,
            Self::Mos6502 => 257,
            Self::Wdc65816 => 258,
            Self::Spc700 => 259,
            Self::M68k => 4,
            Self::I8086 => 3,
            Self::Arm => 40,
        }
    }

    pub const fn from_elf_machine(e_machine: u16) -> Option<Self> {
        match e_machine {
            220 => Some(Self::Z80),
            165 => Some(Self::Mcs51),
            257 => Some(Self::Mos6502),
            258 => Some(Self::Wdc65816),
            259 => Some(Self::Spc700),
            4 => Some(Self::M68k),
            3 => Some(Self::I8086),
            40 => Some(Self::Arm),
            _ => None,
        }
    }

    /// Returns `true` for big-endian target architectures.
    pub const fn is_big_endian(self) -> bool {
        match self {
            Self::M68k => true,
            Self::Z80
            | Self::Mcs51
            | Self::Mos6502
            | Self::Wdc65816
            | Self::Spc700
            | Self::I8086
            | Self::Arm => false,
        }
    }
}

/// ELF-compatible section kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionKind {
    /// Initialized code or data bytes (`SHT_PROGBITS`).
    ProgBits,
    /// Uninitialized space reservation (`SHT_NOBITS`).
    NoBits,
    /// Aun metadata note section (`SHT_NOTE`).
    Note,
}

/// Relocation kinds shared across Aun's 8-bit backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelocKind {
    /// 16-bit target-endian absolute address: `(S + A) & 0xFFFF`.
    Abs16,
    /// 8-bit unsigned direct/zero-page address: `S + A` must fit in `0x00..=0xFF`.
    Abs8,
    /// Low byte of 16-bit address: `(S + A) & 0xFF`.
    Lo8,
    /// High byte of 16-bit address: `((S + A) >> 8) & 0xFF`.
    Hi8,
    /// 8-bit signed PC-relative displacement from `P + 1`: `(S + A) - (P + 1)` in `-128..=127`.
    Rel8,
    /// MCS-51 11-bit paged address for `AJMP`/`ACALL` (patches opcode bits 7..5 at `P` and low byte at `P + 1`).
    Ajmp11,
}

impl RelocKind {
    pub const fn to_elf_type(self) -> u32 {
        match self {
            Self::Abs16 => 1,
            Self::Abs8 => 2,
            Self::Lo8 => 3,
            Self::Hi8 => 4,
            Self::Rel8 => 5,
            Self::Ajmp11 => 6,
        }
    }

    pub const fn from_elf_type(ty: u32) -> Option<Self> {
        match ty {
            1 => Some(Self::Abs16),
            2 => Some(Self::Abs8),
            3 => Some(Self::Lo8),
            4 => Some(Self::Hi8),
            5 => Some(Self::Rel8),
            6 => Some(Self::Ajmp11),
            _ => None,
        }
    }
}

/// A relocation entry inside a [`Section`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reloc {
    pub offset: u32,
    pub symbol: String,
    pub addend: i32,
    pub kind: RelocKind,
}

/// A single section inside a [`RelocObject`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    pub kind: SectionKind,
    /// Target memory space / region name (e.g. `"MainRam"`, `"Code"`, `"PrgRom"`, `"ChrRom"`).
    pub space: Option<String>,
    /// Optional bank name within a `bank_group`.
    pub bank: Option<String>,
    /// Optional overlay identifier (e.g. state name).
    pub overlay: Option<String>,
    /// Optional fixed virtual address (e.g. hardware vector table `0xFFFA`, `.org`).
    pub fixed_addr: Option<u32>,
    /// Required alignment in bytes (must be >= 1, power of two).
    pub align: u32,
    /// Section payload for `ProgBits` / `Note`.
    pub data: Vec<u8>,
    /// Section size for `NoBits` (ignored when `kind != NoBits`).
    pub nobits_size: u32,
    /// Relocations targeting bytes within `data`.
    pub relocs: Vec<Reloc>,
}

impl Section {
    pub fn progbits(name: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            kind: SectionKind::ProgBits,
            space: None,
            bank: None,
            overlay: None,
            fixed_addr: None,
            align: 1,
            data,
            nobits_size: 0,
            relocs: Vec::new(),
        }
    }

    pub fn nobits(name: impl Into<String>, size: u32) -> Self {
        Self {
            name: name.into(),
            kind: SectionKind::NoBits,
            space: None,
            bank: None,
            overlay: None,
            fixed_addr: None,
            align: 1,
            data: Vec::new(),
            nobits_size: size,
            relocs: Vec::new(),
        }
    }

    pub fn byte_len(&self) -> u32 {
        match self.kind {
            SectionKind::NoBits => self.nobits_size,
            SectionKind::ProgBits | SectionKind::Note => self.data.len() as u32,
        }
    }
}

/// Symbol linkage binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolBinding {
    Local,
    Global,
    Weak,
}

/// Where a symbol is defined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SymbolLocation {
    Section { section_idx: usize, offset: u32 },
    Absolute(u32),
    Undefined,
}

/// A symbol table entry inside a [`RelocObject`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    pub name: String,
    pub binding: SymbolBinding,
    pub location: SymbolLocation,
    pub size: u32,
}

/// A relocatable object produced by an Aun backend or external assembler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocObject {
    pub name: String,
    pub arch: Arch,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
}

impl RelocObject {
    pub fn new(name: impl Into<String>, arch: Arch) -> Self {
        Self {
            name: name.into(),
            arch,
            sections: Vec::new(),
            symbols: Vec::new(),
        }
    }
}

/// A placed, relocated section inside a [`LinkedImage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacedSection {
    pub name: String,
    pub kind: SectionKind,
    pub space: Option<String>,
    pub bank: Option<String>,
    pub overlay: Option<String>,
    /// Virtual memory address (VMA).
    pub vma: u32,
    /// Load memory address / ROM offset (LMA). Equals `vma` for non-banked resident sections.
    pub lma: u32,
    pub align: u32,
    pub data: Vec<u8>,
    pub nobits_size: u32,
}

impl PlacedSection {
    pub fn byte_len(&self) -> u32 {
        match self.kind {
            SectionKind::NoBits => self.nobits_size,
            SectionKind::ProgBits | SectionKind::Note => self.data.len() as u32,
        }
    }
}

/// Result of linking one or more [`RelocObject`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedImage {
    pub arch: Arch,
    pub entry: Option<u32>,
    pub sections: Vec<PlacedSection>,
    pub symbols: BTreeMap<String, u32>,
}

impl LinkedImage {
    pub fn new(arch: Arch) -> Self {
        Self {
            arch,
            entry: None,
            sections: Vec::new(),
            symbols: BTreeMap::new(),
        }
    }
}
