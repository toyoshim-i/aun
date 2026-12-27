//! MOS 6502 / Ricoh RP2A03 (Famicom / NES) / Hudson HuC6280 (PC Engine) backend for Aun.

pub mod asm;
pub mod backend;
pub mod codegen;
mod counter;
pub mod layout;
mod peephole;

pub use backend::Mos6502Backend;

use aun_ir::{IrProgram, Mos6502Variant};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub release: bool,
    pub check_bounds: bool,
    pub check_transitions: bool,
    pub check_overflow: bool,
    pub check_bank: bool,
    pub check_asserts: bool,
    pub check_range: bool,
    pub code_origin: u16,
    /// Optional CHR-ROM binary payload (e.g. 8 KB `.chr` pattern tables) for `.nes` packaging.
    pub chr_rom: Option<Vec<u8>>,
    /// Optional iNES / NES 2.0 header config; when `Some`, emits `Mos6502Output::nes_rom`.
    pub nes_header: Option<aun_link::NesHeaderConfig>,
    /// Optional PC Engine HuCard config; when `Some`, emits `Mos6502Output::pce_rom`.
    pub pce_header: Option<aun_link::PceHeaderConfig>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self::debug()
    }
}

impl CompileOptions {
    pub fn debug() -> Self {
        Self {
            release: false,
            check_bounds: true,
            check_transitions: true,
            check_overflow: true,
            check_bank: true,
            check_asserts: true,
            check_range: true,
            code_origin: 0x8000,
            chr_rom: None,
            nes_header: None,
            pce_header: None,
        }
    }

    pub fn release() -> Self {
        Self {
            release: true,
            check_bounds: false,
            check_transitions: false,
            check_overflow: false,
            check_bank: false,
            check_asserts: false,
            check_range: false,
            code_origin: 0x8000,
            chr_rom: None,
            nes_header: None,
            pce_header: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mos6502Output {
    pub variant: Mos6502Variant,
    pub resident_bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub nes_rom: Option<Vec<u8>>,
    pub pce_rom: Option<Vec<u8>>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u16>,
    pub zp_bytes: u16,
    pub ram_bytes: u16,
    pub max_stack_bytes: u16,
}

pub fn compile_mos6502(program: &IrProgram, opts: CompileOptions) -> Result<Mos6502Output, String> {
    codegen::compile(program, opts)
}
