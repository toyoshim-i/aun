//! WDC 65C816 / Ricoh 5A22 (Super Famicom / SNES) backend for Aun.

pub mod asm;
pub mod backend;
pub mod codegen;
pub mod layout;

pub use backend::Wdc65816Backend;

use aun_ir::{IrProgram, Wdc65816Variant};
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
    /// Optional SNES LoROM header config; when `Some`, emits `Wdc65816Output::sfc_rom`.
    pub sfc_header: Option<aun_link::SfcHeaderConfig>,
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
            sfc_header: None,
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
            sfc_header: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Wdc65816Output {
    pub variant: Wdc65816Variant,
    pub resident_bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub sfc_rom: Option<Vec<u8>>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u16>,
    pub dp_bytes: u16,
    pub ram_bytes: u16,
    pub max_stack_bytes: u16,
}

pub fn compile_wdc65816(
    program: &IrProgram,
    opts: CompileOptions,
) -> Result<Wdc65816Output, String> {
    codegen::compile(program, opts)
}
