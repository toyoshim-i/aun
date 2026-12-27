//! Sony SPC700 (SNES S-SMP audio CPU) backend for Aun.

pub mod asm;
pub mod backend;
pub mod codegen;
pub mod layout;

pub use backend::Spc700Backend;

use aun_ir::{IrProgram, Spc700Variant};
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
    /// Optional `.spc` audio dump header config; when `Some`, emits `Spc700Output::spc_file`.
    pub spc_header: Option<aun_link::SpcHeaderConfig>,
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
            code_origin: 0x0200,
            spc_header: None,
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
            code_origin: 0x0200,
            spc_header: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Spc700Output {
    pub variant: Spc700Variant,
    pub resident_bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub spc_file: Option<Vec<u8>>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u16>,
    pub dp_bytes: u16,
    pub aram_bytes: u16,
    pub max_stack_bytes: u16,
}

pub fn compile_spc700(program: &IrProgram, opts: CompileOptions) -> Result<Spc700Output, String> {
    codegen::compile(program, opts)
}
