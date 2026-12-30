//! Motorola 68000 (`m68k`) backend for Aun.

pub mod asm;
pub mod backend;
pub mod codegen;
mod cost_model;
pub mod layout;
mod peephole;

pub use backend::M68kBackend;

use aun_ir::{IrProgram, M68kVariant};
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
    pub code_origin: u32,
    /// Optional Mega Drive / Genesis `.md` header config (`--format md`); when `Some`, emits `M68kOutput::md_rom`.
    pub md_header: Option<aun_link::MdHeaderConfig>,
    /// When `true` (`--format x`), emit a relocatable Sharp X68000 / Human68k `.X` executable
    /// (`M68kOutput::x68k_x`) instead of a fixed-address bare-metal ROM image.
    pub x68k_exec: bool,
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
            code_origin: 0x0000_0200,
            md_header: None,
            x68k_exec: false,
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
            code_origin: 0x0000_0200,
            md_header: None,
            x68k_exec: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct M68kOutput {
    pub variant: M68kVariant,
    pub resident_bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub md_rom: Option<Vec<u8>>,
    pub x68k_x: Option<Vec<u8>>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u32>,
    pub ram_bytes: u32,
    pub max_stack_bytes: u32,
    pub warnings: Vec<String>,
}

pub fn compile_m68k(program: &IrProgram, opts: CompileOptions) -> Result<M68kOutput, String> {
    codegen::compile(program, opts)
}
