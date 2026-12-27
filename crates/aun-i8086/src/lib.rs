//! Intel 8086 (16-bit real mode, Tiny model + automatic `ES` far-segment access) backend for Aun.

pub mod asm;
pub mod backend;
pub mod codegen;
pub mod layout;

pub use backend::I8086Backend;

use aun_ir::{I8086Variant, IrProgram};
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
    /// When `true` (`--format com`), emits a DOS `.COM` image at `ORG 0x0100` (`I8086Output::dos_com`).
    pub emit_dos_com: bool,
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
            code_origin: 0x0100,
            emit_dos_com: false,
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
            code_origin: 0x0100,
            emit_dos_com: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct I8086Output {
    pub variant: I8086Variant,
    pub resident_bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub dos_com: Option<Vec<u8>>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u16>,
    pub ram_bytes: u16,
    pub max_stack_bytes: u16,
}

pub fn compile_i8086(program: &IrProgram, opts: CompileOptions) -> Result<I8086Output, String> {
    codegen::compile(program, opts)
}
