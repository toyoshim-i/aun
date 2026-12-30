pub mod asm;
pub mod backend;
pub mod codegen;
pub mod layout;
pub mod lir;
pub mod mem_report;
pub mod timing;

pub use backend::Mcs51Backend;

use aun_ir::IrProgram;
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
    /// Lay out over-budget programs anyway and list the overflows in
    /// [`mem_report::MemoryReport::budget_errors`].
    pub allow_budget_overflow: bool,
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
            code_origin: 0x0000,
            allow_budget_overflow: false,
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
            code_origin: 0x0000,
            allow_budget_overflow: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mcs51Output {
    pub resident_bin: Vec<u8>,
    pub intel_hex: String,
    pub elf_bytes: Vec<u8>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u16>,
    pub data_bytes: u16,
    pub idata_stack_bytes: u16,
    pub xdata_bytes: u16,
    pub sp_init: u8,
    /// Per-function static 1T E8051 (CH559) cycle span sum.
    pub fn_cycles: HashMap<String, u32>,
    /// Per-function 1T E8051 WCET cycle estimate (omitted for unbounded loops / recursion).
    pub fn_wcet_cycles: HashMap<String, u32>,
    pub memory_report: mem_report::MemoryReport,
}

pub fn compile_mcs51(program: &IrProgram, opts: CompileOptions) -> Result<Mcs51Output, String> {
    codegen::compile(program, opts)
}
