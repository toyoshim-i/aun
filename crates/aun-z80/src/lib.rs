//! Z80 backend: WPO-ABI, instruction selection, *Uchiguri* static RAM overlay,
//! peephole optimizer, built-in SDASZ80-compatible assembler, and linker.

pub mod analysis;
pub mod asm;
pub mod backend;
pub mod codegen;
pub mod cost_model;
pub mod features;
pub mod jumptable;
pub mod lir;
pub mod loop_opt;
pub mod mem_report;
pub mod outliner;
pub mod overlay;
mod packer;
pub mod peephole;
pub mod regalloc;
pub mod sdasz80;
pub mod stack_depth;
pub mod superopt;
pub mod uchiguri;
pub mod vmir;
pub mod wcet;

pub mod pipeline;
mod pipeline_overlay;

#[cfg(test)]
mod tests;

pub use backend::Z80Backend;

pub use mem_report::{
    MemoryReport, OptGoalCandidate, OverlayBudgetEntry, OverlaySpillDecision, SymbolSizeEntry,
    format_memory_report, format_memory_report_full,
};
pub use overlay::ExternalAsm;
use std::collections::HashMap;
use uchiguri::{FnRamFrame, GlobalRamEntry};

/// A compiled code overlay binary linked at its space/`overlay_slot` base address.
#[derive(Debug, Clone)]
pub struct OverlayOutput {
    pub id: u8,
    pub slot_name: String,
    pub state_name: String,
    pub parent_state: Option<String>,
    pub space_name: String,
    pub space_id: u8,
    pub origin: u16,
    pub budget_end: u16,
    pub bin: Vec<u8>,
    pub aligned_size: usize,
    pub asm_listing: String,
    pub asm_files: Vec<String>,
    pub symbols: HashMap<String, u16>,
}

pub use pipeline::{
    collect_asm_layout_equates, collect_sdasz80_layout_equates, compile_z80, compile_z80_sdasz80,
    compile_z80_with_asm, compile_z80_with_external_asms, compile_z80_with_options,
};

/// Result of assembling and linking a Z80 program.
#[derive(Debug, Default)]
pub struct LinkOutput {
    pub resident_bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub overlays: Vec<OverlayOutput>,
    pub asm_listing: String,
    pub symbols: HashMap<String, u16>,
    pub code_origin: u16,
    pub ram_base: u16,
    pub overlay_base: u16,
    pub ram_end: u16,
    pub ram_bytes: u16,
    pub max_stack_bytes: Option<u16>,
    pub stack_analysis: stack_depth::StackAnalysis,
    pub total_tstates: u32,
    pub fn_tstates: HashMap<String, u32>,
    pub fn_wcet_tstates: HashMap<String, u32>,
    pub globals: Vec<GlobalRamEntry>,
    pub fn_frames: Vec<FnRamFrame>,
    pub asm_layout_equates: Vec<(String, u16)>,
    pub memory_report: MemoryReport,
}

/// Compilation and check-elimination options for `aun-z80`.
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
    pub ram_base: u16,
    pub auto_ram_base: bool,
    /// Allow exhaustive multi-space spill retries after failed placement probes.
    pub max_pack_effort: bool,
    pub overlay_load_align: u16,
    /// Optional minimum free bytes required in each primary overlay window after
    /// `overlay_load_align` rounding (#766). `0` preserves default greedy packing.
    pub overlay_main_reserve: usize,
    pub relocatable_ram: bool,
    pub symbol_prefix: Option<String>,
    /// When `true`, records code/overlay/RAM/stack budget overflows into
    /// `LinkOutput::memory_report.budget_errors` instead of aborting early.
    pub allow_budget_overflow: bool,
    /// Explicit stack-depth contracts for out-of-image targets, startups, and
    /// indirect dispatch sites (e.g. from `aun.toml [stack.*]`).
    pub stack_contract: stack_depth::StackContract,
    /// Optional Level 2 disk cache directory for persisting address-independent
    /// Stage 1 overlay blob LIR across compiler invocations.
    pub disk_cache_dir: Option<std::path::PathBuf>,
    /// When `true` (`startup = "none"` / `--no-startup`), omit `__aun_start`,
    /// `__aun_startup_init`, and `__aun_init_rom` so `#[entry]` sits at `code_origin` (#828).
    pub no_startup: bool,
    /// When `true` (`--no-shadow-regs` / `no_shadow_regs = true`), forbid Z80 shadow register
    /// usage and reject targets/ISRs that opt into `AF'`/`BC'`/`DE'`/`HL'` or `using(shadow)`.
    pub no_shadow_regs: bool,
    /// Temporary: compile every function with VMIR instead of keeping the cheaper of VMIR and
    /// direct codegen (`--vmir-only`).
    pub vmir_only: bool,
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
            ram_base: 0xC000,
            auto_ram_base: false,
            max_pack_effort: false,
            overlay_load_align: 1,
            overlay_main_reserve: 0,
            relocatable_ram: false,
            symbol_prefix: None,
            allow_budget_overflow: false,
            stack_contract: stack_depth::StackContract::default(),
            disk_cache_dir: None,
            no_startup: false,
            no_shadow_regs: false,
            vmir_only: false,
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
            ram_base: 0xC000,
            auto_ram_base: false,
            max_pack_effort: false,
            overlay_load_align: 1,
            overlay_main_reserve: 0,
            relocatable_ram: false,
            symbol_prefix: None,
            allow_budget_overflow: false,
            stack_contract: stack_depth::StackContract::default(),
            disk_cache_dir: None,
            no_startup: false,
            no_shadow_regs: false,
            vmir_only: false,
        }
    }
}

/// Reject operations that require an unimplemented 64-bit intermediate before
/// MIR optimizations can turn their raw fixed-point operands into integer idioms.
pub(crate) fn validate_fixed32_arithmetic(program: &aun_ir::IrProgram) -> Result<(), String> {
    for f in &program.functions {
        if f.is_test {
            continue;
        }
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            if let aun_ir::IrInst::BinOp {
                op:
                    op @ (aun_ir::IrBinOp::Mul | aun_ir::IrBinOp::MulFixedTrunc | aun_ir::IrBinOp::Div),
                ty:
                    aun_ir::IrType::Fixed {
                        base: aun_ir::IntType::I32 | aun_ir::IntType::U32,
                        frac_bits,
                    },
                ..
            } = inst
                && *frac_bits != 0
            {
                return Err(format!(
                    "Z80 does not yet support 32-bit fixed-point {op:?} with {frac_bits} fraction bits in `{}`: a 64-bit intermediate is required",
                    f.name
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn fn_export_alias(
    f: &aun_ir::IrFunction,
    symbol_prefix: Option<&str>,
) -> Option<String> {
    let sym = analysis::z80_sym(&f.name);
    if let Some(ref exp) = f.export_name {
        return (exp != &sym).then(|| exp.clone());
    }
    if (f.is_pub || f.name == "main")
        && let Some(pfx) = symbol_prefix
        && !pfx.is_empty()
        && !sym.starts_with(pfx)
    {
        return Some(format!("{pfx}{sym}"));
    }
    None
}

pub(crate) fn global_export_alias(
    g: &aun_ir::IrGlobal,
    symbol_prefix: Option<&str>,
) -> Option<String> {
    if g.is_extern {
        return None;
    }
    if let Some(ref exp) = g.export_name {
        return (exp != &g.name).then(|| exp.clone());
    }
    if !g.name.starts_with("__aun_")
        && g.owner_state.is_none()
        && let Some(pfx) = symbol_prefix
        && !pfx.is_empty()
        && !g.name.starts_with(pfx)
    {
        return Some(format!("{pfx}{}", g.name));
    }
    None
}
