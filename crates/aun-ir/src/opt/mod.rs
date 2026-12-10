//! Layer 2: Target-independent MIR optimization passes (`aun-ir::opt`).

mod bcd;
mod global_remat;
mod memory;
mod narrow_pack;
mod program_dce;
mod simplify;
mod sink;
mod sroa;

#[cfg(test)]
mod tests;

pub use bcd::*;
use memory::*;
pub use narrow_pack::*;
pub use program_dce::*;
pub use simplify::*;

use crate::*;

/// Target-configurable profitability thresholds for the MIR function inliner.
///
/// Backends supply these thresholds through [`OptConfig::inline_policy`] so
/// target-sensitive code-size / call-overhead / register-pressure tradeoffs live
/// in backend policy rather than hardcoded constants inside generic MIR passes (#107).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InlinePolicy {
    pub max_single_caller_insts: usize,
    pub max_hot_single_caller_insts: usize,
    pub max_tiny_leaf_insts: usize,
    pub max_hot_leaf_helper_insts: usize,
    pub max_hot_nonleaf_helper_insts: usize,
    pub max_hot_leaf_total_dup_insts: usize,
    pub max_hot_nonleaf_total_dup_insts: usize,
    pub max_small_hot_leaf_partial_insts: usize,
    pub max_ref_mismatch_insts: usize,
    pub max_caller_insts_after_inline: usize,
    pub max_hot_caller_insts_after_inline: usize,
    pub max_inline_rounds: usize,
}

impl InlinePolicy {
    pub const fn default_8bit() -> Self {
        Self {
            max_single_caller_insts: 64,
            max_hot_single_caller_insts: 140,
            max_tiny_leaf_insts: 6,
            max_hot_leaf_helper_insts: 72,
            max_hot_nonleaf_helper_insts: 36,
            max_hot_leaf_total_dup_insts: 280,
            max_hot_nonleaf_total_dup_insts: 120,
            max_small_hot_leaf_partial_insts: 64,
            max_ref_mismatch_insts: 20,
            max_caller_insts_after_inline: 600,
            max_hot_caller_insts_after_inline: 800,
            max_inline_rounds: 4,
        }
    }
    /// MCS-51 / CH559 inline profitability thresholds (#108).
    ///
    /// Tighter than `default_8bit()` (Z80) because MCS-51 has a 128 B IRAM `Data`
    /// budget where Uchiguri overlays separate callee frames, whereas aggressive
    /// inlining merges callee locals into the caller frame and risks spilling to
    /// `XData`. Meanwhile `acall` + `ret` is only 3 B / 8 1T-cycles on CH559.
    pub const fn mcs51() -> Self {
        Self {
            max_single_caller_insts: 40,
            max_hot_single_caller_insts: 96,
            max_tiny_leaf_insts: 8,
            max_hot_leaf_helper_insts: 48,
            max_hot_nonleaf_helper_insts: 24,
            max_hot_leaf_total_dup_insts: 160,
            max_hot_nonleaf_total_dup_insts: 80,
            max_small_hot_leaf_partial_insts: 40,
            max_ref_mismatch_insts: 16,
            max_caller_insts_after_inline: 320,
            max_hot_caller_insts_after_inline: 480,
            max_inline_rounds: 3,
        }
    }

    /// 16/32-bit targets (M68k, i8086) with generous ROM/RAM budgets and higher call overhead.
    pub const fn wide_16_32bit() -> Self {
        Self {
            max_single_caller_insts: 96,
            max_hot_single_caller_insts: 180,
            max_tiny_leaf_insts: 10,
            max_hot_leaf_helper_insts: 96,
            max_hot_nonleaf_helper_insts: 48,
            max_hot_leaf_total_dup_insts: 360,
            max_hot_nonleaf_total_dup_insts: 160,
            max_small_hot_leaf_partial_insts: 80,
            max_ref_mismatch_insts: 24,
            max_caller_insts_after_inline: 800,
            max_hot_caller_insts_after_inline: 1000,
            max_inline_rounds: 4,
        }
    }
}

impl Default for InlinePolicy {
    fn default() -> Self {
        Self::default_8bit()
    }
}

/// Target optimization configuration controlling target-biased MIR passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptConfig {
    pub rematerialize_local_loads: bool,
    pub demote_cross_block_ssa: bool,
    pub reduce_u8_pow2_mul_div: bool,
    pub enable_osr_u8: bool,
    pub inline_policy: InlinePolicy,
    pub keep_test_roots: bool,
    /// False when linked assembly may write private RAM outside the IR.
    pub prove_private_globals: bool,
    /// Specific global IDs referenced by linked external assembly that must not
    /// be treated as private-only during finite-value proofs.
    pub excluded_private_globals: Vec<u32>,
    /// Specific function IDs referenced by linked external assembly that must not
    /// have their parameters proven solely from IR call sites.
    pub excluded_private_fns: Vec<u32>,
    /// Use `assert!` conditions as VRP optimization assumptions (trapping in debug/test).
    pub assertions_enabled: bool,
    /// Pack multiple `bool` locals into bitmask `u8` storage (useful on tight 8-bit RAM budgets;
    /// disabled on 16/32-bit targets with ample RAM).
    pub pack_bool_locals: bool,
    pub unroll_small_loops: bool,
    /// Target pointer and slice sizes used by memory alias / overlap analyses.
    pub data_layout: DataLayout,
}

impl OptConfig {
    pub const fn z80() -> Self {
        Self {
            rematerialize_local_loads: true,
            demote_cross_block_ssa: true,
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::default_8bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            data_layout: TargetArch::Z80.data_layout(),
        }
    }

    pub const fn mcs51() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: false,
            enable_osr_u8: false,
            inline_policy: InlinePolicy::mcs51(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            data_layout: TargetArch::Mcs51.data_layout(),
        }
    }

    pub const fn mos6502() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::mcs51(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            data_layout: TargetArch::Mos6502.data_layout(),
        }
    }

    pub const fn wdc65816() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::mcs51(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            data_layout: TargetArch::Wdc65816.data_layout(),
        }
    }

    pub const fn spc700() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            // SPC700 MUL YA (9c+setup) / DIV YA, X (12c+setup) are slower than shifts/masks.
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::mcs51(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            data_layout: TargetArch::Spc700.data_layout(),
        }
    }

    pub const fn m68k() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            // M68k MULU (38-70c) / DIVU (76-140c) strongly prefer shifts and OSR.
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::wide_16_32bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            data_layout: TargetArch::M68k.data_layout(),
        }
    }

    pub const fn i8086() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            // 8086 MUL r8 (70-77c) / DIV r8 (80-90c) strongly prefer shifts and OSR.
            reduce_u8_pow2_mul_div: true,
            enable_osr_u8: true,
            inline_policy: InlinePolicy::wide_16_32bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            data_layout: TargetArch::I8086.data_layout(),
        }
    }

    pub const fn arm() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            // Cortex-M33 has single-cycle 32-bit MUL; avoid rewriting u8 mul/div into shift loops.
            reduce_u8_pow2_mul_div: false,
            enable_osr_u8: false,
            inline_policy: InlinePolicy::wide_16_32bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: false,
            unroll_small_loops: true,
            data_layout: TargetArch::Arm.data_layout(),
        }
    }

    pub const fn aarch64() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: false,
            enable_osr_u8: false,
            inline_policy: InlinePolicy::wide_16_32bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: false,
            unroll_small_loops: true,
            data_layout: TargetArch::Aarch64.data_layout(),
        }
    }

    pub const fn pi32v2() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: false,
            enable_osr_u8: false,
            inline_policy: InlinePolicy::wide_16_32bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            data_layout: TargetArch::Pi32v2.data_layout(),
        }
    }

    pub const fn wasm32() -> Self {
        Self {
            rematerialize_local_loads: false,
            demote_cross_block_ssa: false,
            reduce_u8_pow2_mul_div: false,
            enable_osr_u8: false,
            inline_policy: InlinePolicy::wide_16_32bit(),
            keep_test_roots: false,
            prove_private_globals: true,
            excluded_private_globals: Vec::new(),
            excluded_private_fns: Vec::new(),
            assertions_enabled: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            data_layout: TargetArch::Wasm32.data_layout(),
        }
    }

    pub const fn for_arch(arch: TargetArch) -> Self {
        match arch {
            TargetArch::Z80 => Self::z80(),
            TargetArch::Mcs51 => Self::mcs51(),
            TargetArch::Mos6502 => Self::mos6502(),
            TargetArch::Wdc65816 => Self::wdc65816(),
            TargetArch::Spc700 => Self::spc700(),
            TargetArch::M68k => Self::m68k(),
            TargetArch::I8086 => Self::i8086(),
            TargetArch::Arm => Self::arm(),
            TargetArch::Aarch64 => Self::aarch64(),
            TargetArch::Pi32v2 => Self::pi32v2(),
            TargetArch::Wasm32 => Self::wasm32(),
        }
    }

    /// Resolves `OptConfig` from an optional [`TargetDef`], rejecting unknown explicit ISAs.
    pub fn try_for_target(target: Option<&TargetDef>) -> Result<Self, String> {
        match target {
            Some(t) => Ok(Self::for_arch(t.resolved_arch()?)),
            None => Ok(Self::z80()),
        }
    }

    pub fn for_target(target: Option<&TargetDef>) -> Self {
        match target.and_then(|t| TargetArch::parse(&t.arch)) {
            Some(arch) => Self::for_arch(arch),
            None => Self::z80(),
        }
    }
}

impl Default for OptConfig {
    fn default() -> Self {
        Self::z80()
    }
}

/// Optimizes all functions in `program` in-place until fixed point using target defaults.
pub fn optimize_program(program: &mut IrProgram) {
    let cfg = OptConfig::for_target(program.target.as_ref());
    optimize_program_with_config(program, &cfg);
}

/// Optimizes all functions in `program` in-place with an explicit `OptConfig`.
pub fn optimize_program_with_config(program: &mut IrProgram, cfg: &OptConfig) {
    let mut cfg = cfg.clone();
    cfg.data_layout = program.data_layout();
    let cfg = &cfg;
    for func in &mut program.functions {
        optimize_function_with_config(func, cfg);
    }
    elide_bcd_operand_snapshots(program);
    optimize_bcd_chains(program);
    crate::inline::inline_functions(program, cfg);
    crate::specialize::specialize_call_contexts(program, cfg);
    if crate::tabulate::tabulate_pure_functions(program) > 0 {
        // Re-run inlining so tiny tabulated ROM lookup wrappers can inline into callers.
        crate::inline::inline_functions(program, cfg);
    }
    if elide_bcd_operand_snapshots(program) | optimize_bcd_chains(program) {
        for func in &mut program.functions {
            run_cleanup_loop(func, cfg);
        }
    }
    if crate::finite::fold_proven_branches(program, cfg) {
        for func in &mut program.functions {
            run_cleanup_loop(func, cfg);
        }
    }
    let fn_goals: Vec<crate::OptGoal> = program
        .functions
        .iter()
        .map(|f| program.fn_opt_goal(f.id))
        .collect();
    for (func, goal) in program.functions.iter_mut().zip(fn_goals) {
        if goal == crate::OptGoal::Speed && thread_correlated_branches(func) {
            run_cleanup_loop(func, cfg);
        }
    }
    if cfg.rematerialize_local_loads
        && global_remat::rematerialize_unmodified_global_locals(program)
    {
        for func in &mut program.functions {
            run_cleanup_loop(func, cfg);
        }
    }
    if !cfg.demote_cross_block_ssa {
        for func in &mut program.functions {
            sink::sink_pure_defs(func, true);
        }
    }
    crate::outline::outline_semantic_mir(program);
    eliminate_unreachable_functions_with_options(program, cfg.keep_test_roots);
}

/// Strips `IrInst::Assert` instructions whose [`crate::AssertKind`] is not retained by
/// `keep` after VRP has already harvested their range facts, then runs cleanup/DCE so the
/// dead comparison expressions and any parameter loads used only by those checks are
/// eliminated before codegen.
pub fn strip_disabled_asserts<F>(program: &mut IrProgram, cfg: &OptConfig, keep: F)
where
    F: Fn(crate::AssertKind) -> bool,
{
    for func in &mut program.functions {
        let mut stripped = false;
        for bb in &mut func.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| match inst {
                IrInst::Assert { kind, .. } => keep(*kind),
                _ => true,
            });
            if bb.insts.len() != before {
                stripped = true;
            }
        }
        if stripped {
            run_cleanup_loop(func, cfg);
        }
    }
}

/// Optimizes a single `IrFunction` in-place until fixed point with Z80-default config.
pub fn optimize_function(func: &mut IrFunction) {
    optimize_function_with_config(func, &OptConfig::default());
}

/// Optimizes a single `IrFunction` in-place until fixed point with `cfg`.
pub fn optimize_function_with_config(func: &mut IrFunction, cfg: &OptConfig) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    run_cleanup_loop(func, cfg);
    optimize_function_ssa_with_config(func, cfg);
    run_cleanup_loop(func, cfg);
    if cfg.pack_bool_locals && pack_bool_locals(func) {
        run_cleanup_loop(func, cfg);
    }
}

pub(crate) fn run_cleanup_loop(func: &mut IrFunction, cfg: &OptConfig) {
    for _ in 0..8 {
        let mut changed = false;
        changed |= lower_non_escaping_scalar_addr_locals(func);
        changed |= sroa::sroa_local_arrays(func);
        changed |= fold_constants(func, cfg);
        changed |= simplify_insts_and_branches(func);
        changed |= narrow_truncating_binops(func);
        changed |= narrow_zero_extended_locals(func);
        changed |= simplify_cfg(func);
        changed |= forward_and_coalesce_locals(func);
        changed |= forward_memory_loads(func, cfg.data_layout);
        changed |= dce(func);
        changed |= eliminate_dead_local_cycles(func);
        if !changed {
            break;
        }
    }
}

/// Promotes promotable locals to Pruned SSA, runs SCCP + GVN + LICM + OSR + DCE to
/// fixed point, and destructs SSA form back to non-`Phi` MIR.
pub fn optimize_function_ssa(func: &mut IrFunction) {
    optimize_function_ssa_with_config(func, &OptConfig::default());
}

/// Target-configurable variant of `optimize_function_ssa`.
pub fn optimize_function_ssa_with_config(func: &mut IrFunction, cfg: &OptConfig) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    crate::ssa::mem2reg(func);
    for _ in 0..4 {
        let mut changed = false;
        changed |= crate::sccp::sccp(func);
        changed |= crate::vrp::vrp_with_assertions(func, cfg.assertions_enabled);
        changed |= thread_phi_branches(func);
        changed |= narrow_index_addr_u8_casts(func);
        changed |= crate::gvn::gvn(func);
        changed |= forward_memory_loads(func, cfg.data_layout);
        changed |= crate::licm::licm_with_config(func, !cfg.rematerialize_local_loads);
        changed |= crate::osr::osr_with_config(func, cfg.enable_osr_u8);
        changed |= dce(func);
        if !changed {
            break;
        }
    }
    if cfg.unroll_small_loops {
        for _ in 0..4 {
            let changed = crate::loop_opt::unroll_small_constant_loops(func)
                || crate::loop_opt::unroll_hot_runtime_loops_2x(func);
            if !changed {
                break;
            }
            let _ = crate::sccp::sccp(func);
            let _ = crate::gvn::gvn(func);
            let _ = dce(func);
        }
    }
    if !cfg.demote_cross_block_ssa {
        sink::sink_pure_defs(func, true);
    }
    crate::ssa::destruct_ssa_with_options(
        func,
        cfg.rematerialize_local_loads,
        cfg.demote_cross_block_ssa,
    );
}
