//! Layer 2: Target-independent MIR optimization passes (`aun-ir::opt`).

mod bank;
mod bcd;
mod bitwise;
mod const_init_ldir;
mod global_remat;
pub(crate) use global_remat::load_globals_after_calls;
mod memory;
mod narrow_pack;
mod program_dce;
mod range_fusion;
mod simplify;
mod sink;
mod sroa;

#[cfg(test)]
mod tests;

pub use bank::coalesce_bank_regions;
pub use bcd::*;
pub(crate) use memory::fold_const_rom_loads;
use memory::*;
pub use narrow_pack::*;
pub use program_dce::*;
use range_fusion::fuse_two_sided_16bit_range_tests;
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
    pub explicit_only: bool,
}

impl InlinePolicy {
    pub const fn default_8bit() -> Self {
        Self {
            max_single_caller_insts: 128,
            max_hot_single_caller_insts: 256,
            max_tiny_leaf_insts: 6,
            max_hot_leaf_helper_insts: 72,
            max_hot_nonleaf_helper_insts: 36,
            max_hot_leaf_total_dup_insts: 280,
            max_hot_nonleaf_total_dup_insts: 120,
            max_small_hot_leaf_partial_insts: 64,
            max_ref_mismatch_insts: 20,
            max_caller_insts_after_inline: 600,
            max_hot_caller_insts_after_inline: 800,
            explicit_only: false,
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
            explicit_only: false,
            max_inline_rounds: 3,
        }
    }

    /// 16/32-bit targets (M68k, i8086, ARM, AArch64, Pi32v2, Wasm32) with generous ROM/RAM
    /// budgets, multiple address/pointer registers, and higher call+callee-save overhead (#1008).
    pub const fn wide_16_32bit() -> Self {
        Self {
            max_single_caller_insts: 96,
            max_hot_single_caller_insts: 180,
            max_tiny_leaf_insts: 10,
            max_hot_leaf_helper_insts: 112,
            max_hot_nonleaf_helper_insts: 64,
            max_hot_leaf_total_dup_insts: 480,
            max_hot_nonleaf_total_dup_insts: 240,
            max_small_hot_leaf_partial_insts: 80,
            max_ref_mismatch_insts: usize::MAX,
            max_caller_insts_after_inline: 800,
            max_hot_caller_insts_after_inline: 2000,
            explicit_only: false,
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
    /// When `false` (e.g. `--release` with bounds checks disabled), array `IndexAddr` rewrites
    /// may fold constant index offsets without preserving out-of-bounds traps.
    pub check_bounds: bool,
    /// Pack multiple `bool` locals into bitmask `u8` storage (useful on tight 8-bit RAM budgets;
    /// disabled on 16/32-bit targets with ample RAM).
    pub pack_bool_locals: bool,
    pub unroll_small_loops: bool,
    /// Avoid duplicating stack argument setup during loop unswitching (#918).
    pub avoid_stack_call_duplication: bool,
    /// Keep scalar byte-copy loops intact for backend-specific copy instructions.
    pub preserve_byte_copy_loops: bool,
    /// Shifts fold into arithmetic operands, so avoid introducing wide mask constants.
    pub shifted_operands: bool,
    /// Let VRP rewrite `(a *% b) >> 16` on `i32` into the exact `fixed<i32, 16>` multiply when
    /// one operand is a sign-extended narrow value and the operand ranges prove the 32-bit
    /// product cannot overflow (both forms then agree). Only for targets with a cheap exact
    /// 32x16 multiply-high (Cortex-M33 `smulwb` / `smlawb`).
    pub fold_narrow_mul_shr16: bool,
    /// Keep cheap branch-specific halfword offsets near their uses.
    pub remat_u16_offsets: bool,
    /// Recycle dead Phi spill slots immediately after per-function optimization.
    pub recycle_phi_slots: bool,
    /// Specialize private functions whose `&T` / `&mut T` parameter always receives the same
    /// static global address. Enabled on targets with direct absolute addressing; disabled on
    /// RISC targets where keeping a base pointer in a register beats re-materializing globals.
    pub specialize_singleton_refs: bool,
    /// Allow semantic MIR outlining (`__aun_mir_out_*`) inside `OptGoal::Speed` non-loop cold
    /// code. Enabled on tight-ROM 8-bit targets; disabled on 16/32-bit targets where call and
    /// callee-save spill overhead outweigh small fragment savings unless `OptGoal::Size` (#1008).
    pub outline_mir_in_speed: bool,
    /// Maximum integer byte width for which hardware division natively yields both quotient and
    /// remainder in one instruction (e.g. `2` for 68000 `divu.w`/`divs.w` and 8086 `div`/`idiv`).
    /// Suppresses rewriting `x % C` into `x -% (q *% C)` at widths `<= native_divmod_max_bytes`
    /// so the backend can CSE `div` + `rem` into one hardware division (#1011).
    pub native_divmod_max_bytes: u16,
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
            check_bounds: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: true,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: true,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: true,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: true,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: true,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: true,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: true,
            native_divmod_max_bytes: 0,
            data_layout: TargetArch::Spc700.data_layout(),
        }
    }

    pub const fn m68k() -> Self {
        Self {
            // Frame slots are cheap operands (`d16(a5)`), cheaper than a register kept live.
            rematerialize_local_loads: true,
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
            check_bounds: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: false,
            native_divmod_max_bytes: 2,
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
            check_bounds: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: false,
            native_divmod_max_bytes: 2,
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
            check_bounds: true,
            pack_bool_locals: false,
            unroll_small_loops: true,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: true,
            fold_narrow_mul_shr16: true,
            remat_u16_offsets: true,
            recycle_phi_slots: true,
            specialize_singleton_refs: false,
            outline_mir_in_speed: false,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: false,
            unroll_small_loops: true,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: true,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: false,
            outline_mir_in_speed: false,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: false,
            unroll_small_loops: true,
            avoid_stack_call_duplication: true,
            preserve_byte_copy_loops: true,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: false,
            outline_mir_in_speed: false,
            native_divmod_max_bytes: 0,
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
            check_bounds: true,
            pack_bool_locals: false,
            unroll_small_loops: false,
            avoid_stack_call_duplication: false,
            preserve_byte_copy_loops: false,
            shifted_operands: false,
            fold_narrow_mul_shr16: false,
            remat_u16_offsets: false,
            recycle_phi_slots: false,
            specialize_singleton_refs: true,
            outline_mir_in_speed: false,
            native_divmod_max_bytes: 0,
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
    let default_model = crate::cost_model::DefaultCostModel::from_config(&cfg);
    optimize_program_with_cost_model(program, &cfg, &default_model);
}

/// Optimizes all functions in `program` in-place with an explicit `OptConfig` and target
/// [`crate::TargetCostModel`] (#553).
pub fn optimize_program_with_cost_model(
    program: &mut IrProgram,
    cfg: &OptConfig,
    cost_model: &dyn crate::TargetCostModel,
) {
    let mut cfg = cfg.clone();
    cfg.data_layout = program.data_layout();
    let cfg = &cfg;
    // Elide redundant BCD operand snapshots before LICM + SSA destruction can hoist and
    // demote `Cast(snapshot_addr as u16)` across loop boundaries (#545).
    {
        let _t = crate::timings::phase_detail("ir::opt::initial_ssa", || {
            format!("{} fns", program.functions.len())
        });
        elide_bcd_operand_snapshots(program);
        let goal = program.opt_goal;
        // Keep all functions in persistent SSA across initial optimization, inlining, specialization,
        // LUT tabulation, finite-domain branch folding, correlated-branch threading, and loop
        // unswitching, then destruct SSA exactly once before post-destruction layout/loop passes.
        crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
            let fn_goal = func.opt_goal.unwrap_or(goal);
            optimize_function_in_ssa_for_goal(func, cfg, fn_goal);
        });
        fold_const_rom_loads(program, cfg);
        elide_bcd_operand_snapshots(program);
        optimize_bcd_chains(program);
    }
    {
        let _t = crate::timings::phase_detail("ir::opt::inline", || {
            format!("{} fns", program.functions.len())
        });
        crate::inline::inline_functions_in_ssa_with_cost_model(program, cfg, cost_model);
        fold_const_rom_loads(program, cfg);
    }
    {
        let _t = crate::timings::phase("ir::opt::specialize");
        crate::specialize::specialize_call_contexts_in_ssa(program, cfg);
    }
    {
        let _t = crate::timings::phase("ir::opt::tabulate");
        if crate::tabulate::tabulate_pure_functions(program) > 0 {
            // Re-run inlining so tiny tabulated ROM lookup wrappers can inline into callers.
            crate::inline::inline_functions_in_ssa_with_cost_model(program, cfg, cost_model);
            fold_const_rom_loads(program, cfg);
        }
        if elide_bcd_operand_snapshots(program) | optimize_bcd_chains(program) {
            crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
                run_cleanup_loop(func, cfg);
            });
        }
    }
    // Drop unreachable private functions before finite value-set analysis so dead callers'
    // stores do not pollute reachable globals' proven value sets (#708).
    eliminate_unreachable_functions_with_options(program, cfg.keep_test_roots);
    if cfg.specialize_singleton_refs {
        let _t = crate::timings::phase("ir::opt::specialize_refs");
        if crate::specialize::specialize_singleton_ref_params(program, cfg, true) > 0 {
            fold_const_rom_loads(program, cfg);
        }
    }
    {
        let _t = crate::timings::phase("ir::opt::finite_branches");
        if crate::finite::fold_proven_branches_in_ssa(program, cfg) {
            crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
                run_cleanup_loop(func, cfg);
            });
        }
    }
    {
        let _t = crate::timings::phase("ir::opt::correlated_unswitch");
        let fn_goals: Vec<crate::OptGoal> = program
            .functions
            .iter()
            .map(|f| program.fn_opt_goal(f.id))
            .collect();
        crate::parallel::par_for_each_mut_vec(&mut program.functions, |idx, func| {
            if fn_goals[idx] == crate::OptGoal::Speed {
                let mut changed = thread_correlated_branches(func);
                if !cfg.unroll_small_loops && !func.blocks.is_empty() {
                    let mut unswitch_done = std::collections::HashSet::new();
                    if crate::loop_opt::unswitch_hot_invariant_loop_branches_tracking(
                        func,
                        &mut unswitch_done,
                    ) {
                        changed = true;
                    }
                }
                if changed {
                    run_cleanup_loop(func, cfg);
                }
            }
        });
    }
    // Single SSA destruction point for the whole optimization pipeline.
    {
        let _t = crate::timings::phase("ir::opt::destruct_ssa");
        crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
            destruct_ssa_for_config(func, cfg);
        });
        if cfg.recycle_phi_slots {
            crate::ssa::recycle_phi_slots(program);
        }
    }
    {
        let _t = crate::timings::phase("ir::opt::post_ssa");
        if cfg.rematerialize_local_loads
            && global_remat::rematerialize_unmodified_global_locals(program)
        {
            crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
                run_cleanup_loop(func, cfg);
            });
        }
        const_init_ldir::outline_const_static_init_tables(program);
        const_init_ldir::hoist_param_stores_to_local_structs(program);
        const_init_ldir::hoist_diamond_temp_slot_copies(program);
        if !cfg.demote_cross_block_ssa {
            crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
                sink::sink_pure_defs(func, true);
            });
        }
        bank::coalesce_bank_regions(program);
    }
    {
        let _t = crate::timings::phase_detail("ir::opt::outline", || {
            format!("{} fns", program.functions.len())
        });
        crate::outline::outline_semantic_mir_with_config(program, cfg);
    }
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
    let keep_user = keep(crate::AssertKind::User);
    let keep_range = keep(crate::AssertKind::Range);
    let keep_bounds = keep(crate::AssertKind::Bounds);
    crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
        let mut stripped = false;
        let mut uses: HashMap<ValueId, usize> = HashMap::new();
        if !keep_bounds {
            for bb in &func.blocks {
                for inst in &bb.insts {
                    inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
                }
                bb.term.for_each_use(|v| *uses.entry(v).or_default() += 1);
            }
        }
        for bb in &mut func.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| match inst {
                IrInst::Assert { kind, .. } => match kind {
                    crate::AssertKind::User => keep_user,
                    crate::AssertKind::Range => keep_range,
                    crate::AssertKind::Bounds => keep_bounds,
                },
                IrInst::IndexAddr { dst, .. } if !keep_bounds => {
                    uses.get(dst).copied().unwrap_or(0) > 0
                }
                _ => true,
            });
            if bb.insts.len() != before {
                stripped = true;
            }
        }
        if stripped {
            run_cleanup_loop(func, cfg);
        }
    });
}

/// Optimizes a single `IrFunction` in-place until fixed point with Z80-default config.
pub fn optimize_function(func: &mut IrFunction) {
    optimize_function_with_config(func, &OptConfig::default());
}

/// Optimizes a single `IrFunction` in-place until fixed point with `cfg`.
pub fn optimize_function_with_config(func: &mut IrFunction, cfg: &OptConfig) {
    optimize_function_for_goal(func, cfg, OptGoal::default());
}

pub(crate) fn optimize_function_in_ssa_for_goal(
    func: &mut IrFunction,
    cfg: &OptConfig,
    goal: OptGoal,
) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    run_cleanup_loop(func, cfg);
    optimize_ssa_in_ssa_for_goal(func, cfg, goal);
    if sroa::sroa_local_arrays(func) | sroa::sroa_local_slices(func) {
        // Re-promote newly SROA'd local-array elements (e.g. FDN `h[0..8]` after full unroll)
        // into SSA registers and fold away dead array zero-initializations (#523).
        run_cleanup_loop(func, cfg);
        optimize_ssa_in_ssa_for_goal(func, cfg, goal);
    }
}

pub(crate) fn destruct_ssa_for_config(func: &mut IrFunction, cfg: &OptConfig) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    if !cfg.demote_cross_block_ssa {
        sink::sink_pure_defs(func, true);
    }
    let _ = crate::ssa::destruct_ssa_with_options(
        func,
        cfg.rematerialize_local_loads,
        cfg.demote_cross_block_ssa,
    );
    if !cfg.demote_cross_block_ssa {
        sink::sink_unused_header_load_locals(func);
    }
    run_cleanup_loop(func, cfg);
    if cfg.pack_bool_locals && pack_bool_locals(func) {
        run_cleanup_loop(func, cfg);
    }
}

pub(crate) fn optimize_function_for_goal(func: &mut IrFunction, cfg: &OptConfig, goal: OptGoal) {
    optimize_function_in_ssa_for_goal(func, cfg, goal);
    destruct_ssa_for_config(func, cfg);
}

pub(crate) fn run_cleanup_loop(func: &mut IrFunction, cfg: &OptConfig) {
    let _ = run_cleanup_loop_with_sroa_flag(func, cfg);
}

fn run_cleanup_loop_with_sroa_flag(func: &mut IrFunction, cfg: &OptConfig) -> bool {
    let mut any_sroa = false;
    for _ in 0..8 {
        let mut changed = false;
        let promote_ref_params = cfg.data_layout.pointer_bytes >= 4;
        changed |= lower_non_escaping_scalar_addr_locals(func, promote_ref_params);
        let did_sroa = sroa::sroa_local_arrays(func) | sroa::sroa_local_slices(func);
        any_sroa |= did_sroa;
        changed |= did_sroa;
        changed |= fold_constants(func, cfg);
        changed |= simplify_insts_and_branches(func, cfg.check_bounds);
        changed |= bitwise::fold_bitwise_and_known_bits(func);
        changed |= narrow_truncating_binops(func);
        changed |= narrow_zero_extended_locals(func);
        changed |= simplify_cfg(func);
        changed |= fuse_two_sided_16bit_range_tests(func);
        changed |= forward_and_coalesce_locals(func);
        changed |= forward_memory_loads(func, cfg.data_layout);
        changed |= dce(func);
        changed |= eliminate_dead_local_cycles(func);
        if !changed {
            break;
        }
    }
    any_sroa
}

/// Resolves `cond` to an already-materialized `0..=1` scalar value `(val, val_ty, inverted)`
/// when `cond` does not depend on an unfused comparison (so replacing a branch diamond with
/// `add a, k` / `xor 1; add a, k` / `add a, a; add a, k` is strictly smaller and faster, #604).
fn resolve_zero_one_cond(
    blocks: &[BasicBlock],
    const_ints: &HashMap<ValueId, i64>,
    def_inst_loc: &HashMap<ValueId, (usize, usize)>,
    mut cur: ValueId,
) -> Option<(ValueId, IrType, bool)> {
    let lookup_def = |v: ValueId| {
        let &(bi, ii) = def_inst_loc.get(&v)?;
        blocks.get(bi)?.insts.get(ii)
    };
    let is_u8_or_i8_zero_one = |v: ValueId| -> Option<IrType> {
        let inst = lookup_def(v)?;
        match inst {
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ty: ty @ IrType::Int(IntType::U8 | IntType::I8),
                lhs,
                rhs,
                ..
            } if const_ints.get(lhs) == Some(&1) || const_ints.get(rhs) == Some(&1) => {
                Some(ty.clone())
            }
            IrInst::BinOp {
                op: IrBinOp::Shr,
                ty: ty @ IrType::Int(IntType::U8),
                rhs,
                ..
            } if const_ints.get(rhs) == Some(&7) => Some(ty.clone()),
            IrInst::Cast {
                from_ty: IrType::Bool,
                to_ty: ty @ IrType::Int(IntType::U8 | IntType::I8),
                ..
            } => Some(ty.clone()),
            _ => None,
        }
    };
    let mut inverted = false;
    for _ in 0..4 {
        let inst = lookup_def(cur)?;
        match inst {
            IrInst::UnOp {
                op: IrUnOp::Not,
                val,
                ..
            } => {
                cur = *val;
                inverted = !inverted;
            }
            IrInst::BinOp {
                op: op @ (IrBinOp::Eq | IrBinOp::Ne),
                lhs,
                rhs,
                ..
            } => {
                let pair = if let Some(&c) = const_ints.get(rhs)
                    && (c == 0 || c == 1)
                {
                    Some((*lhs, c))
                } else if let Some(&c) = const_ints.get(lhs)
                    && (c == 0 || c == 1)
                {
                    Some((*rhs, c))
                } else {
                    None
                };
                if let Some((other, c)) = pair
                    && let Some(oty) = is_u8_or_i8_zero_one(other)
                {
                    let flip = (*op == IrBinOp::Eq) == (c == 0);
                    return Some((other, oty, inverted ^ flip));
                }
                return None;
            }
            IrInst::Cast {
                val,
                to_ty: IrType::Bool,
                ..
            } => {
                if let Some(oty) = is_u8_or_i8_zero_one(*val) {
                    return Some((*val, oty, inverted));
                }
                return None;
            }
            IrInst::LoadLocal {
                ty: IrType::Bool, ..
            }
            | IrInst::LoadPtr {
                ty: IrType::Bool, ..
            }
            | IrInst::Phi {
                ty: IrType::Bool, ..
            }
            | IrInst::Call { .. }
            | IrInst::ExternCall { .. } => {
                return Some((cur, IrType::Bool, inverted));
            }
            _ => return None,
        }
    }
    None
}

/// Folds pure 1-arm / 2-arm constant-select SSA diamonds:
/// - `if cond { 1 } else { 0 }` (and `{ 0 } else { 1 }`) into `Cast(cond: Bool -> Int)` (#401).
/// - For already-materialized `0..=1` conditions on 8-bit ints, `if cond { k+d } else { k }`
///   (and inverted) with `d in {1, 2}` into branchless `add`/`xor`/`shl` arithmetic (#604).
fn fold_bool_select_diamonds(func: &mut IrFunction) -> bool {
    let cfg = crate::cfg::Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (i, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, i);
    }
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut def_inst_loc: HashMap<ValueId, (usize, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_inst_loc.insert(d, (bi, ii));
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }

    enum SelectRepl {
        ZeroOne {
            dst: ValueId,
            ty: IrType,
            inverted: bool,
        },
        AffineU8 {
            dst: ValueId,
            ty: IrType,
            base: u8,
            shift: u8,
            inverted: bool,
        },
    }

    let mut any_changed = false;
    let mut dead_arms: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
    for ci in 0..func.blocks.len() {
        let cond_id = func.blocks[ci].id;
        if dead_arms.contains(&cond_id) {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[ci].term
        else {
            continue;
        };
        if then_bb == else_bb || dead_arms.contains(&then_bb) || dead_arms.contains(&else_bb) {
            continue;
        }
        let (Some(&ti), Some(&ei)) = (id_to_idx.get(&then_bb), id_to_idx.get(&else_bb)) else {
            continue;
        };
        let arm_only_consts = |bi: usize| {
            func.blocks[bi]
                .insts
                .iter()
                .all(|i| matches!(i, IrInst::ConstInt { .. }))
        };

        // Also handle 2-arm constant-return diamonds (`if cond { return k+d; } else { return k; }`)
        // when `cond` is already a `0..=1` value (#604).
        if cfg.reachable_preds(then_bb) == [cond_id]
            && cfg.reachable_preds(else_bb) == [cond_id]
            && arm_only_consts(ti)
            && arm_only_consts(ei)
            && let (Terminator::Return(Some(tv)), Terminator::Return(Some(ev))) =
                (&func.blocks[ti].term, &func.blocks[ei].term)
            && let (Some(&tc), Some(&ec)) = (const_ints.get(tv), const_ints.get(ev))
            && matches!(func.ret_ty, IrType::Int(IntType::U8 | IntType::I8))
            && let Some((b01_val, b01_ty, cond_inv)) =
                resolve_zero_one_cond(&func.blocks, &const_ints, &def_inst_loc, cond)
        {
            let t8 = tc as u8;
            let e8 = ec as u8;
            let affine = if t8 == e8.wrapping_add(1) {
                Some((e8, 0u8, false))
            } else if e8 == t8.wrapping_add(1) {
                Some((t8, 0u8, true))
            } else if t8 == e8.wrapping_add(2) {
                Some((e8, 1u8, false))
            } else if e8 == t8.wrapping_add(2) {
                Some((t8, 1u8, true))
            } else {
                None
            };
            if let Some((base, shift, inverted)) = affine {
                let ty = func.ret_ty.clone();
                let eff_inv = inverted ^ cond_inv;
                let mut next_val = func.next_val;
                let mut new_insts = Vec::with_capacity(6);
                let mut cur = if b01_ty == ty {
                    b01_val
                } else {
                    let v = next_val;
                    next_val += 1;
                    new_insts.push(IrInst::Cast {
                        dst: v,
                        val: b01_val,
                        from_ty: b01_ty,
                        to_ty: ty.clone(),
                    });
                    v
                };
                if eff_inv {
                    let c1 = next_val;
                    next_val += 1;
                    let v = next_val;
                    next_val += 1;
                    new_insts.push(IrInst::ConstInt {
                        dst: c1,
                        ty: ty.clone(),
                        val: 1,
                    });
                    new_insts.push(IrInst::BinOp {
                        dst: v,
                        op: IrBinOp::BitXor,
                        mode: ArithMode::Wrapping,
                        ty: ty.clone(),
                        lhs: cur,
                        rhs: c1,
                        site_id: 0,
                    });
                    cur = v;
                }
                if shift > 0 {
                    let cs = next_val;
                    next_val += 1;
                    let v = next_val;
                    next_val += 1;
                    new_insts.push(IrInst::ConstInt {
                        dst: cs,
                        ty: ty.clone(),
                        val: i64::from(shift),
                    });
                    new_insts.push(IrInst::BinOp {
                        dst: v,
                        op: IrBinOp::Shl,
                        mode: ArithMode::Wrapping,
                        ty: ty.clone(),
                        lhs: cur,
                        rhs: cs,
                        site_id: 0,
                    });
                    cur = v;
                }
                if base != 0 {
                    let cb = next_val;
                    next_val += 1;
                    let v = next_val;
                    next_val += 1;
                    let base_val = if matches!(ty, IrType::Int(IntType::I8)) {
                        i64::from(base as i8)
                    } else {
                        i64::from(base)
                    };
                    new_insts.push(IrInst::ConstInt {
                        dst: cb,
                        ty: ty.clone(),
                        val: base_val,
                    });
                    new_insts.push(IrInst::BinOp {
                        dst: v,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty,
                        lhs: cur,
                        rhs: cb,
                        site_id: 0,
                    });
                    cur = v;
                }
                func.next_val = next_val;
                let old_len = func.blocks[ci].insts.len();
                func.blocks[ci].insts.extend(new_insts);
                func.blocks[ci].term = Terminator::Return(Some(cur));
                dead_arms.insert(then_bb);
                dead_arms.insert(else_bb);
                for (offset, inst) in func.blocks[ci].insts[old_len..].iter().enumerate() {
                    let ii = old_len + offset;
                    if let Some(d) = inst.dst() {
                        def_inst_loc.insert(d, (ci, ii));
                    }
                    if let IrInst::ConstInt { dst, val, .. } = inst {
                        const_ints.insert(*dst, *val);
                    }
                }
                any_changed = true;
                continue;
            }
        }

        // Recognize either a 2-arm diamond or a 1-arm triangle (`if cond { v = c1 }`).
        let shape: Option<(BlockId, BlockId, BlockId, Vec<BlockId>)> =
            if cfg.reachable_preds(then_bb) == [cond_id]
                && cfg.reachable_preds(else_bb) == [cond_id]
                && let (&Terminator::Goto(t_tgt), &Terminator::Goto(e_tgt)) =
                    (&func.blocks[ti].term, &func.blocks[ei].term)
                && t_tgt == e_tgt
                && arm_only_consts(ti)
                && arm_only_consts(ei)
            {
                Some((t_tgt, then_bb, else_bb, vec![then_bb, else_bb]))
            } else if cfg.reachable_preds(then_bb) == [cond_id]
                && matches!(func.blocks[ti].term, Terminator::Goto(t_tgt) if t_tgt == else_bb)
                && arm_only_consts(ti)
            {
                Some((else_bb, then_bb, cond_id, vec![then_bb]))
            } else if cfg.reachable_preds(else_bb) == [cond_id]
                && matches!(func.blocks[ei].term, Terminator::Goto(e_tgt) if e_tgt == then_bb)
                && arm_only_consts(ei)
            {
                Some((then_bb, cond_id, else_bb, vec![else_bb]))
            } else {
                None
            };
        let Some((merge_id, t_pred, e_pred, kill_arms)) = shape else {
            continue;
        };
        let Some(&mi) = id_to_idx.get(&merge_id) else {
            continue;
        };
        let m_preds = cfg.reachable_preds(merge_id);
        if m_preds.len() != 2 || !m_preds.contains(&t_pred) || !m_preds.contains(&e_pred) {
            continue;
        }
        let phi_count = func.blocks[mi]
            .insts
            .iter()
            .take_while(|i| matches!(i, IrInst::Phi { .. }))
            .count();
        if phi_count == 0 {
            continue;
        }

        let zero_one_cond = resolve_zero_one_cond(&func.blocks, &const_ints, &def_inst_loc, cond);

        let mut replacements: Vec<SelectRepl> = Vec::with_capacity(phi_count);
        let mut all_ok = true;
        for inst in &func.blocks[mi].insts[..phi_count] {
            let IrInst::Phi {
                dst, ty, incoming, ..
            } = inst
            else {
                all_ok = false;
                break;
            };
            if !matches!(ty, IrType::Int(_)) {
                all_ok = false;
                break;
            }
            let tv = incoming
                .iter()
                .find(|&&(p, _)| p == t_pred)
                .map(|&(_, v)| v);
            let ev = incoming
                .iter()
                .find(|&&(p, _)| p == e_pred)
                .map(|&(_, v)| v);
            match (
                tv.and_then(|v| const_ints.get(&v).copied()),
                ev.and_then(|v| const_ints.get(&v).copied()),
            ) {
                (Some(1), Some(0)) if kill_arms.len() == 2 || zero_one_cond.is_some() => {
                    replacements.push(SelectRepl::ZeroOne {
                        dst: *dst,
                        ty: ty.clone(),
                        inverted: false,
                    })
                }
                (Some(0), Some(1)) if kill_arms.len() == 2 || zero_one_cond.is_some() => {
                    replacements.push(SelectRepl::ZeroOne {
                        dst: *dst,
                        ty: ty.clone(),
                        inverted: true,
                    })
                }
                (Some(tc), Some(ec))
                    if matches!(ty, IrType::Int(IntType::U8 | IntType::I8))
                        && zero_one_cond.is_some() =>
                {
                    let t8 = tc as u8;
                    let e8 = ec as u8;
                    if t8 == e8.wrapping_add(1) {
                        replacements.push(SelectRepl::AffineU8 {
                            dst: *dst,
                            ty: ty.clone(),
                            base: e8,
                            shift: 0,
                            inverted: false,
                        });
                    } else if e8 == t8.wrapping_add(1) {
                        replacements.push(SelectRepl::AffineU8 {
                            dst: *dst,
                            ty: ty.clone(),
                            base: t8,
                            shift: 0,
                            inverted: true,
                        });
                    } else if t8 == e8.wrapping_add(2) {
                        replacements.push(SelectRepl::AffineU8 {
                            dst: *dst,
                            ty: ty.clone(),
                            base: e8,
                            shift: 1,
                            inverted: false,
                        });
                    } else if e8 == t8.wrapping_add(2) {
                        replacements.push(SelectRepl::AffineU8 {
                            dst: *dst,
                            ty: ty.clone(),
                            base: t8,
                            shift: 1,
                            inverted: true,
                        });
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                _ => {
                    all_ok = false;
                    break;
                }
            }
        }
        if !all_ok {
            continue;
        }

        let mut next_val = func.next_val;
        let mut new_insts = Vec::with_capacity(replacements.len() * 4);
        for repl in replacements {
            match repl {
                SelectRepl::ZeroOne { dst, ty, inverted } => {
                    let src_bool = if inverted {
                        let nv = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::UnOp {
                            dst: nv,
                            op: IrUnOp::Not,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            val: cond,
                            site_id: 0,
                        });
                        nv
                    } else {
                        cond
                    };
                    new_insts.push(IrInst::Cast {
                        dst,
                        val: src_bool,
                        from_ty: IrType::Bool,
                        to_ty: ty,
                    });
                }
                SelectRepl::AffineU8 {
                    dst,
                    ty,
                    base,
                    shift,
                    inverted,
                } => {
                    let (b01_val, b01_ty, cond_inv) = zero_one_cond.clone().unwrap();
                    let eff_inv = inverted ^ cond_inv;
                    let steps =
                        usize::from(eff_inv) + usize::from(shift > 0) + usize::from(base != 0);
                    let mut cur = if b01_ty == ty {
                        b01_val
                    } else {
                        let d = if steps == 0 {
                            dst
                        } else {
                            let v = next_val;
                            next_val += 1;
                            v
                        };
                        new_insts.push(IrInst::Cast {
                            dst: d,
                            val: b01_val,
                            from_ty: b01_ty,
                            to_ty: ty.clone(),
                        });
                        d
                    };
                    let mut rem = steps;
                    if eff_inv {
                        rem -= 1;
                        let c1 = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::ConstInt {
                            dst: c1,
                            ty: ty.clone(),
                            val: 1,
                        });
                        let d = if rem == 0 {
                            dst
                        } else {
                            let v = next_val;
                            next_val += 1;
                            v
                        };
                        new_insts.push(IrInst::BinOp {
                            dst: d,
                            op: IrBinOp::BitXor,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: cur,
                            rhs: c1,
                            site_id: 0,
                        });
                        cur = d;
                    }
                    if shift > 0 {
                        rem -= 1;
                        let cs = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::ConstInt {
                            dst: cs,
                            ty: ty.clone(),
                            val: i64::from(shift),
                        });
                        let d = if rem == 0 {
                            dst
                        } else {
                            let v = next_val;
                            next_val += 1;
                            v
                        };
                        new_insts.push(IrInst::BinOp {
                            dst: d,
                            op: IrBinOp::Shl,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: cur,
                            rhs: cs,
                            site_id: 0,
                        });
                        cur = d;
                    }
                    if base != 0 {
                        let cb = next_val;
                        next_val += 1;
                        let base_val = if matches!(ty, IrType::Int(IntType::I8)) {
                            i64::from(base as i8)
                        } else {
                            i64::from(base)
                        };
                        new_insts.push(IrInst::ConstInt {
                            dst: cb,
                            ty: ty.clone(),
                            val: base_val,
                        });
                        new_insts.push(IrInst::BinOp {
                            dst,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty,
                            lhs: cur,
                            rhs: cb,
                            site_id: 0,
                        });
                    }
                }
            }
        }
        func.next_val = next_val;
        for inst in &func.blocks[mi].insts[..phi_count] {
            if let Some(d) = inst.dst() {
                def_inst_loc.remove(&d);
            }
        }
        func.blocks[mi].insts.splice(0..phi_count, new_insts);
        func.blocks[ci].term = Terminator::Goto(merge_id);
        for arm in kill_arms {
            dead_arms.insert(arm);
        }
        for (ii, inst) in func.blocks[mi].insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_inst_loc.insert(d, (mi, ii));
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
        any_changed = true;
    }
    if any_changed {
        func.blocks.retain(|b| !dead_arms.contains(&b.id));
    }
    any_changed
}

/// Promotes promotable locals to Pruned SSA, runs SCCP + GVN + LICM + OSR + DCE to
/// fixed point, and destructs SSA form back to non-`Phi` MIR.
pub fn optimize_function_ssa(func: &mut IrFunction) {
    optimize_function_ssa_with_config(func, &OptConfig::default());
}

/// Target-configurable variant of `optimize_function_ssa`.
pub fn optimize_function_ssa_with_config(func: &mut IrFunction, cfg: &OptConfig) {
    optimize_ssa_for_goal(func, cfg, OptGoal::default());
}

fn optimize_ssa_for_goal(func: &mut IrFunction, cfg: &OptConfig, goal: OptGoal) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    optimize_ssa_in_ssa_for_goal(func, cfg, goal);
    if !cfg.demote_cross_block_ssa {
        sink::sink_pure_defs(func, true);
    }
    crate::ssa::destruct_ssa_with_options(
        func,
        cfg.rematerialize_local_loads,
        cfg.demote_cross_block_ssa,
    );
    if !cfg.demote_cross_block_ssa {
        sink::sink_unused_header_load_locals(func);
    }
}

fn optimize_ssa_in_ssa_for_goal(func: &mut IrFunction, cfg: &OptConfig, goal: OptGoal) {
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    crate::ssa::mem2reg(func);
    let mut unswitch_done = std::collections::HashSet::new();
    let mut split_once = std::collections::HashSet::new();
    for _ in 0..6 {
        let mut changed = false;
        changed |= crate::sccp::sccp(func);
        changed |=
            crate::vrp::vrp_with_options(func, cfg.assertions_enabled, cfg.fold_narrow_mul_shr16);
        changed |= thread_phi_branches(func);
        changed |= fold_bool_select_diamonds(func);
        changed |= simplify::fold_unsigned_abs_diff_bounds(func);
        changed |= narrow_index_addr_u8_casts(func);
        changed |= crate::gvn::gvn_with_shifted_operands(func, cfg.shifted_operands);
        changed |= forward_memory_loads(func, cfg.data_layout);
        changed |= crate::select::fuse_same_cond_diamonds(func);
        changed |= crate::licm::licm_with_costs(
            func,
            cfg.remat_u16_offsets,
            !cfg.rematerialize_local_loads,
            cfg.rematerialize_local_loads,
        );
        changed |= crate::osr::osr_with_config(func, cfg.enable_osr_u8);
        changed |= dce(func);
        if cfg.unroll_small_loops {
            changed |= crate::loop_opt::unswitch_with_policy(
                func,
                cfg.avoid_stack_call_duplication,
                &mut unswitch_done,
                &mut split_once,
            );
        }
        if !changed {
            break;
        }
    }
    let default_pct = if cfg.unroll_small_loops {
        (if func.is_hot { OptGoal::Speed } else { goal }).default_unroll_pct()
    } else {
        0
    };
    if default_pct != 0 || !func.unroll_hints.is_empty() {
        for _ in 0..8 {
            let changed = crate::loop_opt::unroll_small_constant_loops_with_policy(
                func,
                default_pct,
                cfg.preserve_byte_copy_loops,
            ) || crate::loop_opt::unroll_hot_runtime_loops_2x_with_policy(
                func,
                default_pct,
                cfg.preserve_byte_copy_loops,
            );
            if !changed {
                break;
            }
            let _ = crate::sccp::sccp(func);
            let _ = crate::gvn::gvn_with_shifted_operands(func, cfg.shifted_operands);
            let _ = dce(func);
        }
    }
}
