//! Layer 2: Target-independent MIR optimization passes (`aun-ir::opt`).

mod bcd;
mod const_init_ldir;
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
    /// Let VRP rewrite `(a *% b) >> 16` on `i32` into the exact `fixed<i32, 16>` multiply when
    /// one operand is a sign-extended narrow value and the operand ranges prove the 32-bit
    /// product cannot overflow (both forms then agree). Only for targets with a cheap exact
    /// 32x16 multiply-high (Cortex-M33 `smulwb` / `smlawb`).
    pub fold_narrow_mul_shr16: bool,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: true,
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
            fold_narrow_mul_shr16: false,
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
            unroll_small_loops: true,
            fold_narrow_mul_shr16: false,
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
            fold_narrow_mul_shr16: false,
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
    elide_bcd_operand_snapshots(program);
    for func in &mut program.functions {
        optimize_function_with_config(func, cfg);
    }
    fold_const_rom_loads(program, cfg);
    elide_bcd_operand_snapshots(program);
    optimize_bcd_chains(program);
    crate::inline::inline_functions_with_cost_model(program, cfg, cost_model);
    fold_const_rom_loads(program, cfg);
    crate::specialize::specialize_call_contexts(program, cfg);
    if crate::tabulate::tabulate_pure_functions(program) > 0 {
        // Re-run inlining so tiny tabulated ROM lookup wrappers can inline into callers.
        crate::inline::inline_functions_with_cost_model(program, cfg, cost_model);
        fold_const_rom_loads(program, cfg);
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
    const_init_ldir::outline_const_static_init_tables(program);
    const_init_ldir::hoist_param_stores_to_local_structs(program);
    const_init_ldir::hoist_diamond_temp_slot_copies(program);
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
    if run_cleanup_loop_with_sroa_flag(func, cfg) {
        // Re-promote newly SROA'd local-array elements (e.g. FDN `h[0..8]` after full unroll)
        // into SSA registers and fold away dead array zero-initializations (#523).
        optimize_function_ssa_with_config(func, cfg);
        run_cleanup_loop(func, cfg);
    }
    if cfg.pack_bool_locals && pack_bool_locals(func) {
        run_cleanup_loop(func, cfg);
    }
}

pub(crate) fn run_cleanup_loop(func: &mut IrFunction, cfg: &OptConfig) {
    let _ = run_cleanup_loop_with_sroa_flag(func, cfg);
}

fn run_cleanup_loop_with_sroa_flag(func: &mut IrFunction, cfg: &OptConfig) -> bool {
    let mut any_sroa = false;
    for _ in 0..8 {
        let mut changed = false;
        changed |= lower_non_escaping_scalar_addr_locals(func);
        let did_sroa = sroa::sroa_local_arrays(func);
        any_sroa |= did_sroa;
        changed |= did_sroa;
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
    any_sroa
}

/// Folds pure 2-arm `if cond { 1 } else { 0 }` (and `{ 0 } else { 1 }`) SSA diamonds into
/// `Cast(cond: Bool -> Int)` (with `UnOp::Not` when inverted), eliminating branch + constant
/// materialization on every ISA (#401).
fn fold_bool_select_diamonds(func: &mut IrFunction) -> bool {
    let cfg = crate::cfg::Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (i, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, i);
    }
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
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
        if cfg.reachable_preds(then_bb) != [cond_id] || cfg.reachable_preds(else_bb) != [cond_id] {
            continue;
        }
        let (&Terminator::Goto(t_tgt), &Terminator::Goto(e_tgt)) =
            (&func.blocks[ti].term, &func.blocks[ei].term)
        else {
            continue;
        };
        if t_tgt != e_tgt {
            continue;
        }
        let merge_id = t_tgt;
        let Some(&mi) = id_to_idx.get(&merge_id) else {
            continue;
        };
        let m_preds = cfg.reachable_preds(merge_id);
        if m_preds.len() != 2 || !m_preds.contains(&then_bb) || !m_preds.contains(&else_bb) {
            continue;
        }
        // Arms may only contain `ConstInt` definitions.
        let arm_only_consts = |bi: usize| {
            func.blocks[bi]
                .insts
                .iter()
                .all(|i| matches!(i, IrInst::ConstInt { .. }))
        };
        if !arm_only_consts(ti) || !arm_only_consts(ei) {
            continue;
        }
        // Every Phi in `merge_bb` must be an integer `0`/`1` (or `1`/`0`) select.
        let phi_count = func.blocks[mi]
            .insts
            .iter()
            .take_while(|i| matches!(i, IrInst::Phi { .. }))
            .count();
        if phi_count == 0 {
            continue;
        }
        let mut replacements: Vec<(ValueId, IrType, bool)> = Vec::with_capacity(phi_count);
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
                .find(|&&(p, _)| p == then_bb)
                .map(|&(_, v)| v);
            let ev = incoming
                .iter()
                .find(|&&(p, _)| p == else_bb)
                .map(|&(_, v)| v);
            match (
                tv.and_then(|v| const_ints.get(&v).copied()),
                ev.and_then(|v| const_ints.get(&v).copied()),
            ) {
                (Some(1), Some(0)) => replacements.push((*dst, ty.clone(), false)),
                (Some(0), Some(1)) => replacements.push((*dst, ty.clone(), true)),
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
        let mut new_insts = Vec::with_capacity(replacements.len() * 2);
        for (dst, ty, inverted) in replacements {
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
        func.next_val = next_val;
        func.blocks[mi].insts.splice(0..phi_count, new_insts);
        func.blocks[ci].term = Terminator::Goto(merge_id);
        dead_arms.insert(then_bb);
        dead_arms.insert(else_bb);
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
    if func.blocks.is_empty() || func.blocks.iter().all(|b| b.insts.is_empty()) {
        return;
    }
    crate::ssa::mem2reg(func);
    let mut conjunctive_unswitched = std::collections::HashSet::new();
    for _ in 0..6 {
        let mut changed = false;
        changed |= crate::sccp::sccp(func);
        changed |=
            crate::vrp::vrp_with_options(func, cfg.assertions_enabled, cfg.fold_narrow_mul_shr16);
        changed |= thread_phi_branches(func);
        changed |= fold_bool_select_diamonds(func);
        changed |= narrow_index_addr_u8_casts(func);
        changed |= crate::gvn::gvn(func);
        changed |= forward_memory_loads(func, cfg.data_layout);
        changed |= crate::select::fuse_same_cond_diamonds(func);
        changed |= crate::licm::licm_with_options(
            func,
            !cfg.rematerialize_local_loads,
            cfg.rematerialize_local_loads,
        );
        changed |= crate::osr::osr_with_config(func, cfg.enable_osr_u8);
        changed |= dce(func);
        if cfg.unroll_small_loops {
            changed |= crate::loop_opt::unswitch_hot_invariant_loop_branches_tracking(
                func,
                &mut conjunctive_unswitched,
            );
        }
        if !changed {
            break;
        }
    }
    if cfg.unroll_small_loops {
        for _ in 0..8 {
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
