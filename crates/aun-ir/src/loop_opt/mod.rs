//! Target-independent MIR loop, memory-coalescing, sinking, and SMC specialization passes (`aun-ir`).

mod countdown;
mod countdown_u16;
mod countdown_u32;
mod countdown_u8_rt;
mod hoist_index;
mod iv_reduce;
mod iv_shift;
mod local_ssa;
mod mem_coalesce;
mod nonzero_guard;
mod osr_byte_copy;
mod reassoc_shift;
mod sink_schedule;
mod slot_passes;
mod smc;
mod unroll;
mod unswitch;
mod volatile_copy;
pub use volatile_copy::*;

use crate::*;
pub use countdown::*;
pub use countdown_u16::*;
pub use countdown_u32::*;
pub use hoist_index::*;
pub use iv_reduce::*;
pub use iv_shift::*;
pub use local_ssa::*;
pub use mem_coalesce::*;
pub use nonzero_guard::is_slot_proven_nonzero_at;
pub use osr_byte_copy::*;
pub use reassoc_shift::*;
pub use sink_schedule::*;
pub use slot_passes::*;
pub use smc::*;
pub use unroll::*;
pub use unswitch::*;

/// Target-configurable policy governing which passes in [`optimize_mir_loops_with_policy`]
/// are enabled for a given architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopOptPolicy {
    /// Only run the post-opt loop pipeline in release builds.
    pub release_only: bool,
    /// Run SMC singleton specialization and constant/single-caller `StateDispatch` folding
    /// *before* `optimize_program_with_config` so inlining/SCCP/GVN simplify them.
    pub pre_opt_smc_fold: bool,
    /// Lower constant fill/copy loops to `IrInst::MemSet` / `IrInst::MemCopy`.
    pub lower_memset_memcpy: bool,
    /// Run pointer OSR and loop index-address strength reduction passes.
    pub pointer_osr: bool,
    /// Maximum stepped OSR pointers per loop (`3` default, `5` on `pi32v2`).
    pub max_osr_ptrs_per_loop: usize,
    /// Allow multi-array static OSR on unrolled (`step > 1`) 32-bit loops.
    pub osr_multi_array_unrolled: bool,
    /// Reduce loop bitmask shifts (`1 << i` -> `mask <<= 1`).
    pub reduce_bitmask_shifts: bool,
    /// Sink cold guard spills and cold loads out of hot loop bodies.
    pub sink_cold_loads: bool,
    /// Rotate counted loops (`while` -> guarded `do-while`).
    pub rotate_counted_loops: bool,
    /// Narrow `u16` induction variables and countdown locals to `u8` (8-bit targets).
    pub narrow_u16_to_u8: bool,
    /// Convert `u16` count-up loops to countdown.
    pub u16_countup_to_countdown: bool,
    /// Convert dead `u32` count-up loops (`step == 1|2`) to rotated countdowns (`DJNZ`).
    pub u32_countup_to_countdown: bool,
    /// Schedule loads near use and sink join copies into predecessors.
    pub schedule_loads: bool,
    /// Sink pure expressions into branches.
    pub sink_pure_exprs: bool,
}

impl LoopOptPolicy {
    /// Full 8-bit speed/size loop pipeline (used by Z80).
    pub const fn full_8bit() -> Self {
        Self {
            release_only: false,
            pre_opt_smc_fold: false,
            lower_memset_memcpy: true,
            pointer_osr: true,
            max_osr_ptrs_per_loop: 3,
            osr_multi_array_unrolled: false,
            reduce_bitmask_shifts: true,
            sink_cold_loads: true,
            rotate_counted_loops: true,
            narrow_u16_to_u8: true,
            u16_countup_to_countdown: true,
            u32_countup_to_countdown: false,
            schedule_loads: true,
            sink_pure_exprs: false,
        }
    }

    /// Size-focused 8-bit loop pipeline for MCS-51 (skips loop rotation / pointer-OSR
    /// that fight folded XData base-immediate addressing).
    pub const fn mcs51() -> Self {
        Self {
            release_only: true,
            pre_opt_smc_fold: true,
            lower_memset_memcpy: true,
            pointer_osr: false,
            max_osr_ptrs_per_loop: 3,
            osr_multi_array_unrolled: false,
            reduce_bitmask_shifts: false,
            sink_cold_loads: false,
            rotate_counted_loops: false,
            narrow_u16_to_u8: true,
            u16_countup_to_countdown: false,
            u32_countup_to_countdown: false,
            schedule_loads: false,
            sink_pure_exprs: true,
        }
    }

    /// 8-bit accumulator/direct-page targets (MOS 6502, WDC 65816, SPC700).
    pub const fn accumulator_8bit() -> Self {
        Self {
            release_only: true,
            pre_opt_smc_fold: true,
            lower_memset_memcpy: true,
            pointer_osr: true,
            max_osr_ptrs_per_loop: 3,
            osr_multi_array_unrolled: false,
            reduce_bitmask_shifts: true,
            sink_cold_loads: false,
            rotate_counted_loops: true,
            narrow_u16_to_u8: true,
            u16_countup_to_countdown: true,
            u32_countup_to_countdown: false,
            schedule_loads: false,
            sink_pure_exprs: true,
        }
    }

    /// Native 16/32-bit targets (M68k, i8086): avoids counterproductive `u16 -> u8` IV narrowing.
    pub const fn wide_16_32bit(lower_memset_memcpy: bool) -> Self {
        Self {
            release_only: true,
            pre_opt_smc_fold: true,
            lower_memset_memcpy,
            pointer_osr: true,
            max_osr_ptrs_per_loop: 3,
            osr_multi_array_unrolled: false,
            reduce_bitmask_shifts: false,
            sink_cold_loads: false,
            rotate_counted_loops: true,
            narrow_u16_to_u8: false,
            u16_countup_to_countdown: false,
            u32_countup_to_countdown: false,
            schedule_loads: false,
            sink_pure_exprs: true,
        }
    }

    /// JieLi `pi32v2` 32-bit DSP loop pipeline: supports up to 5 stepped pointers on 2x-unrolled
    /// loops (since RMW `[rB+imm] += rD` caps at +124) and lowers dead `u32` loops to `DJNZ`.
    pub const fn pi32v2() -> Self {
        Self {
            max_osr_ptrs_per_loop: 5,
            osr_multi_array_unrolled: true,
            u32_countup_to_countdown: true,
            ..Self::wide_16_32bit(false)
        }
    }
}

/// Runs the target-independent MIR loop, memory-coalescing, sinking, and SSA cleanup
/// pipeline with the full 8-bit policy.
pub fn optimize_common_mir_loops(program: &mut IrProgram, is_release: bool) {
    optimize_mir_loops_with_policy(program, &LoopOptPolicy::full_8bit(), is_release);
}

/// Runs the MIR loop, memory-coalescing, sinking, and SSA cleanup pipeline governed by `policy`.
pub fn optimize_mir_loops_with_policy(
    program: &mut IrProgram,
    policy: &LoopOptPolicy,
    is_release: bool,
) {
    if policy.release_only && !is_release {
        return;
    }
    specialize_smc_singleton_methods(program);
    let pointer_bytes = program.data_layout().pointer_bytes;
    let structs = &program.structs;
    let machines = &program.machines;
    let globals = &program.globals;
    let externs = &program.externs;
    let local_ranges = &program.local_ranges;
    let size_mode = program.opt_goal == OptGoal::Size;
    crate::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
        if func.blocks.is_empty() {
            return;
        }
        access_ref_locals_directly(func);
        thread_short_circuit_joins(func);
        if policy.lower_memset_memcpy
            && lower_memset_memcpy_loops_with_globals(func, globals, is_release)
        {
            crate::opt::simplify_cfg(func);
        }
        if policy.pointer_osr {
            bias_global_array_index_slots(func, is_release, false);
            osr_byte_copy_loops(func, globals, is_release);
            reassociate_base_disp_with_ptr_size(func, pointer_bytes);
            hoist_invariant_static_index_addrs(func, is_release);
            hoist_loop_invariant_index_offsets(func, is_release, pointer_bytes);
            reduce_loop_index_addrs_impl(
                func,
                globals,
                is_release,
                pointer_bytes,
                policy.max_osr_ptrs_per_loop,
                policy.osr_multi_array_unrolled,
                !policy.u32_countup_to_countdown,
            );
            hoist_dead_counted_loop_phi_ivs(func, is_release);
            hoist_dead_counted_loop_slot_ivs(func, is_release);
            collapse_osr_ref_aliases(func);
        }
        if policy.reduce_bitmask_shifts {
            reduce_loop_bitmask_shifts(func);
        }
        coalesce_zero_field_stores(func);
        if policy.sink_cold_loads {
            sink_cold_guard_spills_with_context(func, structs, machines, globals);
            sink_cold_loads_with_context(func, structs, machines, globals);
        }
        if policy.u32_countup_to_countdown {
            convert_u32_countup_to_countdown(func);
        }
        if policy.rotate_counted_loops {
            rotate_counted_loops_with_options(func, size_mode);
        }
        shift_derived_u8_iv(func);
        split_or_accumulators(func);
        if policy.narrow_u16_to_u8 {
            narrow_u16_countdown_locals(func);
        }
        convert_trip_counters_to_countdown(func);
        if policy.u16_countup_to_countdown {
            convert_u16_countup_to_countdown(func);
        }
        if policy.narrow_u16_to_u8 {
            narrow_constant_countdowns(func);
            narrow_u16_countup_ivs(func);
            narrow_live_u8_ranged_u16_ivs(func);
        }
        nonzero_guard::fold_dominated_nonzero_guards_with_ranges(func, local_ranges);
        bias_global_array_index_slots(func, is_release, true);
        coalesce_phi_copies(func);
        if policy.schedule_loads {
            schedule_loads_near_use_with_context(func, structs, machines, globals, externs);
            sink_join_copies_into_preds(func);
        }
        // Loop rewrites above leave counters such as `n: u16 = len as u16` used only as bytes.
        if policy.narrow_u16_to_u8 && crate::opt::narrow_zero_extended_locals(func) {
            crate::opt::dce(func);
        }
        if policy.sink_pure_exprs {
            sink_pure_exprs_into_branches(func);
        }
        sink_branch_cmp_to_end(func);
    });
    drop_unused_smc_self(program);
}
