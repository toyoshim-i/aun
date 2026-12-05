//! Target-independent MIR loop, memory-coalescing, sinking, and SMC specialization passes (`aun-ir`).

mod countdown;
mod countdown_u16;
mod iv_reduce;
mod local_ssa;
mod mem_coalesce;
mod osr_byte_copy;
mod reassoc_shift;
mod sink_schedule;
mod smc;

use crate::*;
pub use countdown::*;
pub use countdown_u16::*;
pub use iv_reduce::*;
pub use local_ssa::*;
pub use mem_coalesce::*;
pub use osr_byte_copy::*;
pub use reassoc_shift::*;
pub use sink_schedule::*;
pub use smc::*;

/// Runs the target-independent MIR loop, memory-coalescing, sinking, and SSA cleanup
/// pipeline shared across 8/16-bit backends.
pub fn optimize_common_mir_loops(program: &mut IrProgram, is_release: bool) {
    specialize_smc_singleton_methods(program);
    let structs = &program.structs;
    let machines = &program.machines;
    let globals = &program.globals;
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        access_ref_locals_directly(func);
        thread_short_circuit_joins(func);
        lower_memset_memcpy_loops_with_globals(func, globals, is_release);
        osr_byte_copy_loops(func, globals, is_release);
        reassociate_base_disp(func);
        hoist_invariant_static_index_addrs(func, is_release);
        reduce_loop_index_addrs_with_globals(func, globals, is_release);
        collapse_osr_ref_aliases(func);
        reduce_loop_bitmask_shifts(func);
        coalesce_zero_field_stores(func);
        sink_cold_guard_spills_with_context(func, structs, machines, globals);
        sink_cold_loads_with_context(func, structs, machines, globals);
        rotate_counted_loops(func);
        narrow_u16_countdown_locals(func);
        convert_trip_counters_to_countdown(func);
        convert_u16_countup_to_countdown(func);
        narrow_constant_countdowns(func);
        narrow_u16_countup_ivs(func);
        narrow_live_u8_ranged_u16_ivs(func);
        coalesce_phi_copies(func);
        schedule_loads_near_use_with_context(func, structs, machines, globals, &program.externs);
        sink_join_copies_into_preds(func);
        // Loop rewrites above leave counters such as `n: u16 = len as u16` used only as bytes.
        if crate::opt::narrow_zero_extended_locals(func) {
            crate::opt::dce(func);
        }
        sink_branch_cmp_to_end(func);
    }
    drop_unused_smc_self(program);
}
