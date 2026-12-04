//! Z80-specific MIR loop and arithmetic pre-lowering passes (`aun-z80`).
//!
//! Runs after target-independent `aun-ir` optimization and before `ProgramAnalysis` /
//! Uchiguri static RAM allocation so transformations keep exact IR semantics and scratch liveness.

mod countdown;
mod countdown_u16;
mod iv_reduce;
mod local_ssa;
mod mem_coalesce;
mod osr_byte_copy;
mod reassoc_shift;
mod sink_schedule;
mod smc;

#[cfg(test)]
mod tests;

use aun_ir::*;
pub use countdown::*;
pub use countdown_u16::*;
pub use iv_reduce::*;
pub use local_ssa::*;
pub use mem_coalesce::*;
pub use osr_byte_copy::*;
pub use reassoc_shift::*;
pub use sink_schedule::*;
use smc::*;

/// Target-independent MIR loop and SSA pre-lowering passes (Phase 1 common group,
/// staged here before lifting into `aun-ir` one pass at a time).
fn optimize_common_mir_loops(program: &mut IrProgram, is_release: bool) {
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
        convert_trip_counters_to_countdown(func);
        convert_u16_countup_to_countdown(func);
        narrow_constant_countdowns(func);
        narrow_live_u8_ranged_u16_ivs(func);
        coalesce_phi_copies(func);
        schedule_loads_near_use_with_context(func, structs, machines, globals, &program.externs);
        sink_join_copies_into_preds(func);
        // Loop rewrites above leave counters such as `n: u16 = len as u16` used only as bytes.
        if aun_ir::opt::narrow_zero_extended_locals(func) {
            aun_ir::opt::dce(func);
        }
        sink_branch_cmp_to_end(func);
    }
    drop_unused_smc_self(program);
}

/// Z80-specific MIR pre-codegen passes (IX displacement coalescing, OSR byte-copy,
/// div/rem colocation, and Z80 register-pressure/slot policies).
fn optimize_z80_specific_mir(program: &mut IrProgram) {
    let fn_ret_tys: Vec<IrType> = program.functions.iter().map(|f| f.ret_ty.clone()).collect();
    let ext_ret_tys: Vec<Option<IrType>> = program
        .externs
        .iter()
        .map(|e| e.ret.as_ref().map(|(ty, _)| ty.clone()))
        .collect();
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        coalesce_sibling_static_index_addrs(func);
        colocate_div_rem(func);
        promote_multi_use_ssa_to_slots(func, &fn_ret_tys, &ext_ret_tys);
        rematerialize_cross_block_local_loads(func);
    }
}

/// Entry point for all Z80 pre-codegen MIR optimizations: common group first, then Z80-specific.
pub fn optimize_z80_program(program: &mut IrProgram, is_release: bool) {
    optimize_common_mir_loops(program, is_release);
    optimize_z80_specific_mir(program);
}
