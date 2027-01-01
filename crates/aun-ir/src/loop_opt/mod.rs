//! Target-independent MIR loop, memory-coalescing, sinking, and SMC specialization passes (`aun-ir`).

mod address_form;
mod countdown;
mod countdown_u16;
mod countdown_u32;
mod countdown_u8_rt;
mod hoist_index;
mod iv_reduce;
mod iv_shift;
mod local_ssa;
mod mem_coalesce;
mod nested_cursor;
mod nonzero_guard;
mod osr_byte_copy;
mod reassoc_shift;
pub mod scev;
mod sink_schedule;
mod smc;
mod unroll;
mod unswitch;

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
    /// Place a pointer load after local loads and constants for the same binary operation, so
    /// that a target with memory operands can fold it.
    pub memory_operands_last: bool,
    /// Express constant pointer offsets as `FieldAddr`, for targets with displacements.
    pub constant_offsets_to_fields: bool,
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
            memory_operands_last: false,
            constant_offsets_to_fields: false,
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
            memory_operands_last: false,
            constant_offsets_to_fields: false,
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
            memory_operands_last: false,
            constant_offsets_to_fields: false,
            sink_pure_exprs: true,
        }
    }

    /// Native 16/32-bit targets (ARM, i8086): avoids counterproductive `u16 -> u8` IV narrowing.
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
            memory_operands_last: false,
            constant_offsets_to_fields: false,
            sink_pure_exprs: true,
        }
    }

    /// M68k: most values live in memory outside the few registers of a function, so loads are
    /// placed next to their uses.
    pub const fn m68k() -> Self {
        Self {
            schedule_loads: true,
            memory_operands_last: true,
            constant_offsets_to_fields: true,
            sink_pure_exprs: false,
            ..Self::wide_16_32bit(true)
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
    optimize_mir_loops_for_fns(program, policy, is_release, None);
}

/// Runs the MIR loop pipeline governed by `policy`, optionally restricted to `only_fns` (#968).
pub fn optimize_mir_loops_for_fns(
    program: &mut IrProgram,
    policy: &LoopOptPolicy,
    is_release: bool,
    only_fns: Option<&std::collections::HashSet<usize>>,
) {
    if policy.release_only && !is_release {
        return;
    }
    if only_fns.is_none() {
        specialize_smc_singleton_methods(program);
    }
    let data_layout = program.data_layout();
    let pointer_bytes = data_layout.pointer_bytes;
    let structs = &program.structs;
    let machines = &program.machines;
    let globals = &program.globals;
    let externs = &program.externs;
    let size_mode = program.opt_goal == OptGoal::Size;
    crate::parallel::par_for_each_mut_vec(&mut program.functions, |fi, func| {
        if func.blocks.is_empty() || only_fns.is_some_and(|set| !set.contains(&fi)) {
            return;
        }
        access_ref_locals_directly(func);
        thread_short_circuit_joins(func);
        if policy.lower_memset_memcpy
            && lower_memset_memcpy_loops_with_globals(func, globals, is_release)
        {
            crate::opt::simplify_cfg(func);
        }
        let split_preheaders = if policy.pointer_osr || policy.rotate_counted_loops {
            ensure_dedicated_loop_preheaders(func)
        } else {
            Vec::new()
        };
        if policy.pointer_osr {
            osr_byte_copy_loops(func, globals, is_release, pointer_bytes);
            bias_global_array_index_slots(func, is_release, false, pointer_bytes);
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
            nested_cursor::carry_nested_cursors(func, globals, is_release, pointer_bytes);
            hoist_dead_counted_loop_phi_ivs(func, is_release);
            hoist_dead_counted_loop_slot_ivs(func, is_release);
            collapse_osr_ref_aliases(func);
        }
        if policy.reduce_bitmask_shifts {
            reduce_loop_bitmask_shifts(func);
        }
        coalesce_zero_field_stores(func);
        if policy.lower_memset_memcpy {
            coalesce_field_copies(func, globals, pointer_bytes, size_mode);
        }
        if policy.sink_cold_loads {
            sink_cold_guard_spills_with_layout(func, structs, machines, globals, data_layout);
            sink_cold_loads_with_layout(func, structs, machines, globals, data_layout);
        }
        if policy.u32_countup_to_countdown {
            convert_u32_countup_to_countdown(func);
        }
        if policy.rotate_counted_loops {
            countdown::rotate_counted_loops_with_options(func, size_mode);
        }
        shift_derived_u8_iv(func);
        split_or_accumulators(func);
        if policy.narrow_u16_to_u8 {
            narrow_u16_countdown_locals(func);
        }
        countdown_u8_rt::normalize_u8_countdown_break_loops(func);
        convert_trip_counters_to_countdown(func);
        if policy.u16_countup_to_countdown {
            convert_u16_countup_to_countdown(func);
        }
        if !split_preheaders.is_empty() {
            cleanup_empty_split_preheaders(func, &split_preheaders);
        }
        if policy.narrow_u16_to_u8 {
            narrow_constant_countdowns(func);
            narrow_u16_countup_ivs(func);
            narrow_live_u8_ranged_u16_ivs(func);
        }
        nonzero_guard::fold_dominated_nonzero_guards(func);
        countdown_u8_rt::simplify_zero_init_unsigned_guards(func);
        bias_global_array_index_slots(func, is_release, true, pointer_bytes);
        coalesce_phi_copies(func);
        if policy.schedule_loads {
            schedule_loads_near_use_with_layout(
                func,
                structs,
                machines,
                globals,
                externs,
                data_layout,
            );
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
        if policy.constant_offsets_to_fields {
            address_form::constant_offsets_to_fields(func, pointer_bytes);
        }
        if policy.memory_operands_last {
            place_memory_operands_last(func);
        }
    });
    drop_unused_smc_self(program);
}

/// #896: Splits conditional-branch loop entry edges (`Branch(cond, hdr, other)`) into dedicated
/// `Goto(hdr)` preheader blocks so pointer OSR (`reduce_loop_index_addrs_impl`) and loop
/// rotation/countdown (`rotate_counted_loops` / `convert_trip_counters_to_countdown`) apply to
/// unswitched `#[hot]` loop copies whose empty preheaders were collapsed by `simplify_cfg`.
fn ensure_dedicated_loop_preheaders(func: &mut IrFunction) -> Vec<BlockId> {
    let cfg = crate::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return Vec::new();
    }
    let mut bb_idx: std::collections::HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    type IvInit = (SlotId, IrType, i64);
    let escaped = func.escaped_locals();
    let mut to_split: Vec<(BlockId, BlockId, Vec<IvInit>)> = Vec::new();
    let mut consts: std::collections::HashMap<ValueId, i64> = std::collections::HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = *inst {
                consts.insert(dst, val);
            }
        }
    }
    for nl in loops {
        let header = nl.header;
        let outside: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !nl.body.contains(p))
            .collect();
        if outside.len() != 1 {
            continue;
        }
        let pre = outside[0];
        let Some(&pre_i) = bb_idx.get(&pre) else {
            continue;
        };
        if let Terminator::Branch {
            then_bb, else_bb, ..
        } = func.blocks[pre_i].term
            && (then_bb == header) ^ (else_bb == header)
        {
            // Collect constant local initializers in `pre` for slots written inside `nl.body`
            // (e.g. loop IV `i = 0` shared across two unswitched copies) so `countdown` finds
            // a dedicated `StoreLocal(iv, init)` in each loop's own preheader.
            let mut body_written: std::collections::HashSet<SlotId> =
                std::collections::HashSet::new();
            for &bid in &nl.body {
                if let Some(&bi) = bb_idx.get(&bid) {
                    for inst in &func.blocks[bi].insts {
                        if let IrInst::StoreLocal { slot, .. } = *inst {
                            body_written.insert(slot);
                        }
                    }
                }
            }
            let mut inits: Vec<(SlotId, IrType, i64)> = Vec::new();
            let mut seen_slots: std::collections::HashSet<SlotId> =
                std::collections::HashSet::new();
            for inst in func.blocks[pre_i].insts.iter().rev() {
                if let IrInst::StoreLocal { slot, val, ty } = inst
                    && body_written.contains(slot)
                    && !escaped.get(*slot as usize).copied().unwrap_or(false)
                    && seen_slots.insert(*slot)
                    && let Some(&c) = consts.get(val)
                {
                    inits.push((*slot, ty.clone(), c));
                }
            }
            to_split.push((header, pre, inits));
        }
    }
    if to_split.is_empty() {
        return Vec::new();
    }
    let mut next_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let mut created = Vec::with_capacity(to_split.len());
    for (header, pre, inits) in to_split {
        let split_id = next_id;
        next_id += 1;
        let pre_i = bb_idx[&pre];
        if let Terminator::Branch {
            then_bb, else_bb, ..
        } = &mut func.blocks[pre_i].term
        {
            if *then_bb == header {
                *then_bb = split_id;
            } else if *else_bb == header {
                *else_bb = split_id;
            }
        }
        let hdr_i = bb_idx[&header];
        for inst in &mut func.blocks[hdr_i].insts {
            let IrInst::Phi { incoming, .. } = inst else {
                break;
            };
            for (p, _) in incoming.iter_mut() {
                if *p == pre {
                    *p = split_id;
                }
            }
        }
        let mut split_insts = Vec::with_capacity(inits.len() * 2);
        for (slot, ty, c) in inits {
            let cv = func.next_val;
            func.next_val += 1;
            split_insts.push(IrInst::ConstInt {
                dst: cv,
                ty: ty.clone(),
                val: c,
            });
            split_insts.push(IrInst::StoreLocal { slot, val: cv, ty });
        }
        bb_idx.insert(split_id, func.blocks.len());
        func.blocks.push(BasicBlock {
            id: split_id,
            insts: split_insts,
            term: Terminator::Goto(header),
        });
        created.push(split_id);
    }
    created
}

fn cleanup_empty_split_preheaders(func: &mut IrFunction, created: &[BlockId]) {
    let mut remove: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
    for &bid in created {
        let Some(pos) = func.blocks.iter().position(|b| b.id == bid) else {
            continue;
        };
        if !func.blocks[pos].insts.is_empty() {
            continue;
        }
        let Terminator::Goto(target) = func.blocks[pos].term else {
            continue;
        };
        if target == bid {
            continue;
        }
        // Only bypass if `target` has no Phi referencing `bid`.
        let target_has_phi = func
            .blocks
            .iter()
            .find(|b| b.id == target)
            .is_some_and(|tb| {
                tb.insts.iter().any(|i| {
                    matches!(i, IrInst::Phi { incoming, .. } if incoming.iter().any(|&(p, _)| p == bid))
                })
            });
        if target_has_phi {
            continue;
        }
        for bb in &mut func.blocks {
            match &mut bb.term {
                Terminator::Goto(t) if *t == bid => *t = target,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == bid {
                        *then_bb = target;
                    }
                    if *else_bb == bid {
                        *else_bb = target;
                    }
                }
                _ => {}
            }
        }
        remove.insert(bid);
    }
    if !remove.is_empty() {
        func.blocks.retain(|b| !remove.contains(&b.id));
    }
}
