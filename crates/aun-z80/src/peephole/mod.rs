//! Z80 peephole optimizer over typed instructions and emission metadata.
//!
//! Transformations are strictly local within basic blocks (never crossing labels
//! or directives) and preserve Z80 flag semantics.
//!
//! **IR-First Policy (see `AGENTS.md`)**: Keep this pass strictly local to Z80 instruction
//! cleanups. Put target-independent CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

use crate::lir::builder as b;
use crate::lir::{LirEmission, LirInst, LirItem, LirLine, LirRegion};
use std::collections::{HashMap, HashSet};
mod buffer;
use buffer::LineBuffer;

mod cfg;
mod context;
mod fn_cache;
pub(crate) use fn_cache::Stage1FnCache;
mod global_reload;
mod hal_cleanups;
mod isr_dedup;
mod late_peep;
mod ldir_stride;
pub(crate) use isr_dedup::{fold_identical_isr_clones, prune_unused_isr_main_saves};
mod view;
pub(crate) use view::instruction_view;
use view::{Operand, OperandValue};
mod aligned256_lut;
mod bit_ops;
mod index_copy;
pub(crate) mod liveness;
mod local;
mod loop_bresenham;
mod loop_bresenham_ix;
mod loop_cursor_cold;
mod loop_djnz;
mod loop_djnz_hoist;
pub(crate) use loop_djnz::expand_hot_ldir_to_ldi8;
mod loop_hl;
mod loop_ldir;
mod loop_shift_ptr;
mod loop_u8_spill;
mod mem_rmw;
mod opt_wave;
mod pair_copy;
mod param_spill_sink;
mod push_af_elim;
mod ram_roundtrip;
mod reg_cache;
mod shrink_wrap;
mod size_peep;
mod size_rules;
mod spill;
mod static_copy;
#[cfg(test)]
mod tests;

use cfg::optimize_cfg;
use index_copy::{
    eliminate_redundant_index_reg_copies, fuse_bool_materialization_branches,
    rewrite_live_ix_ram_reloads,
};
use local::run_pass;
use pair_copy::optimize_pair_copies;
use reg_cache::eliminate_redundant_reg_reloads_with_bc;
use spill::{
    coalesce_duplicate_private_spills, coalesce_forward_store_copies,
    eliminate_dead_scratch_stores, hoist_loop_invariant_ix_iy_stride_de, hoist_zero_reg_b,
    promote_entry_16bit_spills_to_hl_or_stack, promote_leaf_u8_spills_to_hl,
    promote_single_block_spills_to_regs, promote_single_block_spills_to_stack,
    rematerialize_indexed_spills,
};

/// Runs peephole optimization passes on Aun-generated Z80 assembly until convergence.
pub fn optimize_asm(src: &str) -> String {
    optimize_asm_per_fn(src, &HashMap::new())
}

/// Runs peephole optimization plus per-function dead private-slot store elimination,
/// single-block scratch DCE, single-block `BC` spill promotion, and `ret`-tail merging.
pub fn optimize_asm_per_fn(
    src: &str,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> String {
    optimize_asm_with_sb(src, fn_private_ranges, &HashMap::new())
}

pub fn optimize_asm_with_sb(
    src: &str,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> String {
    optimize_asm_full(src, fn_private_ranges, fn_sb_ranges, &HashSet::new())
}

pub fn optimize_asm_full(
    src: &str,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
) -> String {
    let lines = LirLine::parse_legacy_lines(&src.lines().map(String::from).collect::<Vec<_>>());
    let lines = optimize_lines(
        lines,
        fn_private_ranges,
        fn_sb_ranges,
        no_bc_fns,
        None,
        false,
        None,
    );
    let mut out = LirLine::into_legacy_lines(lines).join("\n");
    if src.ends_with('\n') {
        out.push('\n');
    }
    out
}

pub(crate) fn build_fn_sb_ranges(
    analysis: &crate::analysis::ProgramAnalysis,
    layout: &crate::uchiguri::RamLayout,
) -> HashMap<String, (u16, u16)> {
    let mut out = HashMap::new();
    for frame in &layout.fn_frames {
        if let Some(&r) = layout.fn_sb_scratch_ranges.get(&frame.func_id) {
            let sym = crate::analysis::z80_sym(&frame.name);
            if analysis
                .fns
                .get(frame.func_id as usize)
                .is_some_and(|fa| fa.has_ix_static_fast_entry)
            {
                out.insert(format!("{sym}__ix"), r);
            }
            out.insert(sym, r);
        }
    }
    out
}

/// Resolves concrete private RAM byte ranges `[addr, addr + size)` for a VMIR-compiled function,
/// excluding any slot that is `addr_taken`, referenced by `VmirInst::FrameAddr`, or byte-overlapping
/// any such indirect-addressed slot (matching `vmir::lower::emit_vmir_compiled_fn_with_ctx` slot
/// address resolution and the legacy `#1015` overlap guard).
pub(crate) fn collect_vmir_private_ranges(
    compiled: &crate::vmir::isel::VmirCompiledFn,
    func_id: u32,
    locals_base: u16,
    layout: &crate::uchiguri::RamLayout,
) -> Vec<(u16, u16)> {
    let mut frame_addr_slots: HashSet<crate::vmir::FrameSlotId> = HashSet::new();
    for block in &compiled.vmir.blocks {
        for inst in &block.insts {
            if let crate::vmir::VmirInst::FrameAddr { slot, .. } = inst {
                frame_addr_slots.insert(*slot);
            }
        }
    }
    let resolve_slot_span = |slot: &crate::vmir::FrameSlotInfo| -> Option<(u16, u16)> {
        if slot.size == 0 {
            return None;
        }
        let &rel_off = compiled.slot_offsets.get(&slot.id)?;
        let addr = match slot.kind {
            crate::vmir::FrameSlotKind::Local(lid) => layout
                .slot_addrs
                .get(&(func_id, lid))
                .copied()
                .unwrap_or_else(|| locals_base.wrapping_add(rel_off)),
            _ => locals_base.wrapping_add(rel_off),
        };
        Some((addr, addr.wrapping_add(slot.size)))
    };
    let indirect_ranges: Vec<(u16, u16)> = compiled
        .vmir
        .frame_slots
        .iter()
        .filter_map(|slot| {
            if slot.addr_taken || frame_addr_slots.contains(&slot.id) {
                resolve_slot_span(slot)
            } else {
                None
            }
        })
        .collect();
    let mut ranges: Vec<(u16, u16)> = Vec::new();
    for slot in &compiled.vmir.frame_slots {
        if slot.addr_taken || frame_addr_slots.contains(&slot.id) {
            continue;
        }
        if let Some((addr, end)) = resolve_slot_span(slot) {
            let overlaps_indirect = indirect_ranges
                .iter()
                .any(|&(is, ie)| addr < ie && end > is);
            if !overlaps_indirect {
                ranges.push((addr, end));
            }
        }
    }
    ranges
}

pub(crate) fn build_fn_private_ranges(
    program: &aun_ir::IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
    layout: &crate::uchiguri::RamLayout,
) -> HashMap<String, Vec<(u16, u16)>> {
    let mut fn_private_ranges: HashMap<String, Vec<(u16, u16)>> = HashMap::new();
    for frame in &layout.fn_frames {
        let fa = analysis.fns.get(frame.func_id as usize);
        let ranges: Vec<(u16, u16)> = if let Some(compiled) = analysis.vmir_fns.get(&frame.func_id)
        {
            collect_vmir_private_ranges(compiled, frame.func_id, frame.locals_base, layout)
        } else {
            let mut ranges: Vec<(u16, u16)> = Vec::new();
            if frame.scratch_size > 0 {
                ranges.push((
                    frame.scratch_base,
                    frame.scratch_base.wrapping_add(frame.scratch_size),
                ));
            }
            if let Some(func) = program.functions.get(frame.func_id as usize)
                && let Some(fa) = fa
            {
                // Defense-in-depth (#1015): collect escaped local byte ranges so no private range
                // can ever overlap an address-taken local even if slots share offsets.
                let escaped_ranges: Vec<(u16, u16)> = func
                    .locals
                    .iter()
                    .enumerate()
                    .filter_map(|(slot_idx, local)| {
                        if fa.escaped_locals.get(slot_idx).copied().unwrap_or(false)
                            && let Some(&addr) = layout.slot_addrs.get(&(func.id, local.id))
                        {
                            let sz = program.type_size(&local.ty);
                            (sz > 0).then_some((addr, addr.wrapping_add(sz)))
                        } else {
                            None
                        }
                    })
                    .collect();
                for (slot_idx, local) in func.locals.iter().enumerate() {
                    if !fa.escaped_locals[slot_idx]
                        && let Some(&addr) = layout.slot_addrs.get(&(func.id, local.id))
                    {
                        let sz = program.type_size(&local.ty);
                        if sz > 0 {
                            let end = addr.wrapping_add(sz);
                            let overlaps_escaped =
                                escaped_ranges.iter().any(|&(es, ee)| addr < ee && end > es);
                            if !overlaps_escaped {
                                ranges.push((addr, end));
                            }
                        }
                    }
                }
            }
            ranges
        };
        // Always register every top-level function symbol so `partition_fn_spans` sees
        // every function boundary even when a callee has zero private RAM ranges.
        let sym = crate::analysis::z80_sym(&frame.name);
        if fa.is_some_and(|a| a.has_ix_static_fast_entry) {
            fn_private_ranges.insert(format!("{sym}__ix"), ranges.clone());
        }
        fn_private_ranges.insert(sym, ranges);
    }
    fn_private_ranges
}

#[cfg(test)]
pub(crate) fn optimize_lir_full(
    stream: LirEmission,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
) -> LirEmission {
    optimize_lir_full_with_goal(
        stream,
        fn_private_ranges,
        fn_sb_ranges,
        no_bc_fns,
        remat_info,
        false,
    )
}

pub(crate) use context::{ModuleCalleeSummaries, SingleFnSummary};

pub(crate) fn optimize_lir_full_with_goal(
    stream: LirEmission,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    size_mode: bool,
) -> LirEmission {
    optimize_lir_full_with_goal_and_cache(
        stream,
        fn_private_ranges,
        fn_sb_ranges,
        no_bc_fns,
        remat_info,
        size_mode,
        None,
    )
}

pub(crate) fn optimize_lir_full_with_goal_and_cache(
    stream: LirEmission,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    size_mode: bool,
    stage1_cache: Option<&Stage1FnCache>,
) -> LirEmission {
    LirEmission::from_lines(optimize_lines(
        stream.into_lines(),
        fn_private_ranges,
        fn_sb_ranges,
        no_bc_fns,
        remat_info,
        size_mode,
        stage1_cache,
    ))
}

thread_local! {
    static SUPPRESS_PEEP_TIMING_NOTE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn with_suppressed_peep_note<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SUPPRESS_PEEP_TIMING_NOTE.with(|c| c.set(self.0));
        }
    }
    let prev = SUPPRESS_PEEP_TIMING_NOTE.with(|c| c.replace(true));
    let _guard = Reset(prev);
    f()
}

/// Runs full single-function Stage-1 + Stage-2 peepholes for `VmirCostProbe` using
/// precomputed `full_summaries` instead of appending and re-optimizing raw callee bodies
/// (#1016, #1017). Returns `(optimized_stream, post_stage1_summary)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_single_fn_for_probe(
    stream: LirEmission,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    full_summaries: std::sync::Arc<ModuleCalleeSummaries>,
    need_summary: bool,
) -> (LirEmission, Option<SingleFnSummary>) {
    with_suppressed_peep_note(|| {
        let lines = stream.into_lines();
        let stage1 = context::with_module_callee_summaries_entry_dead_only(
            std::sync::Arc::clone(&full_summaries),
            || {
                optimize_chunk_intra(
                    lines.into(),
                    fn_private_ranges,
                    fn_sb_ranges,
                    no_bc_fns,
                    remat_info,
                    None,
                )
            },
        );
        let summary = need_summary
            .then(|| context::summarize_single_fn(&stage1, fn_private_ranges, &full_summaries));
        let mut out = context::with_module_callee_summaries(full_summaries, || {
            optimize_chunk_inter(stage1.into(), fn_private_ranges, no_bc_fns)
        });
        size_rules::forward_spilled_reg_reloads(&mut out);
        for line in &mut out {
            line.strip_asm_begin_annotations();
        }
        (LirEmission::from_lines(out), summary)
    })
}

/// Runs only Stage-1 intra-procedural peepholes on a non-candidate callee to extract its
/// [`SingleFnSummary`] for higher-wave callers in `VmirCostProbe` (#1016, #1017).
pub(crate) fn summarize_single_fn_for_probe(
    stream: LirEmission,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    full_summaries: std::sync::Arc<ModuleCalleeSummaries>,
) -> SingleFnSummary {
    with_suppressed_peep_note(|| {
        let lines = stream.into_lines();
        let stage1 = context::with_module_callee_summaries_entry_dead_only(
            std::sync::Arc::clone(&full_summaries),
            || {
                optimize_chunk_intra(
                    lines.into(),
                    fn_private_ranges,
                    fn_sb_ranges,
                    no_bc_fns,
                    remat_info,
                    None,
                )
            },
        );
        context::summarize_single_fn(&stage1, fn_private_ranges, &full_summaries)
    })
}

fn is_uncond_term_line(line: &LirLine) -> bool {
    matches!(
        &line.item,
        LirItem::Inst(
            LirInst::Ret(None)
                | LirInst::Reti
                | LirInst::Retn
                | LirInst::Jp { cond: None, .. }
                | LirInst::Jr { cond: None, .. }
                | LirInst::JpInd(_)
        )
    )
}

fn collect_ram_keys_in_chunk(lines: &[LirLine]) -> HashSet<String> {
    let mut keys = HashSet::new();
    for line in lines {
        let LirItem::Inst(inst) = &line.item else {
            continue;
        };
        match inst {
            LirInst::LdMem8 { addr, .. }
            | LirInst::StMem8 { addr, .. }
            | LirInst::Ld16Mem { addr, .. }
            | LirInst::St16Mem { addr, .. } => {
                if addr.symbol() == Some("__aun_ram") {
                    keys.insert(addr.format_zilog());
                }
            }
            LirInst::Raw(raw) => {
                let code = raw.split(';').next().unwrap_or(raw);
                if let Some(idx) = code.find("(__aun_ram")
                    && let Some(end) = code[idx..].find(')')
                {
                    keys.insert(code[idx + 1..idx + end].trim().to_string());
                }
            }
            _ => {}
        }
    }
    keys
}

fn optimize_lines(
    lines: Vec<LirLine>,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    size_mode: bool,
    stage1_cache: Option<&Stage1FnCache>,
) -> Vec<LirLine> {
    // Partition into independent per-function chunks so each function converges in its own
    // fixed-point loop and runs in parallel via `aun_ir::lir_opt::run_parallel_fn_peephole`.
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let raw_spans = index_copy::collect_fn_spans(&lines, &kinds);
    let mut merged_spans: Vec<(usize, usize, bool, Option<&str>)> =
        Vec::with_capacity(raw_spans.len());
    for (s, e) in raw_spans {
        let has_code = lines[s..e]
            .iter()
            .any(|l| matches!(l.item, LirItem::Inst(_)));
        let starts_with_data_words = lines[s..e]
            .first()
            .is_some_and(|l| matches!(l.item, LirItem::DataWords(_)));
        let first_lbl = match &kinds[s] {
            RuleKind::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        };
        if let Some(prev) = merged_spans.last_mut()
            && prev.2
        {
            if starts_with_data_words || first_lbl.is_some_and(|lbl| is_intra_fn_label(lbl, prev.3))
            {
                // Keep inline `.dw` jump tables and trailing intra-function labels attached to
                // the preceding function chunk so `optimize_cfg` sees all intra-fn references.
                prev.1 = e;
                continue;
            }
            if has_code {
                let prev_ends_uncond = lines[prev.0..prev.1]
                    .iter()
                    .rev()
                    .find(|l| matches!(l.item, LirItem::Inst(_)))
                    .is_some_and(is_uncond_term_line);
                if !prev_ends_uncond {
                    prev.1 = e;
                    continue;
                }
            }
        }
        merged_spans.push((s, e, has_code, first_lbl));
    }

    let code_chunk_count = merged_spans.iter().filter(|c| c.2).count();
    if code_chunk_count <= 1 {
        let _t_peep = aun_ir::timings::phase_detail("z80::peephole", || {
            format!("{} lines, {} fns", lines.len(), code_chunk_count)
        });
        let fn_cache_dir = aun_ir::disk_cache::active_cache_dir();
        let stage1 = if code_chunk_count == 1
            && lines.len() >= 4
            && (stage1_cache.is_some() || fn_cache_dir.is_some())
        {
            let empty_multi = HashSet::new();
            let empty_summaries = context::ModuleCalleeSummaries::default();
            let empty_dead_regs = HashMap::new();
            let key = fn_cache::compute_z80_fn_key(
                &lines,
                None,
                size_mode,
                fn_private_ranges,
                fn_sb_ranges,
                no_bc_fns,
                &empty_multi,
                &empty_summaries,
                &empty_dead_regs,
                remat_info,
            );
            if let Some(cached) = stage1_cache.and_then(|c| c.get(&key)) {
                cached
            } else if let Some(dir) = &fn_cache_dir
                && let Some(bytes) = aun_ir::disk_cache::read_fn_bytes(dir, &key)
                && let Some(cached) = fn_cache::decode_lir_lines(&bytes)
            {
                if let Some(cache) = stage1_cache {
                    cache.insert(key, &cached);
                }
                cached
            } else {
                let opt = optimize_chunk_intra(
                    lines.into(),
                    fn_private_ranges,
                    fn_sb_ranges,
                    no_bc_fns,
                    remat_info,
                    None,
                );
                if let Some(dir) = &fn_cache_dir {
                    let encoded = fn_cache::encode_lir_lines(&opt);
                    let _ = aun_ir::disk_cache::write_fn_bytes(dir, &key, &encoded);
                }
                if let Some(cache) = stage1_cache {
                    cache.insert(key, &opt);
                }
                opt
            }
        } else {
            optimize_chunk_intra(
                lines.into(),
                fn_private_ranges,
                fn_sb_ranges,
                no_bc_fns,
                remat_info,
                None,
            )
        };
        let mut out = optimize_chunk_inter(stage1.into(), fn_private_ranges, no_bc_fns);
        size_rules::forward_spilled_reg_reloads(&mut out);
        for line in &mut out {
            line.strip_asm_begin_annotations();
        }
        return out;
    }

    let uchiguri_equ: Option<LirLine> = lines
        .iter()
        .find(|l| matches!(&l.item, LirItem::Equ(name, _) if name == "__aun_ram"))
        .cloned();

    // Identify `(__aun_ram ...)` slots referenced in >= 2 distinct chunks so `fold_loop_counter_spill`
    // never treats a cross-function global as a private loop counter spill.
    let mut key_chunk_counts: HashMap<String, usize> = HashMap::new();
    for &(s, e, _, _) in &merged_spans {
        for key in collect_ram_keys_in_chunk(&lines[s..e]) {
            *key_chunk_counts.entry(key).or_default() += 1;
        }
    }
    let multi_fn_ram_syms: HashSet<String> = key_chunk_counts
        .into_iter()
        .filter_map(|(k, c)| (c >= 2).then_some(k))
        .collect();

    let callee_dead_regs = context::compute_callee_entry_dead_regs(&lines);
    let stage1_summaries = context::ModuleCalleeSummaries::entry_dead_only(
        std::sync::Arc::unwrap_or_clone(callee_dead_regs.clone()),
    );
    let empty_summaries = std::sync::Arc::new(context::ModuleCalleeSummaries::default());

    let mut units: Vec<aun_ir::lir_opt::FnUnit<LirLine>> = Vec::with_capacity(merged_spans.len());
    let mut cursor = 0usize;
    let mut iter_lines = lines.into_iter();
    for (s, e, has_code, _) in merged_spans {
        debug_assert_eq!(cursor, s);
        let len = e - s;
        let chunk: Vec<LirLine> = iter_lines.by_ref().take(len).collect();
        cursor = e;
        if has_code {
            units.push(aun_ir::lir_opt::FnUnit::code(chunk));
        } else {
            units.push(aun_ir::lir_opt::FnUnit::non_code(chunk));
        }
    }

    // Stage 1: per-function intra-procedural peepholes (parallel + in-memory & disk-cached).
    // Running all spill/HL/DE-introducing passes BEFORE computing `hal_callee_summaries` ensures
    // callers never see stale pre-peephole clobber summaries (#775).
    let fn_cache_dir = aun_ir::disk_cache::active_cache_dir();
    let fn_cache_hits = std::sync::atomic::AtomicUsize::new(0);
    let fn_cache_misses = std::sync::atomic::AtomicUsize::new(0);
    let mut stage1_units = units;
    aun_ir::parallel::par_for_each_mut_vec(&mut stage1_units, |_, unit| {
        if !unit.is_code {
            return;
        }
        let mut chunk = std::mem::take(&mut unit.items);
        let cache_key = ((stage1_cache.is_some() || fn_cache_dir.is_some()) && chunk.len() >= 4)
            .then(|| {
                fn_cache::compute_z80_fn_key(
                    &chunk,
                    uchiguri_equ.as_ref(),
                    size_mode,
                    fn_private_ranges,
                    fn_sb_ranges,
                    no_bc_fns,
                    &multi_fn_ram_syms,
                    &empty_summaries,
                    &callee_dead_regs,
                    remat_info,
                )
            });
        if let Some(ref key) = cache_key {
            if let Some(cached) = stage1_cache.and_then(|c| c.get(key)) {
                unit.items = cached;
                return;
            }
            if let Some(dir) = &fn_cache_dir
                && let Some(bytes) = aun_ir::disk_cache::read_fn_bytes(dir, key)
                && let Some(cached) = fn_cache::decode_lir_lines(&bytes)
            {
                fn_cache_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Some(cache) = stage1_cache {
                    cache.insert(key.clone(), &cached);
                }
                unit.items = cached;
                return;
            }
        }
        let prepended_equ = if let Some(ref eq) = uchiguri_equ
            && detect_uchiguri_base(&chunk).is_none()
        {
            chunk.insert(0, eq.clone());
            true
        } else {
            false
        };
        let mut opt = context::with_module_callee_summaries(stage1_summaries.clone(), || {
            optimize_chunk_intra(
                chunk.into(),
                fn_private_ranges,
                fn_sb_ranges,
                no_bc_fns,
                remat_info,
                Some(&multi_fn_ram_syms),
            )
        });
        if prepended_equ
            && opt
                .first()
                .is_some_and(|l| matches!(&l.item, LirItem::Equ(name, _) if name == "__aun_ram"))
        {
            opt.remove(0);
        }
        if let Some(key) = cache_key {
            if let Some(dir) = &fn_cache_dir {
                let encoded = fn_cache::encode_lir_lines(&opt);
                let _ = aun_ir::disk_cache::write_fn_bytes(dir, &key, &encoded);
                fn_cache_misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(cache) = stage1_cache {
                cache.insert(key, &opt);
            }
        }
        unit.items = opt;
    });
    if fn_cache_dir.is_some() {
        let h = fn_cache_hits.load(std::sync::atomic::Ordering::Relaxed);
        let m = fn_cache_misses.load(std::sync::atomic::Ordering::Relaxed);
        if h + m > 0 {
            aun_ir::timings::note(|| format!("z80::peephole::fn_cache hits={h} misses={m}"));
        }
    }

    // Recompute module callee summaries on the post-Stage-1 LIR so inter-procedural passes in
    // Stage 2 see every scratch register (`H`/`L`/`D`/`E`/etc.) introduced by Stage 1 (#775).
    let stage1_flat: Vec<LirLine> = stage1_units
        .iter()
        .flat_map(|u| u.items.iter().cloned())
        .collect();
    let hal_callee_summaries =
        context::compute_module_callee_summaries(&stage1_flat, fn_private_ranges);
    drop(stage1_flat);

    let mut out = aun_ir::lir_opt::run_parallel_fn_peephole(
        "z80::peephole::inter",
        stage1_units,
        |mut chunk| {
            let prepended_equ = if let Some(ref eq) = uchiguri_equ
                && detect_uchiguri_base(&chunk).is_none()
            {
                chunk.insert(0, eq.clone());
                true
            } else {
                false
            };
            let mut opt =
                context::with_module_callee_summaries(hal_callee_summaries.clone(), || {
                    optimize_chunk_inter(chunk.into(), fn_private_ranges, no_bc_fns)
                });
            if prepended_equ
                && opt.first().is_some_and(
                    |l| matches!(&l.item, LirItem::Equ(name, _) if name == "__aun_ram"),
                )
            {
                opt.remove(0);
            }
            opt
        },
    );
    bypass_single_jp_thunks(&mut out, fn_private_ranges, remat_info);
    aligned256_lut::optimize_aligned256_lut_pairs(
        &mut out,
        fn_private_ranges,
        fn_sb_ranges,
        no_bc_fns,
    );
    size_rules::forward_spilled_reg_reloads(&mut out);
    for line in &mut out {
        line.strip_asm_begin_annotations();
    }
    out
}

/// #797: Bypasses single-instruction tail-jump thunks (`fn_lbl: jp target`, e.g. fixed-point
/// multiply wrappers `qmul: jp __aun_mulfix_s16_trunc`) by rewriting direct `call`/`jp` sites to
/// `target` and removing unreferenced non-public thunks (-3 B per thunk, -10 T per call).
fn bypass_single_jp_thunks(
    lines: &mut Vec<LirLine>,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
) {
    use crate::lir::LirInst;
    let ctx = context::PeepholeFnContext::build(lines);
    let mut raw_thunks: HashMap<String, (String, usize, usize)> = HashMap::new();
    for &(s, e) in &ctx.fn_spans {
        let LirItem::Label(ref name) = lines[s].item else {
            continue;
        };
        if !fn_private_ranges.contains_key(name)
            || name == "main"
            || name == "__aun_start"
            || name.starts_with("__aun_")
            || name.contains("_disp_")
        {
            continue;
        }
        let mut jp_target: Option<String> = None;
        let mut ok = true;
        for line in lines.iter().take(e).skip(s + 1) {
            if line.inline_asm || line.is_barrier() {
                ok = false;
                break;
            }
            match &line.item {
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Inst(LirInst::Jp {
                    cond: None,
                    target: tgt,
                }) if jp_target.is_none() && tgt != name => {
                    jp_target = Some(tgt.clone());
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && let Some(tgt) = jp_target {
            raw_thunks.insert(name.clone(), (tgt, s, e));
        }
    }
    if raw_thunks.is_empty() {
        return;
    }

    // Never bypass a thunk that is referenced outside plain `call`/`jp` (e.g. SMC patchable
    // dispatch sites `ld (M_disp_step + 1), hl`, `.dw` tables, `ld hl, sym`, or inline asm).
    let mut non_call_jp_refs: HashSet<String> = HashSet::new();
    for line in lines.iter() {
        let is_plain_call_or_jp = !line.inline_asm
            && matches!(
                &line.item,
                LirItem::Inst(LirInst::Call { .. } | LirInst::Jp { .. }) | LirItem::Label(_)
            );
        if is_plain_call_or_jp {
            continue;
        }
        line.item.for_each_sym_ref(|tok| {
            if raw_thunks.contains_key(tok) {
                non_call_jp_refs.insert(tok.to_string());
            }
        });
    }
    raw_thunks.retain(|name, _| !non_call_jp_refs.contains(name));
    if raw_thunks.is_empty() {
        return;
    }

    // Resolve transitive thunk chains (`a -> b -> c` => `a -> c`) with cycle guard.
    let mut resolved: HashMap<String, String> = HashMap::new();
    for name in raw_thunks.keys() {
        let mut cur = name.as_str();
        let mut seen: HashSet<&str> = HashSet::from([cur]);
        while let Some((next, _, _)) = raw_thunks.get(cur) {
            if !seen.insert(next.as_str()) {
                break;
            }
            cur = next.as_str();
        }
        if cur != name.as_str() {
            resolved.insert(name.clone(), cur.to_string());
        }
    }
    if resolved.is_empty() {
        return;
    }

    let mut thunk_line = vec![false; lines.len()];
    for (name, &(_, s, e)) in &raw_thunks {
        if resolved.contains_key(name) {
            for f in &mut thunk_line[s..e] {
                *f = true;
            }
        }
    }

    // Rewrite `call <thunk>` and `jp <thunk>` outside the thunks themselves.
    let mut rewrote = false;
    for (idx, line) in lines.iter_mut().enumerate() {
        if thunk_line[idx] || line.inline_asm {
            continue;
        }
        let new_inst = match &line.item {
            LirItem::Inst(LirInst::Call { cond, target }) => {
                resolved.get(target.as_str()).map(|new_tgt| LirInst::Call {
                    cond: *cond,
                    target: new_tgt.clone(),
                })
            }
            LirItem::Inst(LirInst::Jp { cond, target }) => {
                resolved.get(target.as_str()).map(|new_tgt| LirInst::Jp {
                    cond: *cond,
                    target: new_tgt.clone(),
                })
            }
            _ => None,
        };
        if let Some(inst) = new_inst {
            let mut nl = LirLine::from(inst);
            nl.annotations = line.annotations.clone();
            *line = nl;
            rewrote = true;
        }
    }
    if !rewrote {
        return;
    }

    // Determine which thunk symbols are still referenced (data, jr, ld r16, .globl, raw, pub).
    let mut referenced: HashSet<String> = HashSet::new();
    if let Some(ri) = remat_info {
        referenced.extend(ri.pub_fn_syms.iter().cloned());
        referenced.extend(ri.cross_blob_fn_syms.iter().cloned());
    }
    for (idx, line) in lines.iter().enumerate() {
        if thunk_line[idx] {
            continue;
        }
        line.item.for_each_sym_ref(|tok| {
            if resolved.contains_key(tok) {
                referenced.insert(tok.to_string());
            }
        });
    }

    let mut drop_line = vec![false; lines.len()];
    for (name, &(_, s, e)) in &raw_thunks {
        if resolved.contains_key(name) && !referenced.contains(name) {
            for f in &mut drop_line[s..e] {
                *f = true;
            }
        }
    }
    if drop_line.iter().any(|&d| d) {
        let mut keep_idx = 0usize;
        lines.retain(|_| {
            let keep = !drop_line[keep_idx];
            keep_idx += 1;
            keep
        });
    }
}

/// #803: Rewrites direct `call`/`jp` sites in overlay blobs that target known Resident
/// single-`jp` thunks directly to the runtime helper when available in Resident symbols.
pub(crate) fn rewrite_external_jp_thunks(
    items: &mut [LirItem],
    thunks: &HashMap<String, String>,
    available_targets: &std::collections::BTreeSet<String>,
) {
    use crate::lir::LirInst;
    if thunks.is_empty() {
        return;
    }
    for item in items.iter_mut() {
        if let LirItem::Inst(LirInst::Call { target, .. } | LirInst::Jp { target, .. }) = item
            && let Some(new_tgt) = thunks.get(target.as_str())
            && available_targets.contains(new_tgt)
        {
            *target = new_tgt.clone();
        }
    }
}

fn optimize_chunk_intra(
    mut lines: LineBuffer,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    multi_fn_ram_syms: Option<&HashSet<String>>,
) -> Vec<LirLine> {
    let mut converged = false;
    let mut iters = 0usize;
    for _ in 0..24 {
        iters += 1;
        let (next, changed1) = run_pass(&lines);
        let (next, changed1_bit) = bit_ops::run_pass(&next);
        let changed1 = changed1 || changed1_bit;
        let has_idx = context::ChunkFeatures::scan(&next).has_index_reg;
        let (next, changed1a) = if has_idx {
            eliminate_redundant_index_reg_copies(&next)
        } else {
            (next, false)
        };
        let (next, changed1a2) = if has_idx {
            rewrite_live_ix_ram_reloads(&next)
        } else {
            (next, false)
        };
        let (next, changed1a3) = fuse_bool_materialization_branches(&next);
        let (next, changed1a6) =
            opt_wave::eliminate_ram_pair_bounces(&next, fn_private_ranges, fn_sb_ranges);
        let (next1b, changed1b) = eliminate_redundant_reg_reloads_with_bc(
            &next,
            fn_private_ranges,
            fn_sb_ranges,
            no_bc_fns,
            remat_info.map(|ri| &ri.rom_const_syms),
        );
        let (next1c, changed1c) = if fn_sb_ranges.is_empty() && fn_private_ranges.is_empty() {
            (next1b, false)
        } else {
            coalesce_forward_store_copies(&next1b, fn_private_ranges, fn_sb_ranges)
        };
        let (next1c, changed1e) = if fn_sb_ranges.is_empty() {
            (next1c, false)
        } else {
            rematerialize_indexed_spills(&next1c, fn_sb_ranges)
        };
        let (next1d, changed1d) = if fn_private_ranges.is_empty() {
            (next1c, false)
        } else {
            coalesce_duplicate_private_spills(&next1c, fn_private_ranges, fn_sb_ranges)
        };
        let (next2, changed2) = if fn_private_ranges.is_empty() && fn_sb_ranges.is_empty() {
            (next1d, false)
        } else {
            eliminate_dead_scratch_stores(&next1d, fn_private_ranges, fn_sb_ranges)
        };
        let (next2c, changed2c) = if fn_sb_ranges.is_empty() && fn_private_ranges.is_empty() {
            (next2, false)
        } else {
            let (p, ch) = promote_single_block_spills_to_regs(
                &next2,
                fn_private_ranges,
                fn_sb_ranges,
                &['h', 'l', 'b', 'c'],
                Some(no_bc_fns),
            );
            if ch {
                (hal_cleanups::elide_redundant_reg_copies(&p), true)
            } else {
                (p, false)
            }
        };
        let (next3, changed1e2) = if fn_sb_ranges.is_empty() && fn_private_ranges.is_empty() {
            (next2c, false)
        } else {
            global_reload::rematerialize_u8_indexed_and_static_spills(
                &next2c,
                fn_private_ranges,
                fn_sb_ranges,
                remat_info,
            )
        };
        let (next3b, changed3b) = if fn_sb_ranges.is_empty() && fn_private_ranges.is_empty() {
            (next3, false)
        } else {
            promote_single_block_spills_to_stack(&next3, fn_private_ranges, fn_sb_ranges)
        };
        let (next3b, changed3b2) = opt_wave::sink_a_past_push_pop_af(&next3b);
        let (next3b, changed3b4) =
            param_spill_sink::sink_entry_param_spills_past_early_return(&next3b, fn_private_ranges);
        let (next3c, changed3c) = if fn_private_ranges.is_empty() {
            (next3b, false)
        } else {
            promote_leaf_u8_spills_to_hl(&next3b, fn_private_ranges)
        };
        let (next3d, changed3d) = if fn_private_ranges.is_empty() {
            (next3c, false)
        } else {
            promote_entry_16bit_spills_to_hl_or_stack(&next3c, fn_private_ranges)
        };
        let (next4, changed4) = size_peep::optimize_bcd_direct_branch(&next3d);
        let (next4b, changed4b) = size_peep::optimize_z80_size_peepholes(&next4);
        let (next4c, changed4c) = size_rules::run_slot_rules(&next4b);
        let (next4d, changed4d) = size_rules::run_line_rules(&next4c, multi_fn_ram_syms);
        let (next4d2, changed4d2) = size_rules::coalesce_pop_push_pairs(&next4d);
        let (next4e, changed4e) = optimize_pair_copies(&next4d2);
        let next4e = if changed2c || changed4b || changed4c || changed4d {
            hal_cleanups::elide_redundant_reg_copies(&next4e)
        } else {
            next4e
        };
        let (next4f, changed4f) = global_reload::cache_duplicate_ld_a_mem(&next4e, no_bc_fns);
        let (next4g, changed4g) = shrink_wrap::shrink_wrap_cold_push_pop_ix(&next4f);
        let (next4h, changed4h) = hal_cleanups::sink_sat16_store_above_zero_join(&next4g);
        let (next5, changed5) = optimize_cfg(&next4h);
        lines = next5;
        if !changed1
            && !changed1a
            && !changed1a2
            && !changed1a3
            && !changed1a6
            && !changed1b
            && !changed1c
            && !changed1d
            && !changed1e
            && !changed1e2
            && !changed2
            && !changed2c
            && !changed3b
            && !changed3b2
            && !changed3b4
            && !changed3c
            && !changed3d
            && !changed4
            && !changed4b
            && !changed4c
            && !changed4d
            && !changed4d2
            && !changed4e
            && !changed4f
            && !changed4g
            && !changed4h
            && !changed5
        {
            converged = true;
            break;
        }
    }
    if !SUPPRESS_PEEP_TIMING_NOTE.with(|c| c.get()) {
        aun_ir::timings::note(|| format!("z80::peephole iters={iters} converged={converged}"));
    }
    if !converged {
        let (next, _) = run_pass(&lines);
        let (next, _) = bit_ops::run_pass(&next);
        let (next, _) = eliminate_redundant_reg_reloads_with_bc(
            &next,
            fn_private_ranges,
            fn_sb_ranges,
            no_bc_fns,
            remat_info.map(|ri| &ri.rom_const_syms),
        );
        lines = next;
    }
    if !fn_private_ranges.is_empty() {
        lines = hoist_zero_reg_b(&lines, fn_private_ranges, no_bc_fns);
    }
    let intra_feat = context::ChunkFeatures::scan(&lines);
    if intra_feat.has_backedge {
        lines = hoist_loop_invariant_ix_iy_stride_de(&lines, fn_private_ranges);
    }
    let (lines, _) = mem_rmw::fold_mem_inc_dec_to_hl(&lines);
    let (lines, _) = static_copy::coalesce_adjacent_static_copies(&lines);
    let lines = size_rules::fold_adjacent_hl_sym_addrs_final(&lines);
    // In indexed loops HL can be used as a second cursor. Keep private
    // spill addresses explicit until loop promotion has seen
    // the loads on the exit edge. An HL walk hides store/reload pairs.
    let lines = if intra_feat.has_index_reg && intra_feat.has_backedge {
        lines
    } else {
        size_peep::share_hl_static_base(&lines).0
    };
    let (lines, _) = mem_rmw::fold_mem_inc_dec_to_hl(&lines);
    let (lines, _) = push_af_elim::eliminate_push_pop_af_via_hl_or_reg(&lines, no_bc_fns);
    let (lines, _) = opt_wave::walk_ram_arg_loads_via_hl(&lines);
    let (lines, _) = opt_wave::reorder_u8_table_idx_de_first(&lines);
    lines.into_vec()
}

fn optimize_chunk_inter(
    mut lines: LineBuffer,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> Vec<LirLine> {
    let feat = context::ChunkFeatures::scan(&lines);
    if feat.has_backedge {
        lines = loop_hl::promote_de_stride_loop_to_hl(&lines);
        let (bit_opt, _) = bit_ops::run_pass(&lines);
        lines = bit_opt;
    }
    lines = hal_cleanups::elide_redundant_reg_copies(&lines);
    if feat.has_index_reg {
        lines = loop_hl::demote_single_field_ix_loop_to_biased_hl(&lines);
    }
    lines = loop_shift_ptr::fuse_msb_lsb_test_and_shift(&lines);
    if feat.has_backedge {
        if feat.has_index_reg {
            lines = loop_shift_ptr::promote_ix_strided_rmw_and_spill_ptr_loop(
                &lines,
                fn_private_ranges,
            );
        }
        lines = hal_cleanups::promote_three_cursor_strided_loop(&lines, fn_private_ranges);
        lines = late_peep::fold_dec_b_nz_to_djnz(&lines);
        lines = loop_hl::keep_djnz_acc_in_a(&lines);
    }
    lines = loop_bresenham::cse_cmp_sub_carry_branch(&lines);
    if feat.has_backedge {
        lines = loop_bresenham::keep_multiblock_djnz_cursor_in_hl(&lines, fn_private_ranges, false);
        lines = loop_bresenham::avoid_post_rot_mask_spill_via_push_de(&lines, fn_private_ranges);
        lines = loop_bresenham_ix::optimize_xmajor_bresenham_de_sy_ix(&lines, fn_private_ranges);
        lines = loop_bresenham_ix::optimize_ymajor_bresenham_de_sy_ix(&lines, fn_private_ranges);
    }
    if feat.has_ldir {
        if feat.has_backedge {
            lines = loop_ldir::keep_ldir_row_cursor_in_hl(&lines, fn_private_ranges);
            lines = loop_ldir::keep_2d_ldir_ptrs_in_hl_de(&lines, fn_private_ranges);
        }
        lines = loop_ldir::reuse_post_ldir_ptrs(&lines);
    }
    if feat.has_backedge {
        lines = loop_djnz::continue_hl_across_djnz_loops(&lines, fn_private_ranges);
    }
    lines = hal_cleanups::cleanup_hal_leftovers(&lines, fn_private_ranges, no_bc_fns);
    lines = hal_cleanups::fuse_zero_tests_and_const_sub16(&lines);
    if feat.has_backedge {
        lines = loop_u8_spill::promote_djnz_u8_spills_to_regs(&lines, fn_private_ranges, no_bc_fns);
    }
    lines = hal_cleanups::elide_redundant_reg_copies(&lines);
    if feat.has_backedge {
        lines =
            loop_u8_spill::optimize_djnz_2bit_deinterleave_and_hl_cursor(&lines, fn_private_ranges);
        lines = loop_cursor_cold::promote_djnz_cursor_with_cold_flush(&lines, fn_private_ranges);
        lines = loop_bresenham::keep_multiblock_djnz_cursor_in_hl(&lines, fn_private_ranges, true);
        lines = loop_cursor_cold::keep_djnz_scan_ptr_in_hl_with_cold_arm(&lines, fn_private_ranges);
    }
    if feat.has_index_reg && feat.has_backedge {
        lines = size_peep::share_hl_static_base(&lines).0;
    }
    let (lines, _) = index_copy::fold_bc_to_de_hl_arith(&lines);
    let mut lines = late_peep::run_late_peep_folds_with_priv(&lines, fn_private_ranges);
    if feat.has_backedge {
        lines = hoist_loop_invariant_ix_iy_stride_de(&lines, fn_private_ranges);
        lines = loop_djnz_hoist::hoist_multibb_djnz_invariants_and_ix_cursor(
            &lines,
            fn_private_ranges,
            no_bc_fns,
        );
    }
    let mut lines =
        ram_roundtrip::eliminate_ram_roundtrips_with_priv(&lines, fn_private_ranges, no_bc_fns);
    if feat.has_backedge {
        lines = loop_bresenham::hoist_loop_carried_hl_ptr_and_de_stride(&lines, fn_private_ranges);
        lines = loop_djnz::hoist_scan_stride(&lines);
    }
    if context::ChunkFeatures::scan(&lines).has_ex_de_hl {
        let mut lines = cancel_redundant_ex_de_hl_stream(&lines);
        pair_copy::access_memory_through_hl(&mut lines);
        lines
    } else {
        lines.into_vec()
    }
}

/// Cancels redundant `ex de, hl; <DE/HL-clean straight-line insts>; ex de, hl` pairs left behind
/// by inter-block loop hoisting passes (`loop_hl`, `hoist_loop_carried_hl_ptr_and_de_stride`, #952).
fn cancel_redundant_ex_de_hl_stream(lines: &[LirLine]) -> Vec<LirLine> {
    use crate::lir::LirRegion;
    let mut out = Vec::with_capacity(lines.len());
    let mut in_asm = false;
    let mut i = 0;
    while i < lines.len() {
        match lines[i].annotations.region {
            Some(LirRegion::AsmBegin) => in_asm = true,
            Some(LirRegion::AsmEnd) => in_asm = false,
            _ => {}
        }
        if !in_asm && let Some(end_idx) = local::match_redundant_ex_de_hl(lines, i, lines.len()) {
            out.extend_from_slice(&lines[i + 1..end_idx]);
            i = end_idx + 1;
            continue;
        }
        out.push(lines[i].clone());
        i += 1;
    }
    out
}

pub(super) fn is_bb_label(lbl: &str) -> bool {
    lbl.rsplit_once("_bb")
        .is_some_and(|(_, d)| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
}

pub(super) fn ix_displacement(op: &Operand) -> Option<i8> {
    op.indexed(crate::lir::IndexReg::IX)
}
pub(super) fn iy_displacement(op: &Operand) -> Option<i8> {
    op.indexed(crate::lir::IndexReg::IY)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum MemAddr {
    Fixed(u16),
    Uchiguri(u16),
}

impl MemAddr {
    pub(super) fn add(self, off: u16) -> Self {
        match self {
            MemAddr::Fixed(a) => MemAddr::Fixed(a.wrapping_add(off)),
            MemAddr::Uchiguri(o) => MemAddr::Uchiguri(o.wrapping_add(off)),
        }
    }

    pub(super) fn sub_one(self) -> Option<Self> {
        match self {
            MemAddr::Fixed(a) if a > 0 => Some(MemAddr::Fixed(a - 1)),
            MemAddr::Uchiguri(o) if o > 0 => Some(MemAddr::Uchiguri(o - 1)),
            _ => None,
        }
    }

    pub(super) fn format_imm(self) -> b::Arg {
        match self {
            MemAddr::Fixed(a) => b::imm(a),
            MemAddr::Uchiguri(o) => b::offset(b::symbol("__aun_ram"), i32::from(o)),
        }
    }
}

pub(super) fn detect_uchiguri_base(lines: &[LirLine]) -> Option<u16> {
    lines.iter().find_map(|line| match &line.item {
        LirItem::Equ(name, value) if name == "__aun_ram" => Some(*value),
        _ => None,
    })
}

/// Resolves a fixed or `__aun_ram`-relative [`SymExpr`] to an absolute 16-bit RAM address.
pub(super) fn resolve_ram_addr(
    addr: &crate::lir::SymExpr,
    uchiguri_base: Option<u16>,
) -> Option<u16> {
    use crate::lir::SymExpr;
    match addr {
        SymExpr::Addr(a) => Some(*a),
        SymExpr::Sym(s) if s == "__aun_ram" => uchiguri_base,
        SymExpr::SymOffset(s, off) if s == "__aun_ram" => {
            uchiguri_base.and_then(|b| b.checked_add_signed(*off))
        }
        _ => None,
    }
}

/// Returns `true` iff every byte in `[addr, addr + width)` lies within a verified function-private
/// Uchiguri range (`priv_ranges`) or state-buffer range (`sb_range`).
///
/// Non-banked `static mut` globals also live under `__aun_ram + offset` outside `priv_ranges`, so
/// `__aun_ram` expressions are never treated as private without an explicit range match.
pub(super) fn is_private_ram_span(
    addr: &crate::lir::SymExpr,
    width: u16,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
    sb_range: Option<(u16, u16)>,
) -> bool {
    if width == 0 || (priv_ranges.is_empty() && sb_range.is_none()) {
        return false;
    }
    let Some(start) = resolve_ram_addr(addr, uchiguri_base) else {
        return false;
    };
    let Some(end) = start.checked_add(width) else {
        return false;
    };
    priv_ranges.iter().any(|&(lo, hi)| start >= lo && end <= hi)
        || sb_range.is_some_and(|(lo, hi)| start >= lo && end <= hi)
}

/// Typed RAM overlap check between `inst` and `[sym, sym + width)`.
///
/// Treats `Ld16Imm` / `Ld8SymHi` loads of a RAM base as overlapping the full signed 8-bit indexed
/// displacement window `[base - 128, base + 128)` so `(ix/iy + d)` accesses are never missed.
pub(super) fn inst_overlaps_ram_span(
    inst: &LirInst,
    sym: &crate::lir::SymExpr,
    width: i32,
    uchiguri_base: Option<u16>,
) -> bool {
    use crate::lir::SymExpr;
    fn sym_base_off(e: &crate::lir::SymExpr) -> Option<(&str, i32)> {
        match e {
            crate::lir::SymExpr::Sym(s) => Some((s.as_str(), 0)),
            crate::lir::SymExpr::SymOffset(s, o) => Some((s.as_str(), i32::from(*o))),
            _ => None,
        }
    }
    let ranges_overlap = |a: &SymExpr, a_lo_delta: i32, a_hi_delta: i32| -> bool {
        if let (Some(aa), Some(sa)) = (
            resolve_ram_addr(a, uchiguri_base),
            resolve_ram_addr(sym, uchiguri_base),
        ) {
            let a0 = i32::from(aa);
            let s0 = i32::from(sa);
            return a0 + a_lo_delta < s0 + width && s0 < a0 + a_hi_delta;
        }
        if let (Some((ab, ao)), Some((sb, so))) = (sym_base_off(a), sym_base_off(sym)) {
            return ab == sb && ao + a_lo_delta < so + width && so < ao + a_hi_delta;
        }
        false
    };
    match inst {
        LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => ranges_overlap(addr, 0, 1),
        LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => ranges_overlap(addr, 0, 2),
        LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. } => {
            ranges_overlap(val, -128, 128)
        }
        LirInst::Raw(_) => true,
        _ => false,
    }
}

/// Typed RAM overlap check between `line` and `[sym, sym + width)`.
pub(super) fn line_overlaps_ram_span(
    line: &LirLine,
    sym: &crate::lir::SymExpr,
    width: i32,
    uchiguri_base: Option<u16>,
) -> bool {
    let LirItem::Inst(inst) = &line.item else {
        return false;
    };
    inst_overlaps_ram_span(inst, sym, width, uchiguri_base)
}

pub(super) fn uchiguri_immediate(op: &Operand) -> Option<u16> {
    op.uchiguri_immediate()
}
pub(super) fn memory_address(op: &Operand) -> Option<MemAddr> {
    op.memory_ref()
}

/// Accesses in the pass's fixed-address/private-RAM tracking domain. Other
/// address classes retain their pass-specific alias and control-flow barriers.
pub(super) fn fixed_memory_accesses(
    kind: &RuleKind,
) -> impl Iterator<Item = (MemAddr, crate::lir::MemorySize, crate::lir::MemoryKind)> + '_ {
    use crate::lir::MemoryAddress;
    let accesses = match kind {
        RuleKind::Inst { inst, .. } => inst.effects().memory,
        _ => [None, None],
    };
    accesses.into_iter().flatten().filter_map(|access| {
        let MemoryAddress::Fixed(expr) = access.address else {
            return None;
        };
        Some((view::expression_address(expr)?, access.size, access.kind))
    })
}

/// Private static scratch cannot alias the hardware stack. Every other write
/// remains an alias barrier until the transformation proves a fixed disjoint span.
pub(super) fn writes_nonstack_memory(inst: &LirInst) -> bool {
    use crate::lir::{MemoryAddress, MemoryKind, Reg16};
    let effects = inst.effects();
    effects.is_reg_opaque()
        || effects.memory.iter().flatten().any(|access| {
            access.kind != MemoryKind::Read
                && !matches!(
                    access.address,
                    MemoryAddress::Indirect {
                        base: Reg16::SP,
                        ..
                    }
                )
        })
}

pub(super) fn in_ranges(addr: u16, ranges: &[(u16, u16)]) -> bool {
    ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

pub(super) fn in_private_ranges(
    addr: MemAddr,
    uchiguri_base: Option<u16>,
    ranges: &[(u16, u16)],
) -> bool {
    match (addr, uchiguri_base) {
        (MemAddr::Uchiguri(off), Some(base)) => in_ranges(base.wrapping_add(off), ranges),
        (MemAddr::Fixed(a), None) => in_ranges(a, ranges),
        _ => false,
    }
}

pub(crate) fn is_intra_fn_label(lbl: &str, cur_fn_name: Option<&str>) -> bool {
    if let Some(fn_lbl) = cur_fn_name
        && let Some(suffix) = lbl
            .strip_prefix(fn_lbl.strip_suffix("__ix").unwrap_or(fn_lbl))
            .and_then(|s| s.strip_prefix('_'))
    {
        if (suffix.len() > 2
            && suffix.starts_with("bb")
            && suffix[2..].bytes().all(|b| b.is_ascii_digit()))
            || (suffix.len() > 4
                && suffix.starts_with("tail")
                && suffix[4..].bytes().all(|b| b.is_ascii_digit()))
        {
            return true;
        }
        if suffix.rsplit_once('_').is_some_and(|(tag, digits)| {
            !tag.is_empty() && !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
        }) {
            return true;
        }
    }
    const INTRA_SUBSTRS: &[&str] = &[
        "_bb", "_tail", "_sat_", "_cmp_", "_cmp32_", "_mul8_", "_mul16_", "_m16x8_", "_memset_",
        "_div_", "_udiv_", "_sdiv_", "_lp_", "_sk_", "_dn_", "_sh_", "_sh16_", "_sh32_", "_shl_",
        "_shr_", "_palloc_", "_pfree_", "_pget_", "_tr_", "_idx_", "_assert_", "_cast_", "_fxint_",
    ];
    lbl.starts_with("__scan_cold_save_")
        || lbl.starts_with("__scan_reenter_")
        || lbl.starts_with("__aun_asm_")
        || lbl.starts_with("__aun_sldi_")
        || lbl.starts_with("__aun_ldi_run_")
        || lbl.starts_with("__aun_ldi8_")
        || INTRA_SUBSTRS.iter().any(|p| lbl.contains(p))
}

pub(super) type FnSpan<'a> = (usize, usize, Option<&'a [(u16, u16)]>);

pub(super) fn partition_fn_spans<'a>(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_private_ranges: &'a HashMap<String, Vec<(u16, u16)>>,
) -> Vec<FnSpan<'a>> {
    let mut fn_spans: Vec<FnSpan<'a>> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_range: Option<&'a [(u16, u16)]> = None;
    let mut cur_fn_name: Option<&str> = None;
    let mut in_asm = false;
    for (idx, kind) in kinds.iter().enumerate() {
        let region = lines[idx].annotations.region;
        if region == Some(LirRegion::AsmBegin) {
            in_asm = true;
            continue;
        }
        if region == Some(LirRegion::AsmEnd) {
            in_asm = false;
            continue;
        }
        if in_asm {
            continue;
        }
        if let RuleKind::Label(lbl) = kind
            && let Some(ranges) = fn_private_ranges.get(lbl)
        {
            if idx > cur_start {
                fn_spans.push((cur_start, idx, cur_range));
            }
            cur_start = idx;
            cur_range = Some(ranges.as_slice());
            cur_fn_name = Some(lbl.as_str());
        } else if let RuleKind::Label(lbl) = kind
            && cur_range.is_some()
            && !is_intra_fn_label(lbl, cur_fn_name)
        {
            if idx > cur_start {
                fn_spans.push((cur_start, idx, cur_range));
            }
            cur_start = idx;
            cur_range = None;
            cur_fn_name = None;
        }
    }
    if cur_start < kinds.len() {
        fn_spans.push((cur_start, kinds.len(), cur_range));
    }
    fn_spans
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RuleKind {
    EmptyOrComment,
    Label(String),
    Directive,
    Inst {
        mnemonic: view::Mnemonic,
        ops: view::Ops,
        inst: crate::lir::LirInst,
    },
}

pub(super) fn rule_view(raw: &LirLine) -> RuleKind {
    view::view(raw)
}

pub(super) fn is_fixed_or_indexed_operand(op: &Operand) -> bool {
    matches!(
        op.value,
        OperandValue::Memory(_) | OperandValue::Indexed(..)
    )
}
pub(super) fn is_zero_imm(op: &Operand) -> bool {
    op.immediate() == Some(0)
}

#[cfg(test)]
pub(super) fn reads_flags(kind: &RuleKind) -> bool {
    matches!(kind, RuleKind::Inst { inst, .. } if inst.effects().flags_read != crate::lir::FlagSet::NONE)
}

/// Keep the old rule-selection boundary while sourcing flag facts from LIR.
#[cfg(test)]
pub(super) fn clobbers_all_flags(kind: &RuleKind) -> bool {
    use crate::lir::{AluOp8, FlagSet, LirInst, ShiftOp};
    let RuleKind::Inst { inst, ops, .. } = kind else {
        return false;
    };
    let eligible = matches!(
        inst,
        LirInst::Alu8 {
            op: AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Cp | AluOp8::Sub,
            ..
        } | LirInst::Neg
            | LirInst::Shift8 {
                op: ShiftOp::Rlc | ShiftOp::Rrc | ShiftOp::Srl | ShiftOp::Sra | ShiftOp::Sla,
                ..
            }
    ) || matches!(
        inst,
        LirInst::Alu8 {
            op: AluOp8::Add,
            ..
        }
    ) && ops.len() == 2;
    let effects = inst.effects();
    eligible
        && effects
            .flags_written
            .contains(FlagSet::S | FlagSet::Z | FlagSet::PV | FlagSet::C)
        && effects.flags_read == FlagSet::NONE
}

/// Returns `true` if modifying flags at `start` cannot affect any subsequent flag consumer
/// within the current basic block.
pub(super) fn flags_dead_after(kinds: &[RuleKind], start: usize) -> bool {
    liveness::flags_dead_in_block(kinds, start)
}

/// CFG-aware check that all CPU flags are dead starting at `start` (overwritten or
/// reaching an unconditional `ret` on all reachable intra-function paths without being read).
pub(super) fn flags_dead_after_cfg(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
) -> bool {
    let lp: HashMap<&str, usize> = label_pos
        .iter()
        .filter(|(k, _)| is_bb_label(k) || k.contains("_tail") || k.contains("_cmp_"))
        .map(|(k, &v)| (k.as_str(), v))
        .collect();
    liveness::is_dead_at(
        lines,
        kinds,
        lines.len(),
        &lp,
        start,
        crate::lir::RegSet::NONE,
        crate::lir::FlagSet::ALL,
    )
}

pub(super) fn next_non_comment(kinds: &[RuleKind], start: usize) -> Option<usize> {
    (start..kinds.len()).find(|&idx| !matches!(kinds[idx], RuleKind::EmptyOrComment))
}

/// Like [`next_non_comment`], but stops at an inline asm marker, so a rule that starts outside an
/// asm region never edits the instructions inside it.
pub(super) fn next_in_region(lines: &[LirLine], kinds: &[RuleKind], start: usize) -> Option<usize> {
    let next = next_non_comment(kinds, start)?;
    lines[start..next]
        .iter()
        .all(|l| {
            !matches!(
                l.annotations.region,
                Some(LirRegion::AsmBegin | LirRegion::AsmEnd)
            )
        })
        .then_some(next)
}

pub(super) fn build_label_positions(kinds: &[RuleKind]) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for (idx, kind) in kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            map.insert(lbl.clone(), idx);
        }
    }
    map
}

pub(super) fn inst_writes_a_without_reading(kind: &RuleKind) -> bool {
    use crate::lir::{AluOp8, LirInst, Op8, Reg8, Reg16, RegSet};
    let RuleKind::Inst { inst, .. } = kind else {
        return false;
    };
    if matches!(
        inst,
        LirInst::Alu8 {
            op: AluOp8::Xor | AluOp8::Sub,
            src: Op8::Reg(Reg8::A)
        }
    ) {
        return true;
    }
    let eligible = matches!(
        inst,
        LirInst::Ld8 { dst: Reg8::A, .. }
            | LirInst::LdMem8 { dst: Reg8::A, .. }
            | LirInst::LdAInd16(_)
            | LirInst::Pop(Reg16::AF)
            | LirInst::InAImm(_)
            | LirInst::InAC
    );
    let effects = inst.effects();
    eligible
        && effects.writes.contains(RegSet::r8(Reg8::A))
        && !effects.reads.contains(RegSet::r8(Reg8::A))
}

/// Returns `true` if `A` is dead on all reachable intra-function paths starting at `start`.
pub(super) fn reg_a_dead_after(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
) -> bool {
    let lp: HashMap<&str, usize> = label_pos
        .iter()
        .filter(|(k, _)| is_bb_label(k) || k.contains("_tail") || k.contains("_cmp_"))
        .map(|(k, &v)| (k.as_str(), v))
        .collect();
    liveness::is_dead_at(
        lines,
        kinds,
        lines.len(),
        &lp,
        start,
        crate::lir::RegSet::r8(crate::lir::Reg8::A),
        crate::lir::FlagSet::NONE,
    )
}

/// Returns `true` if `HL` is dead on all reachable intra-function paths starting at `start`.
pub(super) fn reg_hl_dead_after(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
) -> bool {
    let lp: HashMap<&str, usize> = label_pos
        .iter()
        .filter(|(k, _)| is_bb_label(k) || k.contains("_tail") || k.contains("_cmp_"))
        .map(|(k, &v)| (k.as_str(), v))
        .collect();
    liveness::is_dead_at(
        lines,
        kinds,
        lines.len(),
        &lp,
        start,
        crate::lir::RegSet::r16(crate::lir::Reg16::HL),
        crate::lir::FlagSet::NONE,
    )
}

/// Keep both call inputs and return outputs when fusing a tail jump.
pub(super) fn tail_jump(target: &Operand, call: &LirLine, ret: &LirLine) -> LirLine {
    let (uses, live) = match (&call.annotations.uses, &ret.annotations.live) {
        (Some(u), Some(l)) => (Some(u.clone()), Some(l.clone())),
        (None, Some(l)) if target.as_str().starts_with("__aun_bank_exit_") => {
            (Some(l.clone()), Some(l.clone()))
        }
        _ => (None, None),
    };
    LirLine::annotated_instruction(
        LirInst::Jp {
            cond: None,
            target: target.to_string(),
        },
        uses,
        live,
    )
}

/// The replacement retains the matched typed operation and changes its operand.
pub(super) fn rule_opcode(kind: &RuleKind) -> b::Opcode {
    let RuleKind::Inst { inst, .. } = kind else {
        unreachable!("typed instruction rule")
    };
    use crate::lir::AluOp8;
    match inst {
        LirInst::Inc8(_) | LirInst::Inc16(_) => b::Opcode::Inc,
        LirInst::Dec8(_) | LirInst::Dec16(_) => b::Opcode::Dec,
        LirInst::Alu8 { op, .. } => match op {
            AluOp8::Add => b::Opcode::Add,
            AluOp8::Adc => b::Opcode::Adc,
            AluOp8::Sub => b::Opcode::Sub,
            AluOp8::Sbc => b::Opcode::Sbc,
            AluOp8::And => b::Opcode::And,
            AluOp8::Or => b::Opcode::Or,
            AluOp8::Xor => b::Opcode::Xor,
            AluOp8::Cp => b::Opcode::Cp,
        },
        _ => panic!("unexpected unary rule source: {inst:?}"),
    }
}

/// Shared instruction effects, with the same conservative interprocedural
/// barriers and value-sensitive zeroing rule used by this pass before migration.
pub(super) fn inst_reads_writes_reg8(kind: &RuleKind, reg: char) -> (bool, bool) {
    use crate::lir::{AluOp8, ControlFlow, LirInst, Op8, Reg8, RegSet};
    let Some(reg) = Reg8::parse(&reg.to_string()) else {
        return (true, true);
    };
    match kind {
        RuleKind::EmptyOrComment => (false, false),
        RuleKind::Label(_) | RuleKind::Directive => (true, true),
        RuleKind::Inst { inst, .. } => {
            let effects = inst.effects();
            if effects.is_reg_opaque()
                || !matches!(effects.flow, ControlFlow::Next | ControlFlow::Branch { .. })
            {
                return (true, true);
            }
            let zeroing = matches!(
                inst,
                LirInst::Alu8 {
                    op: AluOp8::Xor | AluOp8::Sub,
                    src: Op8::Reg(Reg8::A)
                }
            );
            (
                effects.reads.contains(RegSet::r8(reg)) && !(zeroing && reg == Reg8::A),
                effects.writes.contains(RegSet::r8(reg)),
            )
        }
    }
}

fn char_to_reg8(c: char) -> Option<crate::lir::Reg8> {
    use crate::lir::Reg8;
    match c.to_ascii_lowercase() {
        'a' => Some(Reg8::A),
        'b' => Some(Reg8::B),
        'c' => Some(Reg8::C),
        'd' => Some(Reg8::D),
        'e' => Some(Reg8::E),
        'h' => Some(Reg8::H),
        'l' => Some(Reg8::L),
        _ => None,
    }
}

/// Returns `true` if `reg` is provably overwritten before being read on all reachable
/// intra-function paths starting at `start_idx` within `fn_start..fn_end`.
pub(super) fn reg8_dead_after(
    lines: &[LirLine],
    fn_start: usize,
    fn_end: usize,
    start_idx: usize,
    reg: char,
) -> bool {
    let Some(r8) = char_to_reg8(reg) else {
        return false;
    };
    if start_idx < fn_start || start_idx >= fn_end || fn_end > lines.len() {
        return false;
    }
    let fn_lines = &lines[fn_start..fn_end];
    let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    let label_pos = liveness::build_label_pos(&fn_kinds, 0, fn_kinds.len());
    liveness::is_dead_at_tracking_ex_de_hl(
        fn_lines,
        &fn_kinds,
        fn_kinds.len(),
        &label_pos,
        start_idx - fn_start,
        crate::lir::RegSet::r8(r8),
        crate::lir::FlagSet::NONE,
    )
}

/// Returns `true` if both `hi` and `lo` 8-bit registers are provably overwritten before being read
/// on all reachable intra-function paths starting at `start_idx` within `fn_start..fn_end`.
pub(super) fn reg_pair_dead_after(
    lines: &[LirLine],
    fn_start: usize,
    fn_end: usize,
    start_idx: usize,
    hi: char,
    lo: char,
) -> bool {
    let (Some(r_hi), Some(r_lo)) = (char_to_reg8(hi), char_to_reg8(lo)) else {
        return false;
    };
    if start_idx < fn_start || start_idx >= fn_end || fn_end > lines.len() {
        return false;
    }
    let fn_lines = &lines[fn_start..fn_end];
    let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    let label_pos = liveness::build_label_pos(&fn_kinds, 0, fn_kinds.len());
    liveness::is_dead_at(
        fn_lines,
        &fn_kinds,
        fn_kinds.len(),
        &label_pos,
        start_idx - fn_start,
        crate::lir::RegSet::r8(r_hi) | crate::lir::RegSet::r8(r_lo),
        crate::lir::FlagSet::NONE,
    )
}

/// Returns `true` if the carry flag (`C`) is provably overwritten before being read on all
/// reachable intra-function paths starting at `start_idx` within `fn_start..fn_end`.
pub(super) fn flags_carry_dead_after(
    lines: &[LirLine],
    fn_start: usize,
    fn_end: usize,
    start_idx: usize,
) -> bool {
    if start_idx < fn_start || start_idx >= fn_end || fn_end > lines.len() {
        return false;
    }
    let fn_lines = &lines[fn_start..fn_end];
    let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    if matches!(fn_kinds.first(), Some(RuleKind::Label(l)) if l.starts_with("__aun_")) {
        return false;
    }
    let label_pos = liveness::build_label_pos(&fn_kinds, 0, fn_kinds.len());
    liveness::is_dead_at(
        fn_lines,
        &fn_kinds,
        fn_kinds.len(),
        &label_pos,
        start_idx - fn_start,
        crate::lir::RegSet::NONE,
        crate::lir::FlagSet::C,
    )
}

/// Collapses 3-byte forwarding stubs on `#[dispatch(patchable)]` state methods whose final lowered body is
/// solely an unconditional `jp <target>` (whether produced by tail-call optimization of a
/// regular state method or by a `#[naked]` forwarding method). Rewrites SMC state tables,
/// initial `M_disp_<method>` vectors, and inline `ld hl, <stub>` patches directly to `<target>`,
/// and omits the redundant stub when no reference to it remains (#193).
pub(crate) fn collapse_smc_forwarding_stubs(
    stream: LirEmission,
    program: &aun_ir::IrProgram,
    protected_syms: &HashSet<String>,
) -> LirEmission {
    use crate::lir::SymExpr;

    let mut smc_candidates: HashSet<String> = HashSet::new();
    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        for st in &mdef.states {
            for &fid in st.methods.values().chain(st.on_exit.iter()) {
                if let Some(f) = program.functions.get(fid as usize)
                    && !f.is_pub
                    && f.export_name.is_none()
                {
                    smc_candidates.insert(crate::analysis::z80_sym(&f.name));
                }
            }
        }
        for ((mid, _), st_map) in &program.naked_state_methods {
            if *mid != mdef.id {
                continue;
            }
            for &eid in st_map.values() {
                if let Some(body) = program.naked_bodies.get(&eid)
                    && !body.is_pub
                    && body.export_name.is_none()
                    && let Some(ef) = program.externs.get(eid as usize)
                {
                    smc_candidates.insert(crate::analysis::z80_sym(&ef.name));
                }
            }
        }
    }
    if smc_candidates.is_empty() {
        return stream;
    }

    let mut lines = stream.into_lines();
    let mut raw_forwards: HashMap<String, String> = HashMap::new();
    let mut stub_spans: HashMap<String, (usize, usize)> = HashMap::new();

    let is_trivia = |l: &LirLine| {
        matches!(
            l.item,
            LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
        )
    };
    let is_sym_name = |s: &str| {
        !s.is_empty()
            && !s.starts_with("0x")
            && !s.starts_with("0X")
            && !s.as_bytes()[0].is_ascii_digit()
    };

    let mut idx = 0usize;
    while idx < lines.len() {
        if let LirItem::Label(ref lbl) = lines[idx].item
            && smc_candidates.contains(lbl)
            && !protected_syms.contains(lbl)
        {
            // Skip if directly aliased by a preceding label.
            let prev_is_label = (0..idx)
                .rev()
                .find(|&p| !is_trivia(&lines[p]))
                .is_some_and(|p| matches!(lines[p].item, LirItem::Label(_)));
            if !prev_is_label {
                let mut end = idx + 1;
                let mut inst_count = 0usize;
                let mut jp_target: Option<String> = None;
                while end < lines.len() {
                    match &lines[end].item {
                        LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {
                            end += 1;
                        }
                        LirItem::Inst(inst) => {
                            inst_count += 1;
                            if inst_count == 1 {
                                jp_target = match inst {
                                    LirInst::Jp { cond: None, target } => Some(target.clone()),
                                    LirInst::Raw(raw) => match crate::lir::parse_line(raw.trim()) {
                                        LirItem::Inst(LirInst::Jp { cond: None, target }) => {
                                            Some(target)
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                };
                            }
                            end += 1;
                        }
                        LirItem::Label(_)
                        | LirItem::Org(_)
                        | LirItem::Bndry(_)
                        | LirItem::DataBytes(_)
                        | LirItem::DataWords(_)
                        | LirItem::Equ(..) => break,
                    }
                }
                if inst_count == 1
                    && let Some(target) = jp_target
                    && target != *lbl
                    && is_sym_name(&target)
                    && !target.starts_with(&format!("{lbl}_"))
                {
                    raw_forwards.insert(lbl.clone(), target);
                    stub_spans.insert(lbl.clone(), (idx, end));
                }
            }
        }
        idx += 1;
    }

    if raw_forwards.is_empty() {
        return LirEmission::from_lines(lines);
    }

    // Resolve transitive forwarding chains while rejecting cycles.
    let mut forwards: HashMap<String, String> = HashMap::new();
    for src in raw_forwards.keys() {
        let mut cur = src.as_str();
        let mut seen = HashSet::new();
        let mut ok = true;
        while let Some(next) = raw_forwards.get(cur) {
            if !seen.insert(cur) {
                ok = false;
                break;
            }
            cur = next.as_str();
        }
        if ok && cur != src.as_str() {
            forwards.insert(src.clone(), cur.to_string());
        }
    }
    if forwards.is_empty() {
        return LirEmission::from_lines(lines);
    }

    // Rewrite references across the stream (SMC tables, initial dispatch JPs, inline patches, calls).
    for line in &mut lines {
        match &line.item {
            LirItem::DataWords(words) => {
                let mut changed = false;
                let new_words: Vec<SymExpr> = words
                    .iter()
                    .map(|expr| match expr {
                        SymExpr::Sym(s) => {
                            if let Some(tgt) = forwards.get(s.as_str()) {
                                changed = true;
                                SymExpr::Sym(tgt.clone())
                            } else {
                                expr.clone()
                            }
                        }
                        _ => expr.clone(),
                    })
                    .collect();
                if changed {
                    let mut em = LirEmission::new();
                    em.emit_item(LirItem::DataWords(new_words)).unwrap();
                    *line = em.into_lines().pop().unwrap();
                }
            }
            LirItem::Inst(LirInst::Jp { cond, target }) => {
                if let Some(tgt) = forwards.get(target.as_str()) {
                    let ann = line.annotations.clone();
                    let mut rewritten = line.rewrite_instruction(LirInst::Jp {
                        cond: *cond,
                        target: tgt.clone(),
                    });
                    rewritten.annotations = ann;
                    *line = rewritten;
                }
            }
            LirItem::Inst(LirInst::Call { cond, target }) => {
                if let Some(tgt) = forwards.get(target.as_str()) {
                    let ann = line.annotations.clone();
                    let mut rewritten = line.rewrite_instruction(LirInst::Call {
                        cond: *cond,
                        target: tgt.clone(),
                    });
                    rewritten.annotations = ann;
                    *line = rewritten;
                }
            }
            LirItem::Inst(LirInst::Ld16Imm {
                dst,
                val: SymExpr::Sym(s),
            }) => {
                if let Some(tgt) = forwards.get(s.as_str()) {
                    let ann = line.annotations.clone();
                    let mut rewritten = line.rewrite_instruction(LirInst::Ld16Imm {
                        dst: *dst,
                        val: SymExpr::Sym(tgt.clone()),
                    });
                    rewritten.annotations = ann;
                    *line = rewritten;
                }
            }
            _ => {}
        }
    }

    // Collect any remaining references to forwarded stub symbols outside their own stub spans.
    let mut in_stub = vec![false; lines.len()];
    for (lbl, &(s, e)) in &stub_spans {
        if forwards.contains_key(lbl) {
            for slot in &mut in_stub[s..e] {
                *slot = true;
            }
        }
    }
    let mut still_referenced: HashSet<String> = HashSet::new();
    let note_expr = |expr: &SymExpr, out_ref: &mut HashSet<String>| match expr {
        SymExpr::Sym(s) | SymExpr::SymOffset(s, _) => {
            if forwards.contains_key(s.as_str()) {
                out_ref.insert(s.clone());
            }
        }
        _ => {}
    };
    for (i, line) in lines.iter().enumerate() {
        if in_stub[i] {
            continue;
        }
        match &line.item {
            LirItem::DataWords(words) => {
                for expr in words {
                    note_expr(expr, &mut still_referenced);
                }
            }
            LirItem::Inst(inst) => match inst {
                LirInst::Jp { target, .. }
                | LirInst::Jr { target, .. }
                | LirInst::Call { target, .. }
                | LirInst::Djnz(target) => {
                    if forwards.contains_key(target.as_str()) {
                        still_referenced.insert(target.clone());
                    }
                }
                LirInst::Ld16Imm { val: expr, .. }
                | LirInst::Ld16Mem { addr: expr, .. }
                | LirInst::St16Mem { addr: expr, .. }
                | LirInst::LdMem8 { addr: expr, .. }
                | LirInst::StMem8 { addr: expr, .. } => note_expr(expr, &mut still_referenced),
                LirInst::Raw(raw) => {
                    for lbl in forwards.keys() {
                        if raw.contains(lbl.as_str()) {
                            still_referenced.insert(lbl.clone());
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    let mut drop_line = vec![false; lines.len()];
    for (lbl, &(s, e)) in &stub_spans {
        if forwards.contains_key(lbl) && !still_referenced.contains(lbl) {
            for slot in &mut drop_line[s..e] {
                *slot = true;
            }
        }
    }
    let out: Vec<LirLine> = lines
        .into_iter()
        .enumerate()
        .filter_map(|(i, l)| (!drop_line[i]).then_some(l))
        .collect();
    LirEmission::from_lines(out)
}

#[cfg(test)]
mod ex_de_hl_cancel_tests {
    use super::*;
    use crate::lir::{Cond, LirInst, LirItem, LirLine, Reg8};

    #[test]
    fn cancels_ex_de_hl_across_dehl_clean_ops_and_void_ret_cc() {
        let mut lines = LirLine::parse_legacy_lines(&[
            "    ex de, hl".to_string(),
            "    ld a, (__aun_ram + 2)".to_string(),
            "    ld c, a".to_string(),
            "    or a".to_string(),
            "    ret z".to_string(),
            "    ex de, hl".to_string(),
        ]);
        // Mark `ret z` as void (no live return registers).
        lines[4].annotations.live = Some(Vec::new());
        let out = cancel_redundant_ex_de_hl_stream(&lines);
        assert!(
            !out.iter()
                .any(|l| matches!(l.item, LirItem::Inst(LirInst::ExDeHl))),
            "redundant ex de, hl pair around DE/HL-clean ops + void ret z must cancel: {out:?}"
        );
        assert_eq!(out.len(), 4);
    }

    #[test]
    fn preserves_ex_de_hl_when_ret_cc_returns_hl() {
        let mut lines = LirLine::parse_legacy_lines(&[
            "    ex de, hl".to_string(),
            "    or a".to_string(),
            "    ret z".to_string(),
            "    ex de, hl".to_string(),
        ]);
        lines[2].annotations.live = Some(vec![Reg8::H, Reg8::L]);
        assert!(matches!(
            lines[2].item,
            LirItem::Inst(LirInst::Ret(Some(Cond::Z)))
        ));
        let out = cancel_redundant_ex_de_hl_stream(&lines);
        assert_eq!(
            out.iter()
                .filter(|l| matches!(l.item, LirItem::Inst(LirInst::ExDeHl)))
                .count(),
            2,
            "ex de, hl must NOT cancel across ret z that returns HL: {out:?}"
        );
    }

    /// A rule that starts before an asm region must not delete an instruction inside it: the region's
    /// `@uses` would no longer list what the region reads.
    #[test]
    fn copy_before_asm_region_keeps_the_region_body() {
        let src = "foo:\n    ld b, a\n; @aun:asm_begin @uses=b,c @clobbers=a\n    ld a, b\n    add a, c\n; @aun:asm_end\n    ld (hl), b\n    ret ; @live=a\n";
        let out = optimize_asm(src);
        assert!(out.contains("ld a, b\n    add a, c"), "{out}");
    }
}
