//! Z80 peephole optimizer over typed instructions and emission metadata.
//!
//! Transformations are strictly local within basic blocks (never crossing labels
//! or directives) and preserve Z80 flag semantics.
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass strictly local to Z80 instruction
//! cleanups. Put target-independent CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

use crate::lir::builder as b;
use crate::lir::{LirEmission, LirInst, LirItem, LirLine, LirRegion};
use std::collections::{HashMap, HashSet};
mod buffer;
use buffer::LineBuffer;

mod cfg;
mod fn_cache;
mod global_reload;
mod hal_cleanups;
mod hal_cleanups_742;
mod hal_cleanups_ext;
mod isr_dedup;
mod late_peep;
pub(crate) use isr_dedup::fold_identical_isr_clones;
mod view;
pub(crate) use view::instruction_view;
use view::{Operand, OperandValue};
mod aligned256_lut;
mod exx_shadow;
pub(crate) use exx_shadow::{build_di_leaf_fns, promote_di_leaf_spills_to_exx};
mod index_copy;
mod local;
mod loop_bresenham;
mod loop_bresenham_ix;
mod loop_cursor_cold;
mod loop_djnz;
pub(crate) use loop_djnz::expand_hot_ldir_to_ldi8;
mod loop_hl;
mod loop_ldir;
mod loop_shift_ptr;
mod loop_u8_spill;
mod opt_wave;
mod opt_wave_ext;
mod pair_copy;
mod reg_cache;
mod shrink_wrap;
mod size_peep;
mod size_peep_ext;
mod size_peep_ext2;
mod spill;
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
    eliminate_dead_bb_scratch_stores, eliminate_dead_scratch_stores,
    hoist_loop_invariant_ix_iy_stride_de, hoist_zero_reg_b,
    promote_entry_16bit_spills_to_hl_or_stack, promote_leaf_u8_spills_to_hl,
    promote_single_block_spills_to_bc, promote_single_block_spills_to_regs,
    promote_single_block_spills_to_stack, rematerialize_indexed_spills,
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

pub(crate) fn build_fn_private_ranges(
    program: &aun_ir::IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
    layout: &crate::uchiguri::RamLayout,
) -> HashMap<String, Vec<(u16, u16)>> {
    let mut fn_private_ranges: HashMap<String, Vec<(u16, u16)>> = HashMap::new();
    for frame in &layout.fn_frames {
        let mut ranges: Vec<(u16, u16)> = Vec::new();
        let fa = analysis.fns.get(frame.func_id as usize);
        if frame.scratch_size > 0 {
            ranges.push((
                frame.scratch_base,
                frame.scratch_base.wrapping_add(frame.scratch_size),
            ));
        }
        if let Some(func) = program.functions.get(frame.func_id as usize)
            && let Some(fa) = fa
        {
            for (slot_idx, local) in func.locals.iter().enumerate() {
                if !fa.escaped_locals[slot_idx]
                    && let Some(&addr) = layout.slot_addrs.get(&(func.id, local.id))
                {
                    let sz = program.type_size(&local.ty);
                    if sz > 0 {
                        ranges.push((addr, addr.wrapping_add(sz)));
                    }
                }
            }
        }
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

pub(crate) fn optimize_lir_full_with_goal(
    stream: LirEmission,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
    remat_info: Option<&crate::analysis::RematProgramInfo>,
    size_mode: bool,
) -> LirEmission {
    LirEmission::from_lines(optimize_lines(
        stream.into_lines(),
        fn_private_ranges,
        fn_sb_ranges,
        no_bc_fns,
        remat_info,
        size_mode,
    ))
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
        let raw: &str = line;
        let code = raw.split(';').next().unwrap_or(raw);
        if let Some(idx) = code.find("(__aun_ram")
            && let Some(end) = code[idx..].find(')')
        {
            keys.insert(code[idx + 1..idx + end].trim().to_string());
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
        let stage1 = optimize_chunk_intra(
            lines.into(),
            fn_private_ranges,
            fn_sb_ranges,
            no_bc_fns,
            remat_info,
            size_mode,
            None,
        );
        let mut out = optimize_chunk_inter(stage1.into(), fn_private_ranges, no_bc_fns, size_mode);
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

    let callee_dead_regs = size_peep::compute_callee_entry_dead_regs(&lines);
    let empty_summaries = std::sync::Arc::new(hal_cleanups_ext::ModuleCalleeSummaries::default());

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

    // Stage 1: per-function intra-procedural peepholes (parallel + disk-cached).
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
        let cache_key = fn_cache_dir.as_ref().and_then(|_| {
            (chunk.len() >= 4).then(|| {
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
            })
        });
        if let (Some(dir), Some(key)) = (&fn_cache_dir, &cache_key)
            && let Some(bytes) = aun_ir::disk_cache::read_fn_bytes(dir, key)
            && let Some(cached) = fn_cache::decode_lir_lines(&bytes)
        {
            fn_cache_hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            unit.items = cached;
            return;
        }
        let prepended_equ = if let Some(ref eq) = uchiguri_equ
            && detect_uchiguri_base(&chunk).is_none()
        {
            chunk.insert(0, eq.clone());
            true
        } else {
            false
        };
        let mut opt = size_peep::with_callee_entry_dead_regs(callee_dead_regs.clone(), || {
            optimize_chunk_intra(
                chunk.into(),
                fn_private_ranges,
                fn_sb_ranges,
                no_bc_fns,
                remat_info,
                size_mode,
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
        if let (Some(dir), Some(key)) = (&fn_cache_dir, &cache_key) {
            let encoded = fn_cache::encode_lir_lines(&opt);
            let _ = aun_ir::disk_cache::write_fn_bytes(dir, key, &encoded);
            fn_cache_misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
        hal_cleanups_ext::compute_module_callee_summaries(&stage1_flat, fn_private_ranges);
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
            let mut opt = hal_cleanups_ext::with_module_callee_summaries(
                hal_callee_summaries.clone(),
                || optimize_chunk_inter(chunk.into(), fn_private_ranges, no_bc_fns, size_mode),
            );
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
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let spans = index_copy::collect_fn_spans(lines, &kinds);
    let mut raw_thunks: HashMap<String, (String, usize, usize)> = HashMap::new();
    for &(s, e) in &spans {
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
        let text: &str = line;
        let code = text.split(';').next().unwrap_or(text);
        for tok in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if raw_thunks.contains_key(tok) {
                non_call_jp_refs.insert(tok.to_string());
            }
        }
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
        let text: &str = line;
        let code = text.split(';').next().unwrap_or(text);
        for tok in code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if resolved.contains_key(tok) {
                referenced.insert(tok.to_string());
            }
        }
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
    size_mode: bool,
    multi_fn_ram_syms: Option<&HashSet<String>>,
) -> Vec<LirLine> {
    let mut converged = false;
    let mut iters = 0usize;
    for _ in 0..24 {
        iters += 1;
        let (next, changed1) = run_pass(&lines);
        let (next, changed1a) = eliminate_redundant_index_reg_copies(&next);
        let (next, changed1a2) = rewrite_live_ix_ram_reloads(&next);
        let (next, changed1a3) = fuse_bool_materialization_branches(&next);
        let (next, changed1a4) = opt_wave::simplify_zero_init_loop_guards(&next);
        let (next, changed1a5) =
            opt_wave::eliminate_dead_indexed_stores(&next, fn_private_ranges, fn_sb_ranges);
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
        let (next2, changed2) = if fn_private_ranges.is_empty() {
            (next1d, false)
        } else {
            eliminate_dead_scratch_stores(&next1d, fn_private_ranges)
        };
        let (next2b, changed2b) = if fn_sb_ranges.is_empty() {
            (next2, false)
        } else {
            eliminate_dead_bb_scratch_stores(&next2, fn_sb_ranges)
        };
        let (next2c, changed2c) = if fn_sb_ranges.is_empty() && fn_private_ranges.is_empty() {
            (next2b, false)
        } else {
            let (p, ch) = promote_single_block_spills_to_regs(
                &next2b,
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
        let (next3, changed3) = if fn_private_ranges.is_empty() {
            (next2c, false)
        } else {
            promote_single_block_spills_to_bc(&next2c, fn_private_ranges, fn_sb_ranges, no_bc_fns)
        };
        let (next3, changed1e2) = if fn_sb_ranges.is_empty() && fn_private_ranges.is_empty() {
            (next3, false)
        } else {
            global_reload::rematerialize_u8_indexed_and_static_spills(
                &next3,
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
            opt_wave_ext::sink_entry_param_spills_past_early_return(&next3b, fn_private_ranges);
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
        let (next4c, changed4c) = size_peep_ext::optimize_z80_size_peepholes_ext(&next4b);
        let (next4d, changed4d) =
            size_peep_ext2::optimize_z80_size_peepholes_ext2(&next4c, multi_fn_ram_syms);
        let (next4d2, changed4d2) = size_peep_ext2::coalesce_pop_push_pairs(&next4d);
        let (next4e, changed4e) = optimize_pair_copies(&next4d2);
        let next4e = if changed2c || changed4b || changed4c || changed4d {
            hal_cleanups::elide_redundant_reg_copies(&next4e)
        } else {
            next4e
        };
        let (next4f, changed4f) = global_reload::optimize_global_reloads(&next4e, no_bc_fns);
        let (next4g, changed4g) = shrink_wrap::shrink_wrap_cold_push_pop_ix(&next4f);
        let (next4h, changed4h) = hal_cleanups_ext::sink_sat16_store_above_zero_join(&next4g);
        let (next5, changed5) = optimize_cfg(&next4h);
        lines = next5;
        if !changed1
            && !changed1a
            && !changed1a2
            && !changed1a3
            && !changed1a4
            && !changed1a5
            && !changed1a6
            && !changed1b
            && !changed1c
            && !changed1d
            && !changed1e
            && !changed1e2
            && !changed2
            && !changed2b
            && !changed2c
            && !changed3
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
    aun_ir::timings::note(|| format!("z80::peephole iters={iters} converged={converged}"));
    if !converged {
        let (next, _) = run_pass(&lines);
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
    lines = hoist_loop_invariant_ix_iy_stride_de(&lines, fn_private_ranges);
    let (lines, _) = opt_wave_ext::coalesce_static_field_copies(&lines, no_bc_fns, size_mode);
    let (lines, _) = opt_wave_ext::coalesce_indexed_field_copies(&lines, no_bc_fns, size_mode);
    let (lines, _) = opt_wave_ext::fold_mem_inc_dec_to_hl(&lines);
    let lines = size_peep_ext2::fold_adjacent_hl_sym_addrs_final(&lines);
    let (lines, _) = size_peep::share_hl_static_base(&lines);
    let (lines, _) = opt_wave_ext::fold_mem_inc_dec_to_hl(&lines);
    let (lines, _) = opt_wave_ext::eliminate_push_pop_af_via_hl_or_reg(&lines, no_bc_fns);
    let (lines, _) = opt_wave::walk_ram_arg_loads_via_hl(&lines);
    let (lines, _) = opt_wave::reorder_u8_table_idx_de_first(&lines);
    lines.into_vec()
}

fn optimize_chunk_inter(
    mut lines: LineBuffer,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
    size_mode: bool,
) -> Vec<LirLine> {
    lines = loop_hl::promote_de_stride_loop_to_hl(&lines);
    lines = hal_cleanups::elide_redundant_reg_copies(&lines);
    lines = loop_hl::demote_single_field_ix_loop_to_biased_hl(&lines);
    lines = loop_shift_ptr::fuse_msb_lsb_test_and_shift(&lines);
    lines = loop_shift_ptr::promote_ix_strided_rmw_and_spill_ptr_loop(&lines);
    lines = loop_hl::keep_djnz_acc_in_a(&lines);
    lines = loop_djnz::keep_djnz_cursor_in_hl(&lines, fn_private_ranges);
    lines = loop_bresenham::cse_cmp_sub_carry_branch(&lines);
    lines = loop_bresenham::lower_u8_countdown_break_to_djnz(&lines);
    lines = loop_bresenham::keep_multiblock_djnz_cursor_in_hl(&lines, fn_private_ranges, false);
    lines = loop_bresenham::avoid_post_rot_mask_spill_via_push_de(&lines, fn_private_ranges);
    lines = loop_bresenham_ix::optimize_xmajor_bresenham_de_sy_ix(&lines);
    lines = loop_bresenham_ix::optimize_ymajor_bresenham_de_sy_ix(&lines, fn_private_ranges);
    lines = loop_ldir::keep_ldir_row_cursor_in_hl(&lines);
    lines = loop_ldir::keep_2d_ldir_ptrs_in_hl_de(&lines);
    lines = loop_ldir::reuse_post_ldir_ptrs(&lines);
    lines = loop_ldir::continue_hl_across_djnz_loops(&lines);
    lines = hal_cleanups::promote_three_cursor_strided_loop(&lines, fn_private_ranges);
    lines = hal_cleanups::cleanup_hal_leftovers(&lines, fn_private_ranges, no_bc_fns, size_mode);
    lines = hal_cleanups::fuse_zero_tests_and_const_sub16(&lines);
    lines = loop_u8_spill::promote_djnz_u8_spills_to_regs(&lines, fn_private_ranges, no_bc_fns);
    lines = hal_cleanups::elide_redundant_reg_copies(&lines);
    lines = loop_u8_spill::optimize_djnz_2bit_deinterleave_and_hl_cursor(&lines, fn_private_ranges);
    lines = loop_cursor_cold::promote_djnz_cursor_with_cold_flush(&lines, fn_private_ranges);
    lines = loop_bresenham::keep_multiblock_djnz_cursor_in_hl(&lines, fn_private_ranges, true);
    lines = loop_cursor_cold::keep_djnz_scan_ptr_in_hl_with_cold_arm(&lines, fn_private_ranges);
    let (lines, _) = index_copy::fold_bc_to_de_hl_arith(&lines);
    let lines = hoist_loop_invariant_ix_iy_stride_de(&lines, fn_private_ranges);
    let lines = late_peep::run_late_peep_folds(&lines, no_bc_fns);
    lines.into_vec()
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
    effects.unknown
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

pub(super) fn reads_flags(kind: &RuleKind) -> bool {
    matches!(kind, RuleKind::Inst { inst, .. } if inst.effects().flags_read != crate::lir::FlagSet::NONE)
}

/// Keep the old rule-selection boundary while sourcing flag facts from LIR.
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
    let mut k = start;
    while k < kinds.len() {
        match &kinds[k] {
            RuleKind::EmptyOrComment => k += 1,
            RuleKind::Label(_) | RuleKind::Directive => return false,
            kind @ RuleKind::Inst { mnemonic, .. } => {
                if reads_flags(kind) {
                    return false;
                }
                if clobbers_all_flags(kind) {
                    return true;
                }
                // Flag-preserving instructions: keep scanning forward
                if matches!(
                    mnemonic.as_str(),
                    "ld" | "push" | "pop" | "ex" | "nop" | "di" | "ei"
                ) {
                    k += 1;
                    continue;
                }
                // Unconditional control transfer or unknown flag behavior: conservative
                return false;
            }
        }
    }
    false
}

/// CFG-aware check that all CPU flags are dead starting at `start` (overwritten or
/// reaching an unconditional `ret` on all reachable intra-function paths without being read).
pub(super) fn flags_dead_after_cfg(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
) -> bool {
    let mut visited = HashSet::new();
    let mut budget = 64usize;
    let mut k = start;
    while k < kinds.len() {
        if budget == 0 {
            return false;
        }
        budget -= 1;
        if !visited.insert(k) {
            return true;
        }
        if matches!(
            lines[k].annotations.region,
            Some(LirRegion::VolatileBegin | LirRegion::AsmBegin)
        ) {
            return false;
        }
        match &kinds[k] {
            RuleKind::EmptyOrComment => k += 1,
            RuleKind::Label(lbl) => {
                if is_bb_label(lbl) {
                    k += 1;
                } else {
                    return false;
                }
            }
            RuleKind::Directive => return false,
            kind @ RuleKind::Inst { mnemonic, ops, .. } => {
                if reads_flags(kind) {
                    return false;
                }
                if clobbers_all_flags(kind) {
                    return true;
                }
                if mnemonic == "ret" && ops.is_empty() {
                    return true;
                }
                if matches!(mnemonic.as_str(), "jp" | "jr")
                    && ops.len() == 1
                    && !ops[0].trim().starts_with('(')
                {
                    if is_bb_label(ops[0].trim())
                        && let Some(&tp) = label_pos.get(ops[0].trim())
                    {
                        k = tp + 1;
                        continue;
                    }
                    return false;
                }
                let is_inc_dec_16 = matches!(mnemonic.as_str(), "inc" | "dec")
                    && ops.len() == 1
                    && matches!(
                        ops[0].to_ascii_lowercase().as_str(),
                        "bc" | "de" | "hl" | "ix" | "iy" | "sp"
                    );
                if is_inc_dec_16
                    || matches!(
                        mnemonic.as_str(),
                        "ld" | "push" | "pop" | "ex" | "nop" | "di" | "ei" | "set" | "res"
                    )
                {
                    k += 1;
                    continue;
                }
                return false;
            }
        }
    }
    false
}

pub(super) fn next_non_comment(kinds: &[RuleKind], start: usize) -> Option<usize> {
    (start..kinds.len()).find(|&idx| !matches!(kinds[idx], RuleKind::EmptyOrComment))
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

pub(super) fn inst_reads_a(kind: &RuleKind) -> bool {
    use crate::lir::{AluOp8, LirInst, Op8, Reg8, RegSet};
    let RuleKind::Inst { inst, .. } = kind else {
        return true;
    };
    if matches!(
        inst,
        LirInst::Alu8 {
            op: AluOp8::Xor | AluOp8::Sub,
            src: Op8::Reg(Reg8::A)
        }
    ) {
        return false;
    }
    // Retain this DFS's deliberately narrow scan policy. These instruction forms
    // previously consulted operands; other forms remain conservative barriers.
    match inst {
        LirInst::Ld8 { .. }
        | LirInst::LdAInd16(_)
        | LirInst::StInd16A(_)
        | LirInst::LdMem8 { .. }
        | LirInst::StMem8 { .. }
        | LirInst::LdInd8 { .. }
        | LirInst::StHlInd8 { .. }
        | LirInst::Ld16Imm { .. }
        | LirInst::Ld16Mem { .. }
        | LirInst::St16Mem { .. }
        | LirInst::LdSp(_)
        | LirInst::Inc8(_)
        | LirInst::Dec8(_)
        | LirInst::Inc16(_)
        | LirInst::Dec16(_)
        | LirInst::Shift8 { .. }
        | LirInst::Bit { .. }
        | LirInst::Set { .. }
        | LirInst::Res { .. }
        | LirInst::Push(_)
        | LirInst::OutImmA(_)
        | LirInst::OutCA => inst.effects().reads.contains(RegSet::r8(Reg8::A)),
        _ => true,
    }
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

/// Returns `true` if `A` is provably overwritten before being read on all reachable
/// intra-function control-flow paths starting at `start` (bounded DFS across conditional branches).
pub(super) fn reg_a_dead_after(
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
) -> bool {
    let mut visited = HashSet::new();
    let mut budget = 48usize;
    reg_a_dead_dfs(kinds, label_pos, start, &mut visited, &mut budget)
}

fn reg_a_dead_dfs(
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    mut k: usize,
    visited: &mut HashSet<usize>,
    budget: &mut usize,
) -> bool {
    while k < kinds.len() {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if !visited.insert(k) {
            return true;
        }
        match &kinds[k] {
            RuleKind::EmptyOrComment => k += 1,
            RuleKind::Label(lbl) => {
                if is_bb_label(lbl) {
                    k += 1;
                } else {
                    return false;
                }
            }
            RuleKind::Directive => return false,
            RuleKind::Inst { mnemonic, ops, .. } => {
                if inst_writes_a_without_reading(&kinds[k]) {
                    return true;
                }
                if matches!(mnemonic.as_str(), "jp" | "jr") {
                    if ops.len() == 1
                        && is_bb_label(&ops[0])
                        && let Some(&tp) = label_pos.get(ops[0].as_str())
                    {
                        k = tp + 1;
                        continue;
                    }
                    if ops.len() == 2
                        && is_bb_label(&ops[1])
                        && let Some(&tp) = label_pos.get(ops[1].as_str())
                    {
                        return reg_a_dead_dfs(kinds, label_pos, k + 1, visited, budget)
                            && reg_a_dead_dfs(kinds, label_pos, tp + 1, visited, budget);
                    }
                    return false;
                }
                if inst_reads_a(&kinds[k]) {
                    return false;
                }
                k += 1;
            }
        }
    }
    false
}

/// Returns `true` if both `H` and `L` are provably overwritten before being read on all reachable
/// intra-function control-flow paths starting at `start` (bounded DFS across conditional branches).
pub(super) fn reg_hl_dead_after(
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
) -> bool {
    let mut visited = HashSet::new();
    let mut budget = 48usize;
    reg_hl_dead_dfs(
        kinds,
        label_pos,
        start,
        false,
        false,
        &mut visited,
        &mut budget,
    )
}

fn reg_hl_dead_dfs(
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    mut k: usize,
    mut h_dead: bool,
    mut l_dead: bool,
    visited: &mut HashSet<(usize, u8)>,
    budget: &mut usize,
) -> bool {
    while k < kinds.len() {
        if h_dead && l_dead {
            return true;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let state = u8::from(h_dead) | (u8::from(l_dead) << 1);
        if !visited.insert((k, state)) {
            return true;
        }
        match &kinds[k] {
            RuleKind::EmptyOrComment => k += 1,
            RuleKind::Label(lbl) => {
                if is_bb_label(lbl) {
                    k += 1;
                } else {
                    return false;
                }
            }
            RuleKind::Directive => return false,
            RuleKind::Inst { mnemonic, ops, .. } => {
                if ops.iter().any(|o| o.eq_ignore_ascii_case("(hl)")) {
                    return false;
                }
                if matches!(mnemonic.as_str(), "jp" | "jr") {
                    if ops.len() == 1
                        && is_bb_label(&ops[0])
                        && let Some(&tp) = label_pos.get(ops[0].as_str())
                    {
                        k = tp + 1;
                        continue;
                    }
                    if ops.len() == 2
                        && is_bb_label(&ops[1])
                        && let Some(&tp) = label_pos.get(ops[1].as_str())
                    {
                        return reg_hl_dead_dfs(
                            kinds,
                            label_pos,
                            k + 1,
                            h_dead,
                            l_dead,
                            visited,
                            budget,
                        ) && reg_hl_dead_dfs(
                            kinds,
                            label_pos,
                            tp + 1,
                            h_dead,
                            l_dead,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                if mnemonic == "ld" && ops.len() == 2 {
                    let dst = ops[0].to_ascii_lowercase();
                    let src = ops[1].to_ascii_lowercase();
                    if src == "hl" || (src == "h" && !h_dead) || (src == "l" && !l_dead) {
                        return false;
                    }
                    match dst.as_str() {
                        "hl" => return true,
                        "h" => {
                            h_dead = true;
                            k += 1;
                            continue;
                        }
                        "l" => {
                            l_dead = true;
                            k += 1;
                            continue;
                        }
                        _ => {
                            k += 1;
                            continue;
                        }
                    }
                }
                if mnemonic == "pop" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("hl") {
                    return true;
                }
                // Instructions guaranteed not to read/clobber live H or L:
                if matches!(
                    mnemonic.as_str(),
                    "push"
                        | "pop"
                        | "xor"
                        | "and"
                        | "or"
                        | "cp"
                        | "sub"
                        | "adc"
                        | "sbc"
                        | "add"
                        | "inc"
                        | "dec"
                        | "sla"
                        | "sra"
                        | "srl"
                        | "rl"
                        | "rr"
                        | "bit"
                        | "set"
                        | "res"
                        | "neg"
                        | "cpl"
                        | "rla"
                        | "rra"
                        | "rlca"
                        | "rrca"
                        | "scf"
                        | "ccf"
                        | "nop"
                ) && !ops
                    .iter()
                    .any(|o| matches!(o.to_ascii_lowercase().as_str(), "h" | "l" | "hl" | "(hl)"))
                {
                    k += 1;
                    continue;
                }
                return false;
            }
        }
    }
    h_dead && l_dead
}

/// Parses a codegen register annotation (`@uses=a,l` / `@live=h,l,b,c` / `@uses=-`) from the
/// comment part of `line`. Returns `None` when the annotation is absent (callers must then
/// treat the instruction conservatively).
pub(super) fn annot_regs(line: &LirLine, key: &str) -> Option<String> {
    let regs = match key {
        "@uses=" => line.annotations.uses.as_ref(),
        "@live=" => line.annotations.live.as_ref(),
        _ => None,
    }?;
    Some(regs.iter().map(|r| r.as_str()).collect())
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

/// Control-flow effect of an annotated `call` / `ret` / tail `jp` on an 8-bit register, used by
/// the liveness DFS helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AnnotEffect {
    /// Execution continues at the next line; `reads` tells whether the callee consumes `reg`.
    /// The callee may or may not preserve `reg`, so it is never treated as a kill.
    Continue { reads: bool },
    /// The path leaves the function; `reads` tells whether `reg` is live-out.
    Exit { reads: bool },
    /// Conditional return: leaves with `reads` live-out, or falls through to the next line.
    CondExit { reads: bool },
}

pub(super) fn annotated_effect(
    line: &LirLine,
    mnemonic: &str,
    ops: &[Operand],
    label_pos: &HashMap<&str, usize>,
    reg: char,
) -> Option<AnnotEffect> {
    match mnemonic {
        "call" => {
            let uses = annot_regs(line, "@uses=")?;
            Some(AnnotEffect::Continue {
                reads: uses.contains(reg),
            })
        }
        "ret" => {
            let live = annot_regs(line, "@live=")?;
            let reads = live.contains(reg);
            if ops.is_empty() {
                Some(AnnotEffect::Exit { reads })
            } else {
                Some(AnnotEffect::CondExit { reads })
            }
        }
        "jp" if ops.len() == 1
            && !ops[0].trim().starts_with('(')
            && !label_pos.contains_key(ops[0].as_str()) =>
        {
            let uses = annot_regs(line, "@uses=")?;
            let live = annot_regs(line, "@live=")?;
            Some(AnnotEffect::Exit {
                reads: uses.contains(reg) || live.contains(reg),
            })
        }
        _ => None,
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
            if effects.unknown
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

/// Returns `true` if `reg` is provably overwritten before being read on all reachable
/// intra-function paths starting at `start_idx` within `fn_start..fn_end` (bounded DFS).
pub(super) fn reg8_dead_after(
    lines: &[LirLine],
    fn_start: usize,
    fn_end: usize,
    start_idx: usize,
    reg: char,
) -> bool {
    let reg = reg.to_ascii_lowercase();
    if start_idx < fn_start || start_idx >= fn_end || fn_end > lines.len() {
        return false;
    }
    let fn_lines = &lines[fn_start..fn_end];
    let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, kind) in fn_kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            label_pos.insert(lbl.as_str(), idx);
        }
    }
    let mut visited = HashSet::new();
    let mut budget = 256usize;
    reg8_dead_dfs(
        fn_lines,
        &fn_kinds,
        &label_pos,
        start_idx - fn_start,
        reg,
        &mut visited,
        &mut budget,
    )
}

fn reg8_dead_dfs(
    fn_lines: &[LirLine],
    fn_kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    mut k: usize,
    reg: char,
    visited: &mut HashSet<usize>,
    budget: &mut usize,
) -> bool {
    while k < fn_kinds.len() {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if !visited.insert(k) {
            return true;
        }
        let t = fn_lines[k].annotations.region;
        if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
            return false;
        }
        match &fn_kinds[k] {
            RuleKind::EmptyOrComment | RuleKind::Label(_) => k += 1,
            RuleKind::Directive => return false,
            RuleKind::Inst { mnemonic, ops, .. } => {
                if let Some(eff) = annotated_effect(&fn_lines[k], mnemonic, ops, label_pos, reg) {
                    match eff {
                        AnnotEffect::Continue { reads } | AnnotEffect::CondExit { reads } => {
                            if reads {
                                return false;
                            }
                            k += 1;
                            continue;
                        }
                        AnnotEffect::Exit { reads } => return !reads,
                    }
                }
                // `ex de, hl` moves the tracked value into the swap partner register.
                if mnemonic == "ex"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("de")
                    && ops[1].eq_ignore_ascii_case("hl")
                    && matches!(reg, 'd' | 'e' | 'h' | 'l')
                {
                    let swapped = match reg {
                        'd' => 'h',
                        'e' => 'l',
                        'h' => 'd',
                        _ => 'e',
                    };
                    return reg8_dead_dfs(
                        fn_lines,
                        fn_kinds,
                        label_pos,
                        k + 1,
                        swapped,
                        &mut HashSet::new(),
                        budget,
                    );
                }
                if matches!(mnemonic.as_str(), "jp" | "jr") {
                    if ops.len() == 1 && !ops[0].trim().starts_with('(') {
                        if let Some(&tp) = label_pos.get(ops[0].as_str()) {
                            k = tp + 1;
                            continue;
                        }
                        return false;
                    }
                    if ops.len() == 2
                        && let Some(&tp) = label_pos.get(ops[1].as_str())
                    {
                        return reg8_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            k + 1,
                            reg,
                            visited,
                            budget,
                        ) && reg8_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            tp + 1,
                            reg,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                if mnemonic == "djnz" {
                    if reg == 'b' {
                        return false;
                    }
                    if ops.len() == 1
                        && let Some(&tp) = label_pos.get(ops[0].as_str())
                    {
                        return reg8_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            k + 1,
                            reg,
                            visited,
                            budget,
                        ) && reg8_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            tp + 1,
                            reg,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                let (reads, writes) = inst_reads_writes_reg8(&fn_kinds[k], reg);
                if reads {
                    return false;
                }
                if writes {
                    return true;
                }
                k += 1;
            }
        }
    }
    false
}

/// Returns `true` if both `hi` and `lo` 8-bit registers are provably overwritten before being read
/// on all reachable intra-function paths starting at `start_idx` within `fn_start..fn_end` (bounded DFS).
pub(super) fn reg_pair_dead_after(
    lines: &[LirLine],
    fn_start: usize,
    fn_end: usize,
    start_idx: usize,
    hi: char,
    lo: char,
) -> bool {
    let hi = hi.to_ascii_lowercase();
    let lo = lo.to_ascii_lowercase();
    if start_idx < fn_start || start_idx >= fn_end || fn_end > lines.len() {
        return false;
    }
    let fn_lines = &lines[fn_start..fn_end];
    let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, kind) in fn_kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            label_pos.insert(lbl.as_str(), idx);
        }
    }
    let mut visited = HashSet::new();
    let mut budget = 256usize;
    reg_pair_dead_dfs(
        fn_lines,
        &fn_kinds,
        &label_pos,
        start_idx - fn_start,
        hi,
        lo,
        false,
        false,
        &mut visited,
        &mut budget,
    )
}

#[allow(clippy::too_many_arguments)]
fn reg_pair_dead_dfs(
    fn_lines: &[LirLine],
    fn_kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    mut k: usize,
    hi: char,
    lo: char,
    mut hi_dead: bool,
    mut lo_dead: bool,
    visited: &mut HashSet<(usize, u8)>,
    budget: &mut usize,
) -> bool {
    while k < fn_kinds.len() {
        if hi_dead && lo_dead {
            return true;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let state = u8::from(hi_dead) | (u8::from(lo_dead) << 1);
        if !visited.insert((k, state)) {
            return true;
        }
        let t = fn_lines[k].annotations.region;
        if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
            return false;
        }
        match &fn_kinds[k] {
            RuleKind::EmptyOrComment | RuleKind::Label(_) => k += 1,
            RuleKind::Directive => return false,
            RuleKind::Inst { mnemonic, ops, .. } => {
                let eff_hi = annotated_effect(&fn_lines[k], mnemonic, ops, label_pos, hi);
                let eff_lo = annotated_effect(&fn_lines[k], mnemonic, ops, label_pos, lo);
                if let (Some(eh), Some(el)) = (eff_hi, eff_lo) {
                    let reads_hi = matches!(
                        eh,
                        AnnotEffect::Continue { reads: true }
                            | AnnotEffect::Exit { reads: true }
                            | AnnotEffect::CondExit { reads: true }
                    );
                    let reads_lo = matches!(
                        el,
                        AnnotEffect::Continue { reads: true }
                            | AnnotEffect::Exit { reads: true }
                            | AnnotEffect::CondExit { reads: true }
                    );
                    if (reads_hi && !hi_dead) || (reads_lo && !lo_dead) {
                        return false;
                    }
                    if matches!(eh, AnnotEffect::Exit { .. }) {
                        return true;
                    }
                    k += 1;
                    continue;
                }
                if matches!(mnemonic.as_str(), "jp" | "jr") {
                    if ops.len() == 1 && !ops[0].trim().starts_with('(') {
                        if let Some(&tp) = label_pos.get(ops[0].as_str()) {
                            k = tp + 1;
                            continue;
                        }
                        return false;
                    }
                    if ops.len() == 2
                        && let Some(&tp) = label_pos.get(ops[1].as_str())
                    {
                        return reg_pair_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            k + 1,
                            hi,
                            lo,
                            hi_dead,
                            lo_dead,
                            visited,
                            budget,
                        ) && reg_pair_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            tp + 1,
                            hi,
                            lo,
                            hi_dead,
                            lo_dead,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                if mnemonic == "djnz" {
                    if (hi == 'b' && !hi_dead) || (lo == 'b' && !lo_dead) {
                        return false;
                    }
                    if ops.len() == 1
                        && let Some(&tp) = label_pos.get(ops[0].as_str())
                    {
                        return reg_pair_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            k + 1,
                            hi,
                            lo,
                            hi_dead,
                            lo_dead,
                            visited,
                            budget,
                        ) && reg_pair_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            tp + 1,
                            hi,
                            lo,
                            hi_dead,
                            lo_dead,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                let (r_hi, w_hi) = inst_reads_writes_reg8(&fn_kinds[k], hi);
                let (r_lo, w_lo) = inst_reads_writes_reg8(&fn_kinds[k], lo);
                if (r_hi && !hi_dead) || (r_lo && !lo_dead) {
                    return false;
                }
                if w_hi {
                    hi_dead = true;
                }
                if w_lo {
                    lo_dead = true;
                }
                k += 1;
            }
        }
    }
    hi_dead && lo_dead
}

/// Returns `true` if the carry flag (`C`) is provably overwritten before being read on all
/// reachable intra-function paths starting at `start_idx` within `fn_start..fn_end` (bounded DFS).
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
    let is_aun_helper =
        matches!(fn_kinds.first(), Some(RuleKind::Label(l)) if l.starts_with("__aun_"));
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, kind) in fn_kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            label_pos.insert(lbl.as_str(), idx);
        }
    }
    let mut visited = HashSet::new();
    let mut budget = 256usize;
    flags_carry_dead_dfs(
        fn_lines,
        &fn_kinds,
        &label_pos,
        start_idx - fn_start,
        is_aun_helper,
        &mut visited,
        &mut budget,
    )
}

fn flags_carry_dead_dfs(
    fn_lines: &[LirLine],
    fn_kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    mut k: usize,
    is_aun_helper: bool,
    visited: &mut HashSet<usize>,
    budget: &mut usize,
) -> bool {
    while k < fn_kinds.len() {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if !visited.insert(k) {
            return true;
        }
        let t = fn_lines[k].annotations.region;
        if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
            return false;
        }
        match &fn_kinds[k] {
            RuleKind::EmptyOrComment | RuleKind::Label(_) => k += 1,
            RuleKind::Directive => return false,
            RuleKind::Inst { mnemonic, ops, .. } => match mnemonic.as_str() {
                "adc" | "sbc" | "rla" | "rra" | "rl" | "rr" | "scf" | "ccf" | "daa" => {
                    return false;
                }
                "push" if ops.first().is_some_and(|o| o.eq_ignore_ascii_case("af")) => {
                    return false;
                }
                "pop" if ops.first().is_some_and(|o| o.eq_ignore_ascii_case("af")) => {
                    return false;
                }
                "ex" if ops
                    .iter()
                    .any(|o| o.trim().to_ascii_lowercase().starts_with("af")) =>
                {
                    return false;
                }
                "ret" => {
                    if ops.is_empty() {
                        return !is_aun_helper;
                    }
                    if ops.len() == 1
                        && !ops[0].eq_ignore_ascii_case("c")
                        && !ops[0].eq_ignore_ascii_case("nc")
                        && !is_aun_helper
                    {
                        k += 1;
                        continue;
                    }
                    return false;
                }
                "reti" => return !is_aun_helper,
                "jp" | "jr" => {
                    if ops.len() == 1 && !ops[0].trim().starts_with('(') {
                        if let Some(&tp) = label_pos.get(ops[0].as_str()) {
                            k = tp + 1;
                            continue;
                        }
                        return false;
                    }
                    if ops.len() == 2
                        && !ops[0].eq_ignore_ascii_case("c")
                        && !ops[0].eq_ignore_ascii_case("nc")
                        && let Some(&tp) = label_pos.get(ops[1].as_str())
                    {
                        return flags_carry_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            k + 1,
                            is_aun_helper,
                            visited,
                            budget,
                        ) && flags_carry_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            tp + 1,
                            is_aun_helper,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                "djnz" => {
                    if ops.len() == 1
                        && let Some(&tp) = label_pos.get(ops[0].as_str())
                    {
                        return flags_carry_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            k + 1,
                            is_aun_helper,
                            visited,
                            budget,
                        ) && flags_carry_dead_dfs(
                            fn_lines,
                            fn_kinds,
                            label_pos,
                            tp + 1,
                            is_aun_helper,
                            visited,
                            budget,
                        );
                    }
                    return false;
                }
                "or" | "and" | "xor" | "cp" | "sub" | "add" | "sla" | "sra" | "srl" | "rlca"
                | "rrca" | "rlc" | "rrc" | "neg" => return true,
                "ld" | "inc" | "dec" | "bit" | "set" | "res" | "cpl" | "push" | "pop" | "ex"
                | "nop" | "di" | "ei" | "in" | "out" | "ldi" | "ldd" | "ldir" | "lddr" | "cpi"
                | "cpd" | "cpir" | "cpdr" | "rld" | "rrd" => k += 1,
                _ => return false,
            },
        }
    }
    false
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
