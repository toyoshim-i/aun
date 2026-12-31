//! Structured memory & overlay budget report and facts-only overflow summaries.

use crate::analysis::z80_sym;
use crate::overlay::{OverlayOwner, OverlayPlan};
use crate::uchiguri::GlobalRamEntry;
use aun_ir::IrProgram;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

/// Size and classification of one symbol inside Resident, an Overlay, or RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolSizeEntry {
    pub name: String,
    pub kind: &'static str,
    pub bytes: usize,
    pub reason: Option<String>,
}

/// Per-source-file optimization-goal candidate entry for `--memory-report`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptGoalCandidate {
    pub file: String,
    pub current_goal: aun_ir::OptGoal,
    pub speed_bytes: usize,
    pub est_size_bytes: usize,
    pub isr_reachable: bool,
    pub has_budget: bool,
    pub has_hot_loop: bool,
    pub fn_count: usize,
}

/// One overlay placement/spill decision recorded during multi-space packing (#766).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlaySpillDecision {
    pub symbol: String,
    pub kind: &'static str,
    pub bytes: usize,
    pub source: String,
    pub destination: String,
    pub reason: String,
}

/// Budget & top-symbol summary for one overlay blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayBudgetEntry {
    pub state_name: String,
    pub parent_state: Option<String>,
    pub space_name: String,
    pub origin: u16,
    pub size: usize,
    pub aligned_size: usize,
    pub load_align: usize,
    pub budget: usize,
    pub limit: u16,
    pub overflow: bool,
    pub reserve_shortfall: usize,
    pub spill_decisions: Vec<OverlaySpillDecision>,
    pub top_symbols: Vec<SymbolSizeEntry>,
    pub all_symbols: Vec<SymbolSizeEntry>,
}

/// Full compiler-level memory layout report (available via `--memory-report`,
/// including when a build exceeds its code/overlay/RAM/stack budget).
#[derive(Debug, Clone, Default)]
pub struct MemoryReport {
    pub code_origin: u16,
    pub resident_bytes: usize,
    pub resident_top: Vec<SymbolSizeEntry>,
    pub resident_all: Vec<SymbolSizeEntry>,
    pub lca_promoted_resident: Vec<SymbolSizeEntry>,
    pub overlays: Vec<OverlayBudgetEntry>,
    pub opt_goal_candidates: Vec<OptGoalCandidate>,
    pub ram_base: u16,
    pub ram_bytes: usize,
    pub ram_top: Vec<SymbolSizeEntry>,
    pub max_stack_bytes: Option<u16>,
    pub stack_analysis: crate::stack_depth::StackAnalysis,
    pub stack_budget: Option<(String, u16)>,
    pub budget_errors: Vec<String>,
    /// Non-fatal layout notes, such as an alignment gap backfill that had to be skipped.
    pub layout_warnings: Vec<String>,
}

fn is_internal_code_label(sym: &str) -> bool {
    if sym.starts_with("s__")
        || sym.starts_with("l__")
        || sym == "__aun_ram"
        || sym.starts_with("__scan_cold_save_")
        || sym.starts_with("__scan_reenter_")
    {
        return true;
    }
    if crate::lir::is_bb_label(sym) || crate::lir::is_tail_label(sym) {
        return true;
    }
    for suffix in [
        "_lp", "_sk", "_ok", "_done", "_end", "_nz", "_z", "_neg", "_pos", "_pos1", "_pos2",
        "_de8", "_8x16", "_16x16", "_8lp", "_8sk",
    ] {
        if sym.ends_with(suffix) {
            return true;
        }
    }
    for pat in [
        "_sat_",
        "_sat16_",
        "_cmp_",
        "_cmp32_",
        "_adc0_",
        "_sbc0_",
        "_ex_nx",
        "_sw_nx",
        "_en_nx",
        "_ex_done",
        "_sw_done",
        "_m16x8_",
        "_mul16_",
        "_sh32_",
        "_sh_dn_",
        "_fshl32_",
        "_fshr32_",
        "_shr_",
        "_shl_",
        "_memset_",
        "_bcd_",
        "_cast_bool_",
        "_idx_ok_",
        "_idx2_",
        "_clamp16_",
        "_bcl_exit_",
        "_ixpop_",
        "_ixpush_",
    ] {
        if sym.contains(pat) {
            return true;
        }
    }
    false
}

/// Returns `true` if `sym` is a backend-emitted function-local label of the form
/// `<fn>_<tag>_<digits>` where `<fn>` is a known Aun function in `fn_names` (#718).
fn is_fn_local_label(sym: &str, fn_names: &HashSet<String>) -> bool {
    let Some((stem, digits)) = sym.rsplit_once('_') else {
        return false;
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    // Walk underscore boundaries in `stem` (strictly shorter than `stem`, so at least one
    // `<tag>` segment separates `<fn>` from `_<digits>`).
    for (pos, ch) in stem.rmatch_indices('_') {
        let _ = ch;
        if pos > 0 && fn_names.contains(&stem[..pos]) {
            return true;
        }
    }
    false
}

/// Computes exact per-symbol spans inside `[origin, origin + region_bytes)` from
/// assembled symbols, returning the top `limit` largest symbols sorted descending.
/// Non-zero `.align`/`.bndry` padding spans are subtracted from preceding symbols
/// and emitted as dedicated `<pad ...>` rows (`kind == "pad"`).
pub fn compute_region_top_symbols(
    origin: u16,
    region_bytes: usize,
    syms: &HashMap<String, u16>,
    fn_names: &HashSet<String>,
    rom_names: &HashSet<String>,
    alignment_pads: &[(u16, u16)],
    limit: usize,
) -> Vec<SymbolSizeEntry> {
    if region_bytes == 0 {
        return Vec::new();
    }
    let start = origin as usize;
    let end = start + region_bytes;

    // Deduplicate aliases at the same address, preferring Aun fn/const names over prefixed aliases.
    let mut by_addr: BTreeMap<usize, (String, &'static str)> = BTreeMap::new();
    for (name, &addr_u16) in syms {
        let addr = addr_u16 as usize;
        if addr < start
            || addr >= end
            || is_internal_code_label(name)
            || (!fn_names.contains(name)
                && !rom_names.contains(name)
                && is_fn_local_label(name, fn_names))
        {
            continue;
        }
        let kind: &'static str = if fn_names.contains(name) {
            "fn"
        } else if rom_names.contains(name) {
            "const"
        } else if name.starts_with("__aun_")
            || name.contains("_disp_")
            || name.contains("_vtbl_")
            || name.contains("_smc_tbl_")
        {
            "rt"
        } else {
            "asm"
        };
        let prio = |k: &str| match k {
            "fn" | "const" => 0,
            "rt" => 1,
            _ => 2,
        };
        match by_addr.get(&addr) {
            Some((prev_name, prev_kind)) => {
                // The name last: `syms` has no fixed order.
                if (prio(kind), name.len(), name) < (prio(prev_kind), prev_name.len(), prev_name) {
                    by_addr.insert(addr, (name.clone(), kind));
                }
            }
            None => {
                by_addr.insert(addr, (name.clone(), kind));
            }
        }
    }

    let ordered: Vec<(usize, String, &'static str)> =
        by_addr.into_iter().map(|(a, (n, k))| (a, n, k)).collect();
    let region_pads: Vec<(usize, usize)> = alignment_pads
        .iter()
        .filter_map(|&(pad_addr, pad_len)| {
            if pad_len == 0 {
                return None;
            }
            let ps = (pad_addr as usize).max(start);
            let pe = (pad_addr as usize + pad_len as usize).min(end);
            (pe > ps).then_some((ps, pe))
        })
        .collect();

    let mut entries = Vec::with_capacity(ordered.len() + region_pads.len());
    for i in 0..ordered.len() {
        let (addr, ref name, kind) = ordered[i];
        let next_addr = ordered.get(i + 1).map_or(end, |x| x.0);
        let mut bytes = next_addr.saturating_sub(addr);
        for &(ps, pe) in &region_pads {
            let ov_start = addr.max(ps);
            let ov_end = next_addr.min(pe);
            if ov_end > ov_start {
                bytes = bytes.saturating_sub(ov_end - ov_start);
            }
        }
        if bytes > 0 {
            entries.push(SymbolSizeEntry {
                name: name.clone(),
                kind,
                bytes,
                reason: None,
            });
        }
    }
    let mut pad_by_label: BTreeMap<String, usize> = BTreeMap::new();
    for &(ps, pe) in &region_pads {
        let label = match ordered.iter().find(|(a, _, _)| *a >= pe) {
            Some((_, next_name, _)) => format!("<pad before {next_name}>"),
            None => "<pad>".to_string(),
        };
        *pad_by_label.entry(label).or_default() += pe - ps;
    }
    for (label, bytes) in pad_by_label {
        entries.push(SymbolSizeEntry {
            name: label,
            kind: "pad",
            bytes,
            reason: None,
        });
    }
    entries.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
    entries.truncate(limit);
    entries
}

/// Computes exact byte size map for all top-level symbols in `[origin, origin + region_bytes)`.
pub fn compute_symbol_size_map(
    origin: u16,
    region_bytes: usize,
    syms: &HashMap<String, u16>,
    fn_names: &HashSet<String>,
    rom_names: &HashSet<String>,
    alignment_pads: &[(u16, u16)],
) -> HashMap<String, usize> {
    compute_region_top_symbols(
        origin,
        region_bytes,
        syms,
        fn_names,
        rom_names,
        alignment_pads,
        usize::MAX,
    )
    .into_iter()
    .map(|e| (e.name, e.bytes))
    .collect()
}

/// Lists Resident functions that landed in Resident via multi-state LCA promotion
/// or `pub` pinning while having boundary-state callers.
pub fn build_lca_promoted_resident(
    program: &IrProgram,
    plan: &OverlayPlan,
    res_sizes: &HashMap<String, usize>,
    limit: usize,
) -> Vec<SymbolSizeEntry> {
    if !plan.has_any_boundaries() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (fid, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if plan.fn_owner.get(fid) != Some(&OverlayOwner::Resident) {
            continue;
        }
        let Some(reason) = plan.fn_resident_reasons.get(&fid) else {
            continue;
        };
        let sym = z80_sym(&f.name);
        let bytes = res_sizes.get(&sym).copied().unwrap_or(0);
        if bytes == 0 {
            continue;
        }
        out.push(SymbolSizeEntry {
            name: f.name.clone(),
            kind: "fn",
            bytes,
            reason: Some(reason.clone()),
        });
    }
    out.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
    out.truncate(limit);
    out
}

pub fn build_ram_top(globals: &[GlobalRamEntry], limit: usize) -> Vec<SymbolSizeEntry> {
    let mut entries: Vec<SymbolSizeEntry> = globals
        .iter()
        .filter(|g| g.size > 0)
        .map(|g| SymbolSizeEntry {
            name: g.name.clone(),
            kind: "ram",
            bytes: g.size as usize,
            reason: None,
        })
        .collect();
    entries.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
    entries.truncate(limit);
    entries
}

/// Builds per-source-file optimization-goal candidates ordered from least to most
/// speed-relevant (ISR-reachable, `#[budget]`, and hot-loop presence).
pub fn build_opt_goal_candidates(
    program: &IrProgram,
    resident_all: &[SymbolSizeEntry],
    overlays: &[OverlayBudgetEntry],
) -> Vec<OptGoalCandidate> {
    if program.source_files.is_empty() {
        return Vec::new();
    }

    let mut sym_bytes: HashMap<&str, usize> = HashMap::new();
    for e in resident_all {
        *sym_bytes.entry(e.name.as_str()).or_insert(0) += e.bytes;
    }
    for ovl in overlays {
        for e in &ovl.all_symbols {
            *sym_bytes.entry(e.name.as_str()).or_insert(0) += e.bytes;
        }
    }

    // Propagate ISR reachability across the direct call graph.
    let n = program.functions.len();
    let mut isr_reachable = vec![false; n];
    let mut work = std::collections::VecDeque::new();
    for (fid, f) in program.functions.iter().enumerate() {
        if !f.blocks.is_empty() && program.is_isr_root(f) {
            isr_reachable[fid] = true;
            work.push_back(fid);
        }
    }
    while let Some(fid) = work.pop_front() {
        for bb in &program.functions[fid].blocks {
            for inst in &bb.insts {
                if let aun_ir::IrInst::Call { func: cid, .. } = inst {
                    let cid = *cid as usize;
                    if cid < n && !isr_reachable[cid] {
                        isr_reachable[cid] = true;
                        work.push_back(cid);
                    }
                }
            }
        }
    }

    let mut by_file: BTreeMap<String, OptGoalCandidate> = BTreeMap::new();
    for (fid, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let Some(file) = program.fn_source_file(f.id) else {
            continue;
        };
        let sym = z80_sym(&f.name);
        let bytes = sym_bytes.get(sym.as_str()).copied().unwrap_or(0);
        let has_loop = !aun_ir::cfg::Cfg::build(f).natural_loops().is_empty();
        let entry = by_file
            .entry(file.to_string())
            .or_insert_with(|| OptGoalCandidate {
                file: file.to_string(),
                current_goal: program.fn_opt_goal(f.id),
                speed_bytes: 0,
                est_size_bytes: 0,
                isr_reachable: false,
                has_budget: false,
                has_hot_loop: false,
                fn_count: 0,
            });
        entry.speed_bytes += bytes;
        entry.est_size_bytes += bytes;
        entry.isr_reachable |= isr_reachable[fid];
        entry.has_budget |= f.cycle_budget.is_some();
        entry.has_hot_loop |= has_loop;
        entry.fn_count += 1;
    }

    let mut out: Vec<OptGoalCandidate> = by_file.into_values().collect();
    // Order from least to most speed-relevant, largest bytes first within each tier.
    out.sort_by(|a, b| {
        (a.isr_reachable, a.has_budget, a.has_hot_loop)
            .cmp(&(b.isr_reachable, b.has_budget, b.has_hot_loop))
            .then_with(|| b.speed_bytes.cmp(&a.speed_bytes))
            .then_with(|| a.file.cmp(&b.file))
    });
    out
}

fn fmt_top_inline(entries: &[SymbolSizeEntry], max_items: usize) -> String {
    entries
        .iter()
        .take(max_items)
        .map(|e| format!("{} {} B", e.name, e.bytes))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Concise facts-only breakdown attached directly to an `E006` overlay overflow error.
#[allow(clippy::too_many_arguments)]
pub fn format_overlay_overflow_summary(
    space_name: &str,
    space_span: Option<(u16, u16)>,
    resident_bytes: usize,
    resident_top: &[SymbolSizeEntry],
    parent_info: Option<(&str, usize)>,
    blob_state: &str,
    blob_bytes: usize,
    blob_top: &[SymbolSizeEntry],
    lca_promoted: &[SymbolSizeEntry],
) -> String {
    let mut out = String::new();
    if let Some((sp_start, sp_end)) = space_span {
        let total = (sp_end as usize).saturating_sub(sp_start as usize) + 1;
        let _ = writeln!(
            out,
            "  space `{space_name}` (0x{sp_start:04X}..0x{sp_end:04X}, {total} B):"
        );
    }
    let res_top_s = fmt_top_inline(resident_top, 3);
    if res_top_s.is_empty() {
        let _ = writeln!(out, "    Resident:        {resident_bytes:>6} B");
    } else {
        let _ = writeln!(
            out,
            "    Resident:        {resident_bytes:>6} B  (top: {res_top_s})"
        );
    }
    if let Some((pname, pbytes)) = parent_info {
        let _ = writeln!(out, "    Parent({pname}): {pbytes:>6} B");
    }
    let ovl_top_s = fmt_top_inline(blob_top, 3);
    if ovl_top_s.is_empty() {
        let _ = writeln!(out, "    {blob_state}: {blob_bytes:>6} B  [OVER]");
    } else {
        let _ = writeln!(
            out,
            "    {blob_state}: {blob_bytes:>6} B  [OVER] (top: {ovl_top_s})"
        );
    }
    if !lca_promoted.is_empty() {
        let items: Vec<String> = lca_promoted
            .iter()
            .take(3)
            .map(|e| {
                if let Some(ref r) = e.reason {
                    format!("{} {} B ({r})", e.name, e.bytes)
                } else {
                    format!("{} {} B", e.name, e.bytes)
                }
            })
            .collect();
        let _ = writeln!(out, "    Resident-pinned/LCA: {}", items.join("; "));
    }
    out.trim_end().to_string()
}

/// Concise facts-only breakdown attached directly to an `E007` RAM overflow error.
pub fn format_ram_overflow_summary(
    ram_bytes: u16,
    ram_top: &[SymbolSizeEntry],
    max_stack_bytes: Option<u16>,
) -> String {
    let max_stack_bytes = crate::stack_depth::format_bound(max_stack_bytes);
    let mut out = String::new();
    let top_s = fmt_top_inline(ram_top, 5);
    if top_s.is_empty() {
        let _ = writeln!(
            out,
            "  RAM total: {ram_bytes} B, static stack depth: {max_stack_bytes} B"
        );
    } else {
        let _ = writeln!(
            out,
            "  RAM total: {ram_bytes} B (top: {top_s}), static stack depth: {max_stack_bytes} B"
        );
    }
    out.trim_end().to_string()
}

/// The E006 text for an overlay that does not fit. The budget applies to the size rounded up to
/// the load alignment, so that figure is shown whenever it differs from the real size.
pub(crate) fn overlay_overflow_message(
    state: &str,
    space: &str,
    origin: u16,
    (size, aligned_size, align): (usize, usize, usize),
    (budget, limit): (usize, u16),
) -> String {
    let sizes = if aligned_size != size {
        format!("{size} bytes, aligned {aligned_size} bytes to {align}B")
    } else {
        format!("{size}")
    };
    format!(
        "overlay `{state}` exceeds `{space}` budget (0x{origin:04X}, {sizes} > {budget} bytes, limit 0x{limit:04X})"
    )
}

/// Explains why a multi-space secondary spill was skipped on an overflowing state (#709).
pub(crate) fn format_skipped_spill_note(sec_spaces: &[(&str, usize)], overflow: usize) -> String {
    let total_avail: usize = sec_spaces.iter().map(|&(_, avail)| avail).sum();
    let net_over = overflow.saturating_sub(total_avail);
    let desc: Vec<String> = sec_spaces
        .iter()
        .map(|&(name, avail)| format!("{name}: {avail} B available"))
        .collect();
    format!(
        "secondary space split ({}) was not applied because overflow ({overflow} B) exceeds secondary capacity (net overage >= {net_over} B)",
        desc.join(", ")
    )
}

/// Formats the `--memory-report` output for CLI display (top symbols per region).
/// Formats a diagnostic when `--overlay-main-reserve` cannot be satisfied without
/// an actual overlay window overflow (#766).
pub fn format_overlay_reserve_error(
    state_name: &str,
    space_name: &str,
    size: usize,
    aligned_size: usize,
    load_align: usize,
    budget: usize,
    reserve: usize,
) -> String {
    let free = budget.saturating_sub(aligned_size);
    let short = reserve.saturating_sub(free);
    format!(
        "overlay main headroom reserve unsatisfied for state `{state_name}` in `{space_name}`: \
         {free} B free after {load_align} B rounding (payload {size} B, rounded load {aligned_size} B / budget {budget} B), \
         below requested --overlay-main-reserve {reserve} B (short by {short} B)"
    )
}

pub fn format_memory_report(report: &MemoryReport) -> String {
    format_memory_report_full(report, false)
}

/// Formats the `--memory-report` output, optionally listing every symbol per region (`--memory-report=full`).
pub fn format_memory_report_full(report: &MemoryReport, full: bool) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== Aun Memory Report ===");
    let _ = writeln!(
        out,
        "Resident CODE/RODATA: {} B (origin 0x{:04X})",
        report.resident_bytes, report.code_origin
    );
    let res_list = if full && !report.resident_all.is_empty() {
        &report.resident_all
    } else {
        &report.resident_top
    };
    if !res_list.is_empty() {
        let heading = if full {
            "  All Resident symbols:"
        } else {
            "  Top Resident symbols:"
        };
        let _ = writeln!(out, "{heading}");
        for e in res_list {
            let _ = writeln!(out, "    {:>6} B  [{:<5}] {}", e.bytes, e.kind, e.name);
        }
    }
    if !report.lca_promoted_resident.is_empty() {
        let _ = writeln!(
            out,
            "  Resident-pinned / LCA-promoted functions (candidates to demote into overlays):"
        );
        for e in &report.lca_promoted_resident {
            let reason = e.reason.as_deref().unwrap_or("");
            let _ = writeln!(out, "    {:>6} B  {}  -- {}", e.bytes, e.name, reason);
        }
    }
    if !report.overlays.is_empty() {
        let _ = writeln!(out, "Overlays ({}):", report.overlays.len());
        for ovl in &report.overlays {
            let free = ovl.budget.saturating_sub(ovl.aligned_size);
            let status = if ovl.overflow {
                format!("OVER by {} B", ovl.aligned_size.saturating_sub(ovl.budget))
            } else if ovl.reserve_shortfall > 0 {
                format!(
                    "{} B free, RESERVE SHORT by {} B",
                    free, ovl.reserve_shortfall
                )
            } else {
                format!("{free} B free")
            };
            let parent_note = ovl
                .parent_state
                .as_deref()
                .map(|p| format!(" (parent: {p})"))
                .unwrap_or_default();
            if full {
                let _ = writeln!(
                    out,
                    "  {}{} in `{}` @ 0x{:04X}..0x{:04X}: payload {} B, rounded load {} B (align {} B) / {} B [{} after rounding]",
                    ovl.state_name,
                    parent_note,
                    ovl.space_name,
                    ovl.origin,
                    ovl.limit,
                    ovl.size,
                    ovl.aligned_size,
                    ovl.load_align.max(1),
                    ovl.budget,
                    status
                );
                if !ovl.spill_decisions.is_empty() {
                    let _ = writeln!(out, "    Spill decisions ({}):", ovl.spill_decisions.len());
                    for d in &ovl.spill_decisions {
                        let _ = writeln!(
                            out,
                            "      [{:<6}] {} ({} B): {} -> {} -- {}",
                            d.kind, d.symbol, d.bytes, d.source, d.destination, d.reason
                        );
                    }
                }
            } else {
                let _ = writeln!(
                    out,
                    "  {}{} in `{}` @ 0x{:04X}..0x{:04X}: {} B / {} B [{}]",
                    ovl.state_name,
                    parent_note,
                    ovl.space_name,
                    ovl.origin,
                    ovl.limit,
                    ovl.size,
                    ovl.budget,
                    status
                );
            }
            let ovl_list: &[SymbolSizeEntry] = if full && !ovl.all_symbols.is_empty() {
                &ovl.all_symbols
            } else {
                &ovl.top_symbols[..ovl.top_symbols.len().min(5)]
            };
            for e in ovl_list {
                let _ = writeln!(out, "    {:>6} B  [{:<5}] {}", e.bytes, e.kind, e.name);
            }
        }
    }
    if !report.opt_goal_candidates.is_empty() {
        let _ = writeln!(
            out,
            "Optimization-goal candidates (least to most speed-relevant):"
        );
        for c in &report.opt_goal_candidates {
            let goal_s = match c.current_goal {
                aun_ir::OptGoal::Speed => "speed",
                aun_ir::OptGoal::Size => "size",
            };
            let mut flags = Vec::new();
            if c.isr_reachable {
                flags.push("isr");
            }
            if c.has_budget {
                flags.push("budget");
            }
            if c.has_hot_loop {
                flags.push("loop");
            }
            let flags_s = if flags.is_empty() {
                "cold".to_string()
            } else {
                flags.join(",")
            };
            let _ = writeln!(
                out,
                "    {:>6} B (est size: {:>6} B)  [{:<5}] [{}] {}",
                c.speed_bytes, c.est_size_bytes, goal_s, flags_s, c.file
            );
        }
    }
    let stack_note = match &report.stack_budget {
        Some((name, b)) => format!(
            "stack `{name}`: {} / {b} B{}",
            report.stack_analysis,
            if report.max_stack_bytes.is_none() {
                " (unverified)"
            } else {
                ""
            }
        ),
        None => format!("static stack: {} B", report.stack_analysis),
    };
    let _ = writeln!(
        out,
        "RAM: {} B (base 0x{:04X}), {}",
        report.ram_bytes, report.ram_base, stack_note
    );
    if report.max_stack_bytes.is_none() {
        for unknown in &report.stack_analysis.unknowns {
            if let Some(&local_b) = report
                .stack_analysis
                .function_local_bounds
                .get(&unknown.symbol)
            {
                let _ = writeln!(
                    out,
                    "  Unresolved stack {} (local max: {} B): {}",
                    unknown.symbol, local_b, unknown.reason
                );
            } else {
                let _ = writeln!(
                    out,
                    "  Unresolved stack {}: {}",
                    unknown.symbol, unknown.reason
                );
            }
        }
    }
    if !report.stack_analysis.enforced_recursions.is_empty() {
        let _ = writeln!(out, "  Enforced recursion bounds (proven):");
        for r in &report.stack_analysis.enforced_recursions {
            let _ = writeln!(
                out,
                "    {}: max_depth = {}, {} B/frame -> {} B",
                r.symbol, r.max_depth, r.per_frame_bytes, r.total_bytes
            );
        }
    }
    if !report.stack_analysis.assumptions.is_empty() {
        let _ = writeln!(out, "  Stack assumptions (user-declared):");
        for a in &report.stack_analysis.assumptions {
            let _ = writeln!(out, "    {}: {}", a.symbol, a.detail);
        }
    }
    if !report.ram_top.is_empty() {
        let _ = writeln!(out, "  Top RAM globals/buffers:");
        for e in &report.ram_top {
            let _ = writeln!(out, "    {:>6} B  {}", e.bytes, e.name);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CompileOptions, compile_z80_with_options};

    #[test]
    fn region_symbols_choose_the_same_alias_in_any_map_order() {
        let none = HashSet::new();
        for _ in 0..32 {
            let syms: HashMap<String, u16> = (0..8)
                .map(|i| (format!("__aun_tr_m0_f{i}"), 0x0100))
                .collect();
            let got = compute_region_top_symbols(0x0100, 16, &syms, &none, &none, &[], 8);
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].name, "__aun_tr_m0_f0");
        }
    }

    #[test]
    fn overlay_overflow_emits_facts_only_summary_and_memory_report_completes() {
        let src = r#"
            target pc88sr : z80 {
                space MainRam   @ 0x0100..0x04FF;
                stack MainStack @ 0x04C0..0x04FF;

                on_swap(ops: &const [LoadOp]) => dummy_swap(ops);
            }

            fn dummy_swap(_ops: &const [LoadOp]) {}

            // Called from both Title (Resident) and Stage1 (overlay) -> LCA-promoted to Resident!
            fn shared_helper(x: u16) -> u16 {
                let mut acc: u16 = x;
                acc = acc +% (x << 1) +% (x << 2) +% 7u16;
                acc
            }

            const STAGE1_BIG: [u8; 900] = [0x5Au8; 900];

            #[dispatch(patchable)]
            machine Game {
                state Title { c: u8 };
                #[swap_boundary]
                state Stage1 { hp: u8 };

                transitions {
                    Title -> Stage1;
                    Stage1 -> Title;
                }

                on Title {
                    fn tick(&mut self) -> u16 {
                        shared_helper(self.c as u16)
                    }
                }

                on Stage1 {
                    fn tick(&mut self) -> u16 {
                        shared_helper(STAGE1_BIG[self.hp as u16] as u16)
                    }
                }
            }

            pub fn main() -> u16 {
                let mut g: Game = Game::new();
                let a: u16 = g.tick();
                g.transit(Stage1 { hp: 1u8 });
                a +% g.tick()
            }
        "#;

        let prog = aun_front::compile_str(0, src).expect("front");

        // 1. Default build fails with E006 + facts-only breakdown (space, Resident, Stage1, LCA).
        let mut opts = CompileOptions::release();
        opts.ram_base = 0xC000;
        let err = compile_z80_with_options(&prog, &[], opts.clone())
            .expect_err("expected Stage1 overlay budget overflow");
        assert!(
            err.contains("overlay `Stage1` exceeds `MainRam` budget"),
            "err:\n{err}"
        );
        assert!(
            err.contains("Resident:"),
            "expected Resident line in:\n{err}"
        );
        assert!(
            err.contains("STAGE1_BIG"),
            "expected top overlay symbol STAGE1_BIG in:\n{err}"
        );
        assert!(
            err.contains("shared_helper") && err.contains("LCA of"),
            "expected LCA promotion reason for shared_helper in:\n{err}"
        );

        // 2. `--memory-report` mode (`allow_budget_overflow = true`) completes and formats full report!
        opts.allow_budget_overflow = true;
        let out = compile_z80_with_options(&prog, &[], opts)
            .expect("allow_budget_overflow should return LinkOutput with MemoryReport");
        assert!(
            !out.memory_report.budget_errors.is_empty(),
            "expected budget_errors recorded"
        );
        let txt = format_memory_report(&out.memory_report);
        assert!(txt.contains("=== Aun Memory Report ==="), "report:\n{txt}");
        assert!(txt.contains("OVER by"), "expected OVER status in:\n{txt}");
        assert!(
            txt.contains("shared_helper") && txt.contains("LCA of"),
            "expected LCA-promoted section in:\n{txt}"
        );
        assert!(txt.contains("STAGE1_BIG"), "expected STAGE1_BIG in:\n{txt}");
    }

    #[test]
    fn issue128_bndry_padding_reported_as_dedicated_pad_row() {
        let asm = "\
            .area _CODE\n\
            .org 0x0100\n\
            _before::\n\
                .ds 10\n\
            .bndry 256\n\
            _QSQ_LO0::\n\
                .ds 16\n\
        ";
        let out = crate::asm::assemble_z80(asm, 0x0100).expect("assemble");
        assert_eq!(out.alignment_pads, vec![(0x010A, 246)]);
        let rows = compute_region_top_symbols(
            out.origin,
            out.bytes.len(),
            &out.code_symbols,
            &HashSet::new(),
            &HashSet::new(),
            &out.alignment_pads,
            usize::MAX,
        );
        let by_name: HashMap<&str, (&str, usize)> = rows
            .iter()
            .map(|r| (r.name.as_str(), (r.kind, r.bytes)))
            .collect();
        assert_eq!(by_name.get("_before"), Some(&("asm", 10)));
        assert_eq!(by_name.get("<pad before _QSQ_LO0>"), Some(&("pad", 246)));
        assert_eq!(by_name.get("_QSQ_LO0"), Some(&("asm", 16)));
    }

    #[test]
    fn issue544_overlay_memory_report_excludes_sibling_ram_buffers_and_equates() {
        // 1. Direct assembler check: `.equ` constants and `.area _DATA` labels whose numeric
        //    values fall inside `[origin, origin + len)` must not split `_CODE` spans.
        let asm = "\
            SIBLING_RAM_EQU .equ 0xE210\n\
            .area _DATA\n\
            .org 0xE220\n\
            _data_buf::\n\
                .ds 8\n\
            .area _CODE\n\
            .org 0xE200\n\
            _real_fn::\n\
                .ds 64\n\
        ";
        let out = crate::asm::assemble_z80(asm, 0xE200).expect("assemble");
        assert!(out.symbols.contains_key("SIBLING_RAM_EQU"));
        assert!(out.symbols.contains_key("_data_buf"));
        assert!(!out.code_symbols.contains_key("SIBLING_RAM_EQU"));
        assert!(!out.code_symbols.contains_key("_data_buf"));
        let rows = compute_region_top_symbols(
            out.origin,
            out.bytes.len(),
            &out.code_symbols,
            &HashSet::new(),
            &HashSet::new(),
            &out.alignment_pads,
            usize::MAX,
        );
        assert_eq!(rows.len(), 1, "unexpected rows: {rows:?}");
        assert_eq!(rows[0].name, "_real_fn");
        assert_eq!(rows[0].bytes, 64);

        // 2. Full pipeline check: sibling `#[swap_boundary(HighMainRam)]` states where StageA
        //    owns a `#[space(HighMainRam)] static mut` buffer whose address falls inside StageB's
        //    `HighMainRam` code overlay window.
        let src = r#"
            target t : z80 {
                space MainRam @ 0x0100..0x7FFF;
                space HighMainRam @ 0xC000..0xEBFF;
                stack MainStack @ 0x7F80..0x7FFF;
                on_swap(ops: &const [LoadOp]) => swap(ops);
            }
            fn swap(ops: &const [LoadOp]) { let _n: u16 = ops.len(); }
            static mut ACC: u8 = 0u8;

            machine Game {
                state Title;
                #[swap_boundary(HighMainRam)]
                state StageA {
                    #[space(HighMainRam)]
                    static mut S5A_PAD: [u8; 12];
                    #[space(HighMainRam)]
                    #[export("S5A_FUSION_CHS")]
                    static mut S5A_BUF: [u8; 32];
                }
                #[swap_boundary(HighMainRam)]
                state StageB {
                    #[space(HighMainRam)]
                    static mut S5B_SMALL: [u8; 8];
                }
                transitions {
                    Title -> StageA | StageB;
                    StageA -> StageB | Title;
                    StageB -> StageA | Title;
                }
                on Title { fn step(&mut self) {} }
                on StageA {
                    fn step(&mut self) {
                        S5A_PAD[0] = 1u8;
                        S5A_BUF[0] = S5A_PAD[0];
                        ACC = ACC +% S5A_BUF[0];
                    }
                }
                on StageB {
                    fn step(&mut self) {
                        let mut i: u8 = 0u8;
                        while i < 8u8 {
                            S5B_SMALL[i] = i +% ACC;
                            ACC = ACC +% S5B_SMALL[i];
                            i = i +% 1u8;
                        }
                    }
                }
                initial Title;
            }

            static mut G: Game = Game::Title;
            pub fn main() {
                G.step();
                G.transit(StageA);
                G.step();
                G.transit(StageB);
                G.step();
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front compile #544");
        let linked = crate::compile_z80_with_external_asms(
            &prog,
            &[],
            crate::CompileOptions {
                code_origin: 0x0100,
                ram_base: 0x7000,
                ..crate::CompileOptions::release()
            },
        )
        .expect("z80 compile #544");
        let stage_b = linked
            .memory_report
            .overlays
            .iter()
            .find(|o| o.state_name == "Game::StageB")
            .expect("Game::StageB overlay");
        // Confirm the sibling RAM buffer address genuinely overlaps StageB's code window!
        let s5a_buf_addr = *linked
            .symbols
            .get("S5A_FUSION_CHS")
            .expect("S5A_FUSION_CHS sym");
        assert!(
            s5a_buf_addr >= stage_b.origin
                && (s5a_buf_addr as usize) < (stage_b.origin as usize) + stage_b.size,
            "expected S5A_FUSION_CHS (0x{s5a_buf_addr:04X}) to overlap StageB (0x{:04X}..0x{:04X})",
            stage_b.origin,
            stage_b.origin as usize + stage_b.size
        );
        // Neither StageA's RAM static nor its export alias may appear in StageB's code symbols.
        for sym in &stage_b.all_symbols {
            assert!(
                !sym.name.contains("S5A_"),
                "issue #544: sibling RAM buffer `{}` leaked into StageB overlay report:\n{}",
                sym.name,
                format_memory_report(&linked.memory_report)
            );
        }
        assert!(
            stage_b
                .all_symbols
                .iter()
                .any(|s| s.name == "Game__StageB__step" && s.kind == "fn"),
            "expected Game__StageB__step in StageB report:\n{}",
            format_memory_report(&linked.memory_report)
        );
    }

    #[test]
    fn resident_fn_tstates_ignores_equ_extern_addresses() {
        // A fixed-address extern whose numeric value happens to fall inside `main`'s code
        // range must not split `main`'s `fn_tstates` span or appear as a resident T-state entry.
        let make_src = |addr: u16| {
            format!(
                r#"
                target t : z80 {{
                    space MainRam @ 0x0100..0x7FFF;
                    stack MainStack @ 0x7F80..0x7FFF;
                }}
                extern "asm" {{
                    fn ext_fixed(x: u8 in A) -> u8 in A @ 0x{addr:04X} clobbers(A, F);
                }}
                pub fn main(x: u8) -> u8 {{
                    let a: u8 = x +% 1u8;
                    let b: u8 = a +% 2u8;
                    let c: u8 = b +% 3u8;
                    ext_fixed(c) +% a +% b
                }}
            "#
            )
        };
        let compile = |addr: u16| {
            let prog = aun_front::compile_str(0, &make_src(addr)).expect("front compile");
            crate::compile_z80_with_external_asms(
                &prog,
                &[],
                crate::CompileOptions {
                    code_origin: 0x0100,
                    ram_base: 0x7000,
                    ..crate::CompileOptions::release()
                },
            )
            .expect("z80 compile")
        };
        let far = compile(0x8000);
        let main_addr = *far.symbols.get("main").expect("main sym");
        let overlap = compile(main_addr.wrapping_add(4));
        assert!(
            !overlap.fn_tstates.contains_key("ext_fixed"),
            "fixed-addr extern equate must not appear in resident fn_tstates: {:?}",
            overlap.fn_tstates
        );
        assert_eq!(
            overlap.fn_tstates.get("main"),
            far.fn_tstates.get("main"),
            "fixed-addr extern inside main's PC span must not split main's fn_tstates"
        );
    }

    #[test]
    fn issue709_split_overlay_overflow_reports_secondary_spill_reason_and_memory_report_splits() {
        let src = r#"
            target pc88sr : z80 {
                space MainRam     @ 0x0100..0x04FF;
                space HighMainRam @ 0xD000..0xD17F;
                stack MainStack   @ 0x04C0..0x04FF;

                on_swap(ops: &const [LoadOp]) => dummy_swap(ops);
            }

            fn dummy_swap(_ops: &const [LoadOp]) {}

            const BIG_A: [u8; 900] = [0x11u8; 900];
            const BIG_B: [u8; 320] = [0x22u8; 320];

            #[dispatch(patchable)]
            machine Game {
                state Title { c: u8 };
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage5B { hp: u8 };

                transitions {
                    Title -> Stage5B;
                    Stage5B -> Title;
                }

                on Title {
                    fn tick(&mut self) -> u8 { self.c }
                }

                on Stage5B {
                    fn tick(&mut self) -> u8 {
                        BIG_A[self.hp as u16] +% BIG_B[self.hp as u16]
                    }
                }
            }

            pub fn main() -> u8 {
                let mut g: Game = Game::new();
                g.transit(Stage5B { hp: 1u8 });
                g.tick()
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front");

        // 1. Plain build (allow_budget_overflow = false): secondary spill is skipped because
        //    primary overflow exceeds HighMainRam capacity; E006 must explain this (#709).
        let mut opts = CompileOptions::release();
        opts.ram_base = 0xC000;
        let err = compile_z80_with_options(&prog, &[], opts.clone())
            .expect_err("expected Stage5B overflow");
        assert!(
            err.contains("secondary space split (HighMainRam:")
                && err.contains("was not applied because overflow"),
            "issue #709: E006 should explain why HighMainRam split was skipped:\n{err}"
        );

        // 2. `--memory-report` (allow_budget_overflow = true): spills BIG_B into HighMainRam
        //    and reports both MainRam (with reduced real overage) and HighMainRam!
        opts.allow_budget_overflow = true;
        let out =
            compile_z80_with_options(&prog, &[], opts).expect("memory-report mode should complete");
        let rep = format_memory_report(&out.memory_report);
        assert!(
            rep.contains("Game::Stage5B in `MainRam`")
                && rep.contains("Game::Stage5B in `HighMainRam`"),
            "issue #709: --memory-report should show both MainRam and HighMainRam blobs:\n{rep}"
        );
    }

    #[test]
    fn issue718_internal_idx2_and_clamp16_labels_do_not_split_functions() {
        let mut syms: HashMap<String, u16> = HashMap::new();
        syms.insert("s5b_step_projectiles".to_string(), 0x8000);
        syms.insert("s5b_step_projectiles_idx2_0".to_string(), 0x8100);
        syms.insert("main".to_string(), 0x8200);
        syms.insert("main_clamp16_hi_1".to_string(), 0x8210);
        syms.insert("main_clamp16_done_1".to_string(), 0x8220);
        syms.insert("main_custom_future_tag_7".to_string(), 0x8230);
        syms.insert("real_ext_asm_0".to_string(), 0x8280);

        let fn_names: HashSet<String> = ["s5b_step_projectiles", "main"]
            .into_iter()
            .map(String::from)
            .collect();
        let rom_names: HashSet<String> = HashSet::new();

        let rows =
            compute_region_top_symbols(0x8000, 0x0300, &syms, &fn_names, &rom_names, &[], 20);
        let by_name: HashMap<&str, (usize, &str)> = rows
            .iter()
            .map(|r| (r.name.as_str(), (r.bytes, r.kind)))
            .collect();
        assert_eq!(by_name.get("s5b_step_projectiles"), Some(&(0x200, "fn")));
        assert_eq!(by_name.get("main"), Some(&(0x80, "fn")));
        assert_eq!(by_name.get("real_ext_asm_0"), Some(&(0x80, "asm")));
        assert!(!by_name.contains_key("s5b_step_projectiles_idx2_0"));
        assert!(!by_name.contains_key("main_clamp16_done_1"));
        assert!(!by_name.contains_key("main_custom_future_tag_7"));
    }

    #[test]
    fn issue766_overlay_full_report_spill_decisions_and_main_reserve() {
        let src = r#"
            target pc88sr : z80 {
                space MainRam     @ 0x0100..0x05FF;
                space HighMainRam @ 0xD000..0xD3FF;
                stack MainStack   @ 0x05C0..0x05FF;

                on_swap(ops: &const [LoadOp]) => dummy_swap(ops);
            }

            fn dummy_swap(_ops: &const [LoadOp]) {}

            const TBL_A: [u8; 300] = [0x11u8; 300];
            const TBL_B: [u8; 220] = [0x22u8; 220];

            #[dispatch(patchable)]
            machine Game {
                state Title { c: u8 };
                #[swap_boundary(MainRam, HighMainRam)]
                state Stage1 { hp: u8 };

                transitions {
                    Title -> Stage1;
                    Stage1 -> Title;
                }

                on Title {
                    fn tick(&mut self) -> u8 { self.c }
                }

                on Stage1 {
                    fn tick(&mut self) -> u8 {
                        TBL_A[self.hp as u16] +% TBL_B[self.hp as u16]
                    }
                }
            }

            pub fn main() -> u8 {
                let mut g: Game = Game::new();
                g.transit(Stage1 { hp: 1u8 });
                g.tick()
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front #766");

        // 1. Default (`overlay_main_reserve = 0`, 256-byte sectors): fits in MainRam without
        //    spilling to HighMainRam.
        let mut opts = CompileOptions::release();
        opts.ram_base = 0xC000;
        opts.overlay_load_align = 256;
        let base = compile_z80_with_options(&prog, &[], opts.clone()).expect("default #766");
        let base_main = base
            .memory_report
            .overlays
            .iter()
            .find(|o| o.state_name == "Game::Stage1" && o.space_name == "MainRam")
            .expect("base Stage1 MainRam");
        assert!(
            !base
                .memory_report
                .overlays
                .iter()
                .any(|o| o.state_name == "Game::Stage1" && o.space_name == "HighMainRam"),
            "default reserve=0 should keep Stage1 in MainRam"
        );
        let base_free = base_main.budget.saturating_sub(base_main.aligned_size);

        // 2. Request a Main reserve larger than `base_free` by 1 sector (256 B) so one table
        //    spills to HighMainRam, dropping MainRam's rounded load size by at least 256 B.
        let requested_reserve = base_free + 128;
        let mut res_opts = opts.clone();
        res_opts.overlay_main_reserve = requested_reserve;
        let reserved =
            compile_z80_with_options(&prog, &[], res_opts).expect("reserved #766 should succeed");
        let res_main = reserved
            .memory_report
            .overlays
            .iter()
            .find(|o| o.state_name == "Game::Stage1" && o.space_name == "MainRam")
            .expect("reserved Stage1 MainRam");
        let res_high = reserved
            .memory_report
            .overlays
            .iter()
            .find(|o| o.state_name == "Game::Stage1" && o.space_name == "HighMainRam")
            .expect("reserved Stage1 HighMainRam");
        assert!(
            res_main.aligned_size <= base_main.aligned_size - 256,
            "expected MainRam rounded load to shrink by >= 1 sector (256 B): base={}, reserved={}",
            base_main.aligned_size,
            res_main.aligned_size
        );
        assert!(
            res_main.budget.saturating_sub(res_main.aligned_size) >= requested_reserve,
            "MainRam free after rounding must satisfy requested reserve"
        );
        assert!(res_high.size > 0);
        assert!(
            !res_main.spill_decisions.is_empty(),
            "expected recorded spill decisions on MainRam"
        );

        let full_rep = format_memory_report_full(&reserved.memory_report, true);
        assert!(
            full_rep.contains("payload ")
                && full_rep.contains("rounded load ")
                && full_rep.contains("align 256 B")
                && full_rep.contains("free after rounding")
                && full_rep.contains("Spill decisions (")
                && full_rep.contains("MainRam -> HighMainRam")
                && full_rep.contains(&format!("main reserve {requested_reserve} B")),
            "issue #766: --memory-report=full missing placement details:\n{full_rep}"
        );

        // 3. Unsatisfiable reserve must be diagnosed separately from actual E006 overflow.
        let mut bad_opts = opts.clone();
        bad_opts.overlay_main_reserve = base_main.budget + 256;
        let err = compile_z80_with_options(&prog, &[], bad_opts.clone())
            .expect_err("unsatisfiable reserve should fail");
        assert!(
            err.contains("overlay main headroom reserve unsatisfied")
                && !err.contains("exceeds `MainRam` budget"),
            "issue #766: reserve failure must be distinct from overflow:\n{err}"
        );

        bad_opts.allow_budget_overflow = true;
        let bad_rep = compile_z80_with_options(&prog, &[], bad_opts)
            .expect("allow_budget_overflow should still produce report");
        assert!(
            bad_rep
                .memory_report
                .budget_errors
                .iter()
                .any(|e| e.contains("overlay main headroom reserve unsatisfied")),
            "expected reserve diagnostic in budget_errors: {:?}",
            bad_rep.memory_report.budget_errors
        );
        let bad_full = format_memory_report_full(&bad_rep.memory_report, true);
        assert!(
            bad_full.contains("RESERVE SHORT by "),
            "expected RESERVE SHORT marker in full report:\n{bad_full}"
        );
    }
}

#[cfg(test)]
mod overlay_overflow_message_tests {
    use super::overlay_overflow_message;

    #[test]
    fn shows_the_aligned_size_that_exceeds_the_budget() {
        let msg =
            overlay_overflow_message("S", "MainRam", 0x8DBB, (11142, 11264, 256), (11201, 0xB97B));
        assert_eq!(
            msg,
            "overlay `S` exceeds `MainRam` budget (0x8DBB, 11142 bytes, aligned 11264 bytes to 256B > 11201 bytes, limit 0xB97B)"
        );
        let exact = overlay_overflow_message("S", "MainRam", 0x8000, (300, 300, 1), (200, 0x80C7));
        assert_eq!(
            exact,
            "overlay `S` exceeds `MainRam` budget (0x8000, 300 > 200 bytes, limit 0x80C7)"
        );
    }
}
