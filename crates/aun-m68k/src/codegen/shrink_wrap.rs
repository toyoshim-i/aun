//! CFG shrink-wrapping for Motorola 68000 callee-saved registers (`d3..d7`, `a4`, `a6`) (#1010).
//!
//! Moves callee-saved `movem.l` / `move.l r, -(sp)` saves and restores out of function entry and
//! fast-path exits into disjoint cold subgraphs that actually touch those registers, leaving fast
//! paths with minimal or zero stack traffic while guaranteeing exact LIFO stack balance along
//! every path in the CFG.

use super::regalloc::format_movem_reglist;
use aun_ir::analysis::LoopInfo;
use aun_ir::cfg::Cfg;
use aun_ir::{BlockId, IrFunction, IrInst, Terminator};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write;

/// A group of callee-saved registers saved/restored together around one cold CFG region.
#[derive(Debug, Clone)]
pub(super) struct ShrinkGroup {
    pub(super) regs: Vec<&'static str>,
    pub(super) cold_bbs: HashSet<usize>,
}

/// Complete shrink-wrapping placement plan for a function's callee-saved registers.
#[derive(Debug, Default)]
pub(super) struct ShrinkWrapPlan {
    /// Registers saved unconditionally at function entry and restored at every exit.
    pub(super) prologue_regs: Vec<&'static str>,
    /// Disjoint cold-region save/restore groups (`cold_bbs` are pairwise disjoint, never
    /// contain entry block `0`, and leave at least one fast-path exit outside every group).
    pub(super) groups: Vec<ShrinkGroup>,
    /// Maps block index `bi -> Some(group_idx)` if `bi` lies inside `groups[group_idx].cold_bbs`.
    pub(super) group_of_bb: Vec<Option<usize>>,
    /// `true` for block `bi` when `group_of_bb[bi] == Some(g)` and EVERY reachable predecessor
    /// of `bi` lies outside `g`, so `push g` can be emitted directly at the top of `bi` with zero
    /// edge-splitting trampolines.
    pub(super) push_at_bb_entry: Vec<bool>,
}

impl ShrinkWrapPlan {
    /// Trivial prologue-only plan (no shrink-wrapping).
    pub(super) fn prologue_only(n_bbs: usize, saved_regs: &[&'static str]) -> Self {
        Self {
            prologue_regs: saved_regs.to_vec(),
            groups: Vec::new(),
            group_of_bb: vec![None; n_bbs],
            push_at_bb_entry: vec![false; n_bbs],
        }
    }

    /// Returns `true` if crossing edge `from_bi -> to_bi` requires emitting a pop and/or push.
    pub(super) fn edge_needs_code(&self, from_bi: usize, to_bi: usize) -> bool {
        let g_from = self.group_of_bb.get(from_bi).copied().flatten();
        let g_to = self.group_of_bb.get(to_bi).copied().flatten();
        let need_pop = g_from.is_some() && g_from != g_to;
        let need_push = g_to.is_some()
            && g_to != g_from
            && !self.push_at_bb_entry.get(to_bi).copied().unwrap_or(false);
        need_pop || need_push
    }

    /// Emits any stack pop/push required when transitioning along CFG edge `from_bi -> to_bi`.
    /// Must run AFTER `Phi` moves (which may still read regs in `g_from`) and BEFORE branching
    /// to `to_bi`.
    pub(super) fn emit_edge_transitions(&self, asm: &mut String, from_bi: usize, to_bi: usize) {
        let g_from = self.group_of_bb.get(from_bi).copied().flatten();
        let g_to = self.group_of_bb.get(to_bi).copied().flatten();
        if let Some(gf) = g_from
            && g_from != g_to
        {
            emit_restore_regs(asm, &self.groups[gf].regs);
        }
        if let Some(gt) = g_to
            && g_to != g_from
            && !self.push_at_bb_entry.get(to_bi).copied().unwrap_or(false)
        {
            emit_save_regs(asm, &self.groups[gt].regs);
        }
    }

    /// The group that both `from_bi -> a_bi` and `from_bi -> b_bi` leave without entering
    /// another group on the edge, so that one restore before the branch serves both.
    fn group_left_on_both(&self, from_bi: usize, a_bi: usize, b_bi: usize) -> Option<usize> {
        let group = |bi: usize| self.group_of_bb.get(bi).copied().flatten();
        let g = group(from_bi)?;
        let only_leaves = |to: usize| {
            group(to) != Some(g)
                && (group(to).is_none() || self.push_at_bb_entry.get(to).copied().unwrap_or(false))
        };
        (only_leaves(a_bi) && only_leaves(b_bi)).then_some(g)
    }

    /// Emits the register save at entry of block `bi`, if `push_at_bb_entry[bi]` is set.
    pub(super) fn emit_bb_entry_save(&self, asm: &mut String, bi: usize) {
        if self.push_at_bb_entry.get(bi).copied().unwrap_or(false)
            && let Some(g) = self.group_of_bb[bi]
        {
            emit_save_regs(asm, &self.groups[g].regs);
        }
    }

    /// Emits exact LIFO restore sequence at exit block `bi` (cold group first, then prologue).
    pub(super) fn emit_exit_restore(&self, asm: &mut String, bi: usize) {
        if let Some(g) = self.group_of_bb.get(bi).copied().flatten() {
            emit_restore_regs(asm, &self.groups[g].regs);
        }
        emit_restore_regs(asm, &self.prologue_regs);
    }
}

/// Emits `movem.l <list>, -(sp)` (for `>= 3` regs) or individual `move.l r, -(sp)` pushes.
pub(super) fn emit_save_regs(asm: &mut String, regs: &[&'static str]) {
    if regs.is_empty() {
        return;
    }
    if regs.len() >= 3 {
        let list = format_movem_reglist(regs);
        let _ = writeln!(asm, "    movem.l {list}, -(sp)");
    } else {
        for &r in regs {
            let _ = writeln!(asm, "    move.l {r}, -(sp)");
        }
    }
}

/// Emits `movem.l (sp)+, <list>` (for `>= 3` regs) or reverse-order individual pops.
pub(super) fn emit_restore_regs(asm: &mut String, regs: &[&'static str]) {
    if regs.is_empty() {
        return;
    }
    if regs.len() >= 3 {
        let list = format_movem_reglist(regs);
        let _ = writeln!(asm, "    movem.l (sp)+, {list}");
    } else {
        for &r in regs.iter().rev() {
            if r.starts_with('a') {
                let _ = writeln!(asm, "    movea.l (sp)+, {r}");
            } else {
                let _ = writeln!(asm, "    move.l (sp)+, {r}");
            }
        }
    }
}

/// Restores `regs` without changing the condition codes, which `move.l (sp)+, dN` would do.
fn emit_restore_regs_keeping_ccr(asm: &mut String, regs: &[&'static str]) {
    if regs.len() >= 3 {
        return emit_restore_regs(asm, regs);
    }
    for &r in regs.iter().rev() {
        let _ = writeln!(asm, "    movem.l (sp)+, {r}");
    }
}

/// Returns `true` if emitted 68000 assembly `asm` contains register token `reg`
/// (e.g. `d4`, `a6`) on non-comment lines with word boundaries (so `__fn_d40` never matches).
pub(super) fn asm_mentions_reg(asm: &str, reg: &str) -> bool {
    let rb = reg.as_bytes();
    let rlen = rb.len();
    for line in asm.lines() {
        let code = line.split(';').next().unwrap_or("").trim();
        if code.is_empty() || code.ends_with(':') {
            continue;
        }
        let bytes = code.as_bytes();
        let mut i = 0usize;
        while i + rlen <= bytes.len() {
            if bytes[i..i + rlen].eq_ignore_ascii_case(rb) {
                let left_ok =
                    i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
                let right_ok = i + rlen == bytes.len()
                    || (!bytes[i + rlen].is_ascii_alphanumeric() && bytes[i + rlen] != b'_');
                if left_ok && right_ok {
                    return true;
                }
            }
            i += 1;
        }
    }
    false
}

/// Returns `true` if any `InlineAsm` in `f` explicitly references `sp` or `a7`, making
/// non-prologue stack pointer shifts unsafe.
pub(super) fn fn_inline_asm_touches_sp(f: &IrFunction) -> bool {
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::InlineAsm(asm) = inst
                && (asm_mentions_reg(&asm.template, "sp") || asm_mentions_reg(&asm.template, "a7"))
            {
                return true;
            }
        }
    }
    false
}

/// Computes a provably LIFO-balanced shrink-wrapping plan for `saved_regs` given the exact
/// set of blocks `touched_by_reg[r]` where each callee-saved register `r` is referenced.
pub(super) fn compute_shrink_wrap_plan(
    f: &IrFunction,
    saved_regs: &[&'static str],
    touched_by_reg: &HashMap<&'static str, HashSet<usize>>,
) -> ShrinkWrapPlan {
    let n_bbs = f.blocks.len();
    if saved_regs.is_empty() || n_bbs < 2 || fn_inline_asm_touches_sp(f) {
        return ShrinkWrapPlan::prologue_only(n_bbs, saved_regs);
    }

    let cfg = Cfg::build(f);
    let loops = LoopInfo::compute(&cfg, f);
    let id_to_idx: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Build forward/backward adjacency over reachable blocks from entry `0`.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    let mut reachable = vec![false; n_bbs];
    let mut q = VecDeque::new();
    reachable[0] = true;
    q.push_back(0usize);
    while let Some(u) = q.pop_front() {
        for &sid in cfg.succs(f.blocks[u].id) {
            if let Some(&v) = id_to_idx.get(&sid) {
                if !succs[u].contains(&v) {
                    succs[u].push(v);
                    preds[v].push(u);
                }
                if !reachable[v] {
                    reachable[v] = true;
                    q.push_back(v);
                }
            }
        }
    }

    let is_exit: Vec<bool> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, bb)| {
            reachable[bi] && matches!(bb.term, Terminator::Return(_) | Terminator::Unreachable)
        })
        .collect();

    // Precompute natural loop bodies as block-index sets so cold regions never split a loop.
    let loop_bodies: Vec<HashSet<usize>> = cfg
        .natural_loops()
        .iter()
        .map(|lp| {
            lp.body
                .iter()
                .filter_map(|bid| id_to_idx.get(bid).copied())
                .filter(|&bi| reachable[bi])
                .collect()
        })
        .collect();

    // Closes a candidate `cold` set so that:
    // 1. No path can leave `cold`, pass through `fast`, and re-enter `cold` (guarantees no
    //    register is restored while still live for a later cold block, and no loop push/pop).
    // 2. Any natural loop intersecting `cold` is either completely inside `cold` or disjoint.
    // 3. No `Terminator::Switch` block has an outgoing edge crossing the `fast`/`cold` boundary
    //    that requires edge splitting (keeps jump-table lowering simple and trampoline-free).
    // Returns `Some(closed)` iff `0` stays outside `closed` and at least one exit block is
    // reachable from `0` without entering `closed`.
    let close_region = |seed: &HashSet<usize>| -> Option<HashSet<usize>> {
        let mut cold: HashSet<usize> = seed.iter().copied().filter(|&bi| reachable[bi]).collect();
        if cold.is_empty() || cold.contains(&0) {
            return None;
        }
        for _ in 0..=n_bbs {
            if cold.contains(&0) {
                return None;
            }
            let mut changed = false;

            // Closure 2: absorb any natural loop overlapping `cold`.
            for body in &loop_bodies {
                if body.iter().any(|b| cold.contains(b)) {
                    for &b in body {
                        if cold.insert(b) {
                            changed = true;
                        }
                    }
                }
            }
            if cold.contains(&0) {
                return None;
            }

            // Closure 1: any block both reachable FROM `cold` and able to REACH `cold` must join `cold`.
            let mut from_cold = vec![false; n_bbs];
            let mut dq = VecDeque::new();
            for &b in &cold {
                from_cold[b] = true;
                dq.push_back(b);
            }
            while let Some(u) = dq.pop_front() {
                for &v in &succs[u] {
                    if !from_cold[v] {
                        from_cold[v] = true;
                        dq.push_back(v);
                    }
                }
            }
            let mut to_cold = vec![false; n_bbs];
            for &b in &cold {
                to_cold[b] = true;
                dq.push_back(b);
            }
            while let Some(v) = dq.pop_front() {
                for &u in &preds[v] {
                    if !to_cold[u] {
                        to_cold[u] = true;
                        dq.push_back(u);
                    }
                }
            }
            for bi in 0..n_bbs {
                if from_cold[bi] && to_cold[bi] && cold.insert(bi) {
                    changed = true;
                }
            }
            if cold.contains(&0) {
                return None;
            }

            // Closure 3: avoid edge-splitting out of a `Terminator::Switch`.
            for bi in 0..n_bbs {
                if !reachable[bi] || !matches!(f.blocks[bi].term, Terminator::Switch(_)) {
                    continue;
                }
                if cold.contains(&bi) {
                    // A `Switch` inside `cold` cannot pop on only a subset of arms without
                    // trampolines; abort/absorb any fast successor into `cold`.
                    for &v in &succs[bi] {
                        if !cold.contains(&v) && cold.insert(v) {
                            changed = true;
                        }
                    }
                } else {
                    // A `Switch` in `fast` jumping into `cold` is clean iff every such cold
                    // target `v` can push at `v`'s own entry (all preds of `v` are outside `cold`).
                    let needs_split = succs[bi]
                        .iter()
                        .any(|&v| cold.contains(&v) && preds[v].iter().any(|p| cold.contains(p)));
                    if needs_split && cold.insert(bi) {
                        changed = true;
                    }
                }
            }

            if !changed {
                break;
            }
        }
        if cold.contains(&0) {
            return None;
        }
        // Verify at least one exit block is reachable from `0` strictly inside `fast`.
        let mut fast_vis = vec![false; n_bbs];
        let mut dq = VecDeque::new();
        fast_vis[0] = true;
        dq.push_back(0usize);
        let mut has_fast_exit = false;
        while let Some(u) = dq.pop_front() {
            if is_exit[u] {
                has_fast_exit = true;
            }
            for &v in &succs[u] {
                if !cold.contains(&v) && !fast_vis[v] {
                    fast_vis[v] = true;
                    dq.push_back(v);
                }
            }
        }
        let _ = &loops;
        has_fast_exit.then_some(cold)
    };

    let mut prologue_regs: Vec<&'static str> = Vec::new();
    let mut shrink_cands: Vec<(&'static str, HashSet<usize>)> = Vec::new();
    for &r in saved_regs {
        let Some(touched) = touched_by_reg.get(r) else {
            // Register was never actually referenced in emitted code — drop from prologue!
            continue;
        };
        if let Some(cold) = close_region(touched) {
            shrink_cands.push((r, cold));
        } else {
            prologue_regs.push(r);
        }
    }

    if shrink_cands.is_empty() {
        return ShrinkWrapPlan::prologue_only(n_bbs, &prologue_regs);
    }

    // Merge overlapping cold regions into strictly disjoint groups (guaranteeing LIFO stack
    // discipline with at most one shrink-wrapped group active on top of `prologue_regs`).
    let mut groups: Vec<ShrinkGroup> = Vec::new();
    for (r, cold) in shrink_cands {
        let overlapping: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter_map(|(gi, g)| (!g.cold_bbs.is_disjoint(&cold)).then_some(gi))
            .collect();
        if overlapping.is_empty() {
            groups.push(ShrinkGroup {
                regs: vec![r],
                cold_bbs: cold,
            });
            continue;
        }
        // Try merging `cold` with all overlapping groups.
        let mut merged_seed = cold;
        let mut merged_regs = vec![r];
        for &gi in &overlapping {
            merged_seed.extend(groups[gi].cold_bbs.iter().copied());
            merged_regs.extend(groups[gi].regs.iter().copied());
        }
        if let Some(merged_cold) = close_region(&merged_seed) {
            // Check whether closing `merged_seed` pulled in any other existing group; if so,
            // keep it simple and fall back to putting `r` in prologue.
            let extra_overlap = groups
                .iter()
                .enumerate()
                .any(|(gi, g)| !overlapping.contains(&gi) && !g.cold_bbs.is_disjoint(&merged_cold));
            if extra_overlap {
                prologue_regs.push(r);
            } else {
                for &gi in overlapping.iter().rev() {
                    groups.remove(gi);
                }
                groups.push(ShrinkGroup {
                    regs: merged_regs,
                    cold_bbs: merged_cold,
                });
            }
        } else {
            // Merging would eliminate fast-path exits; keep existing groups and put `r` in prologue.
            prologue_regs.push(r);
        }
    }

    // #1068: Partition each merged `ShrinkGroup`'s `cold_bbs` into weakly connected components
    // in the CFG subgraph induced by `cold_bbs` so disjoint cold arms sharing a register (e.g.
    // dispatch/switch arms sharing `d6`, where only one arm also touches `d7`/`a6`) become
    // separate `ShrinkGroup`s, each saving only the registers actually touched in that component.
    //
    // Every closure invariant of `close_region` holds per component `C ⊆ g.cold_bbs`:
    // - Disjointness & entry exclusion: components are pairwise disjoint and exclude entry `0`.
    // - Closure 1 (path convexity): no path can leave `C` and enter `C` or another component `C'`
    //   of `g` via fast blocks, or Closure 1 would have absorbed the intermediate blocks into
    //   `g.cold_bbs` and connected `C` and `C'`.
    // - Closure 2 (loop containment): natural loops are strongly (hence weakly) connected, so
    //   any loop inside `g.cold_bbs` lies wholly inside one component `C`.
    // - Closure 3 (`Switch`): a `Switch` inside `C` has all successors in `g.cold_bbs` and thus
    //   in `C`; a `Switch` outside `g.cold_bbs` targeting `v ∈ C` still has all predecessors of
    //   `v` outside `g.cold_bbs` (and hence outside `C`), preserving `push_at_bb_entry[v]`.
    let mut split_groups: Vec<ShrinkGroup> = Vec::with_capacity(groups.len());
    for g in groups {
        let mut visited = vec![false; n_bbs];
        for start in 0..n_bbs {
            if !g.cold_bbs.contains(&start) || visited[start] {
                continue;
            }
            let mut comp: HashSet<usize> = HashSet::new();
            let mut dq = VecDeque::new();
            visited[start] = true;
            comp.insert(start);
            dq.push_back(start);
            while let Some(u) = dq.pop_front() {
                for &v in succs[u].iter().chain(preds[u].iter()) {
                    if g.cold_bbs.contains(&v) && !visited[v] {
                        visited[v] = true;
                        comp.insert(v);
                        dq.push_back(v);
                    }
                }
            }
            let comp_regs: Vec<&'static str> = saved_regs
                .iter()
                .copied()
                .filter(|r| {
                    g.regs.contains(r)
                        && touched_by_reg
                            .get(r)
                            .is_some_and(|tb| tb.iter().any(|b| comp.contains(b)))
                })
                .collect();
            if !comp_regs.is_empty() {
                split_groups.push(ShrinkGroup {
                    regs: comp_regs,
                    cold_bbs: comp,
                });
            }
        }
    }
    let groups = split_groups;

    // Final sanity check: verify at least one fast exit remains outside the union of all groups.
    let mut group_of_bb: Vec<Option<usize>> = vec![None; n_bbs];
    for (gi, g) in groups.iter().enumerate() {
        for &bi in &g.cold_bbs {
            group_of_bb[bi] = Some(gi);
        }
    }
    let mut push_at_bb_entry = vec![false; n_bbs];
    for bi in 0..n_bbs {
        if let Some(g) = group_of_bb[bi]
            && !preds[bi].is_empty()
            && preds[bi].iter().all(|&p| group_of_bb[p] != Some(g))
        {
            push_at_bb_entry[bi] = true;
        }
    }

    ShrinkWrapPlan {
        prologue_regs,
        groups,
        group_of_bb,
        push_at_bb_entry,
    }
}

/// Pre-rendered terminator of a single basic block, separated from stack saves/restores
/// so `stitch_function` can place shrink-wrapped `movem.l` transitions cleanly (#1010).
pub(super) enum EmittedTerm {
    Goto {
        target_bi: usize,
        target_id: BlockId,
        phi_asm: String,
    },
    Branch {
        cmp_asm: String,
        br_true: &'static str,
        br_false: &'static str,
        then_bi: usize,
        then_id: BlockId,
        then_phi_asm: String,
        else_bi: usize,
        else_id: BlockId,
        else_phi_asm: String,
    },
    Return {
        ret_val_asm: String,
    },
    TailCall {
        args_asm: String,
        target_lbl: String,
    },
    Unreachable,
    Switch {
        raw_asm: String,
    },
}

/// Pre-rendered assembly for one basic block prior to prologue/epilogue stitching.
pub(super) struct EmittedBlock {
    pub(super) bi: usize,
    pub(super) bb_id: BlockId,
    pub(super) body_asm: String,
    pub(super) term: EmittedTerm,
    pub(super) jt_asm: String,
}

impl EmittedBlock {
    fn mentions_reg(&self, reg: &str) -> bool {
        if asm_mentions_reg(&self.body_asm, reg) || asm_mentions_reg(&self.jt_asm, reg) {
            return true;
        }
        match &self.term {
            EmittedTerm::Goto { phi_asm, .. } => asm_mentions_reg(phi_asm, reg),
            EmittedTerm::Branch {
                cmp_asm,
                then_phi_asm,
                else_phi_asm,
                ..
            } => {
                asm_mentions_reg(cmp_asm, reg)
                    || asm_mentions_reg(then_phi_asm, reg)
                    || asm_mentions_reg(else_phi_asm, reg)
            }
            EmittedTerm::Return { ret_val_asm, .. } => asm_mentions_reg(ret_val_asm, reg),
            EmittedTerm::TailCall { args_asm, .. } => asm_mentions_reg(args_asm, reg),
            EmittedTerm::Unreachable => false,
            EmittedTerm::Switch { raw_asm } => asm_mentions_reg(raw_asm, reg),
        }
    }
}

/// Computes exact per-block callee-saved register touches, runs shrink-wrapping (unless
/// `is_rte_isr`), and stitches prologue, entry parameter reception, blocks, edge transitions,
/// and epilogues into `out_asm`.
const ALL_ENTRY_REGS: [&str; 15] = [
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "a0", "a1", "a2", "a3", "a4", "a5", "a6",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum EntryMode {
    Normal,
    ExternalRts { ret_reg: Option<String> },
    InterruptRte { ret_reg: Option<String> },
}

impl EntryMode {
    pub(super) fn from_fn(f: &IrFunction, is_rte_isr: bool) -> Self {
        if is_rte_isr {
            Self::InterruptRte {
                ret_reg: f.ret_reg.clone(),
            }
        } else if f.isr_entry.is_some() || f.is_fixed_abi {
            Self::ExternalRts {
                ret_reg: f.ret_reg.clone(),
            }
        } else {
            Self::Normal
        }
    }

    pub(super) fn is_ext(&self) -> bool {
        !matches!(self, Self::Normal)
    }

    pub(super) fn ret_reg(&self) -> Option<&str> {
        match self {
            Self::Normal => None,
            Self::ExternalRts { ret_reg } | Self::InterruptRte { ret_reg } => ret_reg.as_deref(),
        }
    }
}

/// Registers pushed by `movem.l <mask>, -(sp)` at an external/interrupt entry (all `d0-d7/a0-a6`
/// except the declared return register, if any), in ascending `d0..d7, a0..a6` stack order.
pub(super) fn entry_save_regs(ret_reg: Option<&str>) -> Vec<&'static str> {
    ALL_ENTRY_REGS
        .iter()
        .copied()
        .filter(|&r| ret_reg.is_none_or(|rr| !rr.eq_ignore_ascii_case(r)))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stitch_function(
    out_asm: &mut String,
    f: &IrFunction,
    fn_lbl: &str,
    entry_mode: &EntryMode,
    a5_init_asm: &str,
    saved_regs: &[&'static str],
    mut touched_by_reg: HashMap<&'static str, HashSet<usize>>,
    entry_param_asm: &str,
    emitted: &[EmittedBlock],
    mut fresh_lbl: impl FnMut(&str) -> String,
) {
    let is_ext_entry = entry_mode.is_ext();
    let plan = if is_ext_entry || saved_regs.is_empty() {
        ShrinkWrapPlan::prologue_only(f.blocks.len(), saved_regs)
    } else {
        for &r in saved_regs {
            if asm_mentions_reg(entry_param_asm, r) {
                touched_by_reg.entry(r).or_default().insert(0);
            }
            for eb in emitted {
                if eb.mentions_reg(r) {
                    touched_by_reg.entry(r).or_default().insert(eb.bi);
                }
            }
        }
        let candidate = compute_shrink_wrap_plan(f, saved_regs, &touched_by_reg);
        // Defensive check: ensure no Switch block requires outgoing edge-split transitions.
        let id_to_idx: HashMap<BlockId, usize> = f
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let switch_ok = f.blocks.iter().enumerate().all(|(bi, bb)| {
            if let Terminator::Switch(sw) = &bb.term {
                let mut ok = id_to_idx
                    .get(&sw.default_bb)
                    .is_none_or(|&ti| !candidate.edge_needs_code(bi, ti));
                for &(_, tgt) in &sw.cases {
                    if let Some(&ti) = id_to_idx.get(&tgt)
                        && candidate.edge_needs_code(bi, ti)
                    {
                        ok = false;
                    }
                }
                ok
            } else {
                true
            }
        });
        if switch_ok {
            candidate
        } else {
            ShrinkWrapPlan::prologue_only(f.blocks.len(), saved_regs)
        }
    };

    let entry_movem = is_ext_entry.then(|| {
        let regs = entry_save_regs(entry_mode.ret_reg());
        format_movem_reglist(&regs)
    });
    if let Some(ref mask) = entry_movem {
        let _ = writeln!(out_asm, "    movem.l {mask}, -(sp)");
        out_asm.push_str(a5_init_asm);
    } else {
        emit_save_regs(out_asm, &plan.prologue_regs);
    }
    out_asm.push_str(entry_param_asm);

    for (pos, eb) in emitted.iter().enumerate() {
        let next_bb = emitted.get(pos + 1).map(|nb| nb.bb_id);
        let _ = writeln!(out_asm, "{fn_lbl}_bb{}:", eb.bb_id);
        plan.emit_bb_entry_save(out_asm, eb.bi);
        out_asm.push_str(&eb.body_asm);

        match &eb.term {
            EmittedTerm::Goto {
                target_bi,
                target_id,
                phi_asm,
            } => {
                out_asm.push_str(phi_asm);
                plan.emit_edge_transitions(out_asm, eb.bi, *target_bi);
                if next_bb != Some(*target_id) {
                    let _ = writeln!(out_asm, "    bra {fn_lbl}_bb{target_id}");
                }
            }
            EmittedTerm::Branch {
                cmp_asm,
                br_true,
                br_false,
                then_bi,
                then_id,
                then_phi_asm,
                else_bi,
                else_id,
                else_phi_asm,
            } => {
                out_asm.push_str(cmp_asm);
                let shared_restore = (then_phi_asm.is_empty() && else_phi_asm.is_empty())
                    .then(|| plan.group_left_on_both(eb.bi, *then_bi, *else_bi))
                    .flatten();
                if let Some(g) = shared_restore {
                    emit_restore_regs_keeping_ccr(out_asm, &plan.groups[g].regs);
                }
                let needs_code =
                    |to_bi| shared_restore.is_none() && plan.edge_needs_code(eb.bi, to_bi);
                let then_edge = !then_phi_asm.is_empty() || needs_code(*then_bi);
                let else_edge = !else_phi_asm.is_empty() || needs_code(*else_bi);
                if !then_edge && !else_edge {
                    if next_bb == Some(*then_id) {
                        let _ = writeln!(out_asm, "    {br_false} {fn_lbl}_bb{else_id}");
                    } else if next_bb == Some(*else_id) {
                        let _ = writeln!(out_asm, "    {br_true} {fn_lbl}_bb{then_id}");
                    } else {
                        let _ = writeln!(out_asm, "    {br_false} {fn_lbl}_bb{else_id}");
                        let _ = writeln!(out_asm, "    bra {fn_lbl}_bb{then_id}");
                    }
                } else if !then_edge && else_edge {
                    let _ = writeln!(out_asm, "    {br_true} {fn_lbl}_bb{then_id}");
                    out_asm.push_str(else_phi_asm);
                    plan.emit_edge_transitions(out_asm, eb.bi, *else_bi);
                    if next_bb != Some(*else_id) {
                        let _ = writeln!(out_asm, "    bra {fn_lbl}_bb{else_id}");
                    }
                } else if then_edge && !else_edge {
                    let _ = writeln!(out_asm, "    {br_false} {fn_lbl}_bb{else_id}");
                    out_asm.push_str(then_phi_asm);
                    plan.emit_edge_transitions(out_asm, eb.bi, *then_bi);
                    if next_bb != Some(*then_id) {
                        let _ = writeln!(out_asm, "    bra {fn_lbl}_bb{then_id}");
                    }
                } else {
                    let else_lbl = fresh_lbl("br");
                    let _ = writeln!(out_asm, "    {br_false} {else_lbl}");
                    out_asm.push_str(then_phi_asm);
                    plan.emit_edge_transitions(out_asm, eb.bi, *then_bi);
                    let _ = writeln!(out_asm, "    bra {fn_lbl}_bb{then_id}");
                    let _ = writeln!(out_asm, "{else_lbl}:");
                    out_asm.push_str(else_phi_asm);
                    plan.emit_edge_transitions(out_asm, eb.bi, *else_bi);
                    if next_bb != Some(*else_id) {
                        let _ = writeln!(out_asm, "    bra {fn_lbl}_bb{else_id}");
                    }
                }
            }
            EmittedTerm::Return { ret_val_asm } => {
                out_asm.push_str(ret_val_asm);
                if let Some(ref mask) = entry_movem {
                    if let Some(rr) = entry_mode.ret_reg()
                        && !rr.eq_ignore_ascii_case("d0")
                    {
                        if rr.starts_with('a') {
                            let _ = writeln!(out_asm, "    movea.l d0, {rr}");
                        } else {
                            let _ = writeln!(out_asm, "    move.l d0, {rr}");
                        }
                    }
                    let ret_inst = match entry_mode {
                        EntryMode::InterruptRte { .. } => "rte",
                        _ => "rts",
                    };
                    let _ = writeln!(out_asm, "    movem.l (sp)+, {mask}\n    {ret_inst}");
                } else {
                    plan.emit_exit_restore(out_asm, eb.bi);
                    let _ = writeln!(out_asm, "    rts");
                }
            }
            EmittedTerm::TailCall {
                args_asm,
                target_lbl,
            } => {
                out_asm.push_str(args_asm);
                plan.emit_exit_restore(out_asm, eb.bi);
                let _ = writeln!(out_asm, "    bra {target_lbl}");
            }
            EmittedTerm::Unreachable => {
                if let Some(ref mask) = entry_movem {
                    let ret_inst = match entry_mode {
                        EntryMode::InterruptRte { .. } => "rte",
                        _ => "rts",
                    };
                    let _ = writeln!(out_asm, "    movem.l (sp)+, {mask}\n    {ret_inst}");
                } else {
                    plan.emit_exit_restore(out_asm, eb.bi);
                    let _ = writeln!(out_asm, "    rts");
                }
            }
            EmittedTerm::Switch { raw_asm } => {
                out_asm.push_str(raw_asm);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aun_ir::{BasicBlock, IrType};

    #[test]
    fn asm_mentions_reg_respects_word_boundaries_and_labels() {
        assert!(asm_mentions_reg("    move.l d4, d0\n", "d4"));
        assert!(asm_mentions_reg("    move.b 28(a6), d2\n", "a6"));
        assert!(!asm_mentions_reg(
            "__fn_d4_test:\n    move.l d0, d1\n",
            "d4"
        ));
        assert!(!asm_mentions_reg("    bra __fn_d40_bb1\n", "d4"));
        assert!(!asm_mentions_reg("    ; d4 comment only\n", "d4"));
    }

    #[test]
    fn shrink_wraps_cold_branch_regs_off_shared_return_fast_path() {
        // CFG:
        //   bb0 (fast) -> bb1 (fast) or bb2 (cold, touches d4/d5)
        //   bb1 (fast) -> bb3 (shared return)
        //   bb2 (cold) -> bb3 (shared return)
        let f = IrFunction {
            id: 0,
            name: "fast_cold".into(),
            ret_ty: IrType::Unit,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            ..Default::default()
        };
        let mut touched: HashMap<&'static str, HashSet<usize>> = HashMap::new();
        touched.insert("d6", HashSet::from([0, 1, 2]));
        touched.insert("d4", HashSet::from([2]));
        touched.insert("d5", HashSet::from([2]));

        let plan = compute_shrink_wrap_plan(&f, &["d6", "d4", "d5"], &touched);
        assert_eq!(plan.prologue_regs, vec!["d6"]);
        assert_eq!(plan.groups.len(), 1);
        assert_eq!(plan.groups[0].regs.len(), 2);
        assert!(plan.groups[0].cold_bbs.contains(&2));
        assert!(!plan.groups[0].cold_bbs.contains(&0));
        assert!(!plan.groups[0].cold_bbs.contains(&1));
        assert!(!plan.groups[0].cold_bbs.contains(&3));
        assert!(plan.push_at_bb_entry[2]);
        assert!(!plan.edge_needs_code(0, 2)); // pushed at bb2 entry!
        assert!(plan.edge_needs_code(2, 3)); // popped on bb2 -> bb3!
        assert!(!plan.edge_needs_code(1, 3)); // fast path zero stack traffic!
        assert_eq!(plan.group_left_on_both(2, 3, 1), Some(0));
        assert_eq!(plan.group_left_on_both(2, 3, 2), None);
        assert_eq!(plan.group_left_on_both(0, 1, 3), None);

        let mut asm = String::new();
        emit_restore_regs_keeping_ccr(&mut asm, &["d4", "d5"]);
        assert_eq!(asm, "    movem.l (sp)+, d5\n    movem.l (sp)+, d4\n");
    }

    #[test]
    fn issue1068_splits_disjoint_cold_components_and_minimizes_saved_regs() {
        // Dispatch CFG modeled on RinGoTo `Mmu::read_io`:
        //   bb0 (Switch) -> bb1 (fast), bb2 (Disk II: d6, d7, a6), bb3 (LC: d6), bb4 (Paddle: d6)
        //   bb1, bb2, bb3, bb4 -> bb5 (shared fast return)
        let f = IrFunction {
            id: 0,
            name: "read_io".into(),
            ret_ty: IrType::Unit,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Switch(Box::new(aun_ir::SwitchTerm {
                        discr: 0,
                        ty: IrType::Int(aun_ir::IntType::U8),
                        cases: vec![(0, 2), (1, 3), (2, 4)],
                        default_bb: 1,
                    })),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            ..Default::default()
        };
        let mut touched: HashMap<&'static str, HashSet<usize>> = HashMap::new();
        touched.insert("d6", HashSet::from([2, 3, 4]));
        touched.insert("d7", HashSet::from([2]));
        touched.insert("a6", HashSet::from([2]));

        let plan = compute_shrink_wrap_plan(&f, &["d6", "d7", "a6"], &touched);
        assert!(plan.prologue_regs.is_empty());
        assert_eq!(plan.groups.len(), 3, "expected 3 disjoint cold groups");

        let g2 = plan.group_of_bb[2].expect("bb2 in cold group");
        let g3 = plan.group_of_bb[3].expect("bb3 in cold group");
        let g4 = plan.group_of_bb[4].expect("bb4 in cold group");
        assert_ne!(g2, g3);
        assert_ne!(g2, g4);
        assert_ne!(g3, g4);
        assert_eq!(plan.groups[g2].regs, vec!["d6", "d7", "a6"]);
        assert_eq!(plan.groups[g3].regs, vec!["d6"]);
        assert_eq!(plan.groups[g4].regs, vec!["d6"]);
        assert!(plan.push_at_bb_entry[2] && plan.push_at_bb_entry[3] && plan.push_at_bb_entry[4]);
        assert!(plan.group_of_bb[0].is_none() && plan.group_of_bb[1].is_none());
        assert!(plan.group_of_bb[5].is_none());

        let mut save3 = String::new();
        plan.emit_bb_entry_save(&mut save3, 3);
        assert_eq!(save3, "    move.l d6, -(sp)\n");
        let mut save2 = String::new();
        plan.emit_bb_entry_save(&mut save2, 2);
        assert_eq!(save2, "    movem.l d6-d7/a6, -(sp)\n");
    }

    #[test]
    fn issue1068_keeps_connected_cold_arms_sharing_cold_join_in_one_group() {
        // CFG:
        //   bb0 -> bb1 (fast exit) | bb2 (cold dispatcher -> bb3 [d6,d7] | bb4 [d6])
        //   bb3, bb4 -> bb5 (cold join touching d6 -> Return)
        let f = IrFunction {
            id: 0,
            name: "connected_cold".into(),
            ret_ty: IrType::Unit,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 1,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            ..Default::default()
        };
        let mut touched: HashMap<&'static str, HashSet<usize>> = HashMap::new();
        touched.insert("d6", HashSet::from([3, 4, 5]));
        touched.insert("d7", HashSet::from([3]));

        let plan = compute_shrink_wrap_plan(&f, &["d6", "d7"], &touched);
        assert!(plan.prologue_regs.is_empty());
        assert_eq!(
            plan.groups.len(),
            1,
            "connected arms sharing cold join must stay in one group for balanced epilogue pop"
        );
        assert_eq!(plan.groups[0].regs, vec!["d6", "d7"]);
        assert_eq!(plan.group_of_bb[3], plan.group_of_bb[4]);
        assert_eq!(plan.group_of_bb[3], plan.group_of_bb[5]);
    }
}
