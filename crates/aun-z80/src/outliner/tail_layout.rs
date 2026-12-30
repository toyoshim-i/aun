//! Post-outlining tail call collapsing, cross-jumping tail merging, and fallthrough layout.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::lir::{BankSwitch, ControlFlow, LirInst, LirItem, LirRegion, StackEffect, SymExpr};

use super::{analyze_hotness, reanalyze_single_fn_loops, recompute_loop_hot};

/// Reorders movable top-level code units (functions and outlined helpers) within contiguous
/// unpinned code sections so that unconditional tail jumps `jp target` become zero-byte
/// fallthroughs into `target` (-3 B, -10 T per eliminated jump).
pub(super) fn layout_fallthrough_units(
    items: &mut Vec<LirItem>,
    annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    struct Unit {
        start: usize,
        end: usize,
        entry_labels: Vec<String>,
        all_labels: HashSet<String>,
        last_inst_idx: Option<usize>,
        pinned: bool,
    }

    // Collect labels referenced with a non-zero offset (e.g. `stub + 1` for SMC patching).
    let mut offset_refs: HashSet<String> = HashSet::new();
    let mut record_sym_expr = |e: &SymExpr| {
        if let SymExpr::SymOffset(s, k) = e
            && *k != 0
        {
            offset_refs.insert(s.clone());
        }
    };
    for it in items.iter() {
        match it {
            LirItem::Inst(LirInst::Ld16Imm { val, .. }) => record_sym_expr(val),
            LirItem::Inst(
                LirInst::Ld16Mem { addr, .. }
                | LirInst::St16Mem { addr, .. }
                | LirInst::LdMem8 { addr, .. }
                | LirInst::StMem8 { addr, .. },
            ) => record_sym_expr(addr),
            LirItem::DataWords(words) => {
                for w in words {
                    record_sym_expr(w);
                }
            }
            _ => {}
        }
    }

    // Partition `items` into top-level units. Consecutive top-level labels (e.g. `_foo:` + `foo:`)
    // before any instruction stay in the same unit as multiple entry labels.
    let mut units: Vec<Unit> = Vec::new();
    let mut cur_fn: Option<String> = None;
    let mut cur_start = 0usize;
    let mut cur_has_body = false;
    let mut seen_any_label = false;

    let push_unit = |units: &mut Vec<Unit>, start: usize, end: usize, items: &[LirItem]| {
        if start >= end {
            return;
        }
        let mut entry_labels = Vec::new();
        let mut all_labels = HashSet::new();
        let mut seen_body = false;
        let mut last_inst_idx = None;
        let mut pinned = false;
        for (idx, it) in items.iter().enumerate().take(end).skip(start) {
            match it {
                LirItem::Label(l) => {
                    if !seen_body {
                        entry_labels.push(l.clone());
                    }
                    all_labels.insert(l.clone());
                }
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Inst(LirInst::Raw(_))
                | LirItem::Org(_)
                | LirItem::Bndry(_)
                | LirItem::Region(_)
                | LirItem::DataBytes(_)
                | LirItem::DataWords(_)
                | LirItem::Equ(..) => {
                    seen_body = true;
                    pinned = true;
                }
                LirItem::Inst(_) => {
                    seen_body = true;
                    last_inst_idx = Some(idx);
                }
            }
        }
        if entry_labels.is_empty() || last_inst_idx.is_none() {
            pinned = true;
        }
        units.push(Unit {
            start,
            end,
            entry_labels,
            all_labels,
            last_inst_idx,
            pinned,
        });
    };

    for (idx, it) in items.iter().enumerate() {
        match it {
            LirItem::Label(l) => {
                let is_top = !crate::peephole::is_intra_fn_label(l, cur_fn.as_deref());
                if is_top {
                    if !seen_any_label {
                        if idx > cur_start {
                            push_unit(&mut units, cur_start, idx, items);
                            cur_start = idx;
                        }
                        seen_any_label = true;
                    } else if cur_has_body {
                        push_unit(&mut units, cur_start, idx, items);
                        cur_start = idx;
                        cur_has_body = false;
                    }
                    cur_fn = Some(l.clone());
                }
            }
            LirItem::Blank | LirItem::Comment(_) => {}
            _ => {
                cur_has_body = true;
            }
        }
    }
    push_unit(&mut units, cur_start, items.len(), items);

    if units.len() < 2 {
        return 0;
    }

    // Pin the first unit that contains instructions (entry point at origin 0), any unit with
    // offset-referenced labels, any unit with external `jr`/`djnz`, and any existing fallthrough.
    if let Some(first_code) = units.iter_mut().find(|u| u.last_inst_idx.is_some()) {
        first_code.pinned = true;
    }
    for ui in 0..units.len() {
        if units[ui].all_labels.iter().any(|l| offset_refs.contains(l)) {
            units[ui].pinned = true;
        }
        let mut ext_short_branch = false;
        for it in &items[units[ui].start..units[ui].end] {
            if let LirItem::Inst(LirInst::Jr { target, .. } | LirInst::Djnz(target)) = it
                && !units[ui].all_labels.contains(target)
            {
                ext_short_branch = true;
                break;
            }
        }
        if ext_short_branch {
            units[ui].pinned = true;
        }
        if let Some(li) = units[ui].last_inst_idx {
            let uncond_term = matches!(
                &items[li],
                LirItem::Inst(
                    LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
                        | LirInst::Jp { cond: None, .. }
                        | LirInst::Jr { cond: None, .. }
                        | LirInst::JpInd(_)
                )
            );
            if !uncond_term {
                units[ui].pinned = true;
                if ui + 1 < units.len() {
                    units[ui + 1].pinned = true;
                }
            }
        }
    }

    let tail_jp_target = |u: &Unit| -> Option<&str> {
        let li = u.last_inst_idx?;
        match &items[li] {
            LirItem::Inst(LirInst::Jp { cond: None, target }) => Some(target.as_str()),
            _ => None,
        }
    };

    // Process each contiguous run of unpinned units.
    let mut order: Vec<usize> = Vec::with_capacity(units.len());
    let mut drop_tail: Vec<bool> = vec![false; units.len()];
    let mut eliminated = 0usize;
    let mut ui = 0usize;
    while ui < units.len() {
        if units[ui].pinned {
            order.push(ui);
            ui += 1;
            continue;
        }
        let run_start = ui;
        while ui < units.len() && !units[ui].pinned {
            ui += 1;
        }
        let run_end = ui;

        let mut label_to_unit: HashMap<&str, usize> = HashMap::new();
        for (u, unit) in units[run_start..run_end].iter().enumerate() {
            let u = run_start + u;
            for lbl in &unit.entry_labels {
                label_to_unit.insert(lbl.as_str(), u);
            }
        }

        // If the immediately preceding pinned unit ends with `jp v` into this run, keep `v`
        // as the first chain head so that pinned unit also falls through into `v`.
        let pinned_pred = if run_start > 0 {
            let p = run_start - 1;
            tail_jp_target(&units[p]).and_then(|t| label_to_unit.get(t).copied())
        } else {
            None
        };

        let mut next_of: HashMap<usize, usize> = HashMap::new();
        let mut prev_of: HashMap<usize, usize> = HashMap::new();
        for (u, unit) in units[run_start..run_end].iter().enumerate() {
            let u = run_start + u;
            let Some(tgt) = tail_jp_target(unit) else {
                continue;
            };
            let Some(&v) = label_to_unit.get(tgt) else {
                continue;
            };
            if v == u || prev_of.contains_key(&v) || pinned_pred == Some(v) {
                continue;
            }
            // Reject cycles (walking backward from `u` must not reach `v`).
            let mut cur = u;
            let mut creates_cycle = false;
            while let Some(&p) = prev_of.get(&cur) {
                if p == v {
                    creates_cycle = true;
                    break;
                }
                cur = p;
            }
            if creates_cycle {
                continue;
            }
            next_of.insert(u, v);
            prev_of.insert(v, u);
        }

        let mut emitted: HashSet<usize> = HashSet::new();
        let mut emit_chain = |head: usize,
                              order: &mut Vec<usize>,
                              drop_tail: &mut [bool],
                              eliminated: &mut usize| {
            let mut cur = head;
            loop {
                if !emitted.insert(cur) {
                    break;
                }
                order.push(cur);
                if let Some(&nx) = next_of.get(&cur) {
                    drop_tail[cur] = true;
                    *eliminated += 1;
                    cur = nx;
                } else {
                    break;
                }
            }
        };

        if let Some(v) = pinned_pred
            && !prev_of.contains_key(&v)
        {
            drop_tail[run_start - 1] = true;
            eliminated += 1;
            emit_chain(v, &mut order, &mut drop_tail, &mut eliminated);
        }
        for u in run_start..run_end {
            if !prev_of.contains_key(&u) {
                emit_chain(u, &mut order, &mut drop_tail, &mut eliminated);
            }
        }
    }

    if eliminated == 0 {
        return 0;
    }

    let mut next_items = Vec::with_capacity(items.len());
    let mut next_annots = annots.as_deref().map(|_| Vec::with_capacity(items.len()));
    for u_idx in order {
        let u = &units[u_idx];
        let skip_idx = if drop_tail[u_idx] {
            u.last_inst_idx
        } else {
            None
        };
        for idx in u.start..u.end {
            if Some(idx) == skip_idx {
                continue;
            }
            next_items.push(items[idx].clone());
            if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                na.push(a[idx]);
            }
        }
    }
    *items = next_items;
    if let (Some(na), Some(a)) = (next_annots, annots) {
        *a = na;
    }
    eliminated
}

fn is_tail_terminator(inst: &LirInst) -> bool {
    matches!(
        inst,
        LirInst::Ret(None)
            | LirInst::Reti
            | LirInst::Retn
            | LirInst::Jp { cond: None, .. }
            | LirInst::Jr { cond: None, .. }
            | LirInst::JpInd(_)
    )
}

/// A straight-line instruction run (no labels inside) that ends in an unconditional
/// `ret` / `jp` / `jr` and therefore never falls through.
struct TailRun {
    /// Item indices of the run's instructions, in order (the last one is the terminator).
    insts: Vec<usize>,
    /// Code segment (bumped at every `.org`); tails are shared only within one segment.
    segment: usize,
}

fn fn_span_around(item_fn: &[Option<usize>], anchor: usize, fid: usize) -> (usize, usize) {
    let mut start = anchor;
    while start > 0 && item_fn[start - 1] == Some(fid) {
        start -= 1;
    }
    let mut end = anchor + 1;
    while end < item_fn.len() && item_fn[end] == Some(fid) {
        end += 1;
    }
    (start, end)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailBankAxis {
    Unreached,
    Main,
    Alt,
    Unknown,
}

impl TailBankAxis {
    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unreached, x) | (x, Self::Unreached) => x,
            (a, b) if a == b => a,
            _ => Self::Unknown,
        }
    }

    #[inline]
    fn flip(self) -> Self {
        match self {
            Self::Main => Self::Alt,
            Self::Alt => Self::Main,
            other => other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TailBankState {
    gpr: TailBankAxis,
    af: TailBankAxis,
}

impl TailBankState {
    const UNREACHED: Self = Self {
        gpr: TailBankAxis::Unreached,
        af: TailBankAxis::Unreached,
    };
    const MAIN: Self = Self {
        gpr: TailBankAxis::Main,
        af: TailBankAxis::Main,
    };
    const UNKNOWN: Self = Self {
        gpr: TailBankAxis::Unknown,
        af: TailBankAxis::Unknown,
    };

    #[inline]
    fn join(self, other: Self) -> Self {
        Self {
            gpr: self.gpr.join(other.gpr),
            af: self.af.join(other.af),
        }
    }

    /// Returns `Some((main_gpr, main_af))` iff both axes are statically known (`Main` or `Alt`).
    #[inline]
    fn known_pair(self) -> Option<(bool, bool)> {
        let gpr = match self.gpr {
            TailBankAxis::Main => true,
            TailBankAxis::Alt => false,
            TailBankAxis::Unreached | TailBankAxis::Unknown => return None,
        };
        let af = match self.af {
            TailBankAxis::Main => true,
            TailBankAxis::Alt => false,
            TailBankAxis::Unreached | TailBankAxis::Unknown => return None,
        };
        Some((gpr, af))
    }
}

/// Computes forward CFG Z80 shadow-register bank state `(gpr, af)` before each item in $O(N)$
/// time. Top-level ABI function entries start in `(Main, Main)`, `Exx`/`ExAf` flip their
/// respective axis, `AsmBegin..AsmEnd` / truly-opaque (`Raw`) instructions / conflicting branch
/// merges / indirect-jump (`JpInd`) targets mark the affected state `Unknown`, and outliner
/// helpers (`__aun_out_*`) inherit the join of their callers' bank states.
fn compute_item_bank_states(items: &[LirItem]) -> Vec<TailBankState> {
    let mut item_bank = vec![TailBankState::UNREACHED; items.len()];
    if items.is_empty() {
        return item_bank;
    }

    // Collect non-branch symbol references (jump tables in `DataWords`, computed addresses in
    // `Ld16Imm`) so `JpInd` conservatively poisons address-taken local labels.
    let mut addr_taken_syms: HashSet<&str> = HashSet::new();
    fn record_sym<'a>(out: &mut HashSet<&'a str>, e: &'a SymExpr) {
        if let SymExpr::Sym(s) | SymExpr::SymOffset(s, _) = e {
            out.insert(s.as_str());
        }
    }
    for it in items {
        match it {
            LirItem::DataWords(words) => {
                for w in words {
                    record_sym(&mut addr_taken_syms, w);
                }
            }
            LirItem::Inst(LirInst::Ld16Imm { val, .. }) => record_sym(&mut addr_taken_syms, val),
            _ => {}
        }
    }

    // Partition `items` into basic blocks at every label/origin outside `AsmBegin..AsmEnd`,
    // tracking owning function span id (`block_fn`) and ABI entry seeds.
    let mut block_starts: Vec<usize> = Vec::new();
    let mut block_fn: Vec<usize> = Vec::new();
    let mut label_to_block: HashMap<&str, usize> = HashMap::new();
    let mut entry_seed_blocks: Vec<usize> = Vec::new();
    let mut fn_addr_taken_blocks: Vec<Vec<usize>> = vec![Vec::new()];
    let mut cur_fn_name: Option<&str> = None;
    let mut cur_fn_id: usize = 0;
    let mut scan_asm_depth = 0usize;

    for (idx, it) in items.iter().enumerate() {
        match it {
            LirItem::Region(LirRegion::AsmBegin) => {
                if idx == 0 {
                    block_starts.push(0);
                    block_fn.push(cur_fn_id);
                    entry_seed_blocks.push(0);
                }
                scan_asm_depth += 1;
            }
            LirItem::Region(LirRegion::AsmEnd) => {
                if idx == 0 {
                    block_starts.push(0);
                    block_fn.push(cur_fn_id);
                    entry_seed_blocks.push(0);
                }
                scan_asm_depth = scan_asm_depth.saturating_sub(1);
            }
            LirItem::Label(lbl) if scan_asm_depth == 0 => {
                let is_top_fn =
                    !lbl.starts_with('.') && !crate::peephole::is_intra_fn_label(lbl, cur_fn_name);
                if is_top_fn {
                    cur_fn_name = Some(lbl.as_str());
                    if !block_starts.is_empty() {
                        cur_fn_id = fn_addr_taken_blocks.len();
                        fn_addr_taken_blocks.push(Vec::new());
                    }
                }
                let bid = block_starts.len();
                block_starts.push(idx);
                block_fn.push(cur_fn_id);
                label_to_block.insert(lbl.as_str(), bid);
                if is_top_fn && !lbl.starts_with("__aun_out_") {
                    entry_seed_blocks.push(bid);
                }
                if addr_taken_syms.contains(lbl.as_str()) {
                    fn_addr_taken_blocks[cur_fn_id].push(bid);
                }
            }
            LirItem::Org(_) | LirItem::Bndry(_) if scan_asm_depth == 0 => {
                block_starts.push(idx);
                block_fn.push(cur_fn_id);
            }
            _ => {
                if idx == 0 {
                    block_starts.push(0);
                    block_fn.push(cur_fn_id);
                    entry_seed_blocks.push(0);
                }
            }
        }
    }

    let num_blocks = block_starts.len();
    if num_blocks == 0 {
        return item_bank;
    }

    let mut block_in = vec![TailBankState::UNREACHED; num_blocks];
    let mut in_queue = vec![false; num_blocks];
    let mut worklist: VecDeque<usize> = VecDeque::new();
    let mut jp_ind_poisoned = vec![false; fn_addr_taken_blocks.len()];

    let enqueue = |tb: usize,
                   incoming: TailBankState,
                   block_in: &mut [TailBankState],
                   in_queue: &mut [bool],
                   worklist: &mut VecDeque<usize>| {
        let merged = block_in[tb].join(incoming);
        if merged != block_in[tb] {
            block_in[tb] = merged;
            if !in_queue[tb] {
                in_queue[tb] = true;
                worklist.push_back(tb);
            }
        }
    };

    for bid in entry_seed_blocks {
        enqueue(
            bid,
            TailBankState::MAIN,
            &mut block_in,
            &mut in_queue,
            &mut worklist,
        );
    }

    // Each of the 2 bank axes has lattice height 2 (`Unreached < {Main, Alt} < Unknown`), so each
    // block can strictly ascend at most 4 times. Enforce an explicit `8 * num_blocks` safety cap.
    let max_steps = num_blocks.saturating_mul(8).max(8);
    let mut steps = 0usize;
    while let Some(b) = worklist.pop_front() {
        in_queue[b] = false;
        steps += 1;
        if steps > max_steps {
            item_bank.fill(TailBankState::UNKNOWN);
            break;
        }
        let blk_start = block_starts[b];
        let blk_end = block_starts.get(b + 1).copied().unwrap_or(items.len());
        let mut cur = block_in[b];
        let mut blk_asm_depth = 0usize;
        let mut falls_through = true;

        for (idx, item) in items.iter().enumerate().take(blk_end).skip(blk_start) {
            match item {
                LirItem::Region(LirRegion::AsmBegin) => {
                    blk_asm_depth += 1;
                    cur = TailBankState::UNKNOWN;
                    item_bank[idx] = TailBankState::UNKNOWN;
                    continue;
                }
                LirItem::Region(LirRegion::AsmEnd) => {
                    blk_asm_depth = blk_asm_depth.saturating_sub(1);
                    cur = TailBankState::UNKNOWN;
                    item_bank[idx] = TailBankState::UNKNOWN;
                    continue;
                }
                _ => {}
            }
            if blk_asm_depth > 0 {
                cur = TailBankState::UNKNOWN;
                item_bank[idx] = TailBankState::UNKNOWN;
                if let LirItem::Inst(
                    LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target)
                    | LirInst::Call { target, .. },
                ) = item
                    && let Some(&tb) = label_to_block.get(target.as_str())
                {
                    enqueue(
                        tb,
                        TailBankState::UNKNOWN,
                        &mut block_in,
                        &mut in_queue,
                        &mut worklist,
                    );
                }
                continue;
            }

            match item {
                LirItem::Org(_)
                | LirItem::Bndry(_)
                | LirItem::DataBytes(_)
                | LirItem::DataWords(_)
                | LirItem::Equ(_, _) => {
                    item_bank[idx] = TailBankState::UNKNOWN;
                    falls_through = false;
                    break;
                }
                LirItem::Label(_) | LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {
                    item_bank[idx] = cur;
                }
                LirItem::Inst(inst) => {
                    item_bank[idx] = cur;
                    let effects = inst.effects();
                    if effects.is_truly_opaque() {
                        cur = TailBankState::UNKNOWN;
                    } else {
                        match effects.bank_switch {
                            BankSwitch::None => {}
                            BankSwitch::Af => cur.af = cur.af.flip(),
                            BankSwitch::Gpr => cur.gpr = cur.gpr.flip(),
                        }
                    }
                    match inst {
                        LirInst::Jp { cond, target } | LirInst::Jr { cond, target } => {
                            if let Some(&tb) = label_to_block.get(target.as_str()) {
                                enqueue(tb, cur, &mut block_in, &mut in_queue, &mut worklist);
                            }
                            if cond.is_none() {
                                falls_through = false;
                                break;
                            }
                        }
                        LirInst::Djnz(target) => {
                            if let Some(&tb) = label_to_block.get(target.as_str()) {
                                enqueue(tb, cur, &mut block_in, &mut in_queue, &mut worklist);
                            }
                        }
                        LirInst::Call { target, .. } => {
                            if let Some(&tb) = label_to_block.get(target.as_str()) {
                                enqueue(tb, cur, &mut block_in, &mut in_queue, &mut worklist);
                            }
                            if cur != TailBankState::MAIN && !target.starts_with("__aun_out_") {
                                cur = TailBankState::UNKNOWN;
                            }
                        }
                        LirInst::JpInd(_) => {
                            let fi = block_fn[b];
                            if !jp_ind_poisoned[fi] {
                                jp_ind_poisoned[fi] = true;
                                for &tb in &fn_addr_taken_blocks[fi] {
                                    enqueue(
                                        tb,
                                        TailBankState::UNKNOWN,
                                        &mut block_in,
                                        &mut in_queue,
                                        &mut worklist,
                                    );
                                }
                            }
                            falls_through = false;
                            break;
                        }
                        LirInst::Ret(None) | LirInst::Reti | LirInst::Retn | LirInst::Halt => {
                            falls_through = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }

        if falls_through && b + 1 < num_blocks {
            enqueue(b + 1, cur, &mut block_in, &mut in_queue, &mut worklist);
        }
    }

    item_bank
}

/// Cross-jumping over the final LIR: when two runs ending in the same unconditional
/// terminator share an identical instruction suffix (`>= 2` instructions, `>= 5` bytes),
/// replaces one copy with `jp <label>` into the other. Unlike the peephole-level
/// `merge_ret_tails`, this also covers function entry blocks, blocks entered through an
/// existing `_tail` label, and pairs in different functions (e.g. a shared
/// `call leave_crit; pop ix; ret` epilogue).
///
/// The rewritten copy pays one extra `jp` (10T), so it is never one inside a loop body or a
/// loop-hot function (the kept copy may be hot: it runs unchanged). The jump target is a `{fn}_tail<N>` label (or an existing label right before the
/// shared suffix); `wcet` re-roots the owning CFG at such labels when they are entered from
/// another function.
pub(super) fn merge_shared_tails(
    items: &mut Vec<LirItem>,
    hot_fns: &HashSet<String>,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) -> usize {
    const MAX_ITERS: usize = 256;
    const MIN_BYTES: usize = 5;
    let _t_tail = aun_ir::timings::phase_detail("z80::outliner::tail_merge", || {
        format!("{} items", items.len())
    });
    let mut merged = 0usize;
    let mut hot = analyze_hotness(items);
    let mut item_bank = compute_item_bank_states(items);

    for _ in 0..MAX_ITERS {
        let mut labels: HashSet<&str> = HashSet::new();
        let mut runs: Vec<TailRun> = Vec::new();
        {
            let mut cur: Vec<usize> = Vec::new();
            let mut poisoned = false;
            let mut in_inline_asm = false;
            let mut segment = 0usize;
            for (idx, it) in items.iter().enumerate() {
                match it {
                    LirItem::Blank | LirItem::Comment(_) => {}
                    LirItem::Region(region) => match region {
                        LirRegion::AsmBegin => {
                            in_inline_asm = true;
                            poisoned = true;
                        }
                        LirRegion::AsmEnd => {
                            in_inline_asm = false;
                            poisoned = true;
                        }
                        _ => {}
                    },
                    LirItem::Label(l) => {
                        labels.insert(l.as_str());
                        cur.clear();
                        poisoned = in_inline_asm;
                    }
                    LirItem::Org(_) | LirItem::Bndry(_) => {
                        segment += 1;
                        cur.clear();
                        poisoned = in_inline_asm;
                    }
                    LirItem::Equ(_, _) | LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                        cur.clear();
                        poisoned = true;
                    }
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Raw(_)) {
                            poisoned = true;
                        }
                        cur.push(idx);
                        if is_tail_terminator(inst) {
                            if !poisoned && cur.len() >= 2 && hot.item_fn[idx].is_some() {
                                runs.push(TailRun {
                                    insts: std::mem::take(&mut cur),
                                    segment,
                                });
                            }
                            cur.clear();
                            poisoned = in_inline_asm;
                        }
                    }
                }
            }
        }

        let inst_at = |i: usize| match &items[i] {
            LirItem::Inst(inst) => inst,
            _ => unreachable!(),
        };

        // Bucket tail runs by `(segment, last_inst, second_last_inst)` so only runs sharing at
        // least 2 trailing instructions in the same segment are compared (O(R^2) -> O(R)),
        // while preserving exact `(savings, earliest a, earliest b)` tie-breaking.
        let mut buckets: HashMap<(usize, &LirInst, &LirInst), Vec<usize>> = HashMap::new();
        for (ri, run) in runs.iter().enumerate() {
            let len = run.insts.len();
            let last = inst_at(run.insts[len - 1]);
            let prev = inst_at(run.insts[len - 2]);
            if last.effects().is_reg_opaque() || prev.effects().is_reg_opaque() {
                continue;
            }
            buckets
                .entry((run.segment, last, prev))
                .or_default()
                .push(ri);
        }

        // (savings, earliest_a, earliest_b, victim run, keeper run, common instruction count)
        let mut best: Option<(usize, usize, usize, usize, usize, usize)> = None;
        for group in buckets.values() {
            if group.len() < 2 {
                continue;
            }
            for gi in 0..group.len() {
                let a = group[gi];
                let ra = &runs[a].insts;
                for &b in &group[(gi + 1)..] {
                    let rb = &runs[b].insts;
                    let mut k = 0usize;
                    let mut bytes = 0usize;
                    while k < ra.len() && k < rb.len() {
                        let ia = inst_at(ra[ra.len() - 1 - k]);
                        if ia != inst_at(rb[rb.len() - 1 - k]) || ia.effects().is_reg_opaque() {
                            break;
                        }
                        bytes += ia.byte_len();
                        k += 1;
                    }
                    if k < 2 || bytes < MIN_BYTES {
                        continue;
                    }
                    let a_start = ra[ra.len() - k];
                    let b_start = rb[rb.len() - k];
                    let Some(a_bank) = item_bank[a_start].known_pair() else {
                        continue;
                    };
                    let Some(b_bank) = item_bank[b_start].known_pair() else {
                        continue;
                    };
                    if a_bank != b_bank {
                        continue;
                    }
                    if item_bank[*ra.last().unwrap()].known_pair().is_none()
                        || item_bank[*rb.last().unwrap()].known_pair().is_none()
                    {
                        continue;
                    }
                    let suffix_hot = |r: &[usize]| {
                        r[r.len() - k..]
                            .iter()
                            .any(|&i| hot.is_hot(i) || hot.is_protected(i, hot_fns))
                    };
                    // A run that is shared in full is only reachable through its label: rewriting it
                    // would leave a `label: jp other` trampoline, so it can only be the keeper.
                    let (full_a, full_b) = (k == ra.len(), k == rb.len());
                    // Pick the copy to rewrite: never a hot one (loop span or loop-hot function).
                    let victim = match (suffix_hot(ra) || full_a, suffix_hot(rb) || full_b) {
                        (true, true) => continue,
                        (true, false) => b,
                        (false, _) => a,
                    };
                    let keeper = if victim == a { b } else { a };
                    let savings = bytes - 3;
                    let better = match best {
                        None => true,
                        Some((bs, ba, bb, ..)) => {
                            savings > bs || (savings == bs && (a, b) < (ba, bb))
                        }
                    };
                    if better {
                        best = Some((savings, a, b, victim, keeper, k));
                    }
                }
            }
        }

        let Some((_, _, _, victim, keeper, k)) = best else {
            break;
        };
        let v_insts = &runs[victim].insts;
        let k_insts = &runs[keeper].insts;
        let v_start = v_insts[v_insts.len() - k];
        let v_end = *v_insts.last().unwrap();
        let k_start = k_insts[k_insts.len() - k];

        // Reuse a label sitting right before the kept suffix, else mint `{fn}_tail<N>`.
        let mut reuse: Option<String> = None;
        let mut p = k_start;
        while p > 0 {
            p -= 1;
            match &items[p] {
                LirItem::Blank | LirItem::Comment(_) => continue,
                LirItem::Label(l) => {
                    reuse = Some(l.clone());
                    break;
                }
                _ => break,
            }
        }
        let victim_fn = hot.item_fn[v_start].expect("victim tail run has an owning function");
        let keeper_fn = hot.item_fn[k_start].expect("keeper tail run has an owning function");
        let k_any_in_loop = k_insts[k_insts.len() - k..].iter().any(|&i| hot.in_loop[i]);
        let v_suffix_has_intra_branch =
            v_insts[v_insts.len() - k..]
                .iter()
                .any(|&i| match &items[i] {
                    LirItem::Inst(
                        LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target),
                    ) => {
                        labels.contains(target.as_str())
                            && (!hot.name_to_fn.contains_key(target.as_str())
                                || hot.fn_names[victim_fn] == *target)
                    }
                    _ => false,
                });
        let need_reanalyze_keeper =
            victim_fn == keeper_fn && (k_any_in_loop || v_suffix_has_intra_branch);
        let need_reanalyze_victim = victim_fn != keeper_fn && v_suffix_has_intra_branch;

        let (target, insert) = match reuse {
            Some(l) => (l, false),
            None => {
                let base = hot.fn_names[keeper_fn]
                    .strip_suffix("__ix")
                    .unwrap_or(&hot.fn_names[keeper_fn]);
                let mut n = 9500u32;
                let lbl = loop {
                    let cand = format!("{base}_tail{n}");
                    if !labels.contains(cand.as_str()) {
                        break cand;
                    }
                    n += 1;
                };
                (lbl, true)
            }
        };

        if let Some(a) = annots.as_deref_mut() {
            for (&vi, &ki) in v_insts[v_insts.len() - k..]
                .iter()
                .zip(&k_insts[k_insts.len() - k..])
            {
                a[ki] = crate::superopt::merge_annot(a[ki], a[vi]);
            }
        }

        let mut next: Vec<LirItem> = Vec::with_capacity(items.len() + 1);
        let mut next_in_loop: Vec<bool> = Vec::with_capacity(items.len() + 1);
        let mut next_item_fn: Vec<Option<usize>> = Vec::with_capacity(items.len() + 1);
        let mut next_item_bank: Vec<TailBankState> = Vec::with_capacity(items.len() + 1);
        let mut next_annots: Option<Vec<crate::superopt::Annot>> = annots
            .as_deref()
            .map(|_| Vec::with_capacity(items.len() + 1));
        let mut new_v_start = 0usize;
        let mut new_k_start = 0usize;
        for (idx, it) in items.iter().enumerate() {
            if idx == v_start {
                new_v_start = next.len();
                next.push(LirItem::Inst(LirInst::Jp {
                    cond: None,
                    target: target.clone(),
                }));
                next_in_loop.push(false);
                next_item_fn.push(hot.item_fn[idx]);
                next_item_bank.push(item_bank[idx]);
                if let Some(na) = next_annots.as_mut() {
                    na.push(crate::superopt::Annot::default());
                }
                continue;
            }
            if idx > v_start && idx <= v_end && matches!(it, LirItem::Inst(_)) {
                continue;
            }
            if idx == k_start {
                new_k_start = next.len();
                if insert {
                    next.push(LirItem::Label(target.clone()));
                    next_in_loop.push(hot.in_loop[k_start]);
                    next_item_fn.push(hot.item_fn[k_start]);
                    next_item_bank.push(item_bank[k_start]);
                    if let Some(na) = next_annots.as_mut() {
                        na.push(crate::superopt::Annot::default());
                    }
                }
            }
            next.push(it.clone());
            next_in_loop.push(hot.in_loop[idx]);
            next_item_fn.push(hot.item_fn[idx]);
            next_item_bank.push(item_bank[idx]);
            if let (Some(na), Some(a)) = (next_annots.as_mut(), annots.as_deref()) {
                na.push(a[idx]);
            }
        }
        *items = next;
        hot.in_loop = next_in_loop;
        hot.item_fn = next_item_fn;
        item_bank = next_item_bank;
        if let (Some(na), Some(a)) = (next_annots, annots.as_deref_mut()) {
            *a = na;
        }
        let reanalyze_target = if need_reanalyze_keeper {
            Some((new_k_start, keeper_fn))
        } else if need_reanalyze_victim {
            Some((new_v_start, victim_fn))
        } else {
            None
        };
        if let Some((anchor, fid)) = reanalyze_target {
            let (fn_start, fn_end) = fn_span_around(&hot.item_fn, anchor, fid);
            reanalyze_single_fn_loops(
                items,
                fn_start,
                fn_end,
                &hot.fn_names[fid],
                &hot.name_to_fn,
                &mut hot.in_loop,
            );
            hot.loop_hot = recompute_loop_hot(
                items,
                &hot.in_loop,
                &hot.item_fn,
                &hot.fn_names,
                &hot.name_to_fn,
            );
        }
        merged += 1;
    }
    merged
}

fn update_sp_state_lir(inst: &LirInst, sp_depth: &mut isize, sp_unknown: &mut bool) {
    let effects = inst.effects();
    match effects.stack {
        StackEffect::Unknown | StackEffect::Assign => *sp_unknown = true,
        StackEffect::Adjust(delta) if effects.flow == ControlFlow::Next => {
            // This pass tracks whole pushed words. Preserve the old barrier
            // for byte-granular SP arithmetic, even if a later pair balances.
            if delta % 2 == 0 {
                *sp_depth -= isize::from(delta) / 2;
            } else {
                *sp_unknown = true;
            }
        }
        // A call's instruction-local push is undone by its callee's return.
        _ => {}
    }
}

pub(super) fn collapse_tail_calls_lir(
    items: &mut Vec<LirItem>,
    forbidden_calls: &HashSet<String>,
    mut annots: Option<&mut Vec<crate::superopt::Annot>>,
) {
    let mut drop = vec![false; items.len()];
    let mut in_inline_asm = false;
    let mut sp_depth: isize = 0;
    let mut sp_unknown = false;
    for i in 0..items.len() {
        if drop[i] {
            continue;
        }
        match &items[i] {
            LirItem::Region(region) => {
                if *region == LirRegion::AsmBegin {
                    in_inline_asm = true;
                } else if *region == LirRegion::AsmEnd {
                    in_inline_asm = false;
                }
                continue;
            }
            LirItem::Label(_)
            | LirItem::Org(_)
            | LirItem::Bndry(_)
            | LirItem::Equ(_, _)
            | LirItem::DataBytes(_)
            | LirItem::DataWords(_) => {
                if !in_inline_asm {
                    sp_depth = 0;
                    sp_unknown = false;
                }
                continue;
            }
            LirItem::Blank | LirItem::Comment(_) => continue,
            LirItem::Inst(_) => {}
        }
        if !in_inline_asm
            && let LirItem::Inst(LirInst::Call { cond: None, target }) = &items[i]
            && !forbidden_calls.contains(target.as_str())
            && ((!sp_unknown && sp_depth == 0) || target.starts_with("__aun_out_"))
        {
            let target = target.clone();
            let mut j = i + 1;
            let mut crosses_asm = false;
            while j < items.len() {
                match &items[j] {
                    LirItem::Blank | LirItem::Comment(_) => j += 1,
                    LirItem::Region(region) => {
                        if matches!(region, LirRegion::AsmBegin | LirRegion::AsmEnd) {
                            crosses_asm = true;
                            break;
                        }
                        j += 1;
                    }
                    _ => break,
                }
            }
            if !crosses_asm
                && j < items.len()
                && matches!(items[j], LirItem::Inst(LirInst::Ret(None)))
            {
                items[i] = LirItem::Inst(LirInst::Jp { cond: None, target });
                if let Some(a) = annots.as_deref_mut() {
                    a[i] = crate::superopt::Annot {
                        uses: a[i].uses,
                        live: a[j].live,
                    };
                }
                drop[j] = true;
                continue;
            }
        }
        if let LirItem::Inst(inst) = &items[i] {
            // A callee-cleanup stack-argument extern (`forbidden_calls`) pops its own pushed
            // stack arguments on return, restoring SP balance for subsequent tail calls (#201).
            if !in_inline_asm
                && let LirInst::Call { cond: None, target } = inst
                && forbidden_calls.contains(target.as_str())
            {
                sp_depth = 0;
                sp_unknown = false;
            } else {
                update_sp_state_lir(inst, &mut sp_depth, &mut sp_unknown);
            }
        }
    }
    if drop.iter().any(|&d| d) {
        let mut idx = 0usize;
        items.retain(|_| {
            let keep = !drop[idx];
            idx += 1;
            keep
        });
        if let Some(a) = annots {
            let mut idx = 0usize;
            a.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
    }
}
