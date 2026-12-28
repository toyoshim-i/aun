//! Exact post-peephole LIR cost comparison between VMIR and Legacy Z80 codegen.
//!
//! Replaces heuristic RAM-slot guesses and unconditional `target { allow_regs(...) }` adoption
//! with a single-function apples-to-apples probe: both candidates are lowered to typed LIR,
//! run through the real per-function Z80 peephole + `relax_jp_to_jr`, and compared on exact
//! code bytes, loop-depth-weighted Z80 T-states, and static frame RAM bytes.

use crate::CompileOptions;
use crate::analysis::{ProgramAnalysis, z80_sym};
use crate::features::ShadowOptIn;
use crate::lir::{LirEmission, LirInst, LirItem, LirLine, relax_jp_to_jr};
use crate::overlay::{OverlayOwner, OverlayPlan};
use crate::regalloc::RegMask;
use crate::uchiguri::{FnRamFrame, RamLayout};
use crate::vmir::isel::VmirCompiledFn;
use aun_ir::{IrProgram, OptGoal, SlotId};
use std::collections::{HashMap, HashSet};

/// Exact post-peephole, post-`relax_jp_to_jr` cost metrics for one Z80 function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FnLirCost {
    /// Final encoded Z80 code + inline jump-table size in bytes.
    pub bytes: u32,
    /// Loop-depth-weighted Z80 T-states (`10^min(depth, 3)` per basic block).
    pub weighted_tstates: u64,
    /// Static Uchiguri frame bytes (locals + scratch for Legacy; `frame_bytes` for VMIR).
    pub frame_bytes: u16,
}

/// Reusable lightweight layout + resident overlay plan for single-function cost probing.
pub(crate) struct VmirCostProbe {
    layout: RamLayout,
    plan: OverlayPlan,
    frame_idx_by_fn_id: HashMap<u32, usize>,
    probe_fn_base: u16,
    /// Lazily cached single-function LIR bodies of direct callees so Stage-2 inter-procedural
    /// peepholes (`compute_module_callee_summaries`) see exact callee clobber sets (e.g. `HL`-clean
    /// leaf helpers) during single-function Legacy vs VMIR probing.
    callee_lir_cache: HashMap<u32, Vec<LirLine>>,
}

impl VmirCostProbe {
    /// Builds a deterministic synthetic [`RamLayout`] once per program in $O(G + L)$ time
    /// so individual candidate functions can be lowered and cost-compared on demand.
    pub(crate) fn new(program: &IrProgram, opts: &CompileOptions) -> Self {
        let mut ram_base = opts.ram_base;
        if let Some(target) = &program.target {
            let in_bank_window = target
                .bank_groups
                .iter()
                .any(|bg| ram_base >= bg.start && ram_base <= bg.end);
            if in_bank_window {
                let min_above_overlays = target
                    .overlay_slots
                    .iter()
                    .map(|s| s.end.saturating_add(1))
                    .max()
                    .unwrap_or(0x8000);
                let space_start = target
                    .spaces
                    .first()
                    .map(|s| s.start as u16)
                    .unwrap_or(0x0100);
                ram_base = align_up(
                    min_above_overlays.max(space_start.saturating_add(0x2000)),
                    256,
                );
            }
        }
        let mut bank_cursors: HashMap<String, u16> = HashMap::new();
        if let Some(target) = &program.target {
            for sp in &target.spaces {
                bank_cursors.insert(sp.name.clone(), sp.start as u16);
            }
        }

        let mut cursor = ram_base;
        let mut global_addrs = HashMap::with_capacity(program.globals.len());
        for (gid, g) in program.globals.iter().enumerate() {
            if g.in_rom || g.is_extern {
                continue;
            }
            let align = g.align.max(1);
            let size = program.type_size(&g.ty).max(1);
            let addr = if let Some(fa) = g.fixed_addr {
                fa as u16
            } else if let Some(ref sp_name) = g.space
                && let Some(bcur) = bank_cursors.get_mut(sp_name)
            {
                let placed = align_up(*bcur, align);
                *bcur = placed.wrapping_add(size);
                placed
            } else {
                cursor = align_up(cursor, align);
                let placed = cursor;
                cursor = cursor.wrapping_add(size);
                placed
            };
            global_addrs.insert(gid as u32, addr);
        }

        let machine_stage_addr = if program.machines.is_empty() {
            None
        } else {
            let addr = cursor;
            cursor = cursor.wrapping_add(4);
            Some(addr)
        };

        // Reserve a clean region above globals for dummy callee parameter addresses so any
        // memory-passed `Call` resolves cleanly, followed by a dedicated per-probe frame slot.
        let mut slot_addrs = HashMap::new();
        let mut fn_frames = Vec::with_capacity(program.functions.len());
        let mut frame_idx_by_fn_id = HashMap::with_capacity(program.functions.len());
        for f in &program.functions {
            let fbase = cursor;
            let mut foff = 0u16;
            for local in &f.locals {
                let sz = program.type_size(&local.ty).max(1);
                slot_addrs.insert((f.id, local.id), fbase.wrapping_add(foff));
                foff = foff.wrapping_add(sz);
            }
            cursor = cursor.wrapping_add(foff.max(2));
            let idx = fn_frames.len();
            frame_idx_by_fn_id.insert(f.id, idx);
            fn_frames.push(FnRamFrame {
                func_id: f.id,
                name: f.name.clone(),
                locals_base: fbase,
                locals_size: foff,
                scratch_base: fbase.wrapping_add(foff),
                scratch_size: 0,
                stack_depth: None,
            });
        }
        let probe_fn_base = align_up(cursor.wrapping_add(16), 16);

        let layout = RamLayout {
            ram_base,
            init_ram_end: ram_base,
            overlay_base: probe_fn_base,
            ram_end: probe_fn_base.wrapping_add(256),
            init_bytes: Vec::new(),
            global_addrs,
            slot_addrs,
            fn_scratch_bases: HashMap::new(),
            fn_sb_scratch_ranges: HashMap::new(),
            fn_outer_ix_spill_addrs: HashMap::new(),
            fn_val_offsets: HashMap::new(),
            global_entries: Vec::new(),
            fn_frames,
            machine_stage_addr,
            boundary_ram_regions: HashMap::new(),
        };

        let plan = OverlayPlan {
            machine_has_boundaries: vec![false; program.machines.len()],
            fn_owner: vec![OverlayOwner::Resident; program.functions.len()],
            rom_global_owner: vec![OverlayOwner::Resident; program.globals.len()],
            ext_asm_owner: Vec::new(),
            ext_fn_owner: vec![OverlayOwner::Resident; program.externs.len()],
            blobs: Vec::new(),
            state_blob_indices: HashMap::new(),
            fn_resident_reasons: HashMap::new(),
        };

        Self {
            layout,
            plan,
            frame_idx_by_fn_id,
            probe_fn_base,
            callee_lir_cache: HashMap::new(),
        }
    }

    /// Collects and caches LIR bodies of direct internal callees of `func` so inter-procedural
    /// Stage-2 peepholes see exact callee register preservation during cost probing.
    fn collect_callee_stubs(
        &mut self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        func: &aun_ir::IrFunction,
    ) -> Vec<LirLine> {
        let mut callee_ids: Vec<u32> = Vec::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let aun_ir::IrInst::Call { func: cid, .. } = inst
                    && *cid != func.id
                    && !callee_ids.contains(cid)
                {
                    callee_ids.push(*cid);
                }
            }
        }
        let mut stubs = Vec::new();
        for cid in callee_ids {
            if !self.callee_lir_cache.contains_key(&cid) {
                let Some(cf) = program.functions.get(cid as usize) else {
                    continue;
                };
                if cf.is_test || cf.blocks.is_empty() {
                    continue;
                }
                let lines = if let Some(compiled) = analysis.vmir_fns.get(&cid) {
                    let mut em = LirEmission::new();
                    if crate::vmir::lower::emit_vmir_compiled_fn(
                        program,
                        compiled,
                        &self.layout,
                        &mut em,
                    )
                    .is_ok()
                    {
                        em.into_lines()
                    } else {
                        Vec::new()
                    }
                } else {
                    let cfa = &analysis.fns[cid as usize];
                    let (val_offs, _scratch_sz, _, outer_rel) =
                        crate::uchiguri::color_fn_scratch(program, cf, cfa, &analysis.fn_clobbers);
                    let fidx = self.frame_idx_by_fn_id.get(&cid).copied();
                    let sbase = fidx
                        .map(|i| self.layout.fn_frames[i].scratch_base)
                        .unwrap_or(self.layout.ram_end);
                    self.layout.fn_scratch_bases.insert(cid, sbase);
                    self.layout.fn_val_offsets.insert(cid, val_offs);
                    if let Some(rel) = outer_rel {
                        self.layout
                            .fn_outer_ix_spill_addrs
                            .insert(cid, sbase.wrapping_add(rel));
                    }
                    crate::codegen::emit_legacy_fn_for_probe(
                        program,
                        analysis,
                        &self.layout,
                        &self.plan,
                        opts,
                        cf,
                    )
                    .map(|em| {
                        em.into_lines()
                            .into_iter()
                            .filter(|l| {
                                !matches!(&l.item, LirItem::Equ(name, _) if name == "__aun_ram")
                            })
                            .collect()
                    })
                    .unwrap_or_default()
                };
                self.callee_lir_cache.insert(cid, lines);
            }
            if let Some(lines) = self.callee_lir_cache.get(&cid) {
                stubs.extend(lines.iter().cloned());
            }
        }
        stubs
    }

    /// Compares exact post-peephole LIR costs of Legacy vs VMIR for function `fi`, returning
    /// `Some((legacy_cost, vmir_cost))` when both lower cleanly.
    pub(crate) fn compare_fn(
        &mut self,
        program: &IrProgram,
        analysis: &ProgramAnalysis,
        opts: &CompileOptions,
        fi: usize,
        compiled: &VmirCompiledFn,
    ) -> Option<(FnLirCost, FnLirCost)> {
        let func = &program.functions[fi];
        let fa = &analysis.fns[fi];
        let sym = z80_sym(&func.name);
        let size_mode =
            program.fn_opt_goal(func.id) == OptGoal::Size && func.cycle_budget.is_none();

        // 1. Populate exact single-function Legacy locals + scratch layout for `fi`.
        let (rel_offs, loc_sz) = crate::uchiguri::color_fn_locals(program, func, fa);
        let (val_offs, scratch_sz, ded_bytes, outer_ix_spill_rel) =
            crate::uchiguri::color_fn_scratch(program, func, fa, &analysis.fn_clobbers);
        let fn_base = self.probe_fn_base;
        for (slot_idx, &rel) in rel_offs.iter().enumerate() {
            self.layout
                .slot_addrs
                .insert((func.id, slot_idx as SlotId), fn_base.wrapping_add(rel));
        }
        let scratch_base = fn_base.wrapping_add(loc_sz);
        self.layout.fn_scratch_bases.insert(func.id, scratch_base);
        self.layout.fn_val_offsets.insert(func.id, val_offs);
        if let Some(rel) = outer_ix_spill_rel {
            self.layout
                .fn_outer_ix_spill_addrs
                .insert(func.id, scratch_base.wrapping_add(rel));
        } else {
            self.layout.fn_outer_ix_spill_addrs.remove(&func.id);
        }
        let sb_lo = scratch_base.wrapping_add(ded_bytes);
        let sb_hi = scratch_base.wrapping_add(scratch_sz);
        let mut legacy_sb: HashMap<String, (u16, u16)> = HashMap::new();
        if sb_hi > sb_lo {
            self.layout
                .fn_sb_scratch_ranges
                .insert(func.id, (sb_lo, sb_hi));
            legacy_sb.insert(sym.clone(), (sb_lo, sb_hi));
        } else {
            self.layout.fn_sb_scratch_ranges.remove(&func.id);
        }
        let frame_idx = *self.frame_idx_by_fn_id.get(&func.id)?;
        self.layout.fn_frames[frame_idx].locals_base = fn_base;
        self.layout.fn_frames[frame_idx].locals_size = loc_sz;
        self.layout.fn_frames[frame_idx].scratch_base = scratch_base;
        self.layout.fn_frames[frame_idx].scratch_size = scratch_sz;
        self.layout.ram_end = scratch_base.wrapping_add(scratch_sz).wrapping_add(16);

        // 2. Emit & peephole-optimize Legacy LIR (including direct callee stubs so Stage-2
        //    inter-procedural peepholes see exact callee register preservation).
        let callee_stubs = self.collect_callee_stubs(program, analysis, opts, func);
        let legacy_raw = crate::codegen::emit_legacy_fn_for_probe(
            program,
            analysis,
            &self.layout,
            &self.plan,
            opts,
            func,
        )
        .ok()?;
        let mut legacy_lines = legacy_raw.into_lines();
        legacy_lines.extend(callee_stubs.iter().cloned());
        let legacy_raw = LirEmission::from_lines(legacy_lines);
        let mut legacy_priv_vec: Vec<(u16, u16)> = Vec::new();
        if scratch_sz > 0 {
            legacy_priv_vec.push((scratch_base, scratch_base.wrapping_add(scratch_sz)));
        }
        for (slot_idx, local) in func.locals.iter().enumerate() {
            if !fa.escaped_locals.get(slot_idx).copied().unwrap_or(true)
                && let Some(&addr) = self.layout.slot_addrs.get(&(func.id, local.id))
            {
                let sz = program.type_size(&local.ty);
                if sz > 0 {
                    legacy_priv_vec.push((addr, addr.wrapping_add(sz)));
                }
            }
        }
        let mut legacy_priv = HashMap::new();
        legacy_priv.insert(sym.clone(), legacy_priv_vec);
        let mut legacy_no_bc = HashSet::new();
        if !analysis.fn_clobbers[fi].contains(RegMask::BC) {
            legacy_no_bc.insert(sym.clone());
        }
        let legacy_opt = crate::peephole::optimize_lir_full_with_goal(
            legacy_raw,
            &legacy_priv,
            &legacy_sb,
            &legacy_no_bc,
            None,
            size_mode,
        );
        let mut legacy_items = extract_fn_items(&sym, legacy_opt.into_lines());
        relax_jp_to_jr(&mut legacy_items);
        let legacy_cost = measure_lir_cost(&legacy_items, loc_sz.saturating_add(scratch_sz));

        // 3. Emit & peephole-optimize VMIR LIR.
        self.layout.fn_frames[frame_idx].locals_base = fn_base;
        self.layout.fn_frames[frame_idx].locals_size = compiled.frame_bytes;
        self.layout.fn_frames[frame_idx].scratch_base = fn_base.wrapping_add(compiled.frame_bytes);
        self.layout.fn_frames[frame_idx].scratch_size = 0;
        let mut vmir_raw = LirEmission::new();
        vmir_raw
            .emit_item(LirItem::Equ("__aun_ram".to_string(), self.layout.ram_base))
            .ok()?;
        crate::vmir::lower::emit_vmir_compiled_fn(program, compiled, &self.layout, &mut vmir_raw)
            .ok()?;
        let mut vmir_lines = vmir_raw.into_lines();
        vmir_lines.extend(callee_stubs);
        let vmir_raw = LirEmission::from_lines(vmir_lines);
        let mut vmir_priv_vec: Vec<(u16, u16)> = Vec::new();
        for slot in &compiled.vmir.frame_slots {
            if !slot.addr_taken
                && slot.size > 0
                && let Some(&rel_off) = compiled.slot_offsets.get(&slot.id)
            {
                let addr = fn_base.wrapping_add(rel_off);
                vmir_priv_vec.push((addr, addr.wrapping_add(slot.size)));
            }
        }
        let mut vmir_priv = HashMap::new();
        vmir_priv.insert(sym.clone(), vmir_priv_vec);
        let mut vmir_no_bc = HashSet::new();
        if !compiled.clobber_mask.contains(RegMask::BC) {
            vmir_no_bc.insert(sym.clone());
        }
        let empty_sb = HashMap::new();
        let vmir_opt = crate::peephole::optimize_lir_full_with_goal(
            vmir_raw,
            &vmir_priv,
            &empty_sb,
            &vmir_no_bc,
            None,
            size_mode,
        );
        let mut vmir_items = extract_fn_items(&sym, vmir_opt.into_lines());
        relax_jp_to_jr(&mut vmir_items);
        let vmir_cost = measure_lir_cost(&vmir_items, compiled.frame_bytes);

        Some((legacy_cost, vmir_cost))
    }
}

/// Decides whether to adopt VMIR over Legacy based on exact post-peephole costs, optimization
/// goal (`OptGoal`), and whether shadow registers were enabled by default, target, or per-function.
pub(crate) fn should_adopt_vmir(
    legacy: FnLirCost,
    vmir: FnLirCost,
    goal: OptGoal,
    scope: ShadowOptIn,
) -> bool {
    if goal == OptGoal::Size {
        // Under OptGoal::Size (including per-function `#[opt(size)]`), guarantee ZERO code-size
        // bloat regardless of default-ON, target `allow_regs`, or per-function `#[allow_regs]`,
        // and refuse to trade away large loop speed regressions for a couple of bytes.
        if vmir.bytes > legacy.bytes {
            return false;
        }
        if vmir.weighted_tstates <= legacy.weighted_tstates {
            return vmir.bytes < legacy.bytes
                || vmir.weighted_tstates < legacy.weighted_tstates
                || vmir.frame_bytes < legacy.frame_bytes;
        }
        let saved_bytes = legacy.bytes - vmir.bytes;
        let min_saved = (legacy.bytes / 10).max(4);
        let max_ts = legacy
            .weighted_tstates
            .saturating_add(legacy.weighted_tstates / 5);
        return saved_bytes >= min_saved && vmir.weighted_tstates <= max_ts;
    }

    // Strictly smaller or equal bytes with strictly faster weighted T-states (or strictly smaller
    // bytes with equal/better T-states) is always a clear win under every scope.
    if (vmir.bytes <= legacy.bytes && vmir.weighted_tstates < legacy.weighted_tstates)
        || (vmir.bytes < legacy.bytes && vmir.weighted_tstates <= legacy.weighted_tstates)
    {
        return true;
    }

    match scope {
        ShadowOptIn::Default | ShadowOptIn::Target => {
            // Allow bounded speed-vs-size expansion only when loop-weighted T-states improve
            // meaningfully (>= 10% and >= 40 weighted T-states) and each extra byte pays for
            // itself (>= 16 weighted T-states saved per extra byte, capped at +20% / 32B).
            let ts_saved = legacy
                .weighted_tstates
                .saturating_sub(vmir.weighted_tstates);
            let extra_bytes = vmir.bytes.saturating_sub(legacy.bytes);
            let min_ts_gain = (legacy.weighted_tstates / 10).max(40);
            let max_extra_bytes = (legacy.bytes / 5).clamp(4, 32);
            ts_saved >= min_ts_gain
                && extra_bytes <= max_extra_bytes
                && ts_saved >= (extra_bytes as u64).saturating_mul(16)
        }
        ShadowOptIn::Function => {
            // Per-function `#[allow_regs(...)]` expresses explicit local intent, while still
            // protecting against severe code-size bloat with no runtime or RAM benefit.
            let ts_saved = legacy
                .weighted_tstates
                .saturating_sub(vmir.weighted_tstates);
            let extra_bytes = vmir.bytes.saturating_sub(legacy.bytes);
            let max_extra_bytes = (legacy.bytes / 4).clamp(8, 36);
            extra_bytes <= max_extra_bytes
                && (ts_saved > 0
                    || vmir.frame_bytes < legacy.frame_bytes
                    || vmir.bytes <= legacy.bytes)
        }
    }
}

/// Extracts only the items belonging to function `sym` (dropping trailing appended callee stubs).
fn extract_fn_items(sym: &str, lines: Vec<LirLine>) -> Vec<LirItem> {
    let prefix = format!("{sym}_");
    let mut in_fn = false;
    let mut out = Vec::new();
    for line in lines {
        if let LirItem::Label(ref lbl) = line.item {
            if lbl == sym {
                in_fn = true;
            } else if in_fn && !lbl.starts_with(&prefix) {
                break;
            }
        }
        if in_fn {
            out.push(line.item);
        }
    }
    out
}

fn align_up(addr: u16, align: u16) -> u16 {
    if align <= 1 {
        return addr;
    }
    let rem = addr % align;
    if rem == 0 {
        addr
    } else {
        addr.wrapping_add(align - rem)
    }
}

/// Computes exact natural-loop nesting weights (`10^min(depth, 3)`) directly on the final
/// post-peephole, post-relaxation LIR stream using dominator-verified back-edges, guaranteeing
/// 100% apples-to-apples weighting between Legacy and VMIR without false loops from cold-block
/// layout reordering.
fn compute_lir_loop_weights(items: &[LirItem]) -> Vec<u64> {
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    // 1. Partition `items` into basic blocks at every `Label` and after every terminator.
    let mut is_leader = vec![false; n];
    is_leader[0] = true;
    for (i, item) in items.iter().enumerate() {
        match item {
            LirItem::Label(_) => is_leader[i] = true,
            LirItem::Inst(
                LirInst::Jp { .. }
                | LirInst::Jr { .. }
                | LirInst::Djnz(_)
                | LirInst::JpInd(_)
                | LirInst::Ret(_)
                | LirInst::Reti
                | LirInst::Retn,
            ) => {
                if i + 1 < n {
                    is_leader[i + 1] = true;
                }
            }
            _ => {}
        }
    }
    let mut bb_ranges: Vec<(usize, usize)> = Vec::new();
    let mut item_to_bb = vec![0usize; n];
    let mut label_to_bb: HashMap<&str, usize> = HashMap::new();
    let mut start = 0usize;
    for i in 0..n {
        if i > 0 && is_leader[i] {
            bb_ranges.push((start, i));
            start = i;
        }
        let bi = bb_ranges.len();
        item_to_bb[i] = bi;
        if let LirItem::Label(lbl) = &items[i] {
            label_to_bb.insert(lbl.as_str(), bi);
        }
    }
    bb_ranges.push((start, n));
    let nb = bb_ranges.len();
    if nb <= 1 || nb > 256 {
        return vec![1u64; n];
    }

    // 2. Build intra-function CFG edges (`succs` and `preds`).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, &(s, e)) in bb_ranges.iter().enumerate() {
        let last_inst = items[s..e].iter().rev().find_map(|it| match it {
            LirItem::Inst(inst) => Some(inst),
            _ => None,
        });
        let mut add_edge = |to: usize| {
            if !succs[bi].contains(&to) {
                succs[bi].push(to);
                preds[to].push(bi);
            }
        };
        match last_inst {
            Some(LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target }) => {
                if let Some(&t) = label_to_bb.get(target.as_str()) {
                    add_edge(t);
                }
            }
            Some(
                LirInst::Jp {
                    cond: Some(_),
                    target,
                }
                | LirInst::Jr {
                    cond: Some(_),
                    target,
                }
                | LirInst::Djnz(target),
            ) => {
                if let Some(&t) = label_to_bb.get(target.as_str()) {
                    add_edge(t);
                }
                if bi + 1 < nb {
                    add_edge(bi + 1);
                }
            }
            Some(LirInst::Ret(None) | LirInst::Reti | LirInst::Retn | LirInst::JpInd(_)) => {}
            _ => {
                if bi + 1 < nb {
                    add_edge(bi + 1);
                }
            }
        }
    }

    // 3. Find reachable blocks from entry block `0`.
    let mut reachable = vec![false; nb];
    let mut stack = vec![0usize];
    reachable[0] = true;
    while let Some(u) = stack.pop() {
        for &v in &succs[u] {
            if !reachable[v] {
                reachable[v] = true;
                stack.push(v);
            }
        }
    }

    // 4. Exact dominators over bitsets (`nb <= 256` -> 4x u64 words, converges in 2-4 iters).
    let words = nb.div_ceil(64);
    let mut all_bits = vec![!0u64; words];
    let rem = nb % 64;
    if rem != 0 {
        all_bits[words - 1] = (1u64 << rem) - 1;
    }
    let mut dom = vec![all_bits.clone(); nb];
    dom[0] = vec![0u64; words];
    dom[0][0] = 1u64;
    for _ in 0..32 {
        let mut changed = false;
        for b in 1..nb {
            if !reachable[b] {
                continue;
            }
            let mut next = all_bits.clone();
            let mut any_pred = false;
            for &p in &preds[b] {
                if !reachable[p] {
                    continue;
                }
                any_pred = true;
                for w in 0..words {
                    next[w] &= dom[p][w];
                }
            }
            if !any_pred {
                continue;
            }
            next[b / 64] |= 1u64 << (b % 64);
            if next != dom[b] {
                dom[b] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // 5. Collect true natural loops (back-edges `u -> h` where `h` dominates `u`), merging
    //    latches that share header `h`.
    let mut header_bodies: HashMap<usize, Vec<bool>> = HashMap::new();
    for u in 0..nb {
        if !reachable[u] {
            continue;
        }
        for &h in &succs[u] {
            if (dom[u][h / 64] & (1u64 << (h % 64))) != 0 {
                let body = header_bodies.entry(h).or_insert_with(|| vec![false; nb]);
                body[h] = true;
                if !body[u] {
                    body[u] = true;
                    let mut wl = vec![u];
                    while let Some(x) = wl.pop() {
                        for &p in &preds[x] {
                            if reachable[p] && !body[p] {
                                body[p] = true;
                                wl.push(p);
                            }
                        }
                    }
                }
            }
        }
    }

    let mut bb_depth = vec![0u32; nb];
    for body in header_bodies.values() {
        for (bi, &in_loop) in body.iter().enumerate() {
            if in_loop {
                bb_depth[bi] = bb_depth[bi].saturating_add(1);
            }
        }
    }
    (0..n)
        .map(|i| 10u64.pow(bb_depth[item_to_bb[i]].min(3)))
        .collect()
}

fn inst_bytes_and_tstates(inst: &LirInst, dummy_syms: &HashMap<String, i32>) -> (u32, u32) {
    // Block repeat instructions (`ldir`/`lddr`/`cpir`/`cpdr`) represent an inner loop; model
    // them at the same 10-iteration representative count (`21T * 10 = 210T`) used for explicit
    // LIR backward-branch loops so `ldir` and scalar byte loops compare fairly.
    if matches!(inst, LirInst::Ldir | LirInst::Lddr) {
        return (2, 210);
    }
    if let LirInst::Raw(raw) = inst {
        let code = raw.split(';').next().unwrap_or(raw).trim();
        if code.eq_ignore_ascii_case("ldir") || code.eq_ignore_ascii_case("lddr") {
            return (2, 210);
        }
        let bytes = inst.byte_len() as u32;
        if let Some((mn, rest)) = code
            .split_once(char::is_whitespace)
            .map(|(m, r)| (m, r.trim()))
            .or_else(|| (!code.is_empty()).then_some((code, "")))
        {
            let ops: Vec<String> = if rest.is_empty() {
                Vec::new()
            } else {
                rest.split(',').map(|s| s.trim().to_string()).collect()
            };
            if let Ok((enc, ts)) = crate::asm::encode_inst(
                &mn.to_ascii_lowercase(),
                &ops,
                0,
                dummy_syms,
                "",
                None,
                false,
            ) {
                return (enc.len() as u32, ts as u32);
            }
        }
        return (bytes, 8);
    }
    match crate::asm::typed::encode_lir(inst, 0, dummy_syms, "", None, false) {
        Ok((enc, ts)) => (enc.len() as u32, ts as u32),
        Err(_) => (inst.byte_len() as u32, 8),
    }
}

fn measure_lir_cost(items: &[LirItem], frame_bytes: u16) -> FnLirCost {
    let dummy_syms = HashMap::new();
    let weights = compute_lir_loop_weights(items);
    let mut bytes = 0u32;
    let mut weighted_tstates = 0u64;
    for (i, item) in items.iter().enumerate() {
        match item {
            LirItem::Inst(inst) => {
                let (b, ts) = inst_bytes_and_tstates(inst, &dummy_syms);
                bytes = bytes.saturating_add(b);
                weighted_tstates =
                    weighted_tstates.saturating_add(weights[i].saturating_mul(ts as u64));
            }
            LirItem::DataBytes(_) | LirItem::DataWords(_) => {
                bytes = bytes.saturating_add(item.byte_len() as u32);
            }
            _ => {}
        }
    }
    FnLirCost {
        bytes,
        weighted_tstates,
        frame_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_goal_never_permits_code_bloat_under_any_scope() {
        let legacy = FnLirCost {
            bytes: 100,
            weighted_tstates: 2000,
            frame_bytes: 8,
        };
        let bloated = FnLirCost {
            bytes: 101,
            weighted_tstates: 1200,
            frame_bytes: 0,
        };
        for scope in [
            ShadowOptIn::Default,
            ShadowOptIn::Target,
            ShadowOptIn::Function,
        ] {
            assert!(!should_adopt_vmir(legacy, bloated, OptGoal::Size, scope));
        }
        let smaller = FnLirCost {
            bytes: 98,
            weighted_tstates: 1950,
            frame_bytes: 4,
        };
        assert!(should_adopt_vmir(
            legacy,
            smaller,
            OptGoal::Size,
            ShadowOptIn::Default
        ));
        let slow_tiny_save = FnLirCost {
            bytes: 98,
            weighted_tstates: 3500,
            frame_bytes: 4,
        };
        assert!(!should_adopt_vmir(
            legacy,
            slow_tiny_save,
            OptGoal::Size,
            ShadowOptIn::Default
        ));
    }

    #[test]
    fn speed_goal_rejects_bloated_target_allow_regs_and_accepts_real_loop_wins() {
        // Case A (#990): sp_xor8_fast-like bloat (+77B) must be rejected even under Target scope.
        let legacy_a = FnLirCost {
            bytes: 104,
            weighted_tstates: 1200,
            frame_bytes: 4,
        };
        let vmir_a = FnLirCost {
            bytes: 181,
            weighted_tstates: 1150,
            frame_bytes: 0,
        };
        assert!(!should_adopt_vmir(
            legacy_a,
            vmir_a,
            OptGoal::Speed,
            ShadowOptIn::Target
        ));
        assert!(!should_adopt_vmir(
            legacy_a,
            vmir_a,
            OptGoal::Speed,
            ShadowOptIn::Function
        ));

        // Hot loop win: +4B for 35% fewer loop T-states is accepted under Default and Target.
        let legacy_hot = FnLirCost {
            bytes: 80,
            weighted_tstates: 2000,
            frame_bytes: 6,
        };
        let vmir_hot = FnLirCost {
            bytes: 84,
            weighted_tstates: 1300,
            frame_bytes: 0,
        };
        assert!(should_adopt_vmir(
            legacy_hot,
            vmir_hot,
            OptGoal::Speed,
            ShadowOptIn::Default
        ));
        assert!(should_adopt_vmir(
            legacy_hot,
            vmir_hot,
            OptGoal::Speed,
            ShadowOptIn::Target
        ));
    }
}
