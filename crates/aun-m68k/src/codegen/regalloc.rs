//! Cross-block (`a6`/`a4`) and intra-block (`a2`/`a3`, `d2`) pointer/scalar register
//! allocation and `FieldAddr` -> `d16(An)` displacement folding for Motorola 68000.
//!
//! Reuses shared `aun_ir::cfg::Cfg`, `aun_ir::analysis::{LoopInfo, SsaLiveness}`, and
//! `aun_ir::regalloc::intra::collect_bb_local_uses`.

use crate::layout::type_size;
use aun_ir::analysis::{LoopInfo, SsaLiveness};
use aun_ir::cfg::Cfg;
use aun_ir::regalloc::intra::collect_bb_local_uses;
use aun_ir::{
    BasicBlock, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Caller-saved address registers kept free of non-call instruction clobbers (`a2`, `a3`).
/// Callee-saved `a4` and `a6` are reserved for cross-block pointer pinning (`CrossBlockAregPlan`).
pub(super) const SCRATCH_AREGS: [&str; 2] = ["a2", "a3"];

/// Result of cross-block callee-saved address register (`a6`, `a4`) allocation for a function.
#[derive(Debug, Default)]
pub(super) struct CrossBlockAregPlan {
    /// Non-escaped `IrType::Ref` `LocalSlot`s pinned in callee-saved `a6`/`a4`.
    pub(super) slot_aregs: HashMap<SlotId, &'static str>,
    /// Cross-block 4-byte pointer SSA `ValueId`s pinned in callee-saved `a6`/`a4`.
    pub(super) val_aregs: HashMap<ValueId, &'static str>,
    /// `LoadLocal` destinations zero-cost aliased to an already-pinned immutable `Ref` slot reg.
    pub(super) zero_copy_load_vals: HashSet<ValueId>,
    /// Distinct callee-saved `An` registers used (in deterministic save order).
    pub(super) used_aregs: Vec<&'static str>,
}

/// Raw function-wide `FieldAddr` chain summary and immutable `Ref` parameter load mapping.
#[derive(Debug, Default)]
pub(super) struct FieldChainSummary {
    /// Transitive `FieldAddr` resolution: `field_val -> (root_base, total_disp_0_to_32767)`.
    pub(super) transitive: HashMap<ValueId, (ValueId, i16)>,
    /// Direct `FieldAddr` operand edge: `field_val -> direct_base`.
    pub(super) direct_base: HashMap<ValueId, ValueId>,
    /// `LoadLocal` values reading an unmodified, non-escaped `IrType::Ref` parameter slot.
    pub(super) imm_ref_slots: HashMap<ValueId, SlotId>,
    /// Defining `(bb_idx, inst_idx)` for each `ValueId` in the function.
    pub(super) def_loc: HashMap<ValueId, (usize, usize)>,
}

/// Collects transitive `FieldAddr` chains fitting signed 16-bit displacement (`0..=32767`)
/// and unmodified non-escaped `IrType::Ref` parameter loads in a single linear pass.
pub(super) fn collect_field_chains(f: &IrFunction) -> FieldChainSummary {
    let escaped = f.escaped_locals();
    let mut written_slots: HashSet<SlotId> = HashSet::new();
    let mut raw_field: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut direct_base: HashMap<ValueId, ValueId> = HashMap::new();
    let mut def_loc: HashMap<ValueId, (usize, usize)> = HashMap::new();

    for (bi, bb) in f.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_loc.insert(d, (bi, ii));
            }
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    raw_field.insert(*dst, (*base, *byte_offset));
                    direct_base.insert(*dst, *base);
                }
                _ => {}
            }
        }
    }

    let mut imm_ref_slots: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, ty } = inst {
                let s = *slot as usize;
                if s < f.param_count
                    && !escaped.get(s).copied().unwrap_or(true)
                    && !written_slots.contains(slot)
                    && matches!(ty, IrType::Ref { .. })
                {
                    imm_ref_slots.insert(*dst, *slot);
                }
            }
        }
    }

    let mut transitive: HashMap<ValueId, (ValueId, i16)> = HashMap::new();
    for (&dst, &(base, off)) in &raw_field {
        let mut root = base;
        let mut total = u32::from(off);
        for _ in 0..16 {
            if let Some(&(pbase, poff)) = raw_field.get(&root) {
                let next = total + u32::from(poff);
                if next <= 32767 {
                    root = pbase;
                    total = next;
                    continue;
                }
            }
            break;
        }
        if total <= 32767 {
            transitive.insert(dst, (root, total as i16));
        }
    }

    FieldChainSummary {
        transitive,
        direct_base,
        imm_ref_slots,
        def_loc,
    }
}

/// Returns `true` if `v` is only consumed in `inst` in positions where a plain 68000 `An`
/// register is legal (no byte moves, no `tst`/`cmpi`/`and`/`or`/`eor` on `An`).
fn inst_use_allows_areg(program: &IrProgram, inst: &IrInst, v: ValueId) -> bool {
    match inst {
        IrInst::FieldAddr { base, .. } => *base == v,
        IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
        IrInst::LoadPtr { addr, .. } => *addr == v,
        IrInst::StorePtr { addr, val, .. } => *addr == v || *val == v,
        IrInst::MemCopy {
            dst_addr, src_addr, ..
        } => *dst_addr == v || *src_addr == v,
        IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
        IrInst::MemFill { dst_addr, .. } => *dst_addr == v,
        IrInst::MakeSlice { ptr, len, .. } => *ptr == v && *len != v,
        IrInst::StoreLocal { val, ty, .. } => *val == v && type_size(program, ty) == 4,
        IrInst::Call { args, .. } => args.contains(&v),
        IrInst::CallIndirect {
            addr, args, sig, ..
        } => {
            sig.is_some_and(|sid| {
                program.fn_ptr_sigs[sid as usize]
                    .params
                    .iter()
                    .all(|(_, r)| r.is_empty())
            }) && (*addr == v || args.iter().any(|&(a, _)| a == v))
        }
        IrInst::StateTag { machine_addr, .. } => *machine_addr == v,
        IrInst::StateTransition {
            machine_addr,
            field_vals,
            ..
        } => *machine_addr == v && field_vals.iter().all(|&(_, fv, _)| fv != v),
        IrInst::StateDispatch {
            machine_addr, args, ..
        } => *machine_addr == v || args.contains(&v),
        IrInst::PoolAlloc {
            pool_addr,
            init_addr,
            ..
        } => *pool_addr == v || *init_addr == v,
        IrInst::PoolFree {
            pool_addr, handle, ..
        } => *pool_addr == v && *handle != v,
        IrInst::PoolElemAddr {
            pool_addr, handle, ..
        } => *pool_addr == v && *handle != v,
        IrInst::QueuePush {
            queue_addr, val, ..
        } => *queue_addr == v && *val != v,
        IrInst::QueuePop {
            queue_addr,
            out_addr,
            ..
        } => *queue_addr == v || *out_addr == v,
        IrInst::QueueIsEmpty { queue_addr, .. } | IrInst::QueueLen { queue_addr, .. } => {
            *queue_addr == v
        }
        IrInst::Phi { incoming, .. } => incoming.iter().any(|&(_, iv)| iv == v),
        _ => false,
    }
}

/// Allocates callee-saved address registers (`areg_pool`, up to `["a6", "a4"]`) to hot
/// cross-block pointer parameters (e.g. `&mut self`) and cross-block pointer SSA values,
/// crediting transitive `FieldAddr` accesses back to their root base pointer (#993).
pub(super) fn plan_cross_block_aregs(
    program: &IrProgram,
    f: &IrFunction,
    areg_pool: &[&'static str],
    chains: &FieldChainSummary,
    must_be_in_ram: &HashSet<ValueId>,
    even_ptrs: &HashSet<ValueId>,
    val_size: impl Fn(ValueId) -> u16,
) -> CrossBlockAregPlan {
    if areg_pool.is_empty() || f.blocks.is_empty() {
        return CrossBlockAregPlan::default();
    }

    let cfg = Cfg::build(f);
    let loops = LoopInfo::compute(&cfg, f);
    let ssa_live = SsaLiveness::compute(&cfg, f);
    let n_bbs = f.blocks.len();

    let bb_weight: Vec<u64> = (0..n_bbs)
        .map(|bi| 10u64.pow(loops.depth(bi).min(4)))
        .collect();

    // Check which SSA values have ONLY An-legal uses across the whole function,
    // and accumulate per-value loop-weighted uses (crediting transitive FieldAddr uses
    // back to the root base pointer).
    let mut bad_for_areg: HashSet<ValueId> = HashSet::new();
    let mut weighted_uses: HashMap<ValueId, u64> = HashMap::new();
    let mut raw_use_count: HashMap<ValueId, u32> = HashMap::new();
    let mut use_bbs: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    let mut has_loop_use: HashSet<ValueId> = HashSet::new();

    for (bi, bb) in f.blocks.iter().enumerate() {
        let w = bb_weight[bi];
        let in_loop = loops.depth(bi) > 0;
        for inst in &bb.insts {
            if let IrInst::Phi { incoming, .. } = inst {
                for &(_, v) in incoming {
                    if !inst_use_allows_areg(program, inst, v) {
                        bad_for_areg.insert(v);
                    }
                    *weighted_uses.entry(v).or_insert(0) += w;
                    *raw_use_count.entry(v).or_insert(0) += 1;
                    use_bbs.entry(v).or_default().insert(bi);
                    if in_loop {
                        has_loop_use.insert(v);
                    }
                }
                continue;
            }
            inst.for_each_use(|v| {
                if !inst_use_allows_areg(program, inst, v) {
                    bad_for_areg.insert(v);
                }
                let credit_v = if matches!(inst, IrInst::LoadPtr { addr, .. } if *addr == v)
                    || matches!(inst, IrInst::StorePtr { addr, val, .. } if *addr == v && *val != v)
                {
                    chains.transitive.get(&v).map_or(v, |&(root, _)| root)
                } else {
                    v
                };
                *weighted_uses.entry(credit_v).or_insert(0) += w;
                *raw_use_count.entry(credit_v).or_insert(0) += 1;
                use_bbs.entry(credit_v).or_default().insert(bi);
                if in_loop {
                    has_loop_use.insert(credit_v);
                }
            });
        }
        bb.term.for_each_use(|v| {
            let ok = matches!(&bb.term, Terminator::Return(Some(rv)) if *rv == v);
            if !ok {
                bad_for_areg.insert(v);
            }
            *weighted_uses.entry(v).or_insert(0) += w;
            *raw_use_count.entry(v).or_insert(0) += 1;
            use_bbs.entry(v).or_default().insert(bi);
            if in_loop {
                has_loop_use.insert(v);
            }
        });
    }

    // Group immutable Ref parameter loads by SlotId.
    let mut param_slot_loads: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    for (&v, &slot) in &chains.imm_ref_slots {
        param_slot_loads.entry(slot).or_default().push(v);
    }

    enum AregCand {
        ImmRefParam {
            slot: SlotId,
            load_vals: Vec<ValueId>,
        },
        CrossPtrVal {
            val: ValueId,
        },
    }

    let mut cands: Vec<(u64, u32, AregCand, HashSet<usize>)> = Vec::new();
    let mut covered_vals: HashSet<ValueId> = HashSet::new();

    // 1. Immutable Ref parameters (`&self`, `&mut self`, `&mut bus`, ...).
    let mut param_slots: Vec<SlotId> = param_slot_loads.keys().copied().collect();
    param_slots.sort_unstable();
    for slot in param_slots {
        let mut load_vals = param_slot_loads[&slot].clone();
        load_vals.sort_unstable();
        if load_vals
            .iter()
            .any(|v| must_be_in_ram.contains(v) || bad_for_areg.contains(v) || val_size(*v) != 4)
        {
            continue;
        }
        let mut tot_w = 0u64;
        let mut tot_uses = 0u32;
        let mut all_bbs: HashSet<usize> = HashSet::new();
        let mut in_loop = false;
        for &v in &load_vals {
            tot_w = tot_w.saturating_add(weighted_uses.get(&v).copied().unwrap_or(0));
            tot_uses = tot_uses.saturating_add(raw_use_count.get(&v).copied().unwrap_or(0));
            if let Some(bbs) = use_bbs.get(&v) {
                all_bbs.extend(bbs.iter().copied());
            }
            if has_loop_use.contains(&v) {
                in_loop = true;
            }
        }
        // Only justify prologue/epilogue save/restore when the pointer spans multiple blocks
        // or executes inside a loop (single-block leaf functions use caller-saved a2/a3 for free).
        let is_cross_bb = all_bbs.len() >= 2
            || load_vals.iter().any(|v| {
                chains
                    .def_loc
                    .get(v)
                    .is_some_and(|&(db, _)| all_bbs.iter().any(|&ub| ub != db))
            });
        if (is_cross_bb && tot_uses >= 2) || (in_loop && tot_uses >= 1) {
            // Entry parameter bonus (+2) since pinning also eliminates the entry RAM store.
            let score = tot_w.saturating_add(2);
            let live_bbs: HashSet<usize> = (0..n_bbs).collect();
            for &v in &load_vals {
                covered_vals.insert(v);
            }
            cands.push((
                score,
                slot,
                AregCand::ImmRefParam { slot, load_vals },
                live_bbs,
            ));
        }
    }

    // Map each root base pointer to all transitive FieldAddr values rooted at it so
    // `CrossPtrVal` live ranges include intermediate blocks where a folded child FieldAddr
    // is live in `ssa_live` (preventing a second CrossPtrVal from clobbering the register).
    let mut fields_of_root: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    for (&fv, &(root, _)) in &chains.transitive {
        fields_of_root.entry(root).or_default().push(fv);
    }

    // 2. Other cross-block 4-byte non-Phi pointer SSA values (AddrGlobal/AddrLocal/IndexAddr/etc.).
    for (bi, bb) in f.blocks.iter().enumerate() {
        for inst in &bb.insts {
            let Some(dst) = inst.dst() else {
                continue;
            };
            if covered_vals.contains(&dst)
                || must_be_in_ram.contains(&dst)
                || bad_for_areg.contains(&dst)
                || val_size(dst) != 4
                || !can_def_in_areg(program, even_ptrs, inst)
            {
                continue;
            }
            // Don't pin a foldable FieldAddr separately if its root base is already a pointer base.
            if chains.transitive.contains_key(&dst) {
                continue;
            }
            let tot_uses = raw_use_count.get(&dst).copied().unwrap_or(0);
            let in_loop = has_loop_use.contains(&dst);
            let bbs = use_bbs.get(&dst);
            let is_cross_bb = bbs.is_some_and(|s| s.iter().any(|&ub| ub != bi));
            if !((is_cross_bb && tot_uses >= 3) || (in_loop && tot_uses >= 2)) {
                continue;
            }
            let mut live_bbs: HashSet<usize> = HashSet::new();
            live_bbs.insert(bi);
            if let Some(s) = bbs {
                live_bbs.extend(s.iter().copied());
            }
            let child_fields = fields_of_root.get(&dst).map(Vec::as_slice).unwrap_or(&[]);
            for (lbi, _) in f.blocks.iter().enumerate() {
                let live_here = ssa_live.live_in[lbi].contains(&dst)
                    || ssa_live.live_out[lbi].contains(&dst)
                    || child_fields.iter().any(|fv| {
                        ssa_live.live_in[lbi].contains(fv) || ssa_live.live_out[lbi].contains(fv)
                    });
                if live_here {
                    live_bbs.insert(lbi);
                }
            }
            let score = weighted_uses.get(&dst).copied().unwrap_or(0);
            cands.push((
                score,
                100_000 + dst,
                AregCand::CrossPtrVal { val: dst },
                live_bbs,
            ));
        }
    }

    // Deterministic descending priority order: highest loop-weighted score first.
    cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut reg_live_bbs: Vec<HashSet<usize>> = vec![HashSet::new(); areg_pool.len()];
    let mut plan = CrossBlockAregPlan::default();
    let mut used_flags = vec![false; areg_pool.len()];

    for (_, _, cand, live_bbs) in cands {
        let Some(ridx) = reg_live_bbs
            .iter()
            .position(|used| used.is_disjoint(&live_bbs))
        else {
            continue;
        };
        let reg = areg_pool[ridx];
        reg_live_bbs[ridx].extend(live_bbs);
        used_flags[ridx] = true;
        match cand {
            AregCand::ImmRefParam { slot, load_vals } => {
                plan.slot_aregs.insert(slot, reg);
                for v in load_vals {
                    plan.val_aregs.insert(v, reg);
                    plan.zero_copy_load_vals.insert(v);
                }
            }
            AregCand::CrossPtrVal { val } => {
                plan.val_aregs.insert(val, reg);
            }
        }
    }

    for (idx, &used) in used_flags.iter().enumerate() {
        if used {
            plan.used_aregs.push(areg_pool[idx]);
        }
    }
    plan
}

/// Computes the set of `FieldAddr` values foldable across the entire function into `d16(An)`
/// because all of their consumers are `LoadPtr`/`StorePtr`/folded child `FieldAddr` and their
/// root base pointer is pinned in a callee-saved `An` or an immutable parameter slot (#993).
pub(super) fn compute_fn_folded_fields(
    f: &IrFunction,
    chains: &FieldChainSummary,
    fn_val_aregs: &HashMap<ValueId, &'static str>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
) -> HashMap<ValueId, (ValueId, i16)> {
    // Collect candidate FieldAddrs whose root is globally safe across all blocks.
    let mut eligible: HashMap<ValueId, (ValueId, i16)> = HashMap::new();
    for (&v, &(root, disp)) in &chains.transitive {
        if phi_vals.contains(&v) || must_be_in_ram.contains(&v) {
            continue;
        }
        if fn_val_aregs.contains_key(&root) || chains.imm_ref_slots.contains_key(&root) {
            eligible.insert(v, (root, disp));
        }
    }
    filter_foldable_field_set(f, &mut eligible, &chains.direct_base);
    eligible
}

/// Computes same-block `FieldAddr` folding candidates for `bb` (not already in `fn_folded`),
/// to be fed into `plan_bb_regs` so `root_base` gets extended live-range priority in `a2`/`a3`.
pub(super) fn compute_bb_folded_candidates(
    f: &IrFunction,
    bb_idx: usize,
    chains: &FieldChainSummary,
    fn_folded: &HashMap<ValueId, (ValueId, i16)>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    cross_bb_vals: &HashSet<ValueId>,
) -> HashMap<ValueId, (ValueId, i16)> {
    let bb = &f.blocks[bb_idx];
    let mut cands: HashMap<ValueId, (ValueId, i16)> = HashMap::new();
    for inst in &bb.insts {
        if let IrInst::FieldAddr { dst, .. } = inst
            && !fn_folded.contains_key(dst)
            && !phi_vals.contains(dst)
            && !must_be_in_ram.contains(dst)
            && !cross_bb_vals.contains(dst)
            && let Some(&(root, disp)) = chains.transitive.get(dst)
            && !must_be_in_ram.contains(&root)
        {
            cands.insert(*dst, (root, disp));
        }
    }
    if cands.is_empty() {
        return cands;
    }
    // Validate against all uses inside `bb` (they are guaranteed block-local by `!cross_bb_vals`).
    let mut combined = fn_folded.clone();
    combined.extend(cands.iter().map(|(&k, &v)| (k, v)));
    filter_foldable_field_set_in_bb(bb, &mut combined, &chains.direct_base);
    cands.retain(|k, _| combined.contains_key(k));
    cands
}

/// Verifies lifetime safety for same-block `bb_folded_cands` after `plan_bb_regs` completes:
/// a candidate `v -> (root, disp)` is kept iff `root` lives in a register (`fn_val_aregs` or
/// `bb_dst_regs` `a2`/`a3`) OR `root` is an immutable param slot OR `root`'s `.bss` bytes are
/// never overwritten between `def_pos(v)` and `last_use_pos(v)` in `bb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_bb_folded_fields(
    bb: &BasicBlock,
    emit_end: usize,
    fn_folded: &HashMap<ValueId, (ValueId, i16)>,
    bb_cands: &HashMap<ValueId, (ValueId, i16)>,
    chains: &FieldChainSummary,
    fn_val_aregs: &HashMap<ValueId, &'static str>,
    bb_dst_regs: &HashMap<ValueId, &'static str>,
    elided_consts: &HashSet<ValueId>,
    val_addr: impl Fn(ValueId) -> u32,
    val_size: impl Fn(ValueId) -> u16,
) -> HashMap<ValueId, (ValueId, i16)> {
    let mut active = fn_folded.clone();
    if bb_cands.is_empty() {
        return active;
    }

    let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();
    for (i, inst) in bb.insts.iter().enumerate().take(emit_end) {
        if let Some(d) = inst.dst() {
            def_pos.insert(d, i);
        }
        inst.for_each_use(|v| {
            last_use.insert(v, i);
        });
    }

    // Track which candidates pass lifetime verification.
    let mut kept = bb_cands.clone();
    kept.retain(|&v, &mut (root, _)| {
        if fn_val_aregs.contains_key(&root)
            || chains.imm_ref_slots.contains_key(&root)
            || bb_dst_regs.get(&root).is_some_and(|r| r.starts_with('a'))
        {
            return true;
        }
        let Some(&lpos) = last_use.get(&v) else {
            return true;
        };
        if !def_pos.contains_key(&v) {
            return false;
        }
        // Check from root's definition (or block entry if defined in a predecessor) through
        // `lpos` so chained nested FieldAddrs also guarantee root's .bss slot is uncorrupted.
        let start_pos = def_pos.get(&root).map_or(0, |&rp| rp + 1);
        let r_start = val_addr(root);
        let r_end = r_start + u32::from(val_size(root).max(4));
        for j in start_pos..lpos {
            if let Some(d) = bb.insts[j].dst() {
                if d == v
                    || elided_consts.contains(&d)
                    || fn_folded.contains_key(&d)
                    || fn_val_aregs.contains_key(&d)
                    || bb_dst_regs.contains_key(&d)
                {
                    continue;
                }
                let d_start = val_addr(d);
                let d_end = d_start + u32::from(val_size(d).max(1));
                if d_start < r_end && r_start < d_end {
                    return false;
                }
            }
        }
        true
    });

    active.extend(kept);
    // Ensure consistency if any child FieldAddr was dropped while its parent remained.
    filter_foldable_field_set_in_bb(bb, &mut active, &chains.direct_base);
    active
}

fn filter_foldable_field_set(
    f: &IrFunction,
    foldable: &mut HashMap<ValueId, (ValueId, i16)>,
    direct_base: &HashMap<ValueId, ValueId>,
) {
    for _ in 0..8 {
        let mut bad: HashSet<ValueId> = HashSet::new();
        for bb in &f.blocks {
            collect_non_foldable_uses_in_bb(bb, foldable, direct_base, &mut bad);
        }
        if bad.is_empty() {
            break;
        }
        for v in bad {
            foldable.remove(&v);
        }
    }
}

fn filter_foldable_field_set_in_bb(
    bb: &BasicBlock,
    foldable: &mut HashMap<ValueId, (ValueId, i16)>,
    direct_base: &HashMap<ValueId, ValueId>,
) {
    for _ in 0..8 {
        let mut bad: HashSet<ValueId> = HashSet::new();
        collect_non_foldable_uses_in_bb(bb, foldable, direct_base, &mut bad);
        if bad.is_empty() {
            break;
        }
        for v in bad {
            foldable.remove(&v);
        }
    }
}

fn collect_non_foldable_uses_in_bb(
    bb: &BasicBlock,
    foldable: &HashMap<ValueId, (ValueId, i16)>,
    direct_base: &HashMap<ValueId, ValueId>,
    bad: &mut HashSet<ValueId>,
) {
    for inst in &bb.insts {
        if let IrInst::Phi { incoming, .. } = inst {
            for &(_, v) in incoming {
                if foldable.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        inst.for_each_use(|v| {
            if !foldable.contains_key(&v) {
                return;
            }
            let ok = match inst {
                IrInst::LoadPtr { addr, .. } => *addr == v,
                IrInst::StorePtr { addr, val, .. } => *addr == v && *val != v,
                IrInst::FieldAddr { dst, base, .. } => {
                    *base == v
                        && foldable.contains_key(dst)
                        && direct_base.get(dst).copied() == Some(v)
                        && foldable.get(dst).map(|x| x.0) == foldable.get(&v).map(|x| x.0)
                }
                _ => false,
            };
            if !ok {
                bad.insert(v);
            }
        });
    }
    bb.term.for_each_use(|v| {
        if foldable.contains_key(&v) {
            bad.insert(v);
        }
    });
}

/// Returns `true` if `inst` may clobber caller-saved address registers `a2..a4`.
pub(super) fn inst_clobbers_a_scratch(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::InlineAsm(_)
    )
}

/// Returns `true` if `inst` may clobber caller-saved data register `d2` during execution
/// (after reading its own inputs, before producing its own `dst`).
pub(super) fn inst_clobbers_d2(program: &IrProgram, inst: &IrInst) -> bool {
    match inst {
        IrInst::Call { .. }
        | IrInst::CallIndirect { .. }
        | IrInst::ExternCall { .. }
        | IrInst::StateDispatch { .. }
        | IrInst::InlineAsm(_)
        | IrInst::PoolAlloc { .. }
        | IrInst::PoolFree { .. }
        | IrInst::PoolElemAddr { .. }
        | IrInst::QueuePush { .. }
        | IrInst::QueuePop { .. }
        | IrInst::MemSet { .. }
        | IrInst::FixedInt { .. } => true,
        IrInst::Cast { from_ty, to_ty, .. } => {
            matches!(from_ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                || matches!(to_ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
        }
        IrInst::BinOp { op, ty, .. } => {
            matches!(
                op,
                IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem
            ) || matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0)
                || (matches!(op, IrBinOp::Shl | IrBinOp::Shr) && type_size(program, ty) == 4)
        }
        _ => false,
    }
}

/// Returns `true` if `inst` must not read an input operand from `d2` because it loads
/// arbitrary user-specified registers (potentially overwriting `d2` before reading it).
fn inst_forbids_d2_input(program: &IrProgram, inst: &IrInst) -> bool {
    match inst {
        IrInst::InlineAsm(_) | IrInst::ExternCall { .. } => true,
        IrInst::CallIndirect { sig, .. } => sig
            .map(|sid| {
                !program.fn_ptr_sigs[sid as usize]
                    .params
                    .iter()
                    .all(|(_, r)| r.is_empty())
            })
            .unwrap_or(true),
        _ => false,
    }
}

/// Returns `true` if `v` is only consumed in positions where an M68k address register
/// (`a2`/`a3`) is legal on plain 68000 (no byte moves, no `tst`/`cmpi`/`and`/`or`/`eor` on `An`).
fn all_uses_allow_areg(
    program: &IrProgram,
    bb: &BasicBlock,
    use_positions: &[usize],
    v: ValueId,
    bb_folded_cands: &HashMap<ValueId, (ValueId, i16)>,
) -> bool {
    for &pos in use_positions {
        if pos >= bb.insts.len() {
            match &bb.term {
                Terminator::Return(Some(rv)) if *rv == v => continue,
                _ => return false,
            }
        }
        let inst = &bb.insts[pos];
        let ok = if inst_use_allows_areg(program, inst, v) {
            true
        } else {
            // Also allow uses redirected from a folded FieldAddr whose root base is `v`.
            match inst {
                IrInst::LoadPtr { addr, .. } => bb_folded_cands
                    .get(addr)
                    .is_some_and(|&(root, _)| root == v),
                IrInst::StorePtr { addr, val, .. } => {
                    *val != v
                        && bb_folded_cands
                            .get(addr)
                            .is_some_and(|&(root, _)| root == v)
                }
                _ => false,
            }
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Returns `true` if `inst` is a candidate to write directly into an address register.
fn can_def_in_areg(program: &IrProgram, even_ptrs: &HashSet<ValueId>, inst: &IrInst) -> bool {
    match inst {
        IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::IndexAddr { .. }
        | IrInst::SlicePtr { .. } => true,
        IrInst::LoadLocal { ty, .. } => {
            type_size(program, ty) == 4 && matches!(ty, IrType::Ref { .. })
        }
        IrInst::LoadPtr {
            addr, ty, volatile, ..
        } => {
            type_size(program, ty) == 4
                && matches!(ty, IrType::Ref { .. })
                && (*volatile || even_ptrs.contains(addr))
        }
        _ => false,
    }
}

/// Returns `true` if `inst` can write its scalar (1/2/4-byte) result directly into `d2`.
fn can_def_in_d2(program: &IrProgram, even_ptrs: &HashSet<ValueId>, inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { ty, .. } => matches!(type_size(program, ty), 1 | 2 | 4),
        IrInst::ConstBool { .. }
        | IrInst::StateTag { .. }
        | IrInst::QueueIsEmpty { .. }
        | IrInst::QueueLen { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::LoadPtr {
            addr, ty, volatile, ..
        } => {
            let sz = type_size(program, ty);
            sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(addr)))
        }
        IrInst::BinOp { ty, .. } | IrInst::UnOp { ty, .. } => {
            matches!(type_size(program, ty), 1 | 2 | 4)
        }
        IrInst::Cast { to_ty, .. } => matches!(type_size(program, to_ty), 1 | 2 | 4),
        IrInst::FixedInt { base, .. } => matches!(base.byte_size(), 1 | 2 | 4),
        IrInst::Call {
            dst: Some(_), func, ..
        } => matches!(
            type_size(program, &program.functions[*func as usize].ret_ty),
            1 | 2 | 4
        ),
        _ => false,
    }
}

/// Plans intra-block caller-saved register assignments (`a2`/`a3` for pointers, `d2` for scalars)
/// for block-local SSA temporaries in `bb` in $O(|bb|)$ time.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_bb_regs(
    program: &IrProgram,
    bb: &BasicBlock,
    emit_end: usize,
    total_uses: &HashMap<ValueId, usize>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    elided_consts: &HashSet<ValueId>,
    fn_val_aregs: &HashMap<ValueId, &'static str>,
    fn_folded_fields: &HashMap<ValueId, (ValueId, i16)>,
    bb_folded_cands: &HashMap<ValueId, (ValueId, i16)>,
    cur_slot_regs: &HashMap<SlotId, &'static str>,
    even_ptrs: &HashSet<ValueId>,
    val_size: impl Fn(ValueId) -> u16,
) -> HashMap<ValueId, &'static str> {
    let mut info =
        collect_bb_local_uses(bb, None, total_uses, phi_vals, must_be_in_ram, 4, &val_size);

    // Extend root_base use positions across all same-block folded FieldAddr consumers so
    // `a2`/`a3` stay live through the final `d16(An)` LoadPtr/StorePtr (#993).
    for (field_v, &(root_base, _)) in bb_folded_cands {
        if let Some(f_uses) = info.val_use_pos.get(field_v).cloned()
            && !f_uses.is_empty()
        {
            let entry = info.val_use_pos.entry(root_base).or_default();
            entry.extend(f_uses);
            entry.sort_unstable();
            entry.dedup();
        }
    }

    // Precompute prefix sums of clobbering instructions so live-range interference is O(1).
    let n = bb.insts.len();
    let mut a_clob_prefix = vec![0u32; n + 1];
    let mut d2_clob_prefix = vec![0u32; n + 1];
    for (i, inst) in bb.insts.iter().enumerate() {
        a_clob_prefix[i + 1] = a_clob_prefix[i] + u32::from(inst_clobbers_a_scratch(inst));
        d2_clob_prefix[i + 1] = d2_clob_prefix[i] + u32::from(inst_clobbers_d2(program, inst));
    }

    let mut assigned: HashMap<ValueId, &'static str> = HashMap::new();
    // Active expiry index (`last_use_i`) for each caller-saved register.
    // A register with expiry `e <= i` is dead by instruction `i` (usable at `i`, since `i` reads
    // its inputs before writing its destination).
    let mut areg_free_at: [usize; SCRATCH_AREGS.len()] = [0; SCRATCH_AREGS.len()];
    let mut d2_free_at: usize = 0;

    for (i, inst) in bb.insts.iter().enumerate().take(emit_end) {
        let Some(dst) = inst.dst() else {
            continue;
        };
        if !info.local_rem.contains_key(&dst)
            || elided_consts.contains(&dst)
            || fn_val_aregs.contains_key(&dst)
            || fn_folded_fields.contains_key(&dst)
            || bb_folded_cands.contains_key(&dst)
        {
            continue;
        }
        // Skip producers that will be fused directly into a callee-saved `StoreLocal` slot reg.
        if i + 1 < emit_end
            && let IrInst::StoreLocal {
                slot: dst_slot,
                val: st_val,
                ty: st_ty,
            } = &bb.insts[i + 1]
            && cur_slot_regs.contains_key(dst_slot)
            && matches!(type_size(program, st_ty), 1 | 2 | 4)
            && *st_val == dst
            && total_uses.get(&dst).copied().unwrap_or(0) == 1
            && matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor,
                        ..
                    }
            )
        {
            continue;
        }

        let Some(uses) = info.val_use_pos.get(&dst) else {
            continue;
        };
        let Some(&last_use) = uses.last() else {
            continue;
        };
        if last_use <= i {
            continue;
        }
        // Exclusive interior interval `(i, last_use)` clamped to `n`:
        let interior_end = last_use.min(n);

        // 1. Try caller-saved address register (`a2`/`a3`) for 4-byte pointer/address values.
        if val_size(dst) == 4
            && can_def_in_areg(program, even_ptrs, inst)
            && a_clob_prefix[interior_end] == a_clob_prefix[i + 1]
            && all_uses_allow_areg(program, bb, uses, dst, bb_folded_cands)
            && let Some(slot_idx) = areg_free_at.iter().position(|&exp| exp <= i)
        {
            assigned.insert(dst, SCRATCH_AREGS[slot_idx]);
            areg_free_at[slot_idx] = last_use;
            continue;
        }

        // 2. Try caller-saved data register (`d2`) for 1/2/4-byte scalar values.
        if can_def_in_d2(program, even_ptrs, inst)
            && d2_free_at <= i
            && d2_clob_prefix[interior_end] == d2_clob_prefix[i + 1]
            && uses
                .iter()
                .all(|&u| u >= n || !inst_forbids_d2_input(program, &bb.insts[u]))
        {
            // Also disallow `d2` if a `CallIndirect` with reg bindings is used or if `StorePtr`
            // is odd-aligned (already filtered by `must_be_in_ram`).
            assigned.insert(dst, "d2");
            d2_free_at = last_use;
        }
    }

    assigned
}
