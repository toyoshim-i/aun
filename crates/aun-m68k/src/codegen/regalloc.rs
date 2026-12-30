//! Cross-block (`a6`/`a4`) and intra-block (`a2`/`a3`, `d2`) pointer/scalar register
//! allocation and `FieldAddr` -> `d16(An)` displacement folding for Motorola 68000.
//!
//! Reuses shared `aun_ir::cfg::Cfg`, `aun_ir::analysis::{LoopInfo, SsaLiveness}`, and
//! `aun_ir::regalloc::intra::collect_bb_local_uses`.

use super::PhiCopyMap;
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

/// Result of cross-block address register (`a3`/`a2` caller-saved, `a6`/`a4` callee-saved)
/// allocation for a function (#993, #1010).
#[derive(Debug, Default)]
pub(super) struct CrossBlockAregPlan {
    /// Non-escaped `IrType::Ref` `LocalSlot`s pinned in `a3`/`a2`/`a6`/`a4`.
    pub(super) slot_aregs: HashMap<SlotId, &'static str>,
    /// Cross-block 4-byte pointer SSA `ValueId`s pinned in `a3`/`a2`/`a6`/`a4`.
    pub(super) val_aregs: HashMap<ValueId, &'static str>,
    /// `LoadLocal` destinations zero-cost aliased to an already-pinned immutable `Ref` slot reg.
    pub(super) zero_copy_load_vals: HashSet<ValueId>,
    /// Distinct callee-saved `An` registers (`a6`/`a4`) used (in deterministic save order).
    pub(super) used_aregs: Vec<&'static str>,
    /// Blocks in which each cross-block caller-saved `An` (`a2`/`a3`) is live, so `plan_bb_regs`
    /// never clobbers it with intra-block temporaries (#1010).
    pub(super) caller_areg_live_bbs: HashMap<&'static str, HashSet<usize>>,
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

/// Returns `true` if SSA value `v` (or any folded child `FieldAddr` rooted at `v`) is live
/// across a clobbering instruction matching `is_clobber` (`survives_call_args` allows `v` to
/// die AT a `Call`/`StateDispatch` as an argument, e.g. tail-call fast/slow paths, #1010).
fn val_crosses_clobber(
    f: &IrFunction,
    ssa_live: &SsaLiveness,
    v: ValueId,
    child_fields: &[ValueId],
    is_clobber: impl Fn(&IrInst) -> bool,
    survives_call_args: impl Fn(&IrInst) -> bool,
) -> bool {
    let matches_v = |u: ValueId| u == v || child_fields.contains(&u);
    for (bi, bb) in f.blocks.iter().enumerate() {
        let mut live = ssa_live.live_out[bi].contains(&v)
            || child_fields
                .iter()
                .any(|fv| ssa_live.live_out[bi].contains(fv));
        bb.term.for_each_use(|u| {
            if matches_v(u) {
                live = true;
            }
        });
        for inst in bb.insts.iter().rev() {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            if is_clobber(inst) {
                if live {
                    return true;
                }
                if inst.dst().is_some_and(matches_v) && !survives_call_args(inst) {
                    return true;
                }
                if !survives_call_args(inst) {
                    let mut used = false;
                    inst.for_each_use(|u| {
                        if matches_v(u) {
                            used = true;
                        }
                    });
                    if used {
                        return true;
                    }
                }
            }
            if inst.dst().is_some_and(matches_v) {
                live = false;
            }
            inst.for_each_use(|u| {
                if matches_v(u) {
                    live = true;
                }
            });
        }
    }
    false
}

/// Address values that may read their base from the data register of an immutable `Ref` slot at
/// their own uses, i.e. after the last load of that slot, mapped to the register.
///
/// Loads whose register does not keep the slot for that long are dropped from
/// `chains.imm_ref_slots`: another slot is stored to it, or caller-saved `d2` is clobbered.
pub(super) fn plan_late_slot_reads(
    program: &IrProgram,
    f: &IrFunction,
    chains: &mut FieldChainSummary,
    slot_regs: &HashMap<SlotId, &'static str>,
) -> HashMap<ValueId, &'static str> {
    let in_dreg = |slot: &SlotId| slot_regs.get(slot).copied().filter(|r| r.starts_with('d'));
    let mut addrs: HashMap<ValueId, Vec<ValueId>> = chains
        .imm_ref_slots
        .iter()
        .filter(|(_, slot)| in_dreg(slot).is_some())
        .map(|(&v, _)| (v, Vec::new()))
        .collect();
    if addrs.is_empty() {
        return HashMap::new();
    }
    let mut root_of: HashMap<ValueId, ValueId> = addrs.keys().map(|&v| (v, v)).collect();
    let mut written: HashSet<&'static str> = HashSet::new();
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        match inst {
            IrInst::StoreLocal { slot, .. } => written.extend(in_dreg(slot)),
            IrInst::FieldAddr { dst, base, .. } | IrInst::IndexAddr { dst, base, .. } => {
                let base = chains.transitive.get(dst).map_or(base, |(root, _)| root);
                if let Some(&root) = root_of.get(base) {
                    root_of.insert(*dst, root);
                    addrs.entry(root).or_default().push(*dst);
                }
            }
            _ => {}
        }
    }
    let live = SsaLiveness::compute(&Cfg::build(f), f);
    let mut reads = HashMap::new();
    for (root, derived) in addrs {
        let Some(reg) = in_dreg(&chains.imm_ref_slots[&root]) else {
            continue;
        };
        let lost = written.contains(reg)
            || (reg == "d2"
                && val_crosses_clobber(
                    f,
                    &live,
                    root,
                    &derived,
                    |i| inst_clobbers_d2(program, i) || inst_forbids_d2_input(program, i),
                    |i| matches!(i, IrInst::Call { .. } | IrInst::StateDispatch { .. }),
                ));
        if lost {
            chains.imm_ref_slots.remove(&root);
        } else {
            reads.insert(root, reg);
            reads.extend(derived.into_iter().map(|v| (v, reg)));
        }
    }
    reads
}

/// Returns `true` if `slot` (an unmodified immutable parameter slot) is live across any
/// clobbering instruction, computing exact backward slot liveness in $O(|B| + |I|)$ (#1010).
#[allow(clippy::too_many_arguments)]
fn imm_param_slot_crosses_clobber(
    f: &IrFunction,
    cfg: &Cfg,
    ssa_live: &SsaLiveness,
    slot: SlotId,
    load_vals: &[ValueId],
    fields_of_root: &HashMap<ValueId, Vec<ValueId>>,
    is_clobber: impl Fn(&IrInst) -> bool,
    survives_call_args: impl Fn(&IrInst) -> bool,
) -> bool {
    let n_bbs = f.blocks.len();
    let id_to_idx: HashMap<aun_ir::BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut bb_use = vec![false; n_bbs];
    for (bi, bb) in f.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if matches!(inst, IrInst::LoadLocal { slot: s, .. } if *s == slot) {
                bb_use[bi] = true;
                break;
            }
        }
    }
    let mut live_in = bb_use.clone();
    let mut live_out = vec![false; n_bbs];
    loop {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let new_out = cfg
                .succs(f.blocks[bi].id)
                .iter()
                .any(|sid| id_to_idx.get(sid).is_some_and(|&si| live_in[si]));
            if new_out && !live_out[bi] {
                live_out[bi] = true;
                changed = true;
            }
            let new_in = bb_use[bi] || live_out[bi];
            if new_in && !live_in[bi] {
                live_in[bi] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (bi, bb) in f.blocks.iter().enumerate() {
        let mut live = live_out[bi];
        for inst in bb.insts.iter().rev() {
            if is_clobber(inst) && live {
                return true;
            }
            if matches!(inst, IrInst::LoadLocal { slot: s, .. } if *s == slot) {
                live = true;
            }
        }
    }
    for &lv in load_vals {
        let children = fields_of_root.get(&lv).map(Vec::as_slice).unwrap_or(&[]);
        if val_crosses_clobber(f, ssa_live, lv, children, &is_clobber, &survives_call_args) {
            return true;
        }
    }
    false
}

/// Allocates cross-block address registers — preferring caller-saved `caller_areg_pool`
/// (`["a3", "a2"]`) for call-free live ranges and falling back to callee-saved `callee_areg_pool`
/// (`["a6", "a4"]`) — to hot pointer parameters (e.g. `&mut self`) and cross-block pointer SSA
/// values, crediting transitive `FieldAddr` accesses back to their root base pointer (#993, #1010).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_cross_block_aregs(
    program: &IrProgram,
    f: &IrFunction,
    caller_areg_pool: &[&'static str],
    callee_areg_pool: &[&'static str],
    chains: &FieldChainSummary,
    must_be_in_ram: &HashSet<ValueId>,
    even_ptrs: &HashSet<ValueId>,
    val_size: impl Fn(ValueId) -> u16,
) -> CrossBlockAregPlan {
    if (caller_areg_pool.is_empty() && callee_areg_pool.is_empty()) || f.blocks.is_empty() {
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

    // Map each root base pointer to all transitive FieldAddr values rooted at it so
    // `CrossPtrVal` live ranges include intermediate blocks where a folded child FieldAddr
    // is live in `ssa_live` (preventing a second CrossPtrVal from clobbering the register).
    let mut fields_of_root: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    for (&fv, &(root, _)) in &chains.transitive {
        fields_of_root.entry(root).or_default().push(fv);
    }

    let mut cands: Vec<(u64, u32, AregCand, HashSet<usize>, bool)> = Vec::new();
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
        let is_cross_bb = all_bbs.len() >= 2
            || load_vals.iter().any(|v| {
                chains
                    .def_loc
                    .get(v)
                    .is_some_and(|&(db, _)| all_bbs.iter().any(|&ub| ub != db))
            });
        let crosses_a = imm_param_slot_crosses_clobber(
            f,
            &cfg,
            &ssa_live,
            slot,
            &load_vals,
            &fields_of_root,
            inst_clobbers_a_scratch,
            |inst| matches!(inst, IrInst::Call { .. } | IrInst::StateDispatch { .. }),
        );
        // Justify pinning when spanning multiple blocks or inside a loop (or even 1-block >= 2
        // uses when a zero-cost caller-saved `a3`/`a2` is available).
        if (is_cross_bb && tot_uses >= 2)
            || (in_loop && tot_uses >= 1)
            || (!crosses_a && !caller_areg_pool.is_empty() && tot_uses >= 2)
        {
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
                crosses_a,
            ));
        }
    }

    // 2. Other cross-block (or same-block call-spanning) 4-byte non-Phi pointer SSA values
    // (AddrGlobal/AddrLocal/IndexAddr/etc.).
    for (bi, bb) in f.blocks.iter().enumerate() {
        let mut a_clob_prefix = vec![0u32; bb.insts.len() + 1];
        let mut last_use_in_bb: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            a_clob_prefix[ii + 1] = a_clob_prefix[ii] + u32::from(inst_clobbers_a_scratch(inst));
            inst.for_each_use(|v| {
                let credit_v = if matches!(inst, IrInst::LoadPtr { addr, .. } if *addr == v)
                    || matches!(inst, IrInst::StorePtr { addr, val, .. } if *addr == v && *val != v)
                {
                    chains.transitive.get(&v).map_or(v, |&(root, _)| root)
                } else {
                    v
                };
                last_use_in_bb.insert(credit_v, ii);
            });
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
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
            let spans_call_in_bb = last_use_in_bb
                .get(&dst)
                .is_some_and(|&lu| lu > ii && a_clob_prefix[lu] > a_clob_prefix[ii + 1]);
            if !((is_cross_bb && tot_uses >= 3)
                || (in_loop && tot_uses >= 2)
                || (spans_call_in_bb && tot_uses >= 3))
            {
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
            let crosses_a = val_crosses_clobber(
                f,
                &ssa_live,
                dst,
                child_fields,
                inst_clobbers_a_scratch,
                |inst| matches!(inst, IrInst::Call { .. } | IrInst::StateDispatch { .. }),
            );
            let score = weighted_uses.get(&dst).copied().unwrap_or(0);
            cands.push((
                score,
                100_000 + dst,
                AregCand::CrossPtrVal { val: dst },
                live_bbs,
                crosses_a,
            ));
        }
    }

    // Deterministic descending priority order: highest loop-weighted score first.
    cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut caller_live_bbs: Vec<HashSet<usize>> = vec![HashSet::new(); caller_areg_pool.len()];
    let mut callee_live_bbs: Vec<HashSet<usize>> = vec![HashSet::new(); callee_areg_pool.len()];
    let mut plan = CrossBlockAregPlan::default();
    let mut callee_used_flags = vec![false; callee_areg_pool.len()];

    for (_, _, cand, live_bbs, crosses_a) in cands {
        // Prefer zero-prologue caller-saved `a3`/`a2` whenever live range never crosses a call.
        let assigned_reg = if !crosses_a
            && let Some(cidx) = caller_live_bbs
                .iter()
                .position(|used| used.is_disjoint(&live_bbs))
        {
            caller_live_bbs[cidx].extend(live_bbs);
            Some(caller_areg_pool[cidx])
        } else if let Some(ridx) = callee_live_bbs
            .iter()
            .position(|used| used.is_disjoint(&live_bbs))
        {
            callee_live_bbs[ridx].extend(live_bbs);
            callee_used_flags[ridx] = true;
            Some(callee_areg_pool[ridx])
        } else {
            None
        };
        let Some(reg) = assigned_reg else {
            continue;
        };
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

    for (idx, &used) in callee_used_flags.iter().enumerate() {
        if used {
            plan.used_aregs.push(callee_areg_pool[idx]);
        }
    }
    for (idx, bbs) in caller_live_bbs.into_iter().enumerate() {
        if !bbs.is_empty() {
            plan.caller_areg_live_bbs.insert(caller_areg_pool[idx], bbs);
        }
    }
    plan
}

/// Folded `IndexAddr(..., elem_size=1/2/4)` lowered directly into 68000 `d8(An, Xn.w/l)` (#1002).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FoldedIndexAddr {
    pub(crate) base: ValueId,
    pub(crate) index: ValueId,
    pub(crate) disp8: i8,
    pub(crate) shift: u8,
}

/// Formats a canonical Motorola 68000 `movem.l` register list (e.g. `d5-d7/a4/a6`) (#1004).
pub(super) fn format_movem_reglist(regs: &[&'static str]) -> String {
    let mut d_bits = [false; 8];
    let mut a_bits = [false; 8];
    for &r in regs {
        let bytes = r.as_bytes();
        if bytes.len() == 2 && (b'0'..=b'7').contains(&bytes[1]) {
            let idx = (bytes[1] - b'0') as usize;
            if bytes[0] == b'd' {
                d_bits[idx] = true;
            } else if bytes[0] == b'a' {
                a_bits[idx] = true;
            }
        }
    }
    let mut parts: Vec<String> = Vec::new();
    for (prefix, bits) in [('d', &d_bits), ('a', &a_bits)] {
        let mut i = 0usize;
        while i < 8 {
            if !bits[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i + 1 < 8 && bits[i + 1] {
                i += 1;
            }
            if i > start {
                parts.push(format!("{prefix}{start}-{prefix}{i}"));
            } else {
                parts.push(format!("{prefix}{start}"));
            }
            i += 1;
        }
    }
    parts.join("/")
}

/// Computes same-block `IndexAddr(elem_size=1/2/4)` candidates foldable into 68000 indexed
/// addressing `d8(An, Xn.w/l)` (#1002), along with any block-local `FieldAddr` bases folded
/// into `disp8` (`0..=127`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_bb_folded_index_cands(
    program: &IrProgram,
    bb: &BasicBlock,
    emit_end: usize,
    check_bounds: bool,
    chains: &FieldChainSummary,
    fn_val_regs: &HashMap<ValueId, &'static str>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    cross_bb_vals: &HashSet<ValueId>,
    even_ptrs: &HashSet<ValueId>,
) -> (
    HashMap<ValueId, FoldedIndexAddr>,
    HashMap<ValueId, (ValueId, i16)>,
) {
    let mut raw_cands: HashMap<ValueId, (ValueId, ValueId, u8)> = HashMap::new();
    let mut term_uses: HashSet<ValueId> = HashSet::new();
    bb.term.for_each_use(|v| {
        term_uses.insert(v);
    });
    for inst in bb.insts.iter().take(emit_end) {
        if let IrInst::IndexAddr {
            dst,
            base,
            index,
            elem_size: elem_size @ (1 | 2 | 4),
            len,
            ..
        } = inst
            && (!check_bounds || *len == 0)
            && !phi_vals.contains(dst)
            && !must_be_in_ram.contains(dst)
            && !cross_bb_vals.contains(dst)
            && !fn_val_regs.contains_key(dst)
            && !term_uses.contains(dst)
        {
            raw_cands.insert(*dst, (*base, *index, elem_size.trailing_zeros() as u8));
        }
    }
    if raw_cands.is_empty() {
        return (HashMap::new(), HashMap::new());
    }

    // Reject any candidate consumed by anything other than an aligned/byte `LoadPtr`/`StorePtr`.
    let mut bad: HashSet<ValueId> = HashSet::new();
    let mut has_use: HashSet<ValueId> = HashSet::new();
    for inst in &bb.insts {
        if let IrInst::Phi { incoming, .. } = inst {
            for &(_, v) in incoming {
                if raw_cands.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        inst.for_each_use(|v| {
            if !raw_cands.contains_key(&v) {
                return;
            }
            has_use.insert(v);
            let ok = match inst {
                IrInst::LoadPtr {
                    addr, ty, volatile, ..
                } if *addr == v => {
                    let sz = type_size(program, ty);
                    sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(&v)))
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } if *addr == v && *val != v => {
                    let sz = type_size(program, ty);
                    sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(&v)))
                }
                _ => false,
            };
            if !ok {
                bad.insert(v);
            }
        });
    }
    raw_cands.retain(|k, _| !bad.contains(k) && has_use.contains(k));
    if raw_cands.is_empty() {
        return (HashMap::new(), HashMap::new());
    }

    // Check which block-local `FieldAddr` bases are used ONLY by folded `IndexAddr`s and have
    // a transitive displacement fitting signed 8-bit `0..=127` from an `An`-pinned or immutable
    // root pointer so `self.ram[idx]` folds all the way to `0(a6, d6.l)`.
    let mut field_use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut field_idx_uses: HashMap<ValueId, usize> = HashMap::new();
    for inst in &bb.insts {
        inst.for_each_use(|v| {
            *field_use_counts.entry(v).or_default() += 1;
        });
    }
    bb.term.for_each_use(|v| {
        *field_use_counts.entry(v).or_default() += 1;
    });
    for &(base, _, _) in raw_cands.values() {
        *field_idx_uses.entry(base).or_default() += 1;
    }

    let mut out: HashMap<ValueId, FoldedIndexAddr> = HashMap::new();
    let mut absorbed_fields: HashMap<ValueId, (ValueId, i16)> = HashMap::new();
    for (dst, (base, index, shift)) in raw_cands {
        if let Some(&(root, disp)) = chains.transitive.get(&base)
            && (0..=127).contains(&disp)
            && (fn_val_regs.get(&root).is_some_and(|r| r.starts_with('a'))
                || chains.imm_ref_slots.contains_key(&root))
        {
            out.insert(
                dst,
                FoldedIndexAddr {
                    base: root,
                    index,
                    shift,
                    disp8: disp as i8,
                },
            );
            if !cross_bb_vals.contains(&base)
                && !phi_vals.contains(&base)
                && !must_be_in_ram.contains(&base)
                && field_use_counts.get(&base).copied() == field_idx_uses.get(&base).copied()
            {
                absorbed_fields.insert(base, (root, disp));
            }
        } else {
            out.insert(
                dst,
                FoldedIndexAddr {
                    base,
                    index,
                    shift,
                    disp8: 0,
                },
            );
        }
    }
    (out, absorbed_fields)
}

/// Verifies lifetime safety for same-block `bb_index_cands` after `plan_bb_regs` completes:
/// both `base` and `index` must remain intact from `def_pos(v)` through `last_use(v)` in `bb` (#1002).
#[allow(clippy::too_many_arguments)]
pub(super) fn finalize_bb_folded_index_addrs(
    program: &IrProgram,
    bb: &BasicBlock,
    bb_index_cands: &HashMap<ValueId, FoldedIndexAddr>,
    chains: &FieldChainSummary,
    fn_val_regs: &HashMap<ValueId, &'static str>,
    fn_remat_addrs: &HashMap<ValueId, RematAddr>,
    fn_folded: &HashMap<ValueId, (ValueId, i16)>,
    bb_dst_regs: &HashMap<ValueId, &'static str>,
    elided_consts: &HashSet<ValueId>,
    slot_regs: &HashMap<SlotId, &'static str>,
    slot_range: impl Fn(SlotId) -> (u32, u32),
    val_addr: impl Fn(ValueId) -> u32,
    val_size: impl Fn(ValueId) -> u16,
) -> HashMap<ValueId, FoldedIndexAddr> {
    if bb_index_cands.is_empty() {
        return HashMap::new();
    }
    let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();
    for (i, inst) in bb.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_pos.insert(d, i);
        }
        inst.for_each_use(|v| {
            last_use.insert(v, i);
        });
    }

    // Register allocation knows nothing of the reads added by folding, so a call may still
    // clobber the register, or a store may change the slot whose register `op` shares.
    let fn_reg_lost = |r: &'static str, inst: &IrInst| match inst {
        IrInst::StoreLocal { slot, .. } => slot_regs.get(slot) == Some(&r),
        _ => match r {
            "d2" => inst_clobbers_d2(program, inst),
            "a2" | "a3" => inst_clobbers_a_scratch(inst),
            _ => false,
        },
    };
    let operand_safe = |op: ValueId,
                        lpos: usize,
                        skip_v: ValueId,
                        is_base: bool,
                        folded: &HashMap<ValueId, FoldedIndexAddr>|
     -> bool {
        let start_pos = def_pos.get(&op).map_or(0, |&p| p + 1);
        if let Some(&r) = fn_val_regs.get(&op) {
            return !bb.insts[start_pos..lpos]
                .iter()
                .any(|inst| fn_reg_lost(r, inst));
        }
        if elided_consts.contains(&op)
            || (is_base
                && (chains.imm_ref_slots.contains_key(&op) || fn_remat_addrs.contains_key(&op)))
        {
            return true;
        }
        if let Some(&op_r) = bb_dst_regs.get(&op) {
            // Ensure no instruction between def(op) and lpos clobbers or reassigns `op_r`.
            for j in start_pos..lpos {
                let inst = &bb.insts[j];
                if op_r.starts_with('a') && inst_clobbers_a_scratch(inst) {
                    return false;
                }
                if op_r == "d2" && inst_clobbers_d2(program, inst) {
                    return false;
                }
                if let Some(d) = inst.dst()
                    && d != op
                    && d != skip_v
                    && bb_dst_regs.get(&d) == Some(&op_r)
                {
                    return false;
                }
            }
            return true;
        }
        if fn_folded.contains_key(&op) || bb_index_cands.contains_key(&op) {
            return false;
        }
        let o_start = val_addr(op);
        let o_end = o_start + u32::from(val_size(op).max(1));
        for j in start_pos..lpos {
            if let IrInst::StoreLocal { slot, .. } = &bb.insts[j]
                && !slot_regs.contains_key(slot)
            {
                let (s_start, s_end) = slot_range(*slot);
                if s_start < o_end && o_start < s_end {
                    return false;
                }
            }
            if let Some(d) = bb.insts[j].dst() {
                if d == skip_v
                    || d == op
                    || elided_consts.contains(&d)
                    || fn_folded.contains_key(&d)
                    || folded.contains_key(&d)
                    || fn_val_regs.contains_key(&d)
                    || fn_remat_addrs.contains_key(&d)
                    || bb_dst_regs.contains_key(&d)
                {
                    continue;
                }
                let d_start = val_addr(d);
                let d_end = d_start + u32::from(val_size(d).max(1));
                if d_start < o_end && o_start < d_end {
                    return false;
                }
            }
        }
        true
    };

    let safe = |v: ValueId, fia: &FoldedIndexAddr, folded: &HashMap<ValueId, FoldedIndexAddr>| {
        def_pos.contains_key(&v)
            && last_use.get(&v).is_some_and(|&lpos| {
                operand_safe(fia.base, lpos, v, true, folded)
                    && operand_safe(fia.index, lpos, v, false, folded)
            })
    };

    // A rejected candidate is stored to its own slot after all, which may overlap an operand of
    // one accepted before. Repeat until nothing changes, then settle by assuming all are stored.
    const MAX_ROUNDS: usize = 4;
    let mut kept = bb_index_cands.clone();
    for _ in 0..MAX_ROUNDS {
        let mut next = kept.clone();
        next.retain(|&v, fia| safe(v, fia, &kept));
        if next.len() == kept.len() {
            return kept;
        }
        kept = next;
    }
    let none = HashMap::new();
    kept.retain(|&v, fia| safe(v, fia, &none));
    kept
}

/// Static address (`AddrGlobal`/`AddrLocal`) that can be rematerialized directly into `a0`/`d0`
/// at use sites instead of spilling to a `.bss` temp slot (#999).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RematAddr {
    Global(u32),
    Local(SlotId),
}

/// Result of cross-block data register (`d2` caller-saved, `d3..d7` callee-saved) allocation
/// and unmodified slot-load zero-copy aliasing (#1000, #997, #998, #1010).
#[derive(Debug, Default)]
pub(super) struct CrossBlockDregPlan {
    /// Cross-block scalar SSA `ValueId`s (plus zero-copy aliased `LoadLocal`s) -> `d2`/`d3..d7`.
    pub(super) val_dregs: HashMap<ValueId, &'static str>,
    /// `LoadLocal` destinations zero-cost aliased to an already-pinned `cur_slot_regs` `d2`/`d3..d7`.
    pub(super) zero_copy_load_vals: HashSet<ValueId>,
    /// Distinct newly claimed callee-saved `Dn` registers (disjoint from slot-reg `d3..d7`).
    pub(super) used_dregs: Vec<&'static str>,
    /// Aliased `LoadLocal`s whose backing register is guaranteed 32-bit zero-extended to `bits`.
    pub(super) zext_load_bits: HashMap<ValueId, u8>,
    /// Blocks in which cross-block caller-saved `d2` is live so `plan_bb_regs` skips `d2` (#1010).
    pub(super) caller_d2_live_bbs: HashSet<usize>,
}

/// Computes `AddrGlobal`/`AddrLocal` values safe to rematerialize at use sites whenever they
/// are not assigned a register (`a2`/`a3`/`a4`/`a6`), avoiding `.bss` temp store+reload (#999).
pub(super) fn compute_fn_remat_addrs(
    f: &IrFunction,
    fn_val_regs: &HashMap<ValueId, &'static str>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
) -> HashMap<ValueId, RematAddr> {
    let mut cands: HashMap<ValueId, RematAddr> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrGlobal { dst, global }
                    if !fn_val_regs.contains_key(dst)
                        && !phi_vals.contains(dst)
                        && !must_be_in_ram.contains(dst) =>
                {
                    cands.insert(*dst, RematAddr::Global(*global));
                }
                IrInst::AddrLocal { dst, slot }
                    if !fn_val_regs.contains_key(dst)
                        && !phi_vals.contains(dst)
                        && !must_be_in_ram.contains(dst) =>
                {
                    cands.insert(*dst, RematAddr::Local(*slot));
                }
                _ => {}
            }
        }
    }
    if cands.is_empty() {
        return cands;
    }
    let mut bad: HashSet<ValueId> = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::Phi { incoming, .. } = inst {
                for &(_, v) in incoming {
                    if cands.contains_key(&v) {
                        bad.insert(v);
                    }
                }
                continue;
            }
            inst.for_each_use(|v| {
                if !cands.contains_key(&v) {
                    return;
                }
                let ok = match inst {
                    IrInst::LoadPtr { addr, .. } => *addr == v,
                    IrInst::StorePtr { addr, val, .. } => *addr == v && *val != v,
                    IrInst::FieldAddr { base, .. } => *base == v,
                    IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                    IrInst::MemCopy {
                        dst_addr, src_addr, ..
                    } => *dst_addr == v || *src_addr == v,
                    IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
                    IrInst::MemFill { dst_addr, .. } => *dst_addr == v,
                    IrInst::Call { args, .. } => args.contains(&v),
                    IrInst::StoreLocal { val, .. } => *val == v,
                    _ => false,
                };
                if !ok {
                    bad.insert(v);
                }
            });
        }
        bb.term.for_each_use(|v| {
            if cands.contains_key(&v)
                && !matches!(&bb.term, Terminator::Return(Some(rv)) if *rv == v)
            {
                bad.insert(v);
            }
        });
    }
    for v in bad {
        cands.remove(&v);
    }
    cands
}

/// Zero-copy aliases `LoadLocal` values reading `cur_slot_regs` (`d3..d7`) across blocks when
/// the slot is unmodified during the value's live range, and allocates hot cross-block scalar
/// SSA `ValueId`s into any remaining unused callee-saved `d3..d7` registers (#1000).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_cross_block_dregs(
    program: &IrProgram,
    f: &IrFunction,
    allow_caller_d2: bool,
    free_dregs: &[&'static str],
    cur_slot_regs: &HashMap<SlotId, &'static str>,
    zext_param_bits: &HashMap<SlotId, u8>,
    fn_val_aregs: &HashMap<ValueId, &'static str>,
    chains: &FieldChainSummary,
    elided_consts: &HashSet<ValueId>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    even_ptrs: &HashSet<ValueId>,
    val_size: impl Fn(ValueId) -> u16,
) -> CrossBlockDregPlan {
    let mut plan = CrossBlockDregPlan::default();
    if f.blocks.is_empty() {
        return plan;
    }

    let cfg = Cfg::build(f);
    let loops = LoopInfo::compute(&cfg, f);
    let ssa_live = SsaLiveness::compute(&cfg, f);
    let escaped = f.escaped_locals();
    let n_bbs = f.blocks.len();

    let mut reg_written: HashSet<&'static str> = HashSet::new();
    let mut reg_store_pos: HashMap<(&'static str, usize), Vec<usize>> = HashMap::new();
    let mut val_last_use_in_bb: HashMap<(ValueId, usize), usize> = HashMap::new();
    let mut field_roots: HashSet<ValueId> = HashSet::new();
    for &(root, _) in chains.transitive.values() {
        field_roots.insert(root);
    }

    let bb_weight: Vec<u64> = (0..n_bbs)
        .map(|bi| 10u64.pow(loops.depth(bi).min(4)))
        .collect();
    let mut weighted_uses: HashMap<ValueId, u64> = HashMap::new();
    let mut raw_use_count: HashMap<ValueId, u32> = HashMap::new();
    let mut use_bbs: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    let mut has_loop_use: HashSet<ValueId> = HashSet::new();

    for (bi, bb) in f.blocks.iter().enumerate() {
        let w = bb_weight[bi];
        let in_loop = loops.depth(bi) > 0;
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, .. } = inst
                && let Some(&r) = cur_slot_regs.get(slot)
            {
                reg_written.insert(r);
                reg_store_pos.entry((r, bi)).or_default().push(ii);
            }
            if let IrInst::Phi { incoming, .. } = inst {
                for &(_, v) in incoming {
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
                val_last_use_in_bb.insert((v, bi), ii);
                *weighted_uses.entry(v).or_insert(0) += w;
                *raw_use_count.entry(v).or_insert(0) += 1;
                use_bbs.entry(v).or_default().insert(bi);
                if in_loop {
                    has_loop_use.insert(v);
                }
            });
        }
        let term_pos = bb.insts.len();
        bb.term.for_each_use(|v| {
            val_last_use_in_bb.insert((v, bi), term_pos);
            *weighted_uses.entry(v).or_insert(0) += w;
            *raw_use_count.entry(v).or_insert(0) += 1;
            use_bbs.entry(v).or_default().insert(bi);
            if in_loop {
                has_loop_use.insert(v);
            }
        });
    }

    // Part 1: Zero-copy alias `LoadLocal` values reading a pinned `cur_slot_regs` `d3..d7`
    // whenever NO slot sharing `slot_r` is overwritten while `dst` is live (across one or
    // many blocks).
    for (def_bi, bb) in f.blocks.iter().enumerate() {
        for (def_ii, inst) in bb.insts.iter().enumerate() {
            let IrInst::LoadLocal { dst, slot, ty } = inst else {
                continue;
            };
            let Some(&slot_r) = cur_slot_regs.get(slot) else {
                continue;
            };
            if !slot_r.starts_with('d')
                || escaped.get(*slot as usize).copied().unwrap_or(true)
                || !matches!(type_size(program, ty), 1 | 2 | 4)
                || fn_val_aregs.contains_key(dst)
                || phi_vals.contains(dst)
                || must_be_in_ram.contains(dst)
                || field_roots.contains(dst)
            {
                continue;
            }
            let safe = if !reg_written.contains(&slot_r) {
                true
            } else if ssa_live.live_in[def_bi].contains(dst) {
                false
            } else {
                let mut ok = true;
                // Check defining block after `def_ii`.
                if let Some(ws) = reg_store_pos.get(&(slot_r, def_bi)) {
                    let live_out = ssa_live.live_out[def_bi].contains(dst);
                    let lu = val_last_use_in_bb.get(&(*dst, def_bi)).copied();
                    for &w_ii in ws {
                        if w_ii > def_ii && (live_out || lu.is_some_and(|l| l > w_ii)) {
                            ok = false;
                            break;
                        }
                    }
                }
                // Check every other block where `dst` is live-in.
                if ok {
                    for bi in 0..n_bbs {
                        if bi == def_bi || !ssa_live.live_in[bi].contains(dst) {
                            continue;
                        }
                        if let Some(ws) = reg_store_pos.get(&(slot_r, bi)) {
                            if ssa_live.live_out[bi].contains(dst) {
                                ok = false;
                                break;
                            }
                            let lu = val_last_use_in_bb.get(&(*dst, bi)).copied().unwrap_or(0);
                            if ws.iter().any(|&w_ii| w_ii < lu) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                ok
            };
            if safe {
                if slot_r == "d2"
                    && val_crosses_clobber(
                        f,
                        &ssa_live,
                        *dst,
                        &[],
                        |i| inst_clobbers_d2(program, i) || inst_forbids_d2_input(program, i),
                        |i| matches!(i, IrInst::Call { .. } | IrInst::StateDispatch { .. }),
                    )
                {
                    continue;
                }
                plan.val_dregs.insert(*dst, slot_r);
                plan.zero_copy_load_vals.insert(*dst);
                if !reg_written.contains(&slot_r)
                    && let Some(&zbits) = zext_param_bits.get(slot)
                {
                    plan.zext_load_bits.insert(*dst, zbits);
                }
            }
        }
    }

    // Part 2: Allocate hot cross-block / loop-used scalar SSA values into caller-saved `d2`
    // (when call/clobber-free) or free callee-saved `d3..d7` (#1000, #1010).
    if !allow_caller_d2 && free_dregs.is_empty() {
        return plan;
    }

    let mut cands: Vec<(u64, ValueId, HashSet<usize>, bool)> = Vec::new();
    for (bi, bb) in f.blocks.iter().enumerate() {
        for inst in &bb.insts {
            let Some(dst) = inst.dst() else {
                continue;
            };
            if fn_val_aregs.contains_key(&dst)
                || plan.val_dregs.contains_key(&dst)
                || elided_consts.contains(&dst)
                || phi_vals.contains(&dst)
                || must_be_in_ram.contains(&dst)
                || chains.transitive.contains_key(&dst)
                || field_roots.contains(&dst)
                || !matches!(val_size(dst), 1 | 2 | 4)
                || !can_def_in_cross_dreg(program, even_ptrs, inst)
            {
                continue;
            }
            let tot_uses = raw_use_count.get(&dst).copied().unwrap_or(0);
            let in_loop = has_loop_use.contains(&dst);
            let bbs = use_bbs.get(&dst);
            let is_cross_bb = bbs.is_some_and(|s| s.iter().any(|&ub| ub != bi));
            // A single use only pays off when the loop would reload the value from memory.
            let pays_off = match (is_cross_bb, in_loop) {
                (true, true) => true,
                (false, false) => false,
                _ => tot_uses >= 2,
            };
            if !pays_off {
                continue;
            }
            let mut live_bbs: HashSet<usize> = HashSet::new();
            live_bbs.insert(bi);
            if let Some(s) = bbs {
                live_bbs.extend(s.iter().copied());
            }
            for lbi in 0..n_bbs {
                if ssa_live.live_in[lbi].contains(&dst) || ssa_live.live_out[lbi].contains(&dst) {
                    live_bbs.insert(lbi);
                }
            }
            let crosses_d2 = !allow_caller_d2
                || val_crosses_clobber(
                    f,
                    &ssa_live,
                    dst,
                    &[],
                    |i| inst_clobbers_d2(program, i) || inst_forbids_d2_input(program, i),
                    |i| matches!(i, IrInst::Call { .. } | IrInst::StateDispatch { .. }),
                );
            let score = weighted_uses.get(&dst).copied().unwrap_or(0);
            cands.push((score, dst, live_bbs, crosses_d2));
        }
    }

    cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut reg_live_bbs: Vec<HashSet<usize>> = vec![HashSet::new(); free_dregs.len()];
    let mut used_flags = vec![false; free_dregs.len()];
    for (_, val, live_bbs, crosses_d2) in cands {
        if !crosses_d2 && plan.caller_d2_live_bbs.is_disjoint(&live_bbs) {
            plan.caller_d2_live_bbs.extend(live_bbs);
            plan.val_dregs.insert(val, "d2");
            continue;
        }
        let Some(ridx) = reg_live_bbs
            .iter()
            .position(|used| used.is_disjoint(&live_bbs))
        else {
            continue;
        };
        let reg = free_dregs[ridx];
        reg_live_bbs[ridx].extend(live_bbs);
        used_flags[ridx] = true;
        plan.val_dregs.insert(val, reg);
    }
    for (idx, &used) in used_flags.iter().enumerate() {
        if used {
            plan.used_dregs.push(free_dregs[idx]);
        }
    }
    plan
}

fn can_def_in_cross_dreg(program: &IrProgram, even_ptrs: &HashSet<ValueId>, inst: &IrInst) -> bool {
    match inst {
        IrInst::LoadLocal { ty, .. } => {
            !matches!(ty, IrType::Ref { .. }) && matches!(type_size(program, ty), 1 | 2 | 4)
        }
        IrInst::LoadPtr {
            addr, ty, volatile, ..
        } => {
            let sz = type_size(program, ty);
            !matches!(ty, IrType::Ref { .. })
                && (sz == 1 || (matches!(sz, 2 | 4) && (*volatile || even_ptrs.contains(addr))))
        }
        IrInst::Cast { to_ty, .. } => {
            !matches!(to_ty, IrType::Ref { .. }) && matches!(type_size(program, to_ty), 1 | 2 | 4)
        }
        IrInst::Call {
            dst: Some(_), func, ..
        } => {
            let rty = &program.functions[*func as usize].ret_ty;
            !matches!(rty, IrType::Ref { .. }) && matches!(type_size(program, rty), 1 | 2 | 4)
        }
        _ => can_def_in_d2(program, even_ptrs, inst),
    }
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
    fn_val_regs: &HashMap<ValueId, &'static str>,
    fn_remat_addrs: &HashMap<ValueId, RematAddr>,
    bb_dst_regs: &HashMap<ValueId, &'static str>,
    elided_consts: &HashSet<ValueId>,
    slot_regs: &HashMap<SlotId, &'static str>,
    slot_range: impl Fn(SlotId) -> (u32, u32),
    val_addr: impl Fn(ValueId) -> u32,
    val_size: impl Fn(ValueId) -> u16,
) -> HashMap<ValueId, (ValueId, i16)> {
    let mut active = fn_folded.clone();
    if bb_cands.is_empty() {
        return active;
    }

    let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
    let mut last_use: HashMap<ValueId, usize> = HashMap::new();
    for (i, inst) in bb.insts.iter().enumerate() {
        if i < emit_end
            && let Some(d) = inst.dst()
        {
            def_pos.insert(d, i);
        }
        inst.for_each_use(|v| {
            last_use.insert(v, i);
        });
    }

    // Track which candidates pass lifetime verification.
    let mut kept = bb_cands.clone();
    kept.retain(|&v, &mut (root, _)| {
        if fn_val_regs.get(&root).is_some_and(|r| r.starts_with('a'))
            || chains.imm_ref_slots.contains_key(&root)
            || fn_remat_addrs.contains_key(&root)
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
        for j in start_pos..lpos.min(emit_end) {
            if let IrInst::StoreLocal { slot, .. } = &bb.insts[j]
                && !slot_regs.contains_key(slot)
            {
                let (s_start, s_end) = slot_range(*slot);
                if s_start < r_end && r_start < s_end {
                    return false;
                }
            }
            if let Some(d) = bb.insts[j].dst() {
                if d == v
                    || elided_consts.contains(&d)
                    || fn_folded.contains_key(&d)
                    || fn_val_regs.contains_key(&d)
                    || fn_remat_addrs.contains_key(&d)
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
    // Ensure consistency if any child `bb_cands` FieldAddr was dropped while its parent remained,
    // without ever dropping a cross-block `fn_folded` entry whose defining block skipped emitting it.
    loop {
        let mut bad: HashSet<ValueId> = HashSet::new();
        collect_non_foldable_uses_in_bb(bb, &active, &chains.direct_base, &mut bad);
        bad.retain(|v| !fn_folded.contains_key(v));
        if bad.is_empty() {
            break;
        }
        for v in bad {
            active.remove(&v);
        }
    }
    active
}

fn filter_foldable_field_set(
    f: &IrFunction,
    foldable: &mut HashMap<ValueId, (ValueId, i16)>,
    direct_base: &HashMap<ValueId, ValueId>,
) {
    loop {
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
    loop {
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
            let sz = type_size(program, ty);
            let has_frac = matches!(ty, IrType::Fixed { frac_bits, .. } if *frac_bits > 0);
            has_frac
                || (matches!(
                    op,
                    IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem
                ) && sz == 4)
                || (matches!(op, IrBinOp::Shl | IrBinOp::Shr) && sz == 4)
        }
        _ => false,
    }
}

/// Returns `true` if `inst` must not read an input operand from `d2` because it loads
/// arbitrary user-specified registers (potentially overwriting `d2` before reading it).
pub(super) fn inst_forbids_d2_input(program: &IrProgram, inst: &IrInst) -> bool {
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
    bb_index_cands: &HashMap<ValueId, FoldedIndexAddr>,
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
            // Also allow uses redirected from a folded FieldAddr or FoldedIndexAddr rooted at `v`.
            match inst {
                IrInst::LoadPtr { addr, .. } => {
                    bb_folded_cands
                        .get(addr)
                        .is_some_and(|&(root, _)| root == v)
                        || bb_index_cands
                            .get(addr)
                            .is_some_and(|fia| fia.base == v && fia.index != v)
                }
                IrInst::StorePtr { addr, val, .. } => {
                    *val != v
                        && (bb_folded_cands
                            .get(addr)
                            .is_some_and(|&(root, _)| root == v)
                            || bb_index_cands
                                .get(addr)
                                .is_some_and(|fia| fia.base == v && fia.index != v))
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
        IrInst::Cast { to_ty, .. } => {
            type_size(program, to_ty) == 4 && matches!(to_ty, IrType::Ref { .. })
        }
        _ => false,
    }
}

/// Returns `true` if `inst` can write its scalar (1/2/4-byte) result directly into `d2`.
pub(super) fn can_def_in_d2(
    program: &IrProgram,
    even_ptrs: &HashSet<ValueId>,
    inst: &IrInst,
) -> bool {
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

/// Per-block occupancy of the data registers assigned to cross-block slots and values.
pub(super) struct BlockDregUsage {
    /// Blocks that hold or write a cross-block value in caller-saved `d2`.
    pub(super) caller_d2_bbs: HashSet<usize>,
    /// Callee-saved `d3..d7` each block may use for its own temporaries (#1022): registers the
    /// function saves anyway, then unused ones where one more save is cheaper than spilling.
    pub(super) free_saved: Vec<Vec<&'static str>>,
}

/// Finds which registers of `d_pool` are free in each block.
///
/// A block that writes a register is treated as occupying it throughout, since instruction fusion
/// can move a write ahead of its MIR store. A saved register is only offered to blocks that lie
/// between blocks already touching it, so shrink-wrapped fast paths stay free of `movem`.
/// An unused register is offered inside loops, and everywhere if the entry already needs a
/// `movem`, which one more register makes no longer.
pub(super) fn compute_block_dreg_usage(
    f: &IrFunction,
    phi_copies: &PhiCopyMap,
    d_pool: &[&'static str],
    slot_regs: &HashMap<SlotId, &'static str>,
    val_dregs: &HashMap<ValueId, &'static str>,
    saved_regs: &[&'static str],
    is_rte_isr: bool,
) -> BlockDregUsage {
    let n = f.blocks.len();
    let pool_idx = |r: &str| d_pool.iter().position(|&p| p == r).map(|i| i as u8);
    let slots = slot_regs
        .iter()
        .filter_map(|(&s, r)| Some((s, pool_idx(r)?)))
        .collect();
    let vals = val_dregs
        .iter()
        .filter_map(|(&v, r)| Some((v, pool_idx(r)?)))
        .collect();
    let events = aun_ir::regalloc::compute_bb_cb_live_events(f, phi_copies, &slots, &vals, 0);
    let busy: Vec<u16> = (0..n)
        .map(|bi| {
            let written = events.activate_at[bi].iter().fold(0, |m, &(_, a)| m | a);
            events.entry_masks[bi] | written
        })
        .collect();

    let id_to_idx: HashMap<_, _> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, bb) in f.blocks.iter().enumerate() {
        bb.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_idx.get(&t) {
                succs[bi].push(ti);
                preds[ti].push(bi);
            }
        });
    }
    let reach = |edges: &[Vec<usize>], bit: u16| {
        let mut seen: Vec<bool> = busy.iter().map(|m| m & bit != 0).collect();
        let mut work: Vec<usize> = (0..n).filter(|&b| seen[b]).collect();
        while let Some(b) = work.pop() {
            for &t in &edges[b] {
                if !std::mem::replace(&mut seen[t], true) {
                    work.push(t);
                }
            }
        }
        seen
    };

    let mut free_saved = vec![Vec::new(); n];
    let mut caller_d2_bbs = HashSet::new();
    let mut unused: Vec<&'static str> = Vec::new();
    for (i, &r) in d_pool.iter().enumerate() {
        let bit = 1u16 << i;
        if r == "d2" {
            caller_d2_bbs.extend((0..n).filter(|&b| busy[b] & bit != 0));
            continue;
        }
        if busy.iter().all(|m| m & bit == 0) {
            unused.push(r);
            continue;
        }
        if !saved_regs.contains(&r) && !is_rte_isr {
            continue;
        }
        // Saved in the prologue anyway once the entry block touches it.
        let everywhere = busy[0] & bit != 0;
        let (down, up) = (reach(&succs, bit), reach(&preds, bit));
        for bi in 0..n {
            if busy[bi] & bit == 0 && (everywhere || (down[bi] && up[bi])) {
                free_saved[bi].push(r);
            }
        }
    }
    if !unused.is_empty() {
        let loops = LoopInfo::compute(&Cfg::build(f), f);
        let callee_bits = d_pool
            .iter()
            .enumerate()
            .filter(|&(_, &r)| r != "d2")
            .fold(0u16, |m, (i, _)| m | (1 << i));
        let entry_movem = (busy[0] & callee_bits).count_ones() >= 2;
        for (bi, free) in free_saved.iter_mut().enumerate() {
            if is_rte_isr || entry_movem || loops.is_in_loop(bi) {
                free.extend(&unused);
            }
        }
    }
    BlockDregUsage {
        caller_d2_bbs,
        free_saved,
    }
}

/// Plans intra-block register assignments (`a2`/`a3` for pointers, `d2` or a free already-saved
/// `d3..d7` for scalars) for block-local SSA temporaries in `bb` in $O(|bb|)$ time, avoiding any
/// caller-saved register in `busy_caller_regs` held by a cross-block value or slot (#1010).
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
    bb_index_cands: &HashMap<ValueId, FoldedIndexAddr>,
    cur_slot_regs: &HashMap<SlotId, &'static str>,
    busy_caller_regs: &[&'static str],
    free_saved_dregs: &[&'static str],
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
    // Extend base and index use positions across folded `IndexAddr` consumers (#1002).
    for (idx_v, fia) in bb_index_cands {
        if let Some(i_uses) = info.val_use_pos.get(idx_v).cloned()
            && !i_uses.is_empty()
        {
            for op in [fia.base, fia.index] {
                let entry = info.val_use_pos.entry(op).or_default();
                entry.extend(i_uses.iter().copied());
                entry.sort_unstable();
                entry.dedup();
            }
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
    // Mark any caller-saved reg currently held by a cross-block value/slot as `usize::MAX`.
    let mut areg_free_at: [usize; SCRATCH_AREGS.len()] = [0; SCRATCH_AREGS.len()];
    for (idx, &r) in SCRATCH_AREGS.iter().enumerate() {
        if busy_caller_regs.contains(&r) {
            areg_free_at[idx] = usize::MAX;
        }
    }
    let mut d2_free_at: usize = if busy_caller_regs.contains(&"d2") {
        usize::MAX
    } else {
        0
    };

    let mut saved_free_at = vec![0usize; free_saved_dregs.len()];

    for (i, inst) in bb.insts.iter().enumerate().take(emit_end) {
        let Some(dst) = inst.dst() else {
            continue;
        };
        if !info.local_rem.contains_key(&dst)
            || elided_consts.contains(&dst)
            || fn_val_aregs.contains_key(&dst)
            || fn_folded_fields.contains_key(&dst)
            || bb_folded_cands.contains_key(&dst)
            || bb_index_cands.contains_key(&dst)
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
            && all_uses_allow_areg(program, bb, uses, dst, bb_folded_cands, bb_index_cands)
            && let Some(slot_idx) = areg_free_at.iter().position(|&exp| exp <= i)
        {
            assigned.insert(dst, SCRATCH_AREGS[slot_idx]);
            areg_free_at[slot_idx] = last_use;
            continue;
        }

        // 2. Try `d2`, then a saved register that is free here, for 1/2/4-byte scalar values.
        // Only `d2` is lost across calls and the helper sequences.
        if can_def_in_d2(program, even_ptrs, inst)
            && uses
                .iter()
                .all(|&u| u >= n || !inst_forbids_d2_input(program, &bb.insts[u]))
        {
            // Also disallow `d2` if a `CallIndirect` with reg bindings is used or if `StorePtr`
            // is odd-aligned (already filtered by `must_be_in_ram`).
            if d2_free_at <= i && d2_clob_prefix[interior_end] == d2_clob_prefix[i + 1] {
                assigned.insert(dst, "d2");
                d2_free_at = last_use;
            } else if let Some(k) = saved_free_at.iter().position(|&exp| exp <= i) {
                assigned.insert(dst, free_saved_dregs[k]);
                saved_free_at[k] = last_use;
            }
        }
    }

    assigned
}

#[cfg(test)]
mod tests {
    use super::*;
    use aun_ir::IntType;

    const BASE: ValueId = 0;
    const IDX: ValueId = 1;

    fn addr(dst: ValueId, index: ValueId) -> IrInst {
        IrInst::IndexAddr {
            dst,
            base: BASE,
            index,
            elem_size: 2,
            len: 0,
            site_id: 0,
        }
    }

    fn load(dst: ValueId, addr: ValueId) -> IrInst {
        IrInst::LoadPtr {
            dst,
            addr,
            ty: IrType::Int(IntType::U16),
            volatile: false,
        }
    }

    /// The addresses in `insts` that stay folded, with `BASE` in `a6`, slot 0 in `d3`, slot 1
    /// at 0x40, and every value at the address given by `slots` or else in a slot of its own.
    fn folded(
        insts: Vec<IrInst>,
        val_regs: &[(ValueId, &'static str)],
        slots: &[(ValueId, u32)],
    ) -> Vec<ValueId> {
        let bb = BasicBlock {
            id: 0,
            insts,
            term: Terminator::Return(None),
        };
        let cands = bb
            .insts
            .iter()
            .filter_map(|inst| match *inst {
                IrInst::IndexAddr {
                    dst, base, index, ..
                } => Some((
                    dst,
                    FoldedIndexAddr {
                        base,
                        index,
                        disp8: 0,
                        shift: 1,
                    },
                )),
                _ => None,
            })
            .collect();
        let mut regs: HashMap<_, _> = val_regs.iter().copied().collect();
        regs.insert(BASE, "a6");
        let slots: HashMap<_, _> = slots.iter().copied().collect();
        let kept = finalize_bb_folded_index_addrs(
            &IrProgram::default(),
            &bb,
            &cands,
            &FieldChainSummary::default(),
            &regs,
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &HashSet::new(),
            &HashMap::from([(0, "d3")]),
            |slot| (0x40 * slot, 0x40 * slot + 2),
            |v| slots.get(&v).copied().unwrap_or(0x1000 + 4 * v),
            |v| if cands.contains_key(&v) { 4 } else { 2 },
        );
        let mut kept: Vec<_> = kept.into_keys().collect();
        kept.sort_unstable();
        kept
    }

    #[test]
    fn rejected_index_address_occupies_its_slot() {
        // v11 loses its index v2 to v20, so it is stored over v1, which v10 still reads.
        let insts = vec![addr(10, IDX), addr(11, 2), load(20, 10), load(21, 11)];
        assert_eq!(
            folded(insts.clone(), &[], &[(11, 0x100), (IDX, 0x102)]),
            [10, 11]
        );
        let slots = [(11, 0x100), (IDX, 0x102), (2, 0x200), (20, 0x200)];
        assert!(folded(insts, &[], &slots).is_empty());
    }

    #[test]
    fn index_must_survive_stores_and_calls_before_the_access() {
        let store = |slot| IrInst::StoreLocal {
            slot,
            val: 5,
            ty: IrType::Int(IntType::U16),
        };
        let call = IrInst::Call {
            dst: None,
            func: 0,
            args: vec![],
            site_id: None,
        };
        let with = |inst: IrInst| vec![addr(10, IDX), inst, load(20, 10)];
        assert_eq!(folded(with(store(1)), &[], &[]), [10]);
        assert!(folded(with(store(1)), &[], &[(IDX, 0x40)]).is_empty());
        assert!(folded(with(store(0)), &[(IDX, "d3")], &[]).is_empty());
        assert_eq!(folded(with(store(0)), &[(IDX, "d4")], &[]), [10]);
        assert_eq!(folded(with(call.clone()), &[(IDX, "d4")], &[]), [10]);
        assert!(folded(with(call), &[(IDX, "d2")], &[]).is_empty());
    }
}
