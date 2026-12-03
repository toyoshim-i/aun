use super::*;
use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

/// Computes `(live_in, live_out)` slot sets per basic block for all non-escaped locals.
pub(super) fn compute_non_escaped_slot_liveness(
    func: &IrFunction,
    cfg: &Cfg,
    escaped: &[bool],
) -> (Vec<HashSet<SlotId>>, Vec<HashSet<SlotId>>) {
    let n = func.blocks.len();
    let mut bb_use: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    let mut bb_def: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if (s >= escaped.len() || !escaped[s]) && !bb_def[bi].contains(slot) {
                        bb_use[bi].insert(*slot);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s >= escaped.len() || !escaped[s] {
                        bb_def[bi].insert(*slot);
                    }
                }
                _ => {}
            }
        }
    }
    let id_to_idx: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let mut live_in: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for bi in (0..n).rev() {
            let bid = func.blocks[bi].id;
            if !cfg.is_reachable(bid) {
                continue;
            }
            let mut new_out: HashSet<SlotId> = HashSet::new();
            for &succ in cfg.succs(bid) {
                if let Some(&si) = id_to_idx.get(&succ) {
                    new_out.extend(live_in[si].iter().copied());
                }
            }
            let mut new_in = bb_use[bi].clone();
            for &s in &new_out {
                if !bb_def[bi].contains(&s) {
                    new_in.insert(s);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (live_in, live_out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PtrValRoot {
    UnmodSlot(SlotId),
    BlockSlotEpoch(SlotId, u32),
    Ssa(ValueId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PtrOrigin {
    Global(u32, Option<u16>),
    Local(SlotId, Option<u16>),
    Val(PtrValRoot, Option<u16>),
    Unknown,
}

pub(super) fn type_size_opt(ty: &IrType, structs: &[StructDef], machines: &[MachineDef]) -> Option<u16> {
    match ty {
        IrType::Struct(id) if (*id as usize) >= structs.len() => None,
        IrType::Machine(id) if (*id as usize) >= machines.len() => None,
        IrType::Array { elem, .. } | IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => {
            type_size_opt(elem, structs, machines)?;
            Some(ty.byte_size_with_machines(structs, machines))
        }
        _ => Some(ty.byte_size_with_machines(structs, machines)),
    }
}

pub(super) fn collect_escaped_slots(func: &IrFunction) -> Vec<bool> {
    let mut escaped = func.escaped_locals();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                let s = *slot as usize;
                if s < escaped.len() {
                    escaped[s] = true;
                }
            }
        }
    }
    escaped
}

pub(super) fn compute_ptr_origins(
    func: &IrFunction,
    escaped: &[bool],
    intra_block_idx: Option<usize>,
) -> HashMap<ValueId, PtrOrigin> {
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut written_slots: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                _ => {}
            }
        }
    }
    let mut origins: HashMap<ValueId, PtrOrigin> = HashMap::new();
    let cfg = Cfg::build(func);
    let blocks_to_scan: Vec<usize> = if let Some(bi) = intra_block_idx {
        vec![bi]
    } else {
        cfg.rpo_indices().to_vec()
    };

    for bi in blocks_to_scan {
        let mut slot_epochs: HashMap<SlotId, u32> = HashMap::new();
        let mut slot_origins: HashMap<SlotId, PtrOrigin> = HashMap::new();
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    origins.insert(*dst, PtrOrigin::Global(*global, Some(0)));
                }
                IrInst::AddrLocal { dst, slot } => {
                    origins.insert(*dst, PtrOrigin::Local(*slot, Some(0)));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    let s = *slot as usize;
                    let is_esc = s < escaped.len() && escaped[s];
                    if intra_block_idx.is_some()
                        && !is_esc
                        && let Some(&orig) = slot_origins.get(slot)
                    {
                        origins.insert(*dst, orig);
                    } else {
                        let root = if intra_block_idx.is_some() && !is_esc {
                            let ep = slot_epochs.get(slot).copied().unwrap_or(0);
                            PtrValRoot::BlockSlotEpoch(*slot, ep)
                        } else if !is_esc && !written_slots.contains(slot) {
                            PtrValRoot::UnmodSlot(*slot)
                        } else {
                            PtrValRoot::Ssa(*dst)
                        };
                        origins.insert(*dst, PtrOrigin::Val(root, Some(0)));
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if intra_block_idx.is_some() {
                        let ep = slot_epochs.entry(*slot).or_insert(0);
                        *ep += 1;
                        let s = *slot as usize;
                        let is_esc = s < escaped.len() && escaped[s];
                        if !is_esc && let Some(&orig) = origins.get(val) {
                            slot_origins.insert(*slot, orig);
                        } else {
                            slot_origins.remove(slot);
                        }
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => {
                            PtrOrigin::Global(g, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Local(s, o) => {
                            PtrOrigin::Local(s, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Val(r, o) => {
                            PtrOrigin::Val(r, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Unknown => PtrOrigin::Unknown,
                    };
                    origins.insert(*dst, next);
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    let const_off = const_vals
                        .get(index)
                        .copied()
                        .filter(|&c| *len == 0 || (c >= 0 && (c as u16) < *len))
                        .and_then(|c| u16::try_from(c).ok())
                        .and_then(|i| i.checked_mul(*elem_size));
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => {
                            PtrOrigin::Global(g, o.and_then(|v| const_off.and_then(|k| v.checked_add(k))))
                        }
                        PtrOrigin::Local(s, o) => {
                            PtrOrigin::Local(s, o.and_then(|v| const_off.and_then(|k| v.checked_add(k))))
                        }
                        PtrOrigin::Val(r, o) => {
                            PtrOrigin::Val(r, o.and_then(|v| const_off.and_then(|k| v.checked_add(k))))
                        }
                        PtrOrigin::Unknown => PtrOrigin::Unknown,
                    };
                    origins.insert(*dst, next);
                }
                IrInst::Cast { dst, val, .. } => {
                    if let Some(&o) = origins.get(val) {
                        origins.insert(*dst, o);
                    }
                }
                _ => {}
            }
        }
    }
    origins
}

pub(super) fn ranges_overlap_opt(o1: Option<u16>, s1: Option<u16>, o2: Option<u16>, s2: Option<u16>) -> bool {
    let (Some(a), Some(sa), Some(b), Some(sb)) = (o1, s1, o2, s2) else {
        return true;
    };
    let a_end = (a as u32) + (sa.max(1) as u32);
    let b_end = (b as u32) + (sb.max(1) as u32);
    (a as u32) < b_end && (b as u32) < a_end
}

pub(super) fn ptr_may_alias(
    origins: &HashMap<ValueId, PtrOrigin>,
    a1: ValueId,
    s1: Option<u16>,
    a2: ValueId,
    s2: Option<u16>,
    globals: &[IrGlobal],
) -> bool {
    let o1 = origins.get(&a1).copied().unwrap_or(PtrOrigin::Unknown);
    let o2 = origins.get(&a2).copied().unwrap_or(PtrOrigin::Unknown);
    match (o1, o2) {
        (PtrOrigin::Global(g1, off1), PtrOrigin::Global(g2, off2)) => {
            if g1 == g2 {
                ranges_overlap_opt(off1, s1, off2, s2)
            } else {
                let disjoint = globals.get(g1 as usize).is_some_and(|ga| {
                    ga.fixed_addr.is_none() && !ga.is_extern && ga.owner_state.is_none()
                }) && globals.get(g2 as usize).is_some_and(|gb| {
                    gb.fixed_addr.is_none() && !gb.is_extern && gb.owner_state.is_none()
                });
                !disjoint
            }
        }
        (PtrOrigin::Local(l1, off1), PtrOrigin::Local(l2, off2)) => {
            l1 == l2 && ranges_overlap_opt(off1, s1, off2, s2)
        }
        (PtrOrigin::Global(..), PtrOrigin::Local(..))
        | (PtrOrigin::Local(..), PtrOrigin::Global(..)) => false,
        (PtrOrigin::Val(r1, off1), PtrOrigin::Val(r2, off2)) if r1 == r2 => {
            ranges_overlap_opt(off1, s1, off2, s2)
        }
        _ => true,
    }
}

pub(super) fn escaped_slot_may_alias(origins: &HashMap<ValueId, PtrOrigin>, addr: ValueId, slot: SlotId) -> bool {
    match origins.get(&addr).copied().unwrap_or(PtrOrigin::Unknown) {
        PtrOrigin::Global(..) => false,
        PtrOrigin::Local(s, _) => s == slot,
        _ => true,
    }
}

pub(super) fn is_hard_mem_barrier_for_load_sink(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::LoadPtr { volatile: true, .. }
            | IrInst::StorePtr { volatile: true, .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::InlineAsm { .. }
            | IrInst::PortIn { .. }
            | IrInst::PortOut { .. }
            | IrInst::Assert { .. }
            | IrInst::Panic { .. }
    )
}

pub(super) fn is_sinkable_pure_inst(inst: &IrInst, escaped: &[bool], kept_slots_written: &HashSet<SlotId>) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::UnOp { mode, .. } => *mode != ArithMode::Checked,
        IrInst::BinOp { op, mode, .. } => {
            *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
        }
        IrInst::LoadLocal { slot, .. } => {
            let s = *slot as usize;
            (s >= escaped.len() || !escaped[s]) && !kept_slots_written.contains(slot)
        }
        _ => false,
    }
}

/// Sinks cold-only local stores, non-volatile `LoadPtr`s, and pure computations executed before
/// a conditional branch down into single-predecessor cold targets, then runs intra-block
/// store-to-load forwarding and dead local-store elimination.
pub fn sink_cold_guard_spills(func: &mut IrFunction) -> bool {
    sink_cold_guard_spills_with_context(func, &[], &[], &[])
}

pub fn sink_cold_guard_spills_with_context(
    func: &mut IrFunction,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let mut any_changed = false;

    for _round in 0..16 {
        let cfg = Cfg::build(func);
        // Treat ANY slot referenced by `AddrLocal` (not only `escaped_locals()`, since inlined
        // `LoadPtr`/`StorePtr` on `AddrLocal` also accesses the slot indirectly) as opaque.
        let escaped = collect_escaped_slots(func);
        let is_escaped = |slot: SlotId| -> bool {
            let s = slot as usize;
            s < escaped.len() && escaped[s]
        };
        let (live_in, _live_out) = compute_non_escaped_slot_liveness(func, &cfg, &escaped);
        let id_to_idx: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();

        // Collect all ValueId uses across the function: (use_block_for_dom_check, is_inside_bb).
        // For Phi incoming `(pred_bb, val)`, dominance must cover `pred_bb`.
        let mut ext_uses: HashMap<ValueId, Vec<BlockId>> = HashMap::new();
        let mut fn_consts: HashMap<ValueId, IrInst> = HashMap::new();
        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, .. }
                    | IrInst::ConstBool { dst, .. }
                    | IrInst::AddrLocal { dst, .. }
                    | IrInst::AddrGlobal { dst, .. } => {
                        fn_consts.insert(*dst, inst.clone());
                    }
                    _ => {}
                }
                if let IrInst::Phi { incoming, .. } = inst {
                    for &(pred_bb, v) in incoming {
                        ext_uses.entry(v).or_default().push(pred_bb);
                    }
                } else {
                    inst.for_each_use(|v| {
                        ext_uses.entry(v).or_default().push(bb.id);
                    });
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    ext_uses.entry(v).or_default().push(bb.id);
                }
                _ => {}
            }
        }

        let mut modified_targets: Vec<usize> = Vec::new();
        let mut round_changed = false;

        for b_idx in 0..func.blocks.len() {
            let b_id = func.blocks[b_idx].id;
            if !cfg.is_reachable(b_id) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = func.blocks[b_idx].term
            else {
                continue;
            };
            if then_bb == else_bb {
                continue;
            }
            let b_origins = compute_ptr_origins(func, &escaped, Some(b_idx));

            let candidates = [(then_bb, else_bb), (else_bb, then_bb)];
            for &(target_id, other_id) in &candidates {
                if target_id == b_id || cfg.preds(target_id) != [b_id] {
                    continue;
                }
                let Some(&target_idx) = id_to_idx.get(&target_id) else {
                    continue;
                };
                let Some(&other_idx) = id_to_idx.get(&other_id) else {
                    continue;
                };

                // Record last store position and local LoadLocal info in `b_idx` so operand
                // cloning checks whether a local read is unmodified up to `b_idx` exit.
                let mut last_store_in_b: HashMap<SlotId, usize> = HashMap::new();
                let mut b_loads: HashMap<ValueId, (usize, SlotId, IrType)> = HashMap::new();
                for (ii, inst) in func.blocks[b_idx].insts.iter().enumerate() {
                    match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            last_store_in_b.insert(*slot, ii);
                        }
                        IrInst::LoadLocal { dst, slot, ty } => {
                            b_loads.insert(*dst, (ii, *slot, ty.clone()));
                        }
                        _ => {}
                    }
                }

                // Values whose non-B uses are NOT all dominated by `target_id` (plus `Phi` in `b_id`).
                let only_used_in_target_dom = |v: ValueId, kept_uses: &HashSet<ValueId>| -> bool {
                    if kept_uses.contains(&v) {
                        return false;
                    }
                    let Some(uses) = ext_uses.get(&v) else {
                        return true;
                    };
                    uses.iter().all(|&u_bb| {
                        // Normal uses inside `b_id` were either checked via `kept_uses` or
                        // belonged to later insts in `b_id` that already moved to `target_id`.
                        // Self-loop `other_id == b_id` is handled conservatively via `!cfg.preds(b_id).contains(&b_id)`.
                        if u_bb == b_id {
                            !cfg.preds(b_id).contains(&b_id)
                        } else {
                            cfg.dominates(target_id, u_bb)
                        }
                    })
                };

                let mut kept_uses: HashSet<ValueId> = HashSet::new();
                kept_uses.insert(cond);
                // Never sink a definition past a Phi in `target_id` that reads it.
                for inst in &func.blocks[target_idx].insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for &(_, v) in incoming {
                            kept_uses.insert(v);
                        }
                    } else {
                        break;
                    }
                }
                let mut kept_slots_rw: HashSet<SlotId> = HashSet::new();
                let mut kept_slots_written: HashSet<SlotId> = HashSet::new();
                let mut has_hard_barrier_after = false;
                let mut kept_stores_after: Vec<(ValueId, Option<u16>)> = Vec::new();
                let mut kept_escaped_slot_stores: HashSet<SlotId> = HashSet::new();
                let mut sink_mask = vec![false; func.blocks[b_idx].insts.len()];
                let mut sunk_rev: Vec<IrInst> = Vec::new();
                let mut next_val = func.next_val;
                let mut cloned_val_map: HashMap<ValueId, ValueId> = HashMap::new();

                // Iterate backwards so sinking later stores/loads frees their dependencies before we inspect them.
                for (ii, inst) in func.blocks[b_idx].insts.iter().enumerate().rev() {
                    if matches!(inst, IrInst::Phi { .. }) {
                        continue;
                    }

                    let can_sink = match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            !is_escaped(*slot)
                                && !kept_slots_rw.contains(slot)
                                && !live_in[other_idx].contains(slot)
                        }
                        IrInst::LoadPtr {
                            dst,
                            addr,
                            ty,
                            volatile: false,
                        } => {
                            let load_sz = type_size_opt(ty, structs, machines);
                            only_used_in_target_dom(*dst, &kept_uses)
                                && !has_hard_barrier_after
                                && kept_stores_after.iter().all(|&(sa, s_sz)| {
                                    !ptr_may_alias(&b_origins, *addr, load_sz, sa, s_sz, globals)
                                })
                                && kept_escaped_slot_stores.iter().all(|&es| {
                                    !escaped_slot_may_alias(&b_origins, *addr, es)
                                })
                        }
                        _ if is_sinkable_pure_inst(inst, &escaped, &kept_slots_written) => inst
                            .dst()
                            .is_some_and(|d| only_used_in_target_dom(d, &kept_uses)),
                        _ => false,
                    };

                    if can_sink {
                        sink_mask[ii] = true;
                        let mut moved = inst.clone();
                        // Localize cheap cross-block operands (`ConstInt`/`ConstBool` or unmodified
                        // non-escaped `LoadLocal`) when those operands stay live outside `target_id`.
                        let mut op_clones: Vec<IrInst> = Vec::new();
                        moved.for_each_use_mut(|v| {
                            if let Some(&c_v) = cloned_val_map.get(v) {
                                *v = c_v;
                                return;
                            }
                            if let Some(c_inst) = fn_consts.get(v) {
                                let stays_outside = ext_uses.get(v).is_some_and(|us| {
                                    us.iter().any(|&ub| ub != b_id && !cfg.dominates(target_id, ub))
                                }) || kept_uses.contains(v);
                                if stays_outside {
                                    let nv = next_val;
                                    next_val += 1;
                                    let mut cloned = c_inst.clone();
                                    if let Some(d) = cloned.dst_mut() {
                                        *d = nv;
                                    }
                                    op_clones.push(cloned);
                                    cloned_val_map.insert(*v, nv);
                                    *v = nv;
                                }
                            } else if let Some((def_pos, src_slot, src_ty)) = b_loads.get(v)
                                && !is_escaped(*src_slot)
                                && !kept_slots_written.contains(src_slot)
                                && last_store_in_b
                                    .get(src_slot)
                                    .is_none_or(|&sp| sp < *def_pos)
                            {
                                // Only clone `LoadLocal` if `v` will remain used outside `target_id`
                                // (either already known in `kept_uses`/external, or conservatively when
                                // `b_loads` is live out). Notice `v` might still be sunk later in this
                                // scan if used ONLY in `target_id`; avoid cloning if all external uses
                                // are already inside `target_id` and not in `kept_uses`!
                                let stays_outside = kept_uses.contains(v)
                                    || ext_uses.get(v).is_some_and(|us| {
                                        us.iter().any(|&ub| {
                                            ub != b_id && !cfg.dominates(target_id, ub)
                                        })
                                    });
                                if stays_outside {
                                    let nv = next_val;
                                    next_val += 1;
                                    op_clones.push(IrInst::LoadLocal {
                                        dst: nv,
                                        slot: *src_slot,
                                        ty: src_ty.clone(),
                                    });
                                    cloned_val_map.insert(*v, nv);
                                    *v = nv;
                                }
                            }
                        });
                        // Push `moved` first, then `op_clones` so reversing `sunk_rev` places clones BEFORE `moved`.
                        sunk_rev.push(moved);
                        for cl in op_clones.into_iter().rev() {
                            sunk_rev.push(cl);
                        }
                    } else {
                        inst.for_each_use(|v| {
                            kept_uses.insert(v);
                        });
                        if is_hard_mem_barrier_for_load_sink(inst) {
                            has_hard_barrier_after = true;
                        }
                        match inst {
                            IrInst::LoadLocal { slot, .. } => {
                                kept_slots_rw.insert(*slot);
                            }
                            IrInst::StoreLocal { slot, .. } => {
                                kept_slots_rw.insert(*slot);
                                kept_slots_written.insert(*slot);
                                if is_escaped(*slot) {
                                    kept_escaped_slot_stores.insert(*slot);
                                }
                            }
                            IrInst::StorePtr {
                                addr,
                                ty,
                                volatile: false,
                                ..
                            } => {
                                kept_stores_after
                                    .push((*addr, type_size_opt(ty, structs, machines)));
                            }
                            _ => {}
                        }
                    }
                }

                // Localize any `LoadLocal` in `b_idx` (e.g. from GVN) that stays used in `b_idx`
                // (or `other_id`) AND is also reused inside `target_id`'s dominated region.
                // Re-materializing `LoadLocal` at `phi_end` in `target_id` frees `b_idx`'s SSA
                // value from crossing into `target_id`.
                let mut gvn_loc_clones: Vec<IrInst> = Vec::new();
                let mut gvn_remap: HashMap<ValueId, ValueId> = HashMap::new();
                let mut ordered_loads: Vec<(ValueId, usize, SlotId, IrType)> = b_loads
                    .iter()
                    .map(|(&v, &(pos, sl, ref ty))| (v, pos, sl, ty.clone()))
                    .collect();
                ordered_loads.sort_by_key(|t| t.1);
                for (old_v, def_pos, src_slot, src_ty) in ordered_loads {
                    if sink_mask[def_pos]
                        || is_escaped(src_slot)
                        || last_store_in_b
                            .get(&src_slot)
                            .is_some_and(|&sp| sp >= def_pos)
                    {
                        continue;
                    }
                    let used_in_target = ext_uses.get(&old_v).is_some_and(|us| {
                        us.iter()
                            .any(|&ub| ub != b_id && cfg.dominates(target_id, ub))
                    });
                    if used_in_target {
                        let nv = next_val;
                        next_val += 1;
                        gvn_loc_clones.push(IrInst::LoadLocal {
                            dst: nv,
                            slot: src_slot,
                            ty: src_ty,
                        });
                        gvn_remap.insert(old_v, nv);
                    }
                }

                if !sunk_rev.is_empty() || !gvn_remap.is_empty() {
                    func.next_val = next_val;
                    // Remove sunk instructions from `b_idx`
                    if !sunk_rev.is_empty() {
                        let mut idx = 0;
                        func.blocks[b_idx].insts.retain(|_| {
                            let keep = !sink_mask[idx];
                            idx += 1;
                            keep
                        });
                    }
                    if !gvn_remap.is_empty() {
                        for inst in &mut sunk_rev {
                            inst.for_each_use_mut(|v| {
                                if let Some(&nv) = gvn_remap.get(v) {
                                    *v = nv;
                                }
                            });
                        }
                        for bb in &mut func.blocks {
                            let bid = bb.id;
                            let dom_all = bid != b_id && cfg.dominates(target_id, bid);
                            for inst in &mut bb.insts {
                                if let IrInst::Phi { incoming, .. } = inst {
                                    for (pred_bb, v) in incoming {
                                        if *pred_bb != b_id && cfg.dominates(target_id, *pred_bb)
                                            && let Some(&nv) = gvn_remap.get(v)
                                        {
                                            *v = nv;
                                        }
                                    }
                                } else if dom_all {
                                    inst.for_each_use_mut(|v| {
                                        if let Some(&nv) = gvn_remap.get(v) {
                                            *v = nv;
                                        }
                                    });
                                }
                            }
                            if dom_all {
                                match &mut bb.term {
                                    Terminator::Return(Some(v))
                                    | Terminator::Branch { cond: v, .. } => {
                                        if let Some(&nv) = gvn_remap.get(v) {
                                            *v = nv;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    // Insert cloned loads + sunk instructions (in original order) after any Phi at start of `target_idx`.
                    let phi_end = func.blocks[target_idx]
                        .insts
                        .iter()
                        .position(|i| !matches!(i, IrInst::Phi { .. }))
                        .unwrap_or(func.blocks[target_idx].insts.len());
                    sunk_rev.reverse();
                    let mut to_insert = gvn_loc_clones;
                    to_insert.extend(sunk_rev);
                    func.blocks[target_idx].insts.splice(phi_end..phi_end, to_insert);

                    modified_targets.push(target_idx);
                    round_changed = true;
                    any_changed = true;
                    break; // Recompute uses/liveness cleanly on next pass or outer round
                }
            }
            if round_changed {
                break;
            }
        }

        // Clean up newly exposed redundant StoreLocal -> LoadLocal pairs inside modified targets.
        for target_idx in modified_targets {
            let fresh_cfg = Cfg::build(func);
            let (_in_l, out_l) = compute_non_escaped_slot_liveness(func, &fresh_cfg, &escaped);
            let target_live_out = out_l[target_idx].clone();

            let mut used_outside_target: HashSet<ValueId> = HashSet::new();
            for (bi, bb) in func.blocks.iter().enumerate() {
                if bi == target_idx {
                    for inst in &bb.insts {
                        if matches!(inst, IrInst::Phi { .. }) {
                            inst.for_each_use(|v| {
                                used_outside_target.insert(v);
                            });
                        }
                    }
                    continue;
                }
                for inst in &bb.insts {
                    inst.for_each_use(|v| {
                        used_outside_target.insert(v);
                    });
                }
                if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                    used_outside_target.insert(v);
                }
            }

            // 1. Forward StoreLocal(s, val) -> LoadLocal(s) inside `target_idx` for non-escaped slots
            //    when `dst` is strictly local to `target_idx` (so cross-block `AddrLocal`/`ConstInt`
            //    values are never exposed to `ctx.reset_bb()` invalidation across blocks).
            let mut cur_val: HashMap<SlotId, ValueId> = HashMap::new();
            let mut val_subst: HashMap<ValueId, ValueId> = HashMap::new();
            let mut drop_inst = vec![false; func.blocks[target_idx].insts.len()];
            for (ii, inst) in func.blocks[target_idx].insts.iter_mut().enumerate() {
                if !matches!(inst, IrInst::Phi { .. }) {
                    inst.for_each_use_mut(|v| {
                        while let Some(&repl) = val_subst.get(v) {
                            *v = repl;
                        }
                    });
                }
                match inst {
                    IrInst::StoreLocal { slot, val, .. } if !is_escaped(*slot) => {
                        cur_val.insert(*slot, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if !is_escaped(*slot) => {
                        if let Some(&sv) = cur_val.get(slot)
                            && !used_outside_target.contains(dst)
                        {
                            val_subst.insert(*dst, sv);
                            drop_inst[ii] = true;
                        } else {
                            cur_val.insert(*slot, *dst);
                        }
                    }
                    _ => {}
                }
            }
            if !drop_inst.iter().all(|&d| !d) {
                let mut ii = 0;
                func.blocks[target_idx].insts.retain(|_| {
                    let keep = !drop_inst[ii];
                    ii += 1;
                    keep
                });
            }
            if !val_subst.is_empty() {
                for bb in &mut func.blocks {
                    for inst in &mut bb.insts {
                        inst.for_each_use_mut(|v| {
                            while let Some(&repl) = val_subst.get(v) {
                                *v = repl;
                            }
                        });
                    }
                    match &mut bb.term {
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                            while let Some(&repl) = val_subst.get(v) {
                                *v = repl;
                            }
                        }
                        _ => {}
                    }
                }
            }

            // 2. Eliminate dead non-escaped StoreLocals inside `target_idx`.
            let mut live_after = target_live_out;
            let mut dead_stores = vec![false; func.blocks[target_idx].insts.len()];
            for (ii, inst) in func.blocks[target_idx].insts.iter().enumerate().rev() {
                match inst {
                    IrInst::LoadLocal { slot, .. } if !is_escaped(*slot) => {
                        live_after.insert(*slot);
                    }
                    IrInst::StoreLocal { slot, .. } if !is_escaped(*slot) => {
                        if !live_after.contains(slot) {
                            dead_stores[ii] = true;
                        } else {
                            live_after.remove(slot);
                        }
                    }
                    _ => {}
                }
            }
            if dead_stores.iter().any(|&d| d) {
                let mut ii = 0;
                func.blocks[target_idx].insts.retain(|_| {
                    let keep = !dead_stores[ii];
                    ii += 1;
                    keep
                });
            }
        }

        if !round_changed {
            break;
        }
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Computes the nearest common dominator of a slice of reachable blocks.
pub(super) fn dom_lca(cfg: &Cfg, blocks: &[BlockId]) -> Option<BlockId> {
    let mut cur = *blocks.first()?;
    if !cfg.is_reachable(cur) {
        return None;
    }
    for &b in blocks.iter().skip(1) {
        if !cfg.is_reachable(b) {
            return None;
        }
        let mut a = cur;
        let mut c = b;
        while a != c {
            let ra = cfg.rpo_pos(a)?;
            let rc = cfg.rpo_pos(c)?;
            if ra > rc {
                a = cfg.idom(a)?;
            } else {
                c = cfg.idom(c)?;
            }
        }
        cur = a;
    }
    Some(cur)
}

/// Verifies that no instruction in `insts` conflicts with sinking a non-volatile `LoadPtr(addr, load_sz)`.
pub(super) fn insts_invariant_for_load(
    insts: &[IrInst],
    origins: &HashMap<ValueId, PtrOrigin>,
    escaped: &[bool],
    addr: ValueId,
    load_sz: Option<u16>,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    for inst in insts {
        if is_hard_mem_barrier_for_load_sink(inst) {
            return false;
        }
        match inst {
            IrInst::StorePtr {
                addr: sa,
                ty: sty,
                volatile: false,
                ..
            } => {
                let store_sz = type_size_opt(sty, structs, machines);
                if ptr_may_alias(origins, addr, load_sz, *sa, store_sz, globals) {
                    return false;
                }
            }
            IrInst::StoreLocal { slot, .. } => {
                let s = *slot as usize;
                if s < escaped.len() && escaped[s] && escaped_slot_may_alias(origins, addr, *slot) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Sinks non-volatile `LoadPtr`s (and pure address computations feeding them) across blocks
/// down to the nearest dominating block of their cold-branch uses, provided every CFG path from
/// the original load position to the target block is provably memory-invariant and at no deeper
/// loop nesting depth.
pub fn sink_cold_loads(func: &mut IrFunction) -> bool {
    sink_cold_loads_with_context(func, &[], &[], &[])
}

pub fn sink_cold_loads_with_context(
    func: &mut IrFunction,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let mut any_changed = false;

    for _round in 0..8 {
        let cfg = Cfg::build(func);
        let escaped = collect_escaped_slots(func);
        let origins = compute_ptr_origins(func, &escaped, None);
        let id_to_idx: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();

        let mut use_blocks: HashMap<ValueId, Vec<BlockId>> = HashMap::new();
        let mut phi_blocks: HashMap<ValueId, HashSet<BlockId>> = HashMap::new();
        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for inst in &bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for &(pred_bb, v) in incoming {
                        use_blocks.entry(v).or_default().push(pred_bb);
                        phi_blocks.entry(v).or_default().insert(bb.id);
                    }
                } else {
                    inst.for_each_use(|v| {
                        use_blocks.entry(v).or_default().push(bb.id);
                    });
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                use_blocks.entry(v).or_default().push(bb.id);
            }
        }

        let mut round_changed = false;
        let rpo = cfg.rpo().to_vec();
        for &def_bb_id in rpo.iter().rev() {
            let Some(&def_bi) = id_to_idx.get(&def_bb_id) else {
                continue;
            };
            let len = func.blocks[def_bi].insts.len();
            for ii in (0..len).rev() {
                let inst = &func.blocks[def_bi].insts[ii];
                let (dst, load_info) = match inst {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } => (*dst, Some((*addr, type_size_opt(ty, structs, machines)))),
                    IrInst::FieldAddr { dst, .. }
                    | IrInst::AddrGlobal { dst, .. }
                    | IrInst::AddrLocal { dst, .. } => (*dst, None),
                    _ => continue,
                };
                let Some(uses) = use_blocks.get(&dst) else {
                    continue;
                };
                if uses.is_empty() || uses.iter().any(|&ub| ub == def_bb_id) {
                    continue;
                }
                let Some(lca) = dom_lca(&cfg, uses) else {
                    continue;
                };
                if lca == def_bb_id || !cfg.strictly_dominates(def_bb_id, lca) {
                    continue;
                }

                let mut chosen_target: Option<BlockId> = None;
                let mut cand = lca;
                while cand != def_bb_id {
                    let phi_conflict = phi_blocks.get(&dst).is_some_and(|s| s.contains(&cand));
                    let loop_ok = cfg
                        .natural_loops()
                        .iter()
                        .all(|lp| !lp.body.contains(&cand) || lp.body.contains(&def_bb_id));
                    if !phi_conflict && loop_ok {
                        let mem_ok = if let Some((addr, load_sz)) = load_info {
                            let tail_ok = insts_invariant_for_load(
                                &func.blocks[def_bi].insts[ii + 1..],
                                &origins,
                                &escaped,
                                addr,
                                load_sz,
                                structs,
                                machines,
                                globals,
                            );
                            if !tail_ok {
                                false
                            } else {
                                let mut worklist: Vec<BlockId> = cfg.reachable_preds(cand);
                                let mut visited: HashSet<BlockId> = HashSet::new();
                                let mut all_paths_ok = !worklist.is_empty();
                                while let Some(u) = worklist.pop() {
                                    if u == def_bb_id {
                                        continue;
                                    }
                                    if !visited.insert(u) {
                                        continue;
                                    }
                                    if !cfg.strictly_dominates(def_bb_id, u) {
                                        all_paths_ok = false;
                                        break;
                                    }
                                    let Some(&ui) = id_to_idx.get(&u) else {
                                        all_paths_ok = false;
                                        break;
                                    };
                                    if !insts_invariant_for_load(
                                        &func.blocks[ui].insts,
                                        &origins,
                                        &escaped,
                                        addr,
                                        load_sz,
                                        structs,
                                        machines,
                                        globals,
                                    ) {
                                        all_paths_ok = false;
                                        break;
                                    }
                                    worklist.extend(cfg.reachable_preds(u));
                                }
                                all_paths_ok
                            }
                        } else {
                            true
                        };
                        if mem_ok {
                            chosen_target = Some(cand);
                            break;
                        }
                    }
                    let Some(parent) = cfg.idom(cand) else {
                        break;
                    };
                    cand = parent;
                }

                let Some(target_id) = chosen_target else {
                    continue;
                };
                let Some(&target_bi) = id_to_idx.get(&target_id) else {
                    continue;
                };
                let moved = func.blocks[def_bi].insts.remove(ii);
                let phi_end = func.blocks[target_bi]
                    .insts
                    .iter()
                    .position(|i| !matches!(i, IrInst::Phi { .. }))
                    .unwrap_or(func.blocks[target_bi].insts.len());
                moved.for_each_use(|op_v| {
                    if let Some(vec_u) = use_blocks.get_mut(&op_v) {
                        let mut replaced = false;
                        for ub in vec_u.iter_mut() {
                            if *ub == def_bb_id && !replaced {
                                *ub = target_id;
                                replaced = true;
                            }
                        }
                    }
                });
                func.blocks[target_bi].insts.insert(phi_end, moved);
                round_changed = true;
                any_changed = true;
            }
        }

        if !round_changed {
            break;
        }
    }
    any_changed
}

/// Schedules independent non-volatile `LoadPtr`s and pure computations closer to their first
/// use within each basic block, avoiding simultaneous live ranges and immediate `__aun_ram`
/// spill-then-reload pairs when loading multiple struct fields back-to-back.
pub fn schedule_loads_near_use(func: &mut IrFunction) -> bool {
    schedule_loads_near_use_with_context(func, &[], &[], &[], &[])
}

pub(super) fn is_movable_pure_for_schedule(inst: &IrInst) -> bool {
    match inst {
        IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::UnOp { mode, .. } => *mode != ArithMode::Checked,
        IrInst::BinOp { op, mode, .. } => {
            *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
        }
        _ => false,
    }
}

pub fn schedule_loads_near_use_with_context(
    func: &mut IrFunction,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
    externs: &[IrExternFn],
) -> bool {
    let escaped = collect_escaped_slots(func);
    let is_escaped = |slot: SlotId| -> bool {
        let s = slot as usize;
        s < escaped.len() && escaped[s]
    };
    let mut any_changed = false;

    for bi in 0..func.blocks.len() {
        let len = func.blocks[bi].insts.len();
        if len < 2 {
            continue;
        }
        enum MoveKind {
            Pure,
            Local(SlotId),
            LoadPtr(ValueId, Option<u16>),
        }
        let origins = compute_ptr_origins(func, &escaped, Some(bi));

        for ii in (0..len).rev() {
            let (dst, kind) = {
                let inst = &func.blocks[bi].insts[ii];
                let mk = if is_movable_pure_for_schedule(inst) {
                    Some(MoveKind::Pure)
                } else {
                    match inst {
                        IrInst::LoadLocal { slot, .. } if !is_escaped(*slot) => {
                            Some(MoveKind::Local(*slot))
                        }
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } => {
                            let load_sz = type_size_opt(ty, structs, machines);
                            // Do not sink a scalar LoadPtr away from a same-BB IndexAddr that
                            // produces its address: IndexAddr is not sunk alongside it, so
                            // separating them keeps a 2-byte pointer live across sibling
                            // address calculations and forces address/index spills (#187).
                            let fed_by_same_bb_index = load_sz.is_some_and(|s| s <= 2)
                                && func.blocks[bi].insts[..ii].iter().any(|prev| {
                                    matches!(prev, IrInst::IndexAddr { dst: a, .. } if a == addr)
                                })
                                && !func.blocks[bi].insts[ii + 1..]
                                    .iter()
                                    .any(|later| later.uses_val(*addr));
                            if fed_by_same_bb_index {
                                None
                            } else {
                                Some(MoveKind::LoadPtr(*addr, load_sz))
                            }
                        }
                        _ => None,
                    }
                };
                let (Some(d), Some(k)) = (inst.dst(), mk) else {
                    continue;
                };
                (d, k)
            };

            let insts = &func.blocks[bi].insts;
            let first_use_inst = (ii + 1..insts.len()).find(|&j| insts[j].uses_val(dst));
            let limit = if let Some(fu) = first_use_inst {
                fu
            } else if matches!(
                func.blocks[bi].term,
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == dst
            ) {
                insts.len()
            } else {
                continue;
            };

            let mut target_pos = limit;
            match kind {
                MoveKind::Pure => {}
                MoveKind::Local(slot) => {
                    for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                        if matches!(mid, IrInst::StoreLocal { slot: s, .. } if *s == slot) {
                            target_pos = j;
                            break;
                        }
                    }
                }
                MoveKind::LoadPtr(addr, load_sz) => {
                    for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                        let blocked = if is_hard_mem_barrier_for_load_sink(mid) {
                            true
                        } else {
                            match mid {
                                IrInst::StorePtr {
                                    addr: sa,
                                    ty: sty,
                                    volatile: false,
                                    ..
                                } => {
                                    let store_sz = type_size_opt(sty, structs, machines);
                                    ptr_may_alias(&origins, addr, load_sz, *sa, store_sz, globals)
                                }
                                IrInst::StoreLocal { slot: s, .. } => {
                                    is_escaped(*s) && escaped_slot_may_alias(&origins, addr, *s)
                                }
                                _ => false,
                            }
                        };
                        if blocked {
                            target_pos = j;
                            break;
                        }
                    }
                }
            }

            let only_consts_between = target_pos > ii + 1
                && func.blocks[bi].insts[ii + 1..target_pos]
                    .iter()
                    .all(|m| matches!(m, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }));
            // For ExternCall, sinking the `in A` arg past sibling operand chains avoids spilling A
            // across the evaluation of other arguments.
            let is_call_acc_arg = match func.blocks[bi].insts.get(limit) {
                Some(IrInst::ExternCall {
                    extern_fn, args, ..
                }) => externs.get(*extern_fn as usize).is_some_and(|ef| {
                    let mut acc_idx = None;
                    for (i, (_, _, reg)) in ef.params.iter().enumerate() {
                        if reg.eq_ignore_ascii_case("a") && args.get(i) == Some(&dst) {
                            acc_idx = Some(i);
                            break;
                        }
                    }
                    acc_idx.is_some_and(|ai| {
                        args.iter()
                            .enumerate()
                            .all(|(i, &v)| i == ai || v != dst)
                    })
                }),
                _ => false,
            };
            // Also avoid swapping an instruction past a sibling operand chain that solely builds
            // another operand of the same `limit` instruction (e.g., `w1 = *p11; w2 = *p13; w1 + w2`):
            // reversing `(w1, w2)` -> `(w2, w1)` saves no spills and breaks sequential HL walking.
            let only_sibling_operands_for_limit = !is_call_acc_arg
                && target_pos == limit
                && target_pos > ii + 1
                && {
                    let mid = &func.blocks[bi].insts[ii + 1..target_pos];
                    let side_effect_free = mid.iter().all(|m| {
                        matches!(
                            m,
                            IrInst::ConstInt { .. }
                                | IrInst::ConstBool { .. }
                                | IrInst::LoadPtr {
                                    volatile: false,
                                    ..
                                }
                                | IrInst::LoadLocal { .. }
                        ) || is_movable_pure_for_schedule(m)
                    });
                    if !side_effect_free {
                        false
                    } else {
                        let tail_start = (limit + 1).min(func.blocks[bi].insts.len());
                        let tail = &func.blocks[bi].insts[tail_start..];
                        // Walk backwards from `limit`: every instruction in `mid` must feed
                        // `limit` (either directly or through later instructions in `mid`) and
                        // must not merely compute an unrelated value consumed strictly after `limit`.
                        let mut feeds_limit: Vec<ValueId> = Vec::new();
                        if let Some(lim) = func.blocks[bi].insts.get(limit) {
                            lim.for_each_use(|u| feeds_limit.push(u));
                        } else if let Terminator::Return(Some(v))
                        | Terminator::Branch { cond: v, .. } = &func.blocks[bi].term
                        {
                            feeds_limit.push(*v);
                        }
                        let mut ok = true;
                        for m in mid.iter().rev() {
                            let Some(md) = m.dst() else {
                                ok = false;
                                break;
                            };
                            if !feeds_limit.contains(&md) {
                                let term_uses = matches!(
                                    &func.blocks[bi].term,
                                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if *v == md
                                );
                                let used_later =
                                    term_uses || tail.iter().any(|t| t.uses_val(md));
                                if used_later {
                                    ok = false;
                                    break;
                                }
                            }
                            m.for_each_use(|u| {
                                if !feeds_limit.contains(&u) {
                                    feeds_limit.push(u);
                                }
                            });
                        }
                        ok
                    }
                };
            if target_pos > ii + 1 && !only_consts_between && !only_sibling_operands_for_limit {
                let moved = func.blocks[bi].insts.remove(ii);
                func.blocks[bi].insts.insert(target_pos - 1, moved);
                any_changed = true;
            }
        }
    }
    any_changed
}
