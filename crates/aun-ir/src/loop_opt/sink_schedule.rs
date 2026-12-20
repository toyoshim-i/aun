use super::remove_dead_pure_insts;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{HashMap, HashSet};

/// Computes `(live_in, live_out)` slot sets per basic block for all non-escaped locals.
pub fn compute_non_escaped_slot_liveness(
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
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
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
pub enum PtrValRoot {
    UnmodSlot(SlotId),
    BlockSlotEpoch(SlotId, u32),
    Ssa(ValueId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtrOrigin {
    Global(u32, Option<u16>),
    Local(SlotId, Option<u16>),
    Val(PtrValRoot, Option<u16>),
    Unknown,
}

pub fn type_size_opt(ty: &IrType, structs: &[StructDef], machines: &[MachineDef]) -> Option<u16> {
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

pub fn collect_escaped_slots(func: &IrFunction) -> Vec<bool> {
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

pub fn compute_ptr_origins(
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
                        .filter(|&c| *len == 0 || (c >= 0 && (c as u32) < *len))
                        .and_then(|c| u16::try_from(c).ok())
                        .and_then(|i| i.checked_mul(*elem_size));
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => PtrOrigin::Global(
                            g,
                            o.and_then(|v| const_off.and_then(|k| v.checked_add(k))),
                        ),
                        PtrOrigin::Local(s, o) => PtrOrigin::Local(
                            s,
                            o.and_then(|v| const_off.and_then(|k| v.checked_add(k))),
                        ),
                        PtrOrigin::Val(r, o) => PtrOrigin::Val(
                            r,
                            o.and_then(|v| const_off.and_then(|k| v.checked_add(k))),
                        ),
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

pub fn ranges_overlap_opt(
    o1: Option<u16>,
    s1: Option<u16>,
    o2: Option<u16>,
    s2: Option<u16>,
) -> bool {
    let (Some(a), Some(sa), Some(b), Some(sb)) = (o1, s1, o2, s2) else {
        return true;
    };
    let a_end = (a as u32) + (sa.max(1) as u32);
    let b_end = (b as u32) + (sb.max(1) as u32);
    (a as u32) < b_end && (b as u32) < a_end
}

fn states_are_ancestor_descendant(machines: &[MachineDef], mid: u32, s1: u8, s2: u8) -> bool {
    let Some(mdef) = machines.get(mid as usize) else {
        return false;
    };
    let is_ancestor = |anc: u8, mut cur: u8| -> bool {
        for _ in 0..mdef.states.len() {
            let Some(st) = mdef.states.get(cur as usize) else {
                return false;
            };
            let Some(p) = st.parent else {
                return false;
            };
            if p == anc {
                return true;
            }
            cur = p;
        }
        false
    };
    is_ancestor(s1, s2) || is_ancestor(s2, s1)
}

pub fn ptr_may_alias(
    origins: &HashMap<ValueId, PtrOrigin>,
    a1: ValueId,
    s1: Option<u16>,
    a2: ValueId,
    s2: Option<u16>,
    globals: &[IrGlobal],
    machines: &[MachineDef],
) -> bool {
    let o1 = origins.get(&a1).copied().unwrap_or(PtrOrigin::Unknown);
    let o2 = origins.get(&a2).copied().unwrap_or(PtrOrigin::Unknown);
    match (o1, o2) {
        (PtrOrigin::Global(g1, off1), PtrOrigin::Global(g2, off2)) => {
            if g1 == g2 {
                ranges_overlap_opt(off1, s1, off2, s2)
            } else {
                let disjoint = match (globals.get(g1 as usize), globals.get(g2 as usize)) {
                    (Some(ga), Some(gb))
                        if ga.fixed_addr.is_none()
                            && !ga.is_extern
                            && gb.fixed_addr.is_none()
                            && !gb.is_extern =>
                    {
                        match (ga.owner_state, gb.owner_state) {
                            // Resident globals never overlap any other resident or state-scoped
                            // global in Uchiguri layout (#595).
                            (None, _) | (_, None) => true,
                            // Distinct globals in different machines, the same state, or an
                            // ancestor/descendant pair are simultaneously live and never share
                            // storage; only mutually exclusive sibling states can overlap.
                            (Some((m1, st1)), Some((m2, st2))) => {
                                m1 != m2
                                    || st1 == st2
                                    || states_are_ancestor_descendant(machines, m1, st1, st2)
                            }
                        }
                    }
                    _ => false,
                };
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

pub fn escaped_slot_may_alias(
    origins: &HashMap<ValueId, PtrOrigin>,
    addr: ValueId,
    slot: SlotId,
) -> bool {
    match origins.get(&addr).copied().unwrap_or(PtrOrigin::Unknown) {
        PtrOrigin::Global(..) => false,
        PtrOrigin::Local(s, _) => s == slot,
        _ => true,
    }
}

fn is_bank_transparent_for_load(
    inst: &IrInst,
    origins: &HashMap<ValueId, PtrOrigin>,
    addr: ValueId,
    globals: &[IrGlobal],
) -> bool {
    matches!(inst, IrInst::BankEnter { .. } | IrInst::BankExit { .. })
        && match origins.get(&addr).copied().unwrap_or(PtrOrigin::Unknown) {
            PtrOrigin::Local(..) => true,
            PtrOrigin::Global(gid, _) => globals
                .get(gid as usize)
                .is_some_and(|g| g.space.is_none() && g.fixed_addr.is_none()),
            _ => false,
        }
}

pub fn is_hard_mem_barrier_for_load_sink(inst: &IrInst) -> bool {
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
            | IrInst::DelayCycles { .. }
            | IrInst::InlineAsm { .. }
            | IrInst::PortIn { .. }
            | IrInst::PortOut { .. }
            | IrInst::PortBitIn { .. }
            | IrInst::PortBitOut { .. }
            | IrInst::Assert { .. }
            | IrInst::Panic { .. }
    )
}

pub fn is_sinkable_pure_inst(
    inst: &IrInst,
    escaped: &[bool],
    kept_slots_written: &HashSet<SlotId>,
) -> bool {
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
        let id_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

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
                                    !ptr_may_alias(
                                        &b_origins, *addr, load_sz, sa, s_sz, globals, machines,
                                    )
                                })
                                && kept_escaped_slot_stores
                                    .iter()
                                    .all(|&es| !escaped_slot_may_alias(&b_origins, *addr, es))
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
                                    us.iter()
                                        .any(|&ub| ub != b_id && !cfg.dominates(target_id, ub))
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
                                        us.iter()
                                            .any(|&ub| ub != b_id && !cfg.dominates(target_id, ub))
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
                                        if *pred_bb != b_id
                                            && cfg.dominates(target_id, *pred_bb)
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
                    func.blocks[target_idx]
                        .insts
                        .splice(phi_end..phi_end, to_insert);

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

/// Verifies that no instruction in `insts` conflicts with sinking a non-volatile `LoadPtr(addr, load_sz)`.
pub fn insts_invariant_for_load(
    insts: &[IrInst],
    origins: &HashMap<ValueId, PtrOrigin>,
    escaped: &[bool],
    (addr, load_sz): (ValueId, Option<u16>),
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    for inst in insts {
        if is_hard_mem_barrier_for_load_sink(inst)
            && !is_bank_transparent_for_load(inst, origins, addr, globals)
        {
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
                if ptr_may_alias(origins, addr, load_sz, *sa, store_sz, globals, machines) {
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
        let id_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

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
                if uses.is_empty() || uses.contains(&def_bb_id) {
                    continue;
                }
                let Some(lca) = cfg.dom_lca(uses) else {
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
                                (addr, load_sz),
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
                                        (addr, load_sz),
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

pub fn is_movable_pure_for_schedule(inst: &IrInst) -> bool {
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
    let mut const_ones: Vec<ValueId> = Vec::new();
    let mut const_vals: HashSet<ValueId> = HashSet::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst);
                    if *val == 1 {
                        const_ones.push(*dst);
                    }
                }
                IrInst::ConstBool { dst, .. } => {
                    const_vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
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
                MoveKind::Pure => {
                    // #756 / #768: On 32-bit values (e.g. ARM Hadamard butterfly `t0 = h0 + h1;
                    // t1 = h0 - h1`), do not sink a 2-operand `BinOp` past the last use of its
                    // two distinct non-constant operands when both operands die strictly before
                    // `limit`. Evaluating both `t0` and `t1` while `h0, h1` are live kills both
                    // raw inputs immediately instead of carrying `h0..h7` across the whole block.
                    if let IrInst::BinOp {
                        ty: IrType::Int(it),
                        lhs,
                        rhs,
                        ..
                    } = &insts[ii]
                        && it.byte_size() >= 4
                        && lhs != rhs
                        && !const_vals.contains(lhs)
                        && !const_vals.contains(rhs)
                    {
                        let term_uses = |v: ValueId| {
                            matches!(
                                func.blocks[bi].term,
                                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. }
                                    if tv == v
                            )
                        };
                        if !term_uses(*lhs) && !term_uses(*rhs) {
                            let last_pair_use = (ii + 1..insts.len())
                                .rev()
                                .find(|&j| insts[j].uses_val(*lhs) || insts[j].uses_val(*rhs));
                            match last_pair_use {
                                None => target_pos = ii + 1,
                                Some(last_j) if last_j < limit => {
                                    // Keep `t0 = h0 + h1` right before its butterfly partner
                                    // `t1 = h0 - h1` so `h0, h1` die at `last_j`.
                                    target_pos = target_pos.min(last_j);
                                }
                                _ => {}
                            }
                        }
                    }
                    // Preserve `x >> 1` before `x & 1` on the same `u8` operand so Z80's
                    // `srl a` carry-bit extraction (`fold_srl_bit0_extract`, #551) can reuse
                    // the bit shifted into CF instead of spilling `x` across `and 1`.
                    if let IrInst::BinOp {
                        op: IrBinOp::Shr,
                        lhs,
                        rhs,
                        ty: IrType::Int(IntType::U8),
                        ..
                    } = &insts[ii]
                        && const_ones.contains(rhs)
                    {
                        for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                            if let IrInst::BinOp {
                                op: IrBinOp::BitAnd,
                                lhs: al,
                                rhs: ar,
                                ..
                            } = mid
                                && ((*al == *lhs && const_ones.contains(ar))
                                    || (*ar == *lhs && const_ones.contains(al)))
                            {
                                target_pos = j;
                                break;
                            }
                        }
                    }
                }
                MoveKind::Local(slot) => {
                    for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                        if matches!(mid, IrInst::StoreLocal { slot: s, .. } if *s == slot) {
                            target_pos = j;
                            break;
                        }
                    }
                }
                MoveKind::LoadPtr(addr, load_sz) => {
                    // Identify `(base_val, base_slot, byte_offset)` for `addr` so we preserve
                    // ascending field order (`+0` before `+2` ...) for sequential HL walking (#638).
                    let base_of_addr = |a: ValueId,
                                        up_to: usize|
                     -> (ValueId, Option<SlotId>, u16) {
                        let (base_v, off) = insts[..up_to]
                            .iter()
                            .rev()
                            .find_map(|p| match p {
                                IrInst::FieldAddr {
                                    dst,
                                    base,
                                    byte_offset,
                                } if *dst == a => Some((*base, *byte_offset)),
                                _ => None,
                            })
                            .unwrap_or((a, 0));
                        let base_slot = insts[..up_to].iter().rev().find_map(|p| match p {
                            IrInst::LoadLocal { dst, slot, .. } if *dst == base_v => Some(*slot),
                            _ => None,
                        });
                        (base_v, base_slot, off)
                    };
                    let (self_base, self_slot, self_off) = base_of_addr(addr, ii);
                    let same_base =
                        |other_base: ValueId, other_slot: Option<SlotId>, j: usize| -> bool {
                            if other_base == self_base {
                                return true;
                            }
                            if let (Some(s1), Some(s2)) = (self_slot, other_slot)
                                && s1 == s2
                                && !insts[ii + 1..j].iter().any(
                                    |m| matches!(m, IrInst::StoreLocal { slot, .. } if *slot == s1),
                                )
                            {
                                return true;
                            }
                            false
                        };
                    let mut hit_call_barrier = false;
                    for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                        let blocked = if is_hard_mem_barrier_for_load_sink(mid)
                            && !is_bank_transparent_for_load(mid, &origins, addr, globals)
                        {
                            hit_call_barrier = matches!(
                                mid,
                                IrInst::Call { .. }
                                    | IrInst::CallIndirect { .. }
                                    | IrInst::ExternCall { .. }
                                    | IrInst::StateDispatch { .. }
                                    | IrInst::StateTransition { .. }
                            );
                            true
                        } else {
                            match mid {
                                IrInst::FieldAddr {
                                    dst: fa_dst,
                                    base,
                                    byte_offset,
                                } if *byte_offset > self_off
                                    && insts[j + 1..limit].iter().any(|u| {
                                        matches!(u, IrInst::LoadPtr { addr: a, .. } if a == fa_dst)
                                    }) =>
                                {
                                    let mid_slot =
                                        insts[..j].iter().rev().find_map(|p| match p {
                                            IrInst::LoadLocal { dst, slot, .. }
                                                if *dst == *base =>
                                            {
                                                Some(*slot)
                                            }
                                            _ => None,
                                        });
                                    same_base(*base, mid_slot, j)
                                }
                                IrInst::LoadPtr { addr: mid_addr, .. } => {
                                    let (mb, ms, mo) = base_of_addr(*mid_addr, j);
                                    mo > self_off && same_base(mb, ms, j)
                                }
                                IrInst::StorePtr {
                                    addr: sa,
                                    ty: sty,
                                    volatile: false,
                                    ..
                                } => {
                                    let store_sz = type_size_opt(sty, structs, machines);
                                    ptr_may_alias(
                                        &origins, addr, load_sz, *sa, store_sz, globals, machines,
                                    )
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
                    // If an intervening call barrier blocks the load from reaching its use,
                    // sinking it down to the call saves no spills of `dst` while extending the
                    // base pointer's live range across earlier arithmetic (#638).
                    if hit_call_barrier && target_pos < limit {
                        target_pos = ii + 1;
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
                        args.iter().enumerate().all(|(i, &v)| i == ai || v != dst)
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
                                let used_later = term_uses || tail.iter().any(|t| t.uses_val(md));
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

fn is_branch_sinkable_pure(inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::UnOp { .. } => true,
        IrInst::BinOp { op, mode, .. } => {
            !matches!(op, IrBinOp::Div | IrBinOp::Rem) && *mode != ArithMode::Checked
                || matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                        | IrBinOp::Shl
                        | IrBinOp::Shr
                )
        }
        _ => false,
    }
}

fn inst_may_write_memory(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::StorePtr { .. }
            | IrInst::Call { .. }
            | IrInst::ExternCall { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::InlineAsm { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
    )
}

/// Sinks cheap pure expressions (and non-volatile global/local loads feeding them when no
/// intervening store/call can alias) down from dominating branch/switch headers into the
/// specific descendant branches that actually consume them (#240).
///
/// - **Single-region sinking (0 duplication)**: when the domtree LCA of all uses of `v` is
///   strictly dominated by `def_bb` (at `<=` loop depth), moves `v` into `lca`.
/// - **Sparse multi-arm sinking (bounded duplication)**: when `v` is only used in `2..=6`
///   mutually non-dominating arms out of a wider branch/switch (`non_using_arms >= using_arms`)
///   and the sunk expression tree has `<= 4` non-constant instructions, clones the tree into each
///   using arm and deletes the original dead definition from the header, eliminating live-range
///   spills across untouched arms.
pub fn sink_pure_exprs_into_branches(func: &mut IrFunction) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }
    let cfg = Cfg::build(func);
    let bb_idx_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Compute loop nesting depth per block so we NEVER sink into a deeper loop.
    let mut loop_depth: HashMap<BlockId, usize> = HashMap::new();
    for lp in cfg.natural_loops() {
        for &bid in &lp.body {
            *loop_depth.entry(bid).or_insert(0) += 1;
        }
    }
    let depth_of = |bid: BlockId| loop_depth.get(&bid).copied().unwrap_or(0);

    // Precompute per-block side effects for fast path safety checks.
    let mut bb_writes_mem: HashSet<BlockId> = HashSet::new();
    let mut bb_written_slots: HashMap<BlockId, HashSet<SlotId>> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst_may_write_memory(inst) {
                bb_writes_mem.insert(bb.id);
            }
            if let IrInst::StoreLocal { slot, .. } = inst {
                bb_written_slots.entry(bb.id).or_default().insert(*slot);
            }
        }
    }

    let mut any_changed = false;
    // Iterate up to 3 rounds so dependent chains (e.g. `BitAnd` -> `Ne`) sink together cleanly.
    for _round in 0..3 {
        let mut defs: HashMap<ValueId, (BlockId, usize, usize)> = HashMap::new();
        let mut uses: HashMap<ValueId, Vec<BlockId>> = HashMap::new();
        let mut phi_used: HashSet<ValueId> = HashSet::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(d) = inst.dst() {
                    defs.insert(d, (bb.id, bi, ii));
                }
                if let IrInst::Phi { incoming, .. } = inst {
                    for &(_, v) in incoming {
                        phi_used.insert(v);
                        uses.entry(v).or_default().push(bb.id);
                    }
                } else {
                    inst.for_each_use(|v| {
                        uses.entry(v).or_default().push(bb.id);
                    });
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                uses.entry(v).or_default().push(bb.id);
            }
        }

        // Check if any path from `def_bb` (after `def_ii`) to `target_bb` (before its first inst)
        // writes memory or any of `needed_slots`.
        let path_is_safe = |def_bb: BlockId,
                            def_bi: usize,
                            def_ii: usize,
                            target_bb: BlockId,
                            reads_mem: bool,
                            needed_slots: &HashSet<SlotId>|
         -> bool {
            if reads_mem || !needed_slots.is_empty() {
                // Check tail of `def_bb` after `def_ii`.
                for inst in &func.blocks[def_bi].insts[def_ii + 1..] {
                    if reads_mem && inst_may_write_memory(inst) {
                        return false;
                    }
                    if let IrInst::StoreLocal { slot, .. } = inst
                        && needed_slots.contains(slot)
                    {
                        return false;
                    }
                }
                // BFS backwards from `target_bb` predecessors to `def_bb`.
                let mut visited: HashSet<BlockId> = HashSet::new();
                let mut work: Vec<BlockId> = cfg.preds(target_bb).to_vec();
                while let Some(p) = work.pop() {
                    if p == def_bb || !visited.insert(p) {
                        continue;
                    }
                    if !cfg.is_reachable(p) {
                        continue;
                    }
                    if reads_mem && bb_writes_mem.contains(&p) {
                        return false;
                    }
                    if !needed_slots.is_empty()
                        && let Some(ws) = bb_written_slots.get(&p)
                        && needed_slots.iter().any(|s| ws.contains(s))
                    {
                        return false;
                    }
                    for &pp in cfg.preds(p) {
                        if !visited.contains(&pp) {
                            work.push(pp);
                        }
                    }
                }
            }
            true
        };

        // Helper: collect the small in-block expression tree rooted at `root_val` in `def_bb`
        // (including ConstInt/ConstBool, AddrGlobal, non-volatile LoadPtr(AddrGlobal), LoadLocal,
        // and pure ops defined in `def_bb` that only feed this tree or are cheap to duplicate).
        let collect_tree = |root_val: ValueId,
                            def_bb: BlockId|
         -> Option<(Vec<ValueId>, bool, HashSet<SlotId>)> {
            let mut order: Vec<ValueId> = Vec::new();
            let mut seen: HashSet<ValueId> = HashSet::new();
            let mut reads_mem = false;
            let mut slots: HashSet<SlotId> = HashSet::new();
            let mut non_const_count = 0usize;

            #[allow(clippy::too_many_arguments)]
            fn visit(
                v: ValueId,
                def_bb: BlockId,
                func: &IrFunction,
                defs: &HashMap<ValueId, (BlockId, usize, usize)>,
                seen: &mut HashSet<ValueId>,
                order: &mut Vec<ValueId>,
                reads_mem: &mut bool,
                slots: &mut HashSet<SlotId>,
                non_const_count: &mut usize,
                is_root: bool,
            ) -> bool {
                if !seen.insert(v) {
                    return true;
                }
                let Some(&(dbb, bi, ii)) = defs.get(&v) else {
                    return !is_root;
                };
                if dbb != def_bb {
                    return !is_root;
                }
                let inst = &func.blocks[bi].insts[ii];
                let ok_inst = match inst {
                    IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => true,
                    IrInst::LoadPtr {
                        addr,
                        volatile: false,
                        ..
                    } => {
                        let is_global_addr = defs.get(addr).is_some_and(|&(ab, abi, aii)| {
                            ab == def_bb
                                && matches!(func.blocks[abi].insts[aii], IrInst::AddrGlobal { .. })
                        });
                        if is_global_addr {
                            *reads_mem = true;
                            *non_const_count += 1;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::LoadLocal { slot, .. } => {
                        slots.insert(*slot);
                        *non_const_count += 1;
                        true
                    }
                    _ if is_branch_sinkable_pure(inst) => {
                        *non_const_count += 1;
                        true
                    }
                    _ => false,
                };
                if !ok_inst || *non_const_count > 4 {
                    return false;
                }
                let mut op_ok = true;
                inst.for_each_use(|u| {
                    if op_ok
                        && !visit(
                            u,
                            def_bb,
                            func,
                            defs,
                            seen,
                            order,
                            reads_mem,
                            slots,
                            non_const_count,
                            false,
                        )
                    {
                        op_ok = false;
                    }
                });
                if !op_ok {
                    return false;
                }
                order.push(v);
                true
            }

            if !visit(
                root_val,
                def_bb,
                func,
                &defs,
                &mut seen,
                &mut order,
                &mut reads_mem,
                &mut slots,
                &mut non_const_count,
                true,
            ) {
                return None;
            }
            if non_const_count == 0 {
                return None;
            }
            Some((order, reads_mem, slots))
        };

        let mut round_changed = false;
        let mut candidates: Vec<(ValueId, BlockId, usize, usize)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(d) = inst.dst()
                    && is_branch_sinkable_pure(inst)
                    && !matches!(
                        inst,
                        IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::AddrLocal { .. }
                    )
                    && !phi_used.contains(&d)
                {
                    candidates.push((d, bb.id, bi, ii));
                }
            }
        }

        for (v, def_bb, def_bi, def_ii) in candidates {
            let Some(use_bbs) = uses.get(&v) else {
                continue;
            };
            if use_bbs.is_empty() || use_bbs.contains(&def_bb) {
                continue;
            }
            let mut uniq_uses: Vec<BlockId> = use_bbs.clone();
            uniq_uses.sort_unstable();
            uniq_uses.dedup();

            // Keep only maximal (highest in domtree) use roots: if u1 dominates u2, u1 covers u2.
            let roots: Vec<BlockId> = uniq_uses
                .iter()
                .copied()
                .filter(|&u| {
                    !uniq_uses
                        .iter()
                        .any(|&other| other != u && cfg.dominates(other, u))
                })
                .collect();
            if roots.is_empty() || roots.iter().any(|&u| !cfg.strictly_dominates(def_bb, u)) {
                continue;
            }

            let def_depth = depth_of(def_bb);
            let Some(lca) = cfg.dom_lca(&roots) else {
                continue;
            };

            let target_roots: Vec<BlockId> = if lca != def_bb && cfg.strictly_dominates(def_bb, lca)
            {
                if depth_of(lca) > def_depth {
                    continue;
                }
                vec![lca]
            } else if roots.len() >= 2 && roots.len() <= 6 {
                // Sparse multi-arm sinking: require all roots at `<= def_depth` and ensure the
                // expression is NOT used on every path (at least as many non-using exits/arms).
                if roots.iter().any(|&u| depth_of(u) > def_depth) {
                    continue;
                }
                // Count reachable blocks strictly dominated by `def_bb` that terminate in Return
                // or have no successors inside `roots` (proxy for non-using switch arms).
                let non_using_arms = func
                    .blocks
                    .iter()
                    .filter(|b| {
                        cfg.strictly_dominates(def_bb, b.id)
                            && matches!(b.term, Terminator::Return(_) | Terminator::Goto(_))
                            && !roots.iter().any(|&r| cfg.dominates(r, b.id))
                            && !roots.iter().any(|&r| cfg.dominates(b.id, r))
                    })
                    .count();
                if non_using_arms < roots.len() {
                    continue;
                }
                roots
            } else {
                continue;
            };

            let Some((tree_vals, reads_mem, needed_slots)) = collect_tree(v, def_bb) else {
                continue;
            };
            // Verify every target root has a safe path from `def_bb`.
            if !target_roots
                .iter()
                .all(|&tb| path_is_safe(def_bb, def_bi, def_ii, tb, reads_mem, &needed_slots))
            {
                continue;
            }

            // Clone `tree_vals` into the start (after Phis) of each target root, and rewrite
            // all uses of `v` in blocks dominated by that root.
            let mut root_new_v: Vec<(BlockId, ValueId)> = Vec::with_capacity(target_roots.len());
            let mut next_val = func.next_val;
            for &tb in &target_roots {
                let Some(&tbi) = bb_idx_map.get(&tb) else {
                    continue;
                };
                let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
                let mut cloned_insts: Vec<IrInst> = Vec::with_capacity(tree_vals.len());
                for &tv in &tree_vals {
                    let &(_, bi, ii) = &defs[&tv];
                    let mut inst = func.blocks[bi].insts[ii].clone();
                    inst.for_each_use_mut(|u| {
                        if let Some(&mapped) = val_map.get(u) {
                            *u = mapped;
                        }
                    });
                    let new_d = next_val;
                    next_val += 1;
                    match &mut inst {
                        IrInst::ConstInt { dst, .. }
                        | IrInst::ConstBool { dst, .. }
                        | IrInst::AddrGlobal { dst, .. }
                        | IrInst::AddrLocal { dst, .. }
                        | IrInst::FieldAddr { dst, .. }
                        | IrInst::LoadLocal { dst, .. }
                        | IrInst::LoadPtr { dst, .. }
                        | IrInst::Cast { dst, .. }
                        | IrInst::UnOp { dst, .. }
                        | IrInst::BinOp { dst, .. } => *dst = new_d,
                        _ => {}
                    }
                    val_map.insert(tv, new_d);
                    cloned_insts.push(inst);
                }
                let insert_pos = func.blocks[tbi]
                    .insts
                    .iter()
                    .take_while(|i| matches!(i, IrInst::Phi { .. }))
                    .count();
                func.blocks[tbi]
                    .insts
                    .splice(insert_pos..insert_pos, cloned_insts);
                root_new_v.push((tb, val_map[&v]));
            }
            func.next_val = next_val;

            // Rewrite all uses of `v` in blocks dominated by each target root.
            for bb in &mut func.blocks {
                let Some(&(_, new_v)) = root_new_v.iter().find(|&&(r, _)| cfg.dominates(r, bb.id))
                else {
                    continue;
                };
                for inst in &mut bb.insts {
                    inst.for_each_use_mut(|u| {
                        if *u == v {
                            *u = new_v;
                        }
                    });
                }
                if let Terminator::Return(Some(u)) | Terminator::Branch { cond: u, .. } =
                    &mut bb.term
                    && *u == v
                {
                    *u = new_v;
                }
            }

            round_changed = true;
            any_changed = true;
            break; // Rebuild defs/uses cleanly after each sink.
        }

        if round_changed {
            // Remove now-dead pure/load instructions from the source block.
            loop {
                let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
                for bb in &func.blocks {
                    for inst in &bb.insts {
                        inst.for_each_use(|u| *use_counts.entry(u).or_insert(0) += 1);
                    }
                    if let Terminator::Return(Some(u)) | Terminator::Branch { cond: u, .. } =
                        bb.term
                    {
                        *use_counts.entry(u).or_insert(0) += 1;
                    }
                }
                let mut dropped = false;
                for bb in &mut func.blocks {
                    let before = bb.insts.len();
                    bb.insts.retain(|inst| {
                        let removable = is_branch_sinkable_pure(inst)
                            || matches!(
                                inst,
                                IrInst::LoadLocal { .. }
                                    | IrInst::LoadPtr {
                                        volatile: false,
                                        ..
                                    }
                            );
                        if removable
                            && let Some(d) = inst.dst()
                            && use_counts.get(&d).copied().unwrap_or(0) == 0
                        {
                            return false;
                        }
                        true
                    });
                    if bb.insts.len() != before {
                        dropped = true;
                    }
                }
                if !dropped {
                    break;
                }
            }
        } else {
            break;
        }
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_global(name: &str, owner_state: Option<(u32, u8)>) -> IrGlobal {
        IrGlobal {
            name: name.to_string(),
            ty: IrType::Int(IntType::U8),
            mutable: true,
            in_rom: false,
            volatile: false,
            is_pub: false,
            export_name: None,
            is_extern: false,
            fixed_addr: None,
            space: None,
            align: 1,
            soa: false,
            owner_state,
            owned_by_irq: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: Vec::new(),
        }
    }

    fn mk_state(id: u8, name: &str, parent: Option<u8>) -> StateDef {
        StateDef {
            id,
            name: name.to_string(),
            parent,
            is_leaf: parent.is_some(),
            initial_child: None,
            leaf_range: (id, id),
            fields: Vec::new(),
            size: 0,
            on_enter: None,
            on_exit: None,
            methods: HashMap::new(),
            overlay_slot: None,
            swap_boundary: false,
            code_space: None,
            extra_code_spaces: Vec::new(),
        }
    }

    #[test]
    fn issue595_state_owned_global_aliasing_rules() {
        let machines = vec![MachineDef {
            id: 0,
            name: "Game".to_string(),
            strict_transitions: false,
            smc: false,
            shared_fields: Vec::new(),
            states: vec![
                mk_state(0, "Play", None),
                mk_state(1, "Stage5A", Some(0)),
                mk_state(2, "Stage5B", Some(0)),
            ],
            initial_state: 1,
            transitions: vec![0; 3],
            tag_offset: 0,
            payload_offset: 2,
            total_size: 2,
        }];
        let globals = vec![
            mk_global("G_RESIDENT", None),
            mk_global("PLAY_STATE", Some((0, 0))),
            mk_global("S5A_STATE", Some((0, 1))),
            mk_global("S5B_STATE", Some((0, 2))),
            mk_global("S5B_TELE_BUF", Some((0, 2))),
            mk_global("OTHER_MACHINE_STATE", Some((1, 0))),
        ];
        let mut origins = HashMap::new();
        for g in 0..6u32 {
            origins.insert(g, PtrOrigin::Global(g, Some(0)));
        }

        // Resident vs state-owned: disjoint.
        assert!(!ptr_may_alias(
            &origins,
            0,
            Some(1),
            3,
            Some(1),
            &globals,
            &machines
        ));
        assert!(!ptr_may_alias(
            &origins,
            3,
            Some(1),
            0,
            Some(1),
            &globals,
            &machines
        ));
        // Distinct globals in the same state: disjoint.
        assert!(!ptr_may_alias(
            &origins,
            3,
            Some(1),
            4,
            Some(1),
            &globals,
            &machines
        ));
        // Ancestor state vs child state: disjoint.
        assert!(!ptr_may_alias(
            &origins,
            1,
            Some(1),
            3,
            Some(1),
            &globals,
            &machines
        ));
        assert!(!ptr_may_alias(
            &origins,
            3,
            Some(1),
            1,
            Some(1),
            &globals,
            &machines
        ));
        // Different machines: disjoint.
        assert!(!ptr_may_alias(
            &origins,
            3,
            Some(1),
            5,
            Some(1),
            &globals,
            &machines
        ));
        // Mutually exclusive sibling states in the same machine: may alias!
        assert!(ptr_may_alias(
            &origins,
            2,
            Some(1),
            3,
            Some(1),
            &globals,
            &machines
        ));
        // Same global at overlapping offset: may alias.
        assert!(ptr_may_alias(
            &origins,
            3,
            Some(1),
            3,
            Some(1),
            &globals,
            &machines
        ));
    }

    #[test]
    fn issue638_schedule_preserves_ascending_field_loads_before_call_barrier() {
        let i16t = IrType::Int(IntType::I16);
        let ref_pair = IrType::Ref {
            mutable: false,
            inner: Box::new(IrType::Struct(0)),
        };
        let structs = vec![StructDef {
            name: "Pair".into(),
            fields: vec![
                ("cos_a".into(), i16t.clone(), 0),
                ("sin_a".into(), i16t.clone(), 2),
            ],
            size: 4,
            export_asm_layout: None,
        }];
        let mut func = IrFunction {
            id: 0,
            name: "pair_order".into(),
            is_pub: false,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "e".into(),
                    ty: ref_pair.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "x".into(),
                    ty: i16t.clone(),
                    mutable: false,
                },
            ],
            ret_ty: i16t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_pair,
                    },
                    IrInst::LoadPtr {
                        dst: 1,
                        addr: 0,
                        ty: i16t.clone(),
                        volatile: false,
                    },
                    IrInst::FieldAddr {
                        dst: 2,
                        base: 0,
                        byte_offset: 2,
                    },
                    IrInst::LoadPtr {
                        dst: 3,
                        addr: 2,
                        ty: i16t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 1,
                        ty: i16t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: i16t.clone(),
                        val: 66,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: i16t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::Call {
                        dst: Some(7),
                        func: 1,
                        args: vec![6, 1],
                    },
                    IrInst::Call {
                        dst: Some(8),
                        func: 1,
                        args: vec![6, 3],
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: i16t,
                        lhs: 7,
                        rhs: 8,
                        site_id: 1,
                    },
                ],
                term: Terminator::Return(Some(9)),
            }],
            next_val: 10,
        };
        schedule_loads_near_use_with_context(&mut func, &structs, &[], &[], &[]);
        let pos_cos = func.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::LoadPtr { dst: 1, .. }))
            .unwrap();
        let pos_sin = func.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::LoadPtr { dst: 3, .. }))
            .unwrap();
        let pos_sub = func.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::BinOp { dst: 6, .. }))
            .unwrap();
        assert!(
            pos_cos < pos_sin,
            "offset +0 load (cos_a) must remain before offset +2 load (sin_a): {:?}",
            func.blocks[0].insts
        );
        assert!(
            pos_sin < pos_sub,
            "call-barrier-blocked sin_a must stay before unrelated arithmetic: {:?}",
            func.blocks[0].insts
        );
    }
}
