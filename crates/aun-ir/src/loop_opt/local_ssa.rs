use super::*;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{HashMap, HashSet};

/// Moves a single-use comparison feeding `Terminator::Branch` to the end of its basic block
/// when only pure constants / non-conflicting `StoreLocal` copies (such as short-circuit `&&`/`||`
/// default-value stores) intervene, so `collect_fused_cmp_dsts` fuses the comparison directly
/// into the branch instead of materializing 0/1 and immediately re-testing (#197).
pub fn sink_branch_cmp_to_end(func: &mut IrFunction) -> bool {
    let mut changed = false;
    let escaped = func.escaped_locals();
    for bb_idx in 0..func.blocks.len() {
        let Terminator::Branch { cond, .. } = func.blocks[bb_idx].term else {
            continue;
        };
        let len = func.blocks[bb_idx].insts.len();
        if len < 2 {
            continue;
        }
        if func.blocks[bb_idx].insts[len - 1].dst() == Some(cond) {
            continue;
        }
        let Some(cmp_ii) = func.blocks[bb_idx].insts.iter().position(|inst| {
            matches!(
                inst,
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                } if *dst == cond
            )
        }) else {
            continue;
        };
        // `cond` must not be used anywhere except this block's terminator.
        let used_in_insts = func.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| inst.uses_val(cond))
        }) || func.blocks.iter().enumerate().any(|(bi, b)| {
            bi != bb_idx
                && matches!(
                    b.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == cond
                )
        });
        if used_in_insts {
            continue;
        }
        // Only move past call-free / side-effect-light tail instructions (typically `ConstBool`
        // + `StoreLocal` for `&&`/`||` short-circuit defaults) so live ranges do not cross calls.
        let tail_ok = func.blocks[bb_idx].insts[cmp_ii + 1..].iter().all(|inst| {
            matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::StoreLocal { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::AddrLocal { .. }
                    | IrInst::FieldAddr { .. }
            )
        });
        if !tail_ok {
            continue;
        }

        // If the tail consists solely of `Const*` + non-escaping `StoreLocal(s)` to slots never
        // read in `..=cmp_ii`, hoist those tail instructions BEFORE the comparison's immediate
        // operand loads so `Load + Cmp + Branch` stay adjacent without spilling `A`.
        let tail_slots: Vec<SlotId> = func.blocks[bb_idx].insts[cmp_ii + 1..]
            .iter()
            .filter_map(|inst| match inst {
                IrInst::StoreLocal { slot, .. } => Some(*slot),
                _ => None,
            })
            .collect();
        let can_hoist_tail = !tail_slots.is_empty()
            && func.blocks[bb_idx].insts[cmp_ii + 1..].iter().all(|inst| {
                matches!(
                    inst,
                    IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::StoreLocal { .. }
                )
            })
            && tail_slots
                .iter()
                .all(|&s| (s as usize) >= escaped.len() || !escaped[s as usize])
            && !func.blocks[bb_idx].insts[..=cmp_ii].iter().any(|inst| {
                matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. }
                        | IrInst::StoreLocal { slot, .. }
                        | IrInst::AddrLocal { slot, .. }
                        if tail_slots.contains(slot)
                )
            });

        if can_hoist_tail {
            // Find the earliest operand-producing instruction in this block for `cmp_ii`
            // (walk back over pure Const/Addr/FieldAddr/LoadPtr/LoadLocal feeding `cmp_ii`).
            let mut needed: HashSet<ValueId> = HashSet::new();
            func.blocks[bb_idx].insts[cmp_ii].for_each_use(|v| {
                needed.insert(v);
            });
            let mut insert_pos = cmp_ii;
            for k in (0..cmp_ii).rev() {
                if let Some(d) = func.blocks[bb_idx].insts[k].dst()
                    && needed.contains(&d)
                {
                    if matches!(
                        func.blocks[bb_idx].insts[k],
                        IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::LoadLocal { .. }
                            | IrInst::LoadPtr {
                                volatile: false,
                                ..
                            }
                    ) {
                        insert_pos = k;
                        func.blocks[bb_idx].insts[k].for_each_use(|v| {
                            needed.insert(v);
                        });
                    } else {
                        break;
                    }
                }
            }
            let tail: Vec<IrInst> = func.blocks[bb_idx].insts.drain(cmp_ii + 1..).collect();
            // Only hoist if every value used by `tail` is defined inside `tail` or before `insert_pos`.
            let tail_defs: HashSet<ValueId> = tail.iter().filter_map(|i| i.dst()).collect();
            let mid_defs: HashSet<ValueId> = func.blocks[bb_idx].insts[insert_pos..cmp_ii]
                .iter()
                .filter_map(|i| i.dst())
                .collect();
            let mut tail_uses_mid = false;
            for ti in &tail {
                ti.for_each_use(|v| {
                    if !tail_defs.contains(&v) && mid_defs.contains(&v) {
                        tail_uses_mid = true;
                    }
                });
            }
            if !tail_uses_mid {
                func.blocks[bb_idx]
                    .insts
                    .splice(insert_pos..insert_pos, tail);
                changed = true;
                continue;
            } else {
                func.blocks[bb_idx].insts.extend(tail);
            }
        }

        let cmp_inst = func.blocks[bb_idx].insts.remove(cmp_ii);
        func.blocks[bb_idx].insts.push(cmp_inst);
        changed = true;
    }
    changed
}

/// Sinks a join-block copy `h = p` into the predecessors that set `p`. Loop-carried values
/// leave this shape after SSA destruction: every edge into the latch writes a Phi slot `p`,
/// and the latch copies it back to the variable's slot `h`. An edge that only passed `h`
/// through (`p = h`, e.g. a `continue`) then does nothing, and the others store to `h`
/// directly.
pub fn sink_join_copies_into_preds(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    let escaped = func.escaped_locals();
    let cfg = Cfg::build(func);
    let idx_of: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut changed = false;
    for ji in 0..func.blocks.len() {
        let jid = func.blocks[ji].id;
        // `v = load p; store h, v` at the top of the join, before anything touching `p` or `h`.
        let insts = &func.blocks[ji].insts;
        let Some(li) = insts
            .iter()
            .position(|i| matches!(i, IrInst::LoadLocal { .. }))
        else {
            continue;
        };
        let (
            IrInst::LoadLocal {
                dst: v,
                slot: p,
                ty,
            },
            Some(IrInst::StoreLocal { slot: h, val, .. }),
        ) = (&insts[li], insts.get(li + 1))
        else {
            continue;
        };
        let (v, p, h, ty) = (*v, *p, *h, ty.clone());
        let touches = |i: &IrInst, s: SlotId| matches!(i, IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } if *slot == s);
        if *val != v
            || p == h
            || (p as usize) < func.param_count
            || p as usize >= n_slots
            || h as usize >= n_slots
            || escaped[p as usize]
            || escaped[h as usize]
            || func.locals[p as usize].ty != func.locals[h as usize].ty
            || insts[..li].iter().any(|i| touches(i, p) || touches(i, h))
        {
            continue;
        }
        let v_uses = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.uses_val(v))
            .count();
        let v_in_term = func.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Return(Some(t)) | Terminator::Branch { cond: t, .. } if t == v)
        });
        // `p` is read only here and written only as the last write in a predecessor.
        let p_loads = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == p))
            .count();
        if v_uses != 1 || v_in_term || p_loads != 1 {
            continue;
        }
        let preds = cfg.preds(jid).to_vec();
        if preds.is_empty() {
            continue;
        }
        // Per predecessor: the index of its `p` store and whether it passes `h` through.
        let mut plan: Vec<(usize, usize, bool)> = Vec::new();
        let mut ok = true;
        for pid in &preds {
            let Some(&pi) = idx_of.get(pid) else {
                ok = false;
                break;
            };
            let pb = &func.blocks[pi];
            if pi == ji || !matches!(pb.term, Terminator::Goto(t) if t == jid) {
                ok = false;
                break;
            }
            let Some(si) = pb.insts.iter().rposition(|i| touches(i, p)) else {
                ok = false;
                break;
            };
            let IrInst::StoreLocal { val: x, .. } = &pb.insts[si] else {
                ok = false;
                break;
            };
            // Nothing after the `p` store may read or write `h`.
            if pb.insts[si + 1..].iter().any(|i| touches(i, h)) {
                ok = false;
                break;
            }
            // `p = h` with `h` unchanged since that load passes `h` through.
            let passes_h = pb.insts[..si]
                .iter()
                .rposition(|i| touches(i, h))
                .is_some_and(|k| matches!(&pb.insts[k], IrInst::LoadLocal { dst, .. } if dst == x));
            plan.push((pi, si, passes_h));
        }
        let p_stores = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == p))
            .count();
        // Pass-through edges are what this saves. The other edges only retarget their store,
        // but `p` may sit in a register `h` cannot, and a shared join store lets the tails of
        // those edges merge, so require pass-through edges to be at least half.
        let pass_count = plan.iter().filter(|&&(_, _, passes_h)| passes_h).count();
        if !ok || p_stores != plan.len() || pass_count == 0 || pass_count * 2 < plan.len() {
            continue;
        }
        for (pi, si, passes_h) in plan {
            if passes_h {
                func.blocks[pi].insts.remove(si);
            } else if let IrInst::StoreLocal { slot, ty: sty, .. } = &mut func.blocks[pi].insts[si]
            {
                *slot = h;
                *sty = ty.clone();
            }
        }
        func.blocks[ji].insts.drain(li..li + 2);
        changed = true;
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Rewrites loads and stores through the address of an inlined reference parameter into
/// direct slot accesses. Field access reads such a pointer back through `AddrLocal`, which
/// marks the slot as address-taken and keeps it out of `IX` promotion. Real parameters are
/// left alone (`IX` parameter promotion recognises their form), as are source-level
/// reference bindings: rewriting those too made bbb88 larger.
/// Collapses non-escaping `Ref` locals (`let b: &mut T = &mut ARR[i];`) whose sole store
/// copies an OSR pointer local (`__osr_ptr_*`), rewriting `LoadPtr(AddrLocal(b))` into
/// direct `LoadLocal(osr_slot)` so `detect_ix_local` promotes the loop pointer to `IX`
/// across calls and branches (#186).
pub fn collapse_osr_ref_aliases(func: &mut IrFunction) -> bool {
    let ref_locals: HashMap<SlotId, IrType> = func
        .locals
        .iter()
        .filter(|l| l.id as usize >= func.param_count && matches!(l.ty, IrType::Ref { .. }))
        .map(|l| (l.id, l.ty.clone()))
        .collect();
    if ref_locals.is_empty() {
        return false;
    }
    let cfg = crate::cfg::Cfg::build(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Map `AddrLocal(slot) -> slot` for candidate Ref locals.
    let mut addr_of: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst
                && ref_locals.contains_key(slot)
            {
                addr_of.insert(*dst, *slot);
            }
        }
    }

    // Reject any Ref local whose address escapes (used by anything other than non-volatile LoadPtr).
    let mut escapes: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let direct_load = match inst {
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                } => addr_of
                    .get(addr)
                    .is_some_and(|s| ref_locals.get(s) == Some(ty))
                    .then_some(*addr),
                _ => None,
            };
            inst.for_each_use(|v| {
                if Some(v) != direct_load
                    && let Some(&slot) = addr_of.get(&v)
                {
                    escapes.insert(slot);
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&slot) = addr_of.get(&v)
        {
            escapes.insert(slot);
        }
    }

    // Collect single-store `StoreLocal(alias_slot, LoadLocal(osr_slot))` candidates.
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut single_store: HashMap<SlotId, (usize, usize, SlotId)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut last_load_local: HashMap<ValueId, (usize, SlotId)> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    last_load_local.insert(*dst, (ii, *slot));
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if ref_locals.contains_key(slot) && !escapes.contains(slot) {
                        let cnt = store_counts.entry(*slot).or_insert(0);
                        *cnt += 1;
                        if *cnt == 1
                            && let Some(&(load_ii, osr_slot)) = last_load_local.get(val)
                            && osr_slot != *slot
                            && func
                                .locals
                                .get(osr_slot as usize)
                                .is_some_and(|l| l.name.starts_with("__osr_ptr_"))
                            && !bb.insts[load_ii + 1..ii]
                                .iter()
                                .any(|m| matches!(m, IrInst::StoreLocal { slot: s, .. } if *s == osr_slot))
                        {
                            single_store.insert(*slot, (bi, ii, osr_slot));
                        } else {
                            single_store.remove(slot);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    single_store.retain(|s, _| store_counts.get(s) == Some(&1));
    if single_store.is_empty() {
        return false;
    }

    // Verify that `osr_slot` is not modified on any path from `StoreLocal(alias_slot)`
    // to any read of `alias_slot`.
    let mut valid_aliases: HashMap<SlotId, SlotId> = HashMap::new();
    for (&alias_slot, &(def_bi, def_ii, osr_slot)) in &single_store {
        let mut stores_osr = vec![false; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            stores_osr[bi] = bb
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == osr_slot));
        }
        let store_after_def_in_def_bb = func.blocks[def_bi].insts[def_ii + 1..]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == osr_slot));

        let mut ok = true;
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut osr_stored_before_ii = false;
            for (ii, inst) in bb.insts.iter().enumerate() {
                let reads_alias = match inst {
                    IrInst::LoadPtr {
                        addr,
                        volatile: false,
                        ..
                    } => addr_of.get(addr) == Some(&alias_slot),
                    IrInst::LoadLocal { slot, .. } => *slot == alias_slot,
                    _ => false,
                };
                if reads_alias {
                    if bi == def_bi {
                        if ii <= def_ii
                            || bb.insts[def_ii + 1..ii].iter().any(
                                |m| matches!(m, IrInst::StoreLocal { slot, .. } if *slot == osr_slot),
                            )
                        {
                            ok = false;
                            break;
                        }
                    } else {
                        let def_id = func.blocks[def_bi].id;
                        let use_id = bb.id;
                        if store_after_def_in_def_bb
                            || osr_stored_before_ii
                            || !cfg.dominates(def_id, use_id)
                        {
                            ok = false;
                            break;
                        }
                        let mut visited = vec![false; func.blocks.len()];
                        let mut work = std::collections::VecDeque::new();
                        for &pid in cfg.preds(use_id) {
                            if let Some(&p) = id_to_idx.get(&pid)
                                && p != def_bi
                                && !visited[p]
                            {
                                visited[p] = true;
                                work.push_back(p);
                            }
                        }
                        while let Some(cur) = work.pop_front() {
                            if stores_osr[cur] {
                                ok = false;
                                break;
                            }
                            for &pid in cfg.preds(func.blocks[cur].id) {
                                if let Some(&p) = id_to_idx.get(&pid)
                                    && p != def_bi
                                    && !visited[p]
                                {
                                    visited[p] = true;
                                    work.push_back(p);
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                }
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == osr_slot) {
                    osr_stored_before_ii = true;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            valid_aliases.insert(alias_slot, osr_slot);
        }
    }

    if valid_aliases.is_empty() {
        return false;
    }

    for bb in &mut func.blocks {
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for inst in bb.insts.drain(..) {
            match inst {
                IrInst::AddrLocal { slot, .. } if valid_aliases.contains_key(&slot) => {}
                IrInst::StoreLocal { slot, .. } if valid_aliases.contains_key(&slot) => {}
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } if addr_of
                    .get(&addr)
                    .is_some_and(|s| valid_aliases.contains_key(s)) =>
                {
                    let osr_slot = valid_aliases[&addr_of[&addr]];
                    let ty = func.locals[osr_slot as usize].ty.clone();
                    new_insts.push(IrInst::LoadLocal {
                        dst,
                        slot: osr_slot,
                        ty,
                    });
                }
                IrInst::LoadLocal { dst, slot, .. } if valid_aliases.contains_key(&slot) => {
                    let osr_slot = valid_aliases[&slot];
                    let ty = func.locals[osr_slot as usize].ty.clone();
                    new_insts.push(IrInst::LoadLocal {
                        dst,
                        slot: osr_slot,
                        ty,
                    });
                }
                other => new_insts.push(other),
            }
        }
        bb.insts = new_insts;
    }
    crate::opt::dce(func);
    true
}

pub fn access_ref_locals_directly(func: &mut IrFunction) -> bool {
    let ref_locals: HashMap<SlotId, IrType> = func
        .locals
        .iter()
        .filter(|l| {
            l.id as usize >= func.param_count
                && l.name.starts_with("__inl_")
                && matches!(l.ty, IrType::Ref { .. })
        })
        .map(|l| (l.id, l.ty.clone()))
        .collect();
    if ref_locals.is_empty() {
        return false;
    }
    let mut addr_of: HashMap<ValueId, SlotId> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let IrInst::AddrLocal { dst, slot } = inst
            && ref_locals.contains_key(slot)
        {
            addr_of.insert(*dst, *slot);
        }
    }
    // A slot qualifies only if no address of it is used for anything but a whole access.
    let mut escapes: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let direct = match inst {
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                } => addr_of
                    .get(addr)
                    .is_some_and(|s| matches!(ty, IrType::Ref { .. }) && ref_locals.contains_key(s))
                    .then_some(*addr),
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => addr_of
                    .get(addr)
                    .is_some_and(|_| matches!(ty, IrType::Ref { .. }) && val != addr)
                    .then_some(*addr),
                _ => None,
            };
            inst.for_each_use(|v| {
                if Some(v) != direct
                    && let Some(&slot) = addr_of.get(&v)
                {
                    escapes.insert(slot);
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&slot) = addr_of.get(&v)
        {
            escapes.insert(slot);
        }
    }
    addr_of.retain(|_, slot| !escapes.contains(slot));
    if addr_of.is_empty() {
        return false;
    }
    for bb in &mut func.blocks {
        bb.insts.retain_mut(|inst| {
            match inst {
                IrInst::AddrLocal { dst, .. } => return !addr_of.contains_key(dst),
                IrInst::LoadPtr { dst, addr, ty, .. } => {
                    if let Some(&slot) = addr_of.get(addr) {
                        *inst = IrInst::LoadLocal {
                            dst: *dst,
                            slot,
                            ty: ty.clone(),
                        };
                    }
                }
                IrInst::StorePtr { addr, val, ty, .. } => {
                    if let Some(&slot) = addr_of.get(addr) {
                        *inst = IrInst::StoreLocal {
                            slot,
                            val: *val,
                            ty: ty.clone(),
                        };
                    }
                }
                _ => {}
            }
            true
        });
    }
    true
}

/// Merges non-interfering local slots linked by a `Phi` copy when either:
/// - they form a round-trip copy (`a -> b` and `b -> a`), or
/// - the copy lies inside a natural loop body (eliminating loop-carried `continue`-edge
///   and multi-hop `Phi` copy chains without extending cold non-loop live ranges).
pub fn coalesce_phi_copies(func: &mut IrFunction) -> bool {
    let mut rejected: HashSet<(SlotId, SlotId)> = HashSet::new();
    let mut changed = false;
    loop {
        let cfg = Cfg::build(func);
        let loop_bbs: HashSet<BlockId> = cfg
            .natural_loops()
            .iter()
            .flat_map(|lp| lp.body.iter().copied())
            .collect();
        let escaped = func.escaped_locals();
        let eligible = |slot: SlotId| {
            slot as usize >= func.param_count
                && !escaped.get(slot as usize).copied().unwrap_or(false)
        };
        let local = |slot: SlotId| func.locals.iter().find(|l| l.id == slot);
        let mut copied: HashSet<(SlotId, SlotId)> = HashSet::new();
        let mut loop_candidate: Option<(SlotId, SlotId)> = None;
        let mut candidate = None;
        'search: for bb in &func.blocks {
            let in_loop = loop_bbs.contains(&bb.id);
            let mut loaded: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        loaded.insert(*dst, *slot);
                    }
                    IrInst::StoreLocal { slot: to, val, .. } => {
                        if let Some(&from) = loaded.get(val)
                            && from != *to
                            && !rejected.contains(&(from, *to))
                            && eligible(from)
                            && eligible(*to)
                            && let (Some(a), Some(b)) = (local(from), local(*to))
                            && a.ty == b.ty
                            && (a.name.starts_with("__phi_") || b.name.starts_with("__phi_"))
                        {
                            copied.insert((from, *to));
                            // Prefer direct round trips first; otherwise coalesce loop-body
                            // Phi copies so continue-edge and multi-hop loop Phis disappear.
                            if copied.contains(&(*to, from)) {
                                candidate = Some((from, *to));
                                break 'search;
                            }
                            if in_loop && loop_candidate.is_none() {
                                loop_candidate = Some((from, *to));
                            }
                        }
                        loaded.retain(|_, s| s != to);
                    }
                    _ => {}
                }
            }
        }
        let Some((from, to)) = candidate.or(loop_candidate) else {
            break;
        };
        if slots_interfere(func, from, to) {
            rejected.insert((from, to));
            rejected.insert((to, from));
            continue;
        }

        // Keep the source-level variable's slot when only one side is a `Phi` temporary.
        let from_is_phi = func
            .locals
            .iter()
            .any(|l| l.id == from && l.name.starts_with("__phi_"));
        let (keep, drop) = if from_is_phi { (to, from) } else { (from, to) };
        for bb in &mut func.blocks {
            let mut current: HashSet<ValueId> = HashSet::new();
            bb.insts.retain_mut(|inst| match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    if *slot == drop {
                        *slot = keep;
                    }
                    if *slot == keep {
                        current.insert(*dst);
                    }
                    true
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if *slot == drop {
                        *slot = keep;
                    }
                    if *slot != keep {
                        return true;
                    }
                    if current.contains(val) {
                        return false;
                    }
                    current.clear();
                    true
                }
                _ => true,
            });
        }
        changed = true;
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Whether slots `a` and `b` must stay apart: one is written with something other than the
/// other's current value while the other is still needed, or a value read from one is used
/// after a write to the other (the backend may read it from the slot lazily).
pub fn slots_interfere(func: &IrFunction, a: SlotId, b: SlotId) -> bool {
    let bit = |slot: SlotId| {
        if slot == a {
            1u8
        } else if slot == b {
            2
        } else {
            0
        }
    };
    let cfg = Cfg::build(func);
    let idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, bb)| (bb.id, i))
        .collect();

    // Per block: values loaded from either slot, and for each store whether it writes the
    // other slot's current value.
    let mut copies: HashSet<(usize, usize)> = HashSet::new();
    let mut loads: HashMap<ValueId, (usize, u8)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut current: HashMap<ValueId, u8> = HashMap::new();
        let mut stale: HashSet<ValueId> = HashSet::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            let mut used_stale = false;
            inst.for_each_use(|v| used_stale |= stale.contains(&v));
            if used_stale {
                return true;
            }
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if bit(*slot) != 0 => {
                    current.insert(*dst, bit(*slot));
                    loads.insert(*dst, (bi, bit(*slot)));
                }
                IrInst::StoreLocal { slot, val, .. } if bit(*slot) != 0 => {
                    let written = bit(*slot);
                    if current.get(val).is_some_and(|&m| m != written) {
                        copies.insert((bi, ii));
                    }
                    // Loads of either slot other than the stored value no longer match.
                    for &v in current.keys() {
                        if v != *val {
                            stale.insert(v);
                        }
                    }
                    current.retain(|v, _| v == val);
                }
                _ => {}
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && stale.contains(&v)
        {
            return true;
        }
    }
    // A value read from a slot and used in another block cannot be tracked here.
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut escapes = false;
        let mut check = |v: ValueId| {
            escapes |= loads.get(&v).is_some_and(|&(def, _)| def != bi);
        };
        for inst in &bb.insts {
            inst.for_each_use(&mut check);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            check(v);
        }
        if escapes {
            return true;
        }
    }

    let transfer = |bi: usize, mut live: u8| {
        for inst in func.blocks[bi].insts.iter().rev() {
            match inst {
                IrInst::LoadLocal { slot, .. } => live |= bit(*slot),
                IrInst::StoreLocal { slot, .. } => live &= !bit(*slot),
                _ => {}
            }
        }
        live
    };
    let live_out = |live_in: &[u8], bi: usize| {
        cfg.succs(func.blocks[bi].id)
            .iter()
            .filter_map(|s| idx.get(s))
            .fold(0u8, |acc, &s| acc | live_in[s])
    };
    let mut live_in = vec![0u8; func.blocks.len()];
    loop {
        let mut grew = false;
        for bi in (0..func.blocks.len()).rev() {
            let next = transfer(bi, live_out(&live_in, bi));
            if next != live_in[bi] {
                live_in[bi] = next;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out(&live_in, bi);
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::LoadLocal { slot, .. } => live |= bit(*slot),
                IrInst::StoreLocal { slot, .. } if bit(*slot) != 0 => {
                    let other = 3 & !bit(*slot);
                    if live & other != 0 && !copies.contains(&(bi, ii)) {
                        return true;
                    }
                    live &= !bit(*slot);
                }
                _ => {}
            }
        }
    }
    false
}

pub fn merge_single_pred_gotos(func: &mut IrFunction) {
    let n = func.blocks.len();
    if n < 2 {
        return;
    }
    let entry_id = func.blocks[0].id;
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut in_deg = vec![0usize; n];
    for bb in &func.blocks {
        bb.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_idx.get(&t) {
                in_deg[ti] += 1;
            }
        });
    }
    let has_phi: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| {
            bb.insts
                .iter()
                .any(|inst| matches!(inst, IrInst::Phi { .. }))
        })
        .collect();
    let mut dead = vec![false; n];
    let mut any_merged = false;
    for i in 0..n {
        if dead[i] {
            continue;
        }
        let src_id = func.blocks[i].id;
        while let Terminator::Goto(target) = func.blocks[i].term {
            if target == entry_id || target == src_id {
                break;
            }
            let Some(&ti) = id_to_idx.get(&target) else {
                break;
            };
            if dead[ti] || in_deg[ti] != 1 || has_phi[ti] {
                break;
            }
            let target_insts = std::mem::take(&mut func.blocks[ti].insts);
            let target_term = func.blocks[ti].term.clone();
            func.blocks[i].insts.extend(target_insts);
            func.blocks[i].term = target_term;
            dead[ti] = true;
            any_merged = true;
        }
    }
    if any_merged {
        let mut idx = 0usize;
        func.blocks.retain(|_| {
            let keep = !dead[idx];
            idx += 1;
            keep
        });
    }
}

/// Threads short-circuit boolean join blocks (`tmp = false/cond2; goto join; join: v = LoadLocal(tmp); Branch(v, T, F)`)
/// directly into branches/gotos so `while a && b` exposes clean loop guard blocks to OSR and countdown passes.
pub fn thread_short_circuit_joins(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty()
        || func
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, IrInst::Phi { .. })))
    {
        return false;
    }
    let mut any_changed = false;
    for _ in 0..16 {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
        let mut load_counts: HashMap<SlotId, usize> = HashMap::new();
        let mut addr_taken: HashSet<SlotId> = HashSet::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstBool { dst, val } = inst {
                    const_bools.insert(*dst, *val);
                }
                if let IrInst::LoadLocal { slot, .. } = inst {
                    *load_counts.entry(*slot).or_insert(0) += 1;
                }
                if let IrInst::AddrLocal { slot, .. } = inst {
                    addr_taken.insert(*slot);
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_insert(0) += 1;
            }
        }
        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        let mut target_join: Option<(BlockId, SlotId, BlockId, BlockId, Vec<usize>)> = None;
        for bb in &func.blocks {
            if bb.id == entry_id || bb.insts.len() != 1 {
                continue;
            }
            let IrInst::LoadLocal {
                dst: v,
                slot: tmp,
                ty: IrType::Bool,
            } = bb.insts[0]
            else {
                continue;
            };
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                continue;
            };
            if cond != v
                || then_bb == bb.id
                || else_bb == bb.id
                || addr_taken.contains(&tmp)
                || load_counts.get(&tmp).copied() != Some(1)
                || val_uses.get(&v).copied() != Some(1)
            {
                continue;
            }
            let preds = cfg.reachable_preds(bb.id);
            if preds.is_empty() {
                continue;
            }
            let mut pred_idxs = Vec::with_capacity(preds.len());
            let mut ok = true;
            for p in preds {
                if p == bb.id {
                    ok = false;
                    break;
                }
                let Some(&pi) = bb_map.get(&p) else {
                    ok = false;
                    break;
                };
                if !matches!(func.blocks[pi].term, Terminator::Goto(t) if t == bb.id) {
                    ok = false;
                    break;
                }
                if !matches!(
                    func.blocks[pi].insts.last(),
                    Some(IrInst::StoreLocal { slot, .. }) if *slot == tmp
                ) {
                    ok = false;
                    break;
                }
                pred_idxs.push(pi);
            }
            if ok {
                target_join = Some((bb.id, tmp, then_bb, else_bb, pred_idxs));
                break;
            }
        }
        let Some((_join_id, _tmp, then_bb, else_bb, pred_idxs)) = target_join else {
            break;
        };
        for pi in pred_idxs {
            let Some(IrInst::StoreLocal { val, .. }) = func.blocks[pi].insts.pop() else {
                unreachable!();
            };
            func.blocks[pi].term = if let Some(&b) = const_bools.get(&val) {
                Terminator::Goto(if b { then_bb } else { else_bb })
            } else {
                Terminator::Branch {
                    cond: val,
                    then_bb,
                    else_bb,
                }
            };
        }
        // Thread empty Goto trampolines created by folding constant StoreLocal branches.
        let mut empty_goto: HashMap<BlockId, BlockId> = HashMap::new();
        for bb in &func.blocks {
            if bb.id != entry_id
                && bb.insts.is_empty()
                && let Terminator::Goto(t) = bb.term
                && t != bb.id
            {
                empty_goto.insert(bb.id, t);
            }
        }
        if !empty_goto.is_empty() {
            let resolve = |mut b: BlockId| -> BlockId {
                let mut seen = HashSet::new();
                while let Some(&next) = empty_goto.get(&b) {
                    if !seen.insert(b) {
                        break;
                    }
                    b = next;
                }
                b
            };
            for bb in &mut func.blocks {
                match &mut bb.term {
                    Terminator::Goto(t) => *t = resolve(*t),
                    Terminator::Branch {
                        then_bb: tb,
                        else_bb: eb,
                        ..
                    } => {
                        *tb = resolve(*tb);
                        *eb = resolve(*eb);
                    }
                    _ => {}
                }
            }
        }
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
        any_changed = true;
    }
    any_changed
}
