use super::*;
use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

/// Moves a single-use comparison feeding `Terminator::Branch` to the end of its basic block
/// when only pure constants / non-conflicting `StoreLocal` copies (such as short-circuit `&&`/`||`
/// default-value stores) intervene, so `collect_fused_cmp_dsts` fuses the comparison directly
/// into the branch instead of materializing 0/1 and immediately re-testing (#197).
pub(super) fn sink_branch_cmp_to_end(func: &mut IrFunction) -> bool {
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

/// Re-reads a local in each block that uses an earlier block's `LoadLocal` of it, or a field
/// address derived from one, when no path from that load to the use writes the local. A value
/// crossing blocks otherwise goes through a scratch slot (a store and a reload), and per-block
/// passes such as `IX` local promotion only follow loads made in the same block.
pub fn rematerialize_cross_block_local_loads(func: &mut IrFunction) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let escaped = func.escaped_locals();
    let cfg = Cfg::build(func);
    let idx_of: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let block_stores: Vec<HashSet<SlotId>> = func
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .filter_map(|i| match i {
                    IrInst::StoreLocal { slot, .. } => Some(*slot),
                    _ => None,
                })
                .collect()
        })
        .collect();
    // (value, slot, type, def block) for loads of non-escaped locals with no later store
    // to the same slot in their own block.
    let mut loads: HashMap<ValueId, (SlotId, IrType, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::LoadLocal { dst, slot, ty } = inst
                && !escaped.get(*slot as usize).copied().unwrap_or(true)
                && !bb.insts[ii + 1..]
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if s == slot))
            {
                loads.insert(*dst, (*slot, ty.clone(), bi));
            }
        }
    }
    // Field addresses off such a load: value -> (root load, summed offset, defining block).
    let mut fields: HashMap<ValueId, (ValueId, u16, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } = inst
            {
                let root = if loads.contains_key(base) {
                    Some((*base, 0u16))
                } else {
                    fields.get(base).map(|&(r, o, _)| (r, o))
                };
                if let Some((r, o)) = root
                    && let Some(off) = o.checked_add(*byte_offset)
                {
                    fields.insert(*dst, (r, off, bi));
                }
            }
        }
    }
    let def_block = |v: ValueId| {
        loads
            .get(&v)
            .map(|&(_, _, d)| d)
            .or_else(|| fields.get(&v).map(|&(_, _, d)| d))
    };
    // Uses in other blocks than the value's own: (use block, value).
    let mut cross: Vec<(usize, ValueId)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut seen: HashSet<ValueId> = HashSet::new();
        let mut note = |v: ValueId| {
            if def_block(v).is_some_and(|d| d != bi) && seen.insert(v) {
                cross.push((bi, v));
            }
        };
        for inst in &bb.insts {
            inst.for_each_use(&mut note);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            note(v);
        }
    }
    let mut next_val = func.next_val;
    let mut changed = false;
    for (ui, v) in cross {
        let (root, field_off) = match fields.get(&v) {
            Some(&(r, o, _)) => (r, Some(o)),
            None => (v, None),
        };
        let (slot, ty, di) = loads[&root].clone();
        let (def_id, use_id) = (func.blocks[di].id, func.blocks[ui].id);
        if di == ui || !cfg.dominates(def_id, use_id) {
            continue;
        }
        // The use block must not write the slot before its first use of `v`.
        let first_use = func.blocks[ui].insts.iter().position(|i| i.uses_val(v));
        let upto = first_use.unwrap_or(func.blocks[ui].insts.len());
        if func.blocks[ui].insts[..upto]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            continue;
        }
        // Every block on a path from the load to the use, not passing the load's block again,
        // must leave the slot alone.
        let mut stack: Vec<BlockId> = cfg.succs(def_id).to_vec();
        let mut visited: HashSet<BlockId> = HashSet::new();
        let mut ok = true;
        while let Some(b) = stack.pop() {
            if b == def_id || b == use_id || !visited.insert(b) {
                continue;
            }
            let Some(&bi) = idx_of.get(&b) else {
                continue;
            };
            // Only blocks that can still reach the use matter.
            if !cfg.reaches_avoiding(b, use_id, def_id) {
                continue;
            }
            if block_stores[bi].contains(&slot) {
                ok = false;
                break;
            }
            stack.extend(cfg.succs(b).iter().copied());
        }
        if !ok {
            continue;
        }
        let nv = next_val;
        next_val += 1;
        let block = &mut func.blocks[ui];
        for inst in &mut block.insts {
            inst.for_each_use_mut(|u| {
                if *u == v {
                    *u = nv;
                }
            });
        }
        if let Terminator::Return(Some(t)) | Terminator::Branch { cond: t, .. } = &mut block.term
            && *t == v
        {
            *t = nv;
        }
        match field_off {
            None => block
                .insts
                .insert(upto, IrInst::LoadLocal { dst: nv, slot, ty }),
            Some(off) => {
                let base = next_val;
                next_val += 1;
                block.insts.insert(
                    upto,
                    IrInst::FieldAddr {
                        dst: nv,
                        base,
                        byte_offset: off,
                    },
                );
                block.insts.insert(
                    upto,
                    IrInst::LoadLocal {
                        dst: base,
                        slot,
                        ty,
                    },
                );
            }
        }
        changed = true;
    }
    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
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
pub(super) fn collapse_osr_ref_aliases(func: &mut IrFunction) -> bool {
    let ref_locals: HashMap<SlotId, IrType> = func
        .locals
        .iter()
        .filter(|l| l.id as usize >= func.param_count && matches!(l.ty, IrType::Ref { .. }))
        .map(|l| (l.id, l.ty.clone()))
        .collect();
    if ref_locals.is_empty() {
        return false;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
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
    aun_ir::opt::dce(func);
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
pub(super) fn slots_interfere(func: &IrFunction, a: SlotId, b: SlotId) -> bool {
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

/// Materializes multi-use cross-block or cross-call 1-2 byte SSA values into `LocalSlot`s
/// (and re-emits `LoadLocal` at each use for immutable single-load param slots) so `regalloc`
/// can allocate them to `B`/`C`/`BC`/`E`/`D` with full IPRA instead of spilling them to
/// Uchiguri scratch RAM.
pub(super) fn promote_multi_use_ssa_to_slots(
    func: &mut IrFunction,
    fn_ret_tys: &[IrType],
    ext_ret_tys: &[Option<IrType>],
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let is_promotable_scalar = |ty: &IrType| -> bool {
        match ty {
            IrType::Bool => true,
            IrType::Int(it) | IrType::Fixed { base: it, .. } => it.byte_size() <= 2,
            _ => false,
        }
    };
    let n_slots = func.locals.len();
    let mut store_counts = vec![0usize; n_slots];
    let mut addr_taken = vec![false; n_slots];

    enum DefKind {
        ImmutableLoad(SlotId, IrType),
        Computed(IrType),
    }
    let mut defs: HashMap<ValueId, (usize, usize, DefKind)> = HashMap::new();
    let mut uses: HashMap<ValueId, Vec<(usize, Option<usize>)>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(c) = store_counts.get_mut(*slot as usize) {
                        *c += 1;
                    }
                }
                IrInst::AddrLocal { slot, .. } => {
                    if let Some(f) = addr_taken.get_mut(*slot as usize) {
                        *f = true;
                    }
                }
                _ => {}
            }
            let mut seen_in_inst: Vec<ValueId> = Vec::new();
            inst.for_each_use(|v| {
                if !seen_in_inst.contains(&v) {
                    seen_in_inst.push(v);
                    uses.entry(v).or_default().push((bi, Some(ii)));
                }
            });
            match inst {
                IrInst::LoadLocal { dst, slot, ty } if is_promotable_scalar(ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::ImmutableLoad(*slot, ty.clone())));
                }
                IrInst::BinOp { dst, ty, op, .. } => {
                    let res_ty = if matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    ) {
                        IrType::Bool
                    } else {
                        ty.clone()
                    };
                    if is_promotable_scalar(&res_ty) {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(res_ty)));
                    }
                }
                IrInst::UnOp { dst, ty, .. } if is_promotable_scalar(ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                }
                IrInst::Cast { dst, to_ty, .. } if is_promotable_scalar(to_ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::Computed(to_ty.clone())));
                }
                IrInst::LoadPtr {
                    dst,
                    ty,
                    volatile: false,
                    ..
                } if is_promotable_scalar(ty) => {
                    // Do not materialize 1-byte `LoadPtr` values that feed a `StorePtr` (preserves
                    // `ByteCopyLoop` pattern recognition in `analysis::detect_byte_copy_loops`).
                    let feeds_store_ptr = func.blocks.iter().any(|b| {
                        b.insts
                            .iter()
                            .any(|u| matches!(u, IrInst::StorePtr { val, .. } if *val == *dst))
                    });
                    if !feeds_store_ptr {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                IrInst::Call {
                    dst: Some(dst),
                    func: cid,
                    ..
                } => {
                    if let Some(ty) = fn_ret_tys.get(*cid as usize)
                        && is_promotable_scalar(ty)
                    {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                IrInst::ExternCall {
                    dst: Some(dst),
                    extern_fn,
                    ..
                } => {
                    if let Some(Some(ty)) = ext_ret_tys.get(*extern_fn as usize)
                        && is_promotable_scalar(ty)
                    {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                _ => {}
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                uses.entry(v).or_default().push((bi, None));
            }
            _ => {}
        }
    }

    // Decide which SSA values to promote.
    let mut to_promote: HashMap<ValueId, (SlotId, IrType, bool)> = HashMap::new(); // (slot, ty, drop_def)
    let mut def_order: Vec<ValueId> = defs.keys().copied().collect();
    def_order.sort_unstable();

    for v in def_order {
        let Some(u_list) = uses.get(&v) else {
            continue;
        };
        if u_list.len() < 2 {
            continue;
        }
        let (def_bi, def_ii, ref kind) = defs[&v];
        let cross_bb = u_list.iter().any(|&(ubi, _)| ubi != def_bi);
        let same_bb_across_call = !cross_bb && {
            let last_ii = u_list
                .iter()
                .map(|&(_, oii)| oii.unwrap_or(func.blocks[def_bi].insts.len()))
                .max()
                .unwrap_or(def_ii);
            func.blocks[def_bi].insts[def_ii + 1..last_ii]
                .iter()
                .any(|i| {
                    matches!(
                        i,
                        IrInst::Call { .. }
                            | IrInst::CallIndirect { .. }
                            | IrInst::ExternCall { .. }
                    )
                })
        };
        if !cross_bb && !same_bb_across_call {
            continue;
        }
        match kind {
            DefKind::ImmutableLoad(slot, ty) => {
                let s = *slot as usize;
                if s < n_slots && store_counts[s] == 0 && !addr_taken[s] {
                    to_promote.insert(v, (*slot, ty.clone(), true));
                }
            }
            DefKind::Computed(ty) => {
                // Leave single-block 16-bit pointer bases (`v + const` -> `LoadPtr`/`StorePtr`)
                // intact so `analysis::detect_iy_bb_ptrs` can promote them to `IY` displacement addressing.
                let is_u16 = matches!(ty, IrType::Int(it) if it.byte_size() == 2);
                if !cross_bb && is_u16 {
                    let ptr_like_uses = u_list
                        .iter()
                        .filter(|&&(ubi, oii)| {
                            oii.is_some_and(|uii| {
                                matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::LoadPtr { addr, .. }
                                        | IrInst::StorePtr { addr, .. }
                                        if addr == v
                                ) || matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::FieldAddr { base, .. } if base == v
                                ) || matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::BinOp {
                                        op: IrBinOp::Add,
                                        lhs,
                                        rhs,
                                        ..
                                    } if lhs == v || rhs == v
                                )
                            })
                        })
                        .count();
                    if ptr_like_uses >= 3 {
                        continue;
                    }
                }
                let new_slot = func.locals.len() as SlotId;
                func.locals.push(LocalSlot {
                    id: new_slot,
                    name: format!("__ssa_r{v}"),
                    ty: ty.clone(),
                    mutable: false,
                });
                to_promote.insert(v, (new_slot, ty.clone(), false));
            }
        }
    }

    if to_promote.is_empty() {
        return false;
    }

    // Rewrite blocks: insert StoreLocal after promoted computed defs, drop promoted ImmutableLoads,
    // and insert fresh LoadLocal before every use of a promoted ValueId.
    for bi in 0..func.blocks.len() {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);
        for (ii, mut inst) in old_insts.into_iter().enumerate() {
            // Check if this instruction itself is a dropped ImmutableLoad.
            if let IrInst::LoadLocal { dst, .. } = &inst
                && let Some(&(_, _, true)) = to_promote.get(dst)
            {
                continue;
            }
            // Collect promoted operands used by this instruction.
            let mut remap: Vec<(ValueId, ValueId)> = Vec::new();
            inst.for_each_use(|v| {
                if to_promote.contains_key(&v) && !remap.iter().any(|&(old, _)| old == v) {
                    let fresh = func.next_val;
                    func.next_val += 1;
                    remap.push((v, fresh));
                }
            });
            for &(old_v, fresh_v) in &remap {
                let (slot, ref ty, _) = to_promote[&old_v];
                new_insts.push(IrInst::LoadLocal {
                    dst: fresh_v,
                    slot,
                    ty: ty.clone(),
                });
            }
            if !remap.is_empty() {
                inst.for_each_use_mut(|v| {
                    if let Some(&(_, fresh_v)) = remap.iter().find(|&&(old_v, _)| old_v == *v) {
                        *v = fresh_v;
                    }
                });
            }
            let computed_store = inst.dst().and_then(|d| {
                to_promote
                    .get(&d)
                    .filter(|&&(_, _, drop_def)| !drop_def)
                    .map(|&(slot, ref ty, _)| (d, slot, ty.clone()))
            });
            let _ = ii;
            new_insts.push(inst);
            if let Some((d, slot, ty)) = computed_store {
                new_insts.push(IrInst::StoreLocal { slot, val: d, ty });
            }
        }
        // Rewrite terminator if it uses a promoted ValueId.
        match &mut func.blocks[bi].term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if let Some(&(slot, ref ty, _)) = to_promote.get(v) {
                    let fresh = func.next_val;
                    func.next_val += 1;
                    new_insts.push(IrInst::LoadLocal {
                        dst: fresh,
                        slot,
                        ty: ty.clone(),
                    });
                    *v = fresh;
                }
            }
            _ => {}
        }
        func.blocks[bi].insts = new_insts;
    }
    true
}

pub(super) fn merge_single_pred_gotos(func: &mut IrFunction) {
    loop {
        let mut in_deg: HashMap<BlockId, usize> = HashMap::new();
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => *in_deg.entry(t).or_default() += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *in_deg.entry(then_bb).or_default() += 1;
                    *in_deg.entry(else_bb).or_default() += 1;
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
        let entry_id = func.blocks.first().map(|b| b.id);
        let mut merged = false;
        for i in 0..func.blocks.len() {
            if let Terminator::Goto(target) = func.blocks[i].term
                && Some(target) != entry_id
                && target != func.blocks[i].id
                && in_deg.get(&target).copied() == Some(1)
                && let Some(ti) = func.blocks.iter().position(|b| b.id == target)
                && !func.blocks[ti]
                    .insts
                    .iter()
                    .any(|inst| matches!(inst, IrInst::Phi { .. }))
            {
                let target_insts = std::mem::take(&mut func.blocks[ti].insts);
                let target_term = func.blocks[ti].term.clone();
                func.blocks[i].insts.extend(target_insts);
                func.blocks[i].term = target_term;
                func.blocks.remove(ti);
                merged = true;
                break;
            }
        }
        if !merged {
            break;
        }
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

/// Moves matching 16-bit or 32-bit unsigned `(Div, Rem)` / `(Rem, Div)` instructions in the same
/// basic block adjacent to each other so codegen can fuse both into a single `__aun_udivmod16` /
/// `__aun_udivrem32` call.
pub fn colocate_div_rem(func: &mut IrFunction) {
    let escaped = func.escaped_locals();
    // Collect function-wide constants first so LICM-hoisted constants remain visible across blocks.
    let mut fn_consts: HashMap<ValueId, (IrType, i64)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, ty, val } = inst {
                fn_consts.insert(*dst, (ty.clone(), *val));
            }
        }
    }
    for bb in &mut func.blocks {
        let mut i = 0;
        while i < bb.insts.len() {
            let Some((op1, mode1, ty1, lhs1, rhs1)) = (match &bb.insts[i] {
                IrInst::BinOp {
                    op: op @ (IrBinOp::Div | IrBinOp::Rem),
                    mode,
                    ty: ty @ (IrType::Int(IntType::U32) | IrType::Int(IntType::U16)),
                    lhs,
                    rhs,
                    ..
                } => Some((*op, *mode, ty.clone(), *lhs, *rhs)),
                _ => None,
            }) else {
                i += 1;
                continue;
            };

            // Track unmodified non-escaped local loads up to `i`,
            // then scan forward for a matching partner op whose operands are equivalent.
            let mut slot_rep: HashMap<SlotId, ValueId> = HashMap::new();
            let mut val_from_slot: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in &bb.insts[..i] {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            slot_rep.entry(*slot).or_insert(*dst);
                            val_from_slot.insert(*dst, *slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        slot_rep.remove(slot);
                    }
                    _ => {}
                }
            }

            let mut partner_idx: Option<usize> = None;
            let mut cur_slot_rep = slot_rep;
            let mut cur_val_slot = val_from_slot;
            let lhs1_const = fn_consts.get(&lhs1).cloned();
            let rhs1_const = fn_consts.get(&rhs1).cloned();
            let lhs1_slot = cur_val_slot.get(&lhs1).copied();
            let rhs1_slot = cur_val_slot.get(&rhs1).copied();
            let mut lhs1_slot_clobbered = false;
            let mut rhs1_slot_clobbered = false;

            for (j, inst) in bb.insts.iter().enumerate().skip(i + 1) {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            cur_slot_rep.entry(*slot).or_insert(*dst);
                            cur_val_slot.insert(*dst, *slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        if lhs1_slot == Some(*slot) {
                            lhs1_slot_clobbered = true;
                        }
                        if rhs1_slot == Some(*slot) {
                            rhs1_slot_clobbered = true;
                        }
                        cur_slot_rep.remove(slot);
                    }
                    IrInst::BinOp {
                        op: op2 @ (IrBinOp::Div | IrBinOp::Rem),
                        mode: mode2,
                        ty: ty2,
                        lhs: lhs2,
                        rhs: rhs2,
                        ..
                    } if *op2 != op1 && *mode2 == mode1 && *ty2 == ty1 => {
                        let lhs_eq = *lhs2 == lhs1
                            || (lhs1_const.is_some() && fn_consts.get(lhs2).cloned() == lhs1_const)
                            || (!lhs1_slot_clobbered
                                && lhs1_slot.is_some()
                                && cur_val_slot.get(lhs2).copied() == lhs1_slot);
                        let rhs_eq = *rhs2 == rhs1
                            || (rhs1_const.is_some() && fn_consts.get(rhs2).cloned() == rhs1_const)
                            || (!rhs1_slot_clobbered
                                && rhs1_slot.is_some()
                                && cur_val_slot.get(rhs2).copied() == rhs1_slot);
                        if lhs_eq && rhs_eq {
                            partner_idx = Some(j);
                            break;
                        }
                    }
                    _ => {}
                }
            }

            if let Some(j) = partner_idx {
                if j > i + 1 {
                    let mut moved = bb.insts.remove(j);
                    if let IrInst::BinOp { lhs, rhs, .. } = &mut moved {
                        *lhs = lhs1;
                        *rhs = rhs1;
                    }
                    bb.insts.insert(i + 1, moved);
                } else if let IrInst::BinOp { lhs, rhs, .. } = &mut bb.insts[j] {
                    *lhs = lhs1;
                    *rhs = rhs1;
                }
                i += 2;
                continue;
            }
            i += 1;
        }
    }
}
