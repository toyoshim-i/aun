use super::*;
use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Reassociates `(root + const_k) + var_idx` into `FieldAddr(root + var_idx, const_k)` when
/// `root + const_k` has no other uses and multiple offsets share `(root, var_idx)`. This avoids
/// hoisting/spilling `N` separate `root + const_k` base pointers across a loop.
pub fn reassociate_base_disp(func: &mut IrFunction) -> bool {
    let mut all_defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut use_count: HashMap<ValueId, usize> = HashMap::new();
    let mut slot_stores: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let escaped = collect_escaped_slots(func);
    let is_escaped = |s: SlotId| (s as usize) < escaped.len() && escaped[s as usize];

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                all_defs.insert(d, inst.clone());
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            if let IrInst::StoreLocal { slot, val, .. } = inst
                && !is_escaped(*slot)
            {
                slot_stores.entry(*slot).or_default().push(*val);
            }
            inst.for_each_use(|v| *use_count.entry(v).or_default() += 1);
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_count.entry(*v).or_default() += 1;
            }
            Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
        }
    }

    // Non-escaped slots with a single `StoreLocal` act as SSA copies across `destruct_ssa` boundaries.
    let single_store_slot: HashMap<SlotId, ValueId> = slot_stores
        .into_iter()
        .filter_map(|(s, vs)| (vs.len() == 1).then_some((s, vs[0])))
        .collect();

    let canon_val = |mut v: ValueId| -> ValueId {
        for _ in 0..4 {
            if let Some(IrInst::LoadLocal { slot, .. }) = all_defs.get(&v)
                && let Some(&sv) = single_store_slot.get(slot)
            {
                v = sv;
                continue;
            }
            break;
        }
        v
    };

    let decompose = |v: ValueId| -> (ValueId, u16, Option<ValueId>) {
        let cv = canon_val(v);
        match all_defs.get(&cv) {
            Some(IrInst::BinOp {
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(IntType::U16),
                lhs,
                rhs,
                ..
            }) => {
                if let Some(&k) = consts.get(rhs)
                    && (1..=0x7FFF).contains(&k)
                {
                    (canon_val(*lhs), k as u16, Some(v))
                } else if let Some(&k) = consts.get(lhs)
                    && (1..=0x7FFF).contains(&k)
                {
                    (canon_val(*rhs), k as u16, Some(v))
                } else {
                    (cv, 0, None)
                }
            }
            Some(IrInst::FieldAddr {
                base, byte_offset, ..
            }) if *byte_offset > 0 => (canon_val(*base), *byte_offset, Some(v)),
            _ => (cv, 0, None),
        }
    };

    let mut changed = false;
    let mut next_val = func.next_val;
    let u16t = IrType::Int(IntType::U16);

    for bb in &mut func.blocks {
        let mut def_pos_in_bb: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_pos_in_bb.insert(d, ii);
            }
        }

        #[derive(Clone)]
        struct Cand {
            ii: usize,
            dst: ValueId,
            const_k: u16,
            base_k_val: Option<ValueId>,
        }
        let mut groups: HashMap<(ValueId, ValueId), Vec<Cand>> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(IntType::U16),
                lhs,
                rhs,
                ..
            } = inst
            {
                let (rl, kl, bkl) = decompose(*lhs);
                let (rr, kr, bkr) = decompose(*rhs);
                let cr = canon_val(*rhs);
                let cl = canon_val(*lhs);
                if kl > 0 && kr == 0 {
                    groups.entry((rl, cr)).or_default().push(Cand {
                        ii,
                        dst: *dst,
                        const_k: kl,
                        base_k_val: bkl,
                    });
                } else if kr > 0 && kl == 0 {
                    groups.entry((rr, cl)).or_default().push(Cand {
                        ii,
                        dst: *dst,
                        const_k: kr,
                        base_k_val: bkr,
                    });
                } else if kl == 0 && kr == 0 {
                    // `root + var_idx` (`const_k == 0`) can serve as the anchor for either side.
                    groups.entry((cl, cr)).or_default().push(Cand {
                        ii,
                        dst: *dst,
                        const_k: 0,
                        base_k_val: None,
                    });
                    if cl != cr {
                        groups.entry((cr, cl)).or_default().push(Cand {
                            ii,
                            dst: *dst,
                            const_k: 0,
                            base_k_val: None,
                        });
                    }
                }
            }
        }

        let mut keys: Vec<(ValueId, ValueId)> = groups.keys().copied().collect();
        keys.sort_unstable();
        let mut used_insts: HashSet<usize> = HashSet::new();
        let mut replace_inst: HashMap<usize, IrInst> = HashMap::new();
        let mut insert_before: HashMap<usize, Vec<IrInst>> = HashMap::new();

        for key in keys {
            let cands = &groups[&key];
            let has_nonzero = cands.iter().any(|c| c.const_k > 0);
            if !has_nonzero || cands.len() < 2 {
                continue;
            }
            if cands.iter().any(|c| used_insts.contains(&c.ii)) {
                continue;
            }
            // Every `base_k` that would be replaced must have no uses outside this group.
            let mut bk_counts: HashMap<ValueId, usize> = HashMap::new();
            for c in cands {
                if let Some(bk) = c.base_k_val {
                    *bk_counts.entry(bk).or_default() += 1;
                }
            }
            let all_dead = bk_counts
                .iter()
                .all(|(bk, &cnt)| use_count.get(bk).copied().unwrap_or(0) == cnt);
            if !all_dead {
                continue;
            }

            let (root_base, var_idx) = key;
            let first_ii = cands.iter().map(|c| c.ii).min().unwrap();
            // Check if a `const_k == 0` instruction already exists at `first_ii`; otherwise we can
            // only insert `Add(root_base, var_idx)` if both are directly available in this BB.
            let p_val = if let Some(z) = cands.iter().find(|c| c.const_k == 0 && c.ii == first_ii) {
                z.dst
            } else {
                let root_ready = def_pos_in_bb.get(&root_base).is_none_or(|&p| p < first_ii);
                let var_ready = def_pos_in_bb.get(&var_idx).is_none_or(|&p| p < first_ii);
                if !root_ready || !var_ready {
                    continue;
                }
                let pv = next_val;
                next_val += 1;
                insert_before.entry(first_ii).or_default().push(IrInst::BinOp {
                    dst: pv,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: root_base,
                    rhs: var_idx,
                    site_id: 0,
                });
                pv
            };

            for c in cands {
                used_insts.insert(c.ii);
                if c.const_k == 0 {
                    if c.dst != p_val {
                        replace_inst.insert(
                            c.ii,
                            IrInst::FieldAddr {
                                dst: c.dst,
                                base: p_val,
                                byte_offset: 0,
                            },
                        );
                    }
                } else {
                    replace_inst.insert(
                        c.ii,
                        IrInst::FieldAddr {
                            dst: c.dst,
                            base: p_val,
                            byte_offset: c.const_k,
                        },
                    );
                }
            }
        }

        if replace_inst.is_empty() {
            continue;
        }
        let mut new_insts = Vec::with_capacity(bb.insts.len() + insert_before.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(seq) = insert_before.remove(&ii) {
                new_insts.extend(seq);
            }
            if let Some(rep) = replace_inst.remove(&ii) {
                new_insts.push(rep);
            } else {
                new_insts.push(inst.clone());
            }
        }
        bb.insts = new_insts;
        changed = true;
    }

    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
        // Also drop `StoreLocal`s to non-escaped slots that now have zero `LoadLocal`s.
        let mut loaded_slots: HashSet<SlotId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::LoadLocal { slot, .. } = inst {
                    loaded_slots.insert(*slot);
                }
            }
        }
        for bb in &mut func.blocks {
            bb.insts.retain(|inst| {
                !matches!(
                    inst,
                    IrInst::StoreLocal { slot, .. } if !is_escaped(*slot) && !loaded_slots.contains(slot)
                )
            });
        }
        remove_dead_pure_insts(func);
    }
    changed
}

/// Converts loop-invariant `const_mask << iv` shifts (`u8` `iv` starting at 0, trip count <= 8)
/// into a rotating bitmask local (`mask <<= 1` at the loop latch) so codegen emits `add a, a` /
/// register shift instead of an inner `djnz` variable-shift loop.
pub fn reduce_loop_bitmask_shifts(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));
        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let (Some(&pre_idx), Some(&latch_idx)) =
            (bb_idx_map.get(&preheader_id), bb_idx_map.get(&latch))
        else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
            }
        }

        // Find single-update non-escaped u8 IV incremented by +1 in `latch`.
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    if let IrInst::StoreLocal { slot, val, .. } = inst {
                        slot_stores.entry(*slot).or_default().push((bid, ii, *val));
                    }
                }
            }
        }

        let mut local_loads_latch: HashMap<ValueId, SlotId> = HashMap::new();
        let mut add_defs_latch: HashMap<ValueId, (IrType, ValueId, ValueId)> = HashMap::new();
        for inst in &func.blocks[latch_idx].insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    local_loads_latch.insert(*dst, *slot);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    add_defs_latch.insert(*dst, (ty.clone(), *lhs, *rhs));
                }
                _ => {}
            }
        }

        let mut candidate_iv: Option<(SlotId, usize, i64)> = None;
        for (&slot, stores) in &slot_stores {
            if stores.len() != 1 || (slot as usize) >= escaped.len() || escaped[slot as usize] {
                continue;
            }
            let (sbid, sii, sval) = stores[0];
            if sbid != latch {
                continue;
            }
            let Some((ty, l, r)) = add_defs_latch.get(&sval) else {
                continue;
            };
            if *ty != IrType::Int(IntType::U8) {
                continue;
            }
            let step_one = (local_loads_latch.get(l) == Some(&slot) && consts.get(r) == Some(&1))
                || (local_loads_latch.get(r) == Some(&slot) && consts.get(l) == Some(&1));
            if !step_one {
                continue;
            }
            if find_loop_iv_init(func, &cfg, preheader_id, slot, &consts) != Some(0) {
                continue;
            }
            let Some(bound) = find_loop_iv_upper_bound(func, header, &body, slot, &consts) else {
                continue;
            };
            if (2..=8).contains(&bound) {
                candidate_iv = Some((slot, sii, bound));
                break;
            }
        }
        let Some((iv_slot, latch_store_idx, bound)) = candidate_iv else {
            continue;
        };

        // Find all `(base_const: u8) << iv` instructions inside `body` before the latch step.
        let mut cands_by_base: HashMap<u8, Vec<(usize, usize)>> = HashMap::new();
        for &bid in &body {
            let bi = bb_idx_map[&bid];
            let mut iv_loads: HashSet<ValueId> = HashSet::new();
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if bid == latch && ii >= latch_store_idx {
                    break;
                }
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                        iv_loads.insert(*dst);
                    }
                    IrInst::BinOp {
                        op: IrBinOp::Shl,
                        ty: IrType::Int(IntType::U8),
                        lhs,
                        rhs,
                        ..
                    } if iv_loads.contains(rhs) => {
                        if let Some(&c) = consts.get(lhs)
                            && (1..=255).contains(&c)
                            && ((c as u16) << ((bound - 1) as u32)) <= 255
                        {
                            cands_by_base.entry(c as u8).or_default().push((bi, ii));
                        }
                    }
                    _ => {}
                }
            }
        }
        if cands_by_base.is_empty() {
            continue;
        }

        let u8t = IrType::Int(IntType::U8);
        let mut bases: Vec<u8> = cands_by_base.keys().copied().collect();
        bases.sort_unstable();
        let mut insert_at_latch_offset = 0usize;
        for base_c in bases {
            let sites = &cands_by_base[&base_c];
            let mask_slot = func.locals.len() as SlotId;
            func.locals.push(LocalSlot {
                id: mask_slot,
                name: format!("_osr_mask_{mask_slot}"),
                ty: u8t.clone(),
                mutable: true,
            });
            let init_v = func.next_val;
            func.next_val += 1;
            func.blocks[pre_idx].insts.extend([
                IrInst::ConstInt {
                    dst: init_v,
                    ty: u8t.clone(),
                    val: base_c as i64,
                },
                IrInst::StoreLocal {
                    slot: mask_slot,
                    val: init_v,
                    ty: u8t.clone(),
                },
            ]);
            for &(bi, ii) in sites {
                if let Some(d) = func.blocks[bi].insts[ii].dst() {
                    func.blocks[bi].insts[ii] = IrInst::LoadLocal {
                        dst: d,
                        slot: mask_slot,
                        ty: u8t.clone(),
                    };
                }
            }
            let m_v = func.next_val;
            let one_v = func.next_val + 1;
            let sh_v = func.next_val + 2;
            func.next_val += 3;
            let pos = latch_store_idx + 1 + insert_at_latch_offset;
            func.blocks[latch_idx].insts.splice(
                pos..pos,
                [
                    IrInst::LoadLocal {
                        dst: m_v,
                        slot: mask_slot,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: one_v,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: sh_v,
                        op: IrBinOp::Shl,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: m_v,
                        rhs: one_v,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: mask_slot,
                        val: sh_v,
                        ty: u8t.clone(),
                    },
                ],
            );
            insert_at_latch_offset += 4;
        }
        any_changed = true;
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Lowers call-free byte-slice / byte-array copy loops with a `u8` column cap (`col < limit`,
/// `limit <= 255`) or an early byte-sentinel exit (e.g. NUL-terminated `if ch == 0 { break/return; }`)
/// into a canonical walking-pointer countdown loop (`src_ptr`, `dst_ptr`, `cnt`) so Z80 codegen
/// keeps `HL = src`, `DE = dst`, `B/BC = cnt`, and `A = ch` without per-character RAM spills.
pub fn osr_byte_copy_loops(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, Vec<BlockId>, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id
                    && (1..=2).contains(&latches.len())
                    && !processed_headers.contains(&h))
                .then_some((h, latches, body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));
        let Some((header, latches, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre_or_guard_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let Some(&pg_idx) = bb_idx_map.get(&pre_or_guard_id) else {
            continue;
        };
        let pg_edge_ok = match func.blocks[pg_idx].term {
            Terminator::Goto(t) => t == header,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => (then_bb == header) ^ (else_bb == header),
            _ => false,
        };
        if !pg_edge_ok {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut all_defs: HashMap<ValueId, IrInst> = HashMap::new();
        let mut addr_local_of: HashMap<ValueId, SlotId> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                    all_defs.insert(d, inst.clone());
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        addr_local_of.insert(*dst, *slot);
                    }
                    _ => {}
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_insert(0) += 1;
            }
        }

        // Verify no value defined inside `body` is used outside `body`.
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        let mut body_inst_by_dst: HashMap<ValueId, (BlockId, usize, IrInst)> = HashMap::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    if let Some(d) = inst.dst() {
                        body_defs.insert(d);
                        body_inst_by_dst.insert(d, (bid, ii, inst.clone()));
                    }
                }
            }
        }
        let used_outside = func.blocks.iter().any(|bb| {
            !body.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    let mut hit = false;
                    inst.for_each_use(|v| {
                        if body_defs.contains(&v) {
                            hit = true;
                        }
                    });
                    hit
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                    if body_defs.contains(&v)
                ))
        });
        if used_outside {
            continue;
        }

        // Validate allowed instructions inside `body` and locate the single 1B LoadPtr and StorePtr.
        let mut bad_inst = false;
        let mut elem_load: Option<(BlockId, usize, ValueId, ValueId, IrType)> = None;
        let mut elem_store: Option<(BlockId, usize, ValueId, ValueId, IrType)> = None;
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut slot_loads: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut local_ptr_stored_in_body: HashSet<SlotId> = HashSet::new();

        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                bad_inst = true;
                break;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::SlicePtr { .. }
                    | IrInst::SliceLen { .. }
                    | IrInst::Cast { .. }
                    | IrInst::UnOp { .. }
                    | IrInst::BinOp { .. } => {}
                    IrInst::IndexAddr { elem_size, .. } => {
                        if *elem_size != 1 {
                            bad_inst = true;
                            break;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        slot_loads.entry(*slot).or_default().push((bid, ii, *dst));
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        if (*slot as usize) < escaped.len() && escaped[*slot as usize] {
                            bad_inst = true;
                            break;
                        }
                        slot_stores.entry(*slot).or_default().push((bid, ii, *val));
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } => {
                        if matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
                            && addr_local_of.contains_key(addr)
                        {
                            // Invariant slice parameter/local load
                        } else if matches!(ty, IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool)
                        {
                            if elem_load.is_some() {
                                bad_inst = true;
                                break;
                            }
                            elem_load = Some((bid, ii, *dst, *addr, ty.clone()));
                        } else {
                            bad_inst = true;
                            break;
                        }
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if matches!(ty, IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool) => {
                        if let Some(&slot) = addr_local_of.get(addr) {
                            local_ptr_stored_in_body.insert(slot);
                        }
                        if elem_store.is_some() {
                            bad_inst = true;
                            break;
                        }
                        elem_store = Some((bid, ii, *addr, *val, ty.clone()));
                    }
                    _ => {
                        bad_inst = true;
                        break;
                    }
                }
            }
            if bad_inst {
                break;
            }
        }
        if bad_inst {
            continue;
        }
        let (Some((load_bid, load_ii, load_dst, src_addr, load_ty)), Some((store_bid, _store_ii, dst_addr, store_val, store_ty))) =
            (elem_load, elem_store)
        else {
            continue;
        };

        // Identify +1 induction variable(s) updated once in a loop latch (or pre-join step block),
        // optionally with a second early-exit assignment (`iv = bound`) in another block of `body`.
        let latch_set: HashSet<BlockId> = latches.iter().copied().collect();
        let peel_empty_to_header = |mut cur: BlockId| -> Option<Vec<BlockId>> {
            let mut trail = Vec::new();
            let mut seen = HashSet::new();
            while cur != header {
                if !body.contains(&cur) || !seen.insert(cur) {
                    return None;
                }
                let &bi = bb_idx_map.get(&cur)?;
                let bb = &func.blocks[bi];
                if !bb.insts.is_empty() {
                    return None;
                }
                let Terminator::Goto(next) = bb.term else {
                    return None;
                };
                trail.push(cur);
                cur = next;
            }
            Some(trail)
        };
        let reaches_latch_via_empty = |bid: BlockId| -> bool {
            if latch_set.contains(&bid) {
                return true;
            }
            let Some(&bi) = bb_idx_map.get(&bid) else {
                return false;
            };
            let Terminator::Goto(next) = func.blocks[bi].term else {
                return false;
            };
            peel_empty_to_header(next).is_some()
        };

        type IvCandInfo = (BlockId, Option<(BlockId, usize, ValueId)>);
        let mut iv_cands_info: HashMap<SlotId, IvCandInfo> = HashMap::new();
        for (&slot, stores) in &slot_stores {
            if !(1..=2).contains(&stores.len())
                || (slot as usize) >= escaped.len()
                || escaped[slot as usize]
            {
                continue;
            }
            if !matches!(
                func.locals.get(slot as usize).map(|l| &l.ty),
                Some(IrType::Int(IntType::U8 | IntType::U16))
            ) {
                continue;
            }
            let is_step_one = |sbid: BlockId, sval: ValueId| -> bool {
                if !reaches_latch_via_empty(sbid) {
                    return false;
                }
                let Some((_, _, IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                })) = body_inst_by_dst.get(&sval)
                else {
                    return false;
                };
                if *mode == ArithMode::Saturating
                    || !matches!(ty, IrType::Int(IntType::U8 | IntType::U16))
                {
                    return false;
                }
                let is_slot_load = |v: ValueId| {
                    matches!(
                        body_inst_by_dst.get(&v),
                        Some((lb, _, IrInst::LoadLocal { slot: ls, .. }))
                            if *lb == sbid && *ls == slot
                    )
                };
                (is_slot_load(*lhs) && consts.get(rhs) == Some(&1))
                    || (is_slot_load(*rhs) && consts.get(lhs) == Some(&1))
            };
            if stores.len() == 1 {
                let (sbid, _, sval) = stores[0];
                if is_step_one(sbid, sval) {
                    iv_cands_info.insert(slot, (sbid, None));
                }
            } else {
                let (s0, s1) = (stores[0], stores[1]);
                if is_step_one(s0.0, s0.2) && s1.0 != s0.0 && reaches_latch_via_empty(s1.0) {
                    iv_cands_info.insert(slot, (s0.0, Some(s1)));
                } else if is_step_one(s1.0, s1.2)
                    && s0.0 != s1.0
                    && reaches_latch_via_empty(s0.0)
                {
                    iv_cands_info.insert(slot, (s1.0, Some(s0)));
                }
            }
        }
        let iv_cands: HashSet<SlotId> = iv_cands_info.keys().copied().collect();
        if iv_cands.is_empty() {
            continue;
        }

        // Helper: extract `(base, extra_off, addr_len, idx_slot)` from an `IndexAddr` or `base + (idx as u16)` address.
        let extract_indexed = |addr_v: ValueId| -> Option<(ValueId, Option<ValueId>, u16, SlotId)> {
            let unwrap_idx_slot = |iv: ValueId| -> Option<SlotId> {
                let mut cur = iv;
                if let Some((_, _, IrInst::Cast {
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                    ..
                })) = body_inst_by_dst.get(&cur)
                {
                    cur = *val;
                }
                match body_inst_by_dst.get(&cur) {
                    Some((_, _, IrInst::LoadLocal { slot, .. })) if iv_cands.contains(slot) => {
                        Some(*slot)
                    }
                    _ => None,
                }
            };
            match body_inst_by_dst.get(&addr_v) {
                Some((_, _, IrInst::IndexAddr {
                    base,
                    index,
                    elem_size: 1,
                    len,
                    ..
                })) => unwrap_idx_slot(*index).map(|s| (*base, None, *len, s)),
                Some((_, _, IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode,
                    ty: IrType::Int(IntType::U16),
                    lhs,
                    rhs,
                    ..
                })) if *mode != ArithMode::Saturating => {
                    if let Some(s) = unwrap_idx_slot(*rhs) {
                        Some((*lhs, None, 0, s))
                    } else if let Some(s) = unwrap_idx_slot(*lhs) {
                        Some((*rhs, None, 0, s))
                    } else {
                        let match_inner = |cand: ValueId| -> Option<(ValueId, SlotId)> {
                            if let Some((_, _, IrInst::BinOp {
                                op: IrBinOp::Add,
                                mode: m2,
                                ty: IrType::Int(IntType::U16),
                                lhs: l2,
                                rhs: r2,
                                ..
                            })) = body_inst_by_dst.get(&cand)
                                && *m2 != ArithMode::Saturating
                            {
                                if let Some(s) = unwrap_idx_slot(*r2) {
                                    return Some((*l2, s));
                                }
                                if let Some(s) = unwrap_idx_slot(*l2) {
                                    return Some((*r2, s));
                                }
                            }
                            None
                        };
                        if let Some((k, s)) = match_inner(*rhs) {
                            Some((*lhs, Some(k), 0, s))
                        } else if let Some((k, s)) = match_inner(*lhs) {
                            Some((*rhs, Some(k), 0, s))
                        } else {
                            None
                        }
                    }
                }
                _ => None,
            }
        };

        let Some((src_base, src_extra_off, src_addr_len, iv_slot)) = extract_indexed(src_addr)
        else {
            continue;
        };
        if !is_release && src_addr_len > 0 {
            continue;
        }
        if find_loop_iv_init(func, &cfg, pre_or_guard_id, iv_slot, &consts) != Some(0) {
            continue;
        }
        let Some((dst_base, dst_extra_off, dst_addr_len, dst_idx_slot)) = extract_indexed(dst_addr)
        else {
            continue;
        };
        let col_slot = if dst_idx_slot == iv_slot {
            None
        } else {
            Some(dst_idx_slot)
        };
        let (step_store_bid, iv_early_assign) = iv_cands_info[&iv_slot];
        if let Some(cs) = col_slot {
            let (col_step_bid, col_early) = iv_cands_info[&cs];
            if col_early.is_some() || col_step_bid != step_store_bid {
                continue;
            }
        }

        // Any other `StoreLocal` in `body` may only be a single-iteration temporary holding `load_dst`.
        let mut ch_slot_opt: Option<SlotId> = None;
        let mut bad_stores = false;
        for (&slot, stores) in &slot_stores {
            if slot == iv_slot || Some(slot) == col_slot {
                continue;
            }
            if stores.len() != 1 || ch_slot_opt.is_some() {
                bad_stores = true;
                break;
            }
            let (sbid, sii, sval) = stores[0];
            if sbid != load_bid || sii <= load_ii || sval != load_dst {
                bad_stores = true;
                break;
            }
            let all_loads_after = slot_loads.get(&slot).is_some_and(|ls| {
                ls.iter().all(|&(lbid, lii, _)| {
                    (lbid == load_bid && lii > sii) || (lbid == store_bid && lbid != load_bid)
                })
            });
            if !all_loads_after {
                bad_stores = true;
                break;
            }
            ch_slot_opt = Some(slot);
        }
        if bad_stores {
            continue;
        }

        // Verify `store_val` is `load_dst` (or `LoadLocal(ch_slot)`).
        let is_ch_val = |v: ValueId| -> bool {
            let mut cur = v;
            if let Some((_, _, IrInst::Cast {
                val,
                from_ty,
                to_ty,
                ..
            })) = body_inst_by_dst.get(&cur)
                && matches!(
                    from_ty,
                    IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                )
                && matches!(
                    to_ty,
                    IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                )
            {
                cur = *val;
            }
            cur == load_dst
                || ch_slot_opt.is_some_and(|cs| {
                    matches!(
                        body_inst_by_dst.get(&cur),
                        Some((_, _, IrInst::LoadLocal { slot, .. })) if *slot == cs
                    )
                })
        };
        if !is_ch_val(store_val) {
            continue;
        }

        // Walk CFG inside `body`: guard_blocks* -> load_bid [-> store_bid] -> header.
        struct GuardInfo {
            slot: SlotId,
            limit_val: ValueId,
            inclusive: bool,
            exit_bb: BlockId,
        }
        let mut visited_body: HashSet<BlockId> = HashSet::new();
        let mut guards: Vec<GuardInfo> = Vec::new();
        let mut cur_bid = header;
        let mut cfg_ok = true;

        while cur_bid != load_bid {
            if !visited_body.insert(cur_bid) {
                cfg_ok = false;
                break;
            }
            let bb = &func.blocks[bb_idx_map[&cur_bid]];
            let pure_guard = bb.insts.iter().all(|inst| {
                matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::LoadLocal { .. }
                        | IrInst::LoadPtr { volatile: false, .. }
                        | IrInst::SliceLen { .. }
                        | IrInst::Cast { .. }
                        | IrInst::BinOp {
                            op: IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
                            ..
                        }
                )
            });
            if !pure_guard {
                cfg_ok = false;
                break;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                cfg_ok = false;
                break;
            };
            let (next_bb, exit_bb, cont_on_true) =
                if body.contains(&then_bb) && !body.contains(&else_bb) {
                    (then_bb, else_bb, true)
                } else if body.contains(&else_bb) && !body.contains(&then_bb) {
                    (else_bb, then_bb, false)
                } else {
                    cfg_ok = false;
                    break;
                };
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op,
                ty: IrType::Int(IntType::U8 | IntType::U16),
                lhs,
                rhs,
                ..
            }) = bb.insts.last()
            else {
                cfg_ok = false;
                break;
            };
            if *cmp_dst != cond {
                cfg_ok = false;
                break;
            }
            // Normalize condition when continuing into loop (`cont_on_true == true` vs `false`):
            let eff_op = if cont_on_true {
                *op
            } else {
                match *op {
                    IrBinOp::Lt => IrBinOp::Ge,
                    IrBinOp::Le => IrBinOp::Gt,
                    IrBinOp::Gt => IrBinOp::Le,
                    IrBinOp::Ge => IrBinOp::Lt,
                    _ => unreachable!(),
                }
            };
            let slot_of_load = |v: ValueId| -> Option<SlotId> {
                match body_inst_by_dst.get(&v) {
                    Some((_, _, IrInst::LoadLocal { slot, .. })) => Some(*slot),
                    _ => None,
                }
            };
            let matched_guard = match eff_op {
                IrBinOp::Lt | IrBinOp::Le => slot_of_load(*lhs)
                    .filter(|&s| s == iv_slot || Some(s) == col_slot)
                    .map(|s| (s, *rhs, eff_op == IrBinOp::Le)),
                IrBinOp::Gt | IrBinOp::Ge => slot_of_load(*rhs)
                    .filter(|&s| s == iv_slot || Some(s) == col_slot)
                    .map(|s| (s, *lhs, eff_op == IrBinOp::Ge)),
                _ => None,
            };
            let Some((g_slot, g_limit, inclusive)) = matched_guard else {
                cfg_ok = false;
                break;
            };
            guards.push(GuardInfo {
                slot: g_slot,
                limit_val: g_limit,
                inclusive,
                exit_bb,
            });
            cur_bid = next_bb;
        }
        if !cfg_ok || !visited_body.insert(load_bid) {
            continue;
        }

        // Check `load_bid` -> optional sentinel exit (`break`/`return` or `iv = bound` idiom)
        // -> `store_bid` -> (optional empty join) -> `header`.
        // When `sentinel_exit_bb` is `None`, the sentinel exit uses `iv = bound` and exits to `iv_g.exit_bb`.
        let mut sentinel_info: Option<(u8, bool, Option<BlockId>)> = None;
        let mut sentinel_early_assign_val: Option<ValueId> = None;
        let load_bb = &func.blocks[bb_idx_map[&load_bid]];
        if load_bid == store_bid {
            if iv_early_assign.is_some()
                || latches.len() != 1
                || load_bid != latches[0]
                || step_store_bid != load_bid
                || !matches!(load_bb.term, Terminator::Goto(t) if t == header)
            {
                continue;
            }
        } else {
            if step_store_bid != store_bid || !visited_body.insert(store_bid) {
                continue;
            }
            let store_bb = &func.blocks[bb_idx_map[&store_bid]];
            let Terminator::Goto(store_next) = store_bb.term else {
                continue;
            };
            let Some(store_trail) = peel_empty_to_header(store_next) else {
                continue;
            };
            if store_trail.iter().any(|b| visited_body.contains(b)) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = load_bb.term
            else {
                continue;
            };
            let (cont_bb, other_bb, cont_on_true) = if then_bb == store_bid {
                (then_bb, else_bb, true)
            } else if else_bb == store_bid {
                (else_bb, then_bb, false)
            } else {
                continue;
            };
            if cont_bb != store_bid {
                continue;
            }
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs,
                rhs,
                ..
            }) = load_bb.insts.last()
            else {
                continue;
            };
            if *cmp_dst != cond
                || !matches!(cmp_ty, IrType::Int(IntType::U8 | IntType::I8))
            {
                continue;
            }
            let sval = if is_ch_val(*lhs) {
                consts.get(rhs).copied()
            } else if is_ch_val(*rhs) {
                consts.get(lhs).copied()
            } else {
                None
            };
            let Some(sval) = sval.filter(|&v| (0..=255).contains(&v)) else {
                continue;
            };
            let exit_on_eq = if cont_on_true {
                *cmp_op == IrBinOp::Ne
            } else {
                *cmp_op == IrBinOp::Eq
            };
            if !body.contains(&other_bb) {
                if iv_early_assign.is_some()
                    || latches.len() != 1
                    || (!store_trail.is_empty() && store_trail.last() != Some(&latches[0]))
                    || (store_trail.is_empty() && store_bid != latches[0])
                {
                    continue;
                }
                visited_body.extend(store_trail);
                sentinel_info = Some((sval as u8, exit_on_eq, Some(other_bb)));
            } else {
                let early_bb = other_bb;
                if early_bb == store_bid || !visited_body.insert(early_bb) {
                    continue;
                }
                let Some((e_bid, e_ii, assigned_val)) = iv_early_assign else {
                    continue;
                };
                if e_bid != early_bb {
                    continue;
                }
                let early_block = &func.blocks[bb_idx_map[&early_bb]];
                let early_insts_ok = early_block.insts.iter().enumerate().all(|(ii, inst)| {
                    if ii == e_ii {
                        matches!(
                            inst,
                            IrInst::StoreLocal { slot, val, .. }
                                if *slot == iv_slot && *val == assigned_val
                        )
                    } else {
                        match inst {
                            IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrLocal { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::SlicePtr { .. }
                            | IrInst::SliceLen { .. }
                            | IrInst::Cast { .. }
                            | IrInst::UnOp { .. } => true,
                            IrInst::BinOp { mode, .. } => *mode != ArithMode::Saturating,
                            IrInst::LoadLocal { slot, .. } => {
                                *slot != iv_slot && Some(*slot) != col_slot
                            }
                            IrInst::LoadPtr {
                                addr,
                                volatile: false,
                                ..
                            } => addr_local_of.contains_key(addr),
                            _ => false,
                        }
                    }
                });
                if !early_insts_ok {
                    continue;
                }
                let Terminator::Goto(early_next) = early_block.term else {
                    continue;
                };
                let Some(early_trail) = peel_empty_to_header(early_next) else {
                    continue;
                };
                if early_trail.iter().any(|b| visited_body.contains(b)) {
                    continue;
                }
                visited_body.extend(store_trail);
                visited_body.extend(early_trail);
                sentinel_early_assign_val = Some(assigned_val);
                sentinel_info = Some((sval as u8, exit_on_eq, None));
            }
        }

        if visited_body.len() != body.len() {
            continue;
        }

        // Extract `iv_guard` (`i < len`) and optional `col_guard` (`col < limit`).
        let mut iv_guard: Option<&GuardInfo> = None;
        let mut col_guard: Option<&GuardInfo> = None;
        let mut dup_guard = false;
        for g in &guards {
            if g.slot == iv_slot {
                if iv_guard.is_some() {
                    dup_guard = true;
                    break;
                }
                iv_guard = Some(g);
            } else if Some(g.slot) == col_slot {
                if col_guard.is_some() {
                    dup_guard = true;
                    break;
                }
                col_guard = Some(g);
            }
        }
        let Some(iv_g) = iv_guard else {
            continue;
        };
        if dup_guard {
            continue;
        }
        if iv_g.inclusive {
            // Only handle strict `<` for runtime `len` unless constant `<= k`!
            if !consts.contains_key(&iv_g.limit_val) {
                continue;
            }
        }
        let is_bare_ret_none = |bid: BlockId| -> bool {
            bb_idx_map.get(&bid).is_some_and(|&bi| {
                func.blocks[bi].insts.is_empty()
                    && matches!(func.blocks[bi].term, Terminator::Return(None))
            })
        };
        if let Some(cg) = col_guard
            && cg.exit_bb != iv_g.exit_bb
            && !(is_bare_ret_none(cg.exit_bb) && is_bare_ret_none(iv_g.exit_bb))
        {
            continue;
        }
        let exit_bound_bb = iv_g.exit_bb;
        let sentinel_info: Option<(u8, bool, BlockId)> =
            sentinel_info.map(|(sval, exit_on_eq, es_opt)| {
                (sval, exit_on_eq, es_opt.unwrap_or(exit_bound_bb))
            });

        // Determine if `col_guard` provides a `u8` limit in `1..=255`.
        let col_u8_limit: Option<u8> = if let Some(cg) = col_guard {
            let is_u8_col = func.locals[cg.slot as usize].ty == IrType::Int(IntType::U8);
            if !is_u8_col {
                continue;
            }
            let Some(raw_lim) = consts.get(&cg.limit_val).copied() else {
                continue;
            };
            let excl = if cg.inclusive { raw_lim + 1 } else { raw_lim };
            if !(1..=255).contains(&excl) {
                continue;
            }
            Some(excl as u8)
        } else {
            None
        };

        // Check debug-mode fixed array bounds safety for `dst_addr_len > 0`.
        if !is_release
            && dst_addr_len > 0
            && col_u8_limit.is_none_or(|lim| (lim as u16) > dst_addr_len)
        {
            continue;
        }

        // Determine if `len` is a `u8` constant `<= 255` or `u8` type.
        let iv_ty = func.locals[iv_slot as usize].ty.clone();
        let iv_excl_const: Option<i64> = consts
            .get(&iv_g.limit_val)
            .copied()
            .map(|v| if iv_g.inclusive { v + 1 } else { v });
        if let Some(c) = iv_excl_const
            && c <= 0
        {
            continue;
        }

        // Preserve `z80_e2e_256b_aligned_hud_and_vram_copy_loops` (`G_HUD.line[c] = s[i]`,
        // no sentinel check, no `col_guard`, `u16` runtime length) for `inc ix` + `dec bc` + `ld h, 0xC1`.
        if col_u8_limit.is_none()
            && sentinel_info.is_none()
            && iv_excl_const.is_none_or(|c| c > 255)
        {
            continue;
        }

        // Check live-out constraints on all exits.
        let mut all_exits = vec![exit_bound_bb];
        if let Some((_, _, es)) = sentinel_info {
            if !all_exits.contains(&es) {
                all_exits.push(es);
            }
        }
        if all_exits
            .iter()
            .any(|&eb| slot_live_out_at_exit(func, &cfg, eb, iv_slot))
        {
            continue;
        }
        if let Some(cs) = ch_slot_opt
            && all_exits
                .iter()
                .any(|&eb| slot_live_out_at_exit(func, &cfg, eb, cs))
        {
            continue;
        }
        let col_live_out = col_slot.is_some_and(|cs| {
            all_exits
                .iter()
                .any(|&eb| slot_live_out_at_exit(func, &cfg, eb, cs))
        });

        // Verify all base/limit expressions can be materialized in `pre_or_guard_id`.
        fn can_mat_pre(
            v: ValueId,
            body: &BTreeSet<BlockId>,
            pre_id: BlockId,
            iv_slot: SlotId,
            col_slot: Option<SlotId>,
            cfg: &Cfg,
            def_bb: &HashMap<ValueId, BlockId>,
            body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
            escaped: &[bool],
            slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
            addr_local_of: &HashMap<ValueId, SlotId>,
            local_ptr_stored_in_body: &HashSet<SlotId>,
        ) -> bool {
            if let Some(db) = def_bb.get(&v)
                && !body.contains(db)
            {
                return cfg.dominates(*db, pre_id);
            }
            let Some((_, _, inst)) = body_inst_by_dst.get(&v) else {
                return false;
            };
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. } => true,
                IrInst::LoadLocal { slot, .. } => {
                    *slot != iv_slot
                        && Some(*slot) != col_slot
                        && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                        && !slot_stores.contains_key(slot)
                }
                IrInst::LoadPtr {
                    addr,
                    volatile: false,
                    ..
                } => addr_local_of.get(addr).is_some_and(|&slot| {
                    slot != iv_slot
                        && Some(slot) != col_slot
                        && ((slot as usize) >= escaped.len() || !escaped[slot as usize])
                        && !slot_stores.contains_key(&slot)
                        && !local_ptr_stored_in_body.contains(&slot)
                        && can_mat_pre(
                            *addr,
                            body,
                            pre_id,
                            iv_slot,
                            col_slot,
                            cfg,
                            def_bb,
                            body_inst_by_dst,
                            escaped,
                            slot_stores,
                            addr_local_of,
                            local_ptr_stored_in_body,
                        )
                }),
                IrInst::FieldAddr { base, .. }
                | IrInst::SlicePtr { slice: base, .. }
                | IrInst::SliceLen { slice: base, .. } => can_mat_pre(
                    *base,
                    body,
                    pre_id,
                    iv_slot,
                    col_slot,
                    cfg,
                    def_bb,
                    body_inst_by_dst,
                    escaped,
                    slot_stores,
                    addr_local_of,
                    local_ptr_stored_in_body,
                ),
                IrInst::Cast { val, .. } | IrInst::UnOp { val, .. } => can_mat_pre(
                    *val,
                    body,
                    pre_id,
                    iv_slot,
                    col_slot,
                    cfg,
                    def_bb,
                    body_inst_by_dst,
                    escaped,
                    slot_stores,
                    addr_local_of,
                    local_ptr_stored_in_body,
                ),
                IrInst::BinOp {
                    mode, lhs, rhs, ..
                } if *mode != ArithMode::Saturating => {
                    can_mat_pre(
                        *lhs,
                        body,
                        pre_id,
                        iv_slot,
                        col_slot,
                        cfg,
                        def_bb,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    ) && can_mat_pre(
                        *rhs,
                        body,
                        pre_id,
                        iv_slot,
                        col_slot,
                        cfg,
                        def_bb,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    )
                }
                _ => false,
            }
        }

        let check_mat = |v: ValueId| {
            can_mat_pre(
                v,
                &body,
                pre_or_guard_id,
                iv_slot,
                col_slot,
                &cfg,
                &def_bb,
                &body_inst_by_dst,
                &escaped,
                &slot_stores,
                &addr_local_of,
                &local_ptr_stored_in_body,
            )
        };
        if !check_mat(src_base)
            || !src_extra_off.is_none_or(check_mat)
            || !check_mat(dst_base)
            || !dst_extra_off.is_none_or(check_mat)
            || !check_mat(iv_g.limit_val)
            || !sentinel_early_assign_val.is_none_or(check_mat)
        {
            continue;
        }

        // Verify `iv = assigned_val` provably fails `iv_g` immediately at the loop header.
        if let Some(assigned_val) = sentinel_early_assign_val {
            #[allow(clippy::too_many_arguments)]
            fn equiv_invariant_val(
                v1: ValueId,
                v2: ValueId,
                iv_slot: SlotId,
                col_slot: Option<SlotId>,
                all_defs: &HashMap<ValueId, IrInst>,
                consts: &HashMap<ValueId, i64>,
                escaped: &[bool],
                slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
                addr_local_of: &HashMap<ValueId, SlotId>,
                local_ptr_stored_in_body: &HashSet<SlotId>,
                depth: u8,
            ) -> bool {
                if depth > 8 {
                    return false;
                }
                if v1 == v2 {
                    return true;
                }
                if let (Some(c1), Some(c2)) = (consts.get(&v1), consts.get(&v2)) {
                    return c1 == c2;
                }
                match (all_defs.get(&v1), all_defs.get(&v2)) {
                    (
                        Some(IrInst::LoadLocal { slot: s1, .. }),
                        Some(IrInst::LoadLocal { slot: s2, .. }),
                    ) => {
                        *s1 == *s2
                            && *s1 != iv_slot
                            && Some(*s1) != col_slot
                            && ((*s1 as usize) >= escaped.len() || !escaped[*s1 as usize])
                            && !slot_stores.contains_key(s1)
                    }
                    (
                        Some(IrInst::LoadPtr {
                            addr: a1,
                            volatile: false,
                            ..
                        }),
                        Some(IrInst::LoadPtr {
                            addr: a2,
                            volatile: false,
                            ..
                        }),
                    ) => {
                        if let (Some(&s1), Some(&s2)) =
                            (addr_local_of.get(a1), addr_local_of.get(a2))
                        {
                            s1 == s2
                                && s1 != iv_slot
                                && Some(s1) != col_slot
                                && ((s1 as usize) >= escaped.len() || !escaped[s1 as usize])
                                && !slot_stores.contains_key(&s1)
                                && !local_ptr_stored_in_body.contains(&s1)
                        } else {
                            false
                        }
                    }
                    (
                        Some(IrInst::SliceLen { slice: sl1, .. }),
                        Some(IrInst::SliceLen { slice: sl2, .. }),
                    )
                    | (
                        Some(IrInst::SlicePtr { slice: sl1, .. }),
                        Some(IrInst::SlicePtr { slice: sl2, .. }),
                    ) => equiv_invariant_val(
                        *sl1,
                        *sl2,
                        iv_slot,
                        col_slot,
                        all_defs,
                        consts,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                        depth + 1,
                    ),
                    (
                        Some(IrInst::FieldAddr {
                            base: b1,
                            byte_offset: o1,
                            ..
                        }),
                        Some(IrInst::FieldAddr {
                            base: b2,
                            byte_offset: o2,
                            ..
                        }),
                    ) => {
                        o1 == o2
                            && equiv_invariant_val(
                                *b1,
                                *b2,
                                iv_slot,
                                col_slot,
                                all_defs,
                                consts,
                                escaped,
                                slot_stores,
                                addr_local_of,
                                local_ptr_stored_in_body,
                                depth + 1,
                            )
                    }
                    (
                        Some(IrInst::Cast {
                            val: a1,
                            from_ty: f1,
                            to_ty: t1,
                            ..
                        }),
                        Some(IrInst::Cast {
                            val: a2,
                            from_ty: f2,
                            to_ty: t2,
                            ..
                        }),
                    ) => {
                        f1 == f2
                            && t1 == t2
                            && equiv_invariant_val(
                                *a1,
                                *a2,
                                iv_slot,
                                col_slot,
                                all_defs,
                                consts,
                                escaped,
                                slot_stores,
                                addr_local_of,
                                local_ptr_stored_in_body,
                                depth + 1,
                            )
                    }
                    _ => false,
                }
            }

            let exits_immediately = if iv_g.inclusive {
                matches!(
                    (consts.get(&assigned_val), consts.get(&iv_g.limit_val)),
                    (Some(&c1), Some(&c2)) if c1 > c2
                )
            } else if let (Some(&c1), Some(&c2)) =
                (consts.get(&assigned_val), consts.get(&iv_g.limit_val))
            {
                c1 >= c2 && c2 >= 0
            } else {
                equiv_invariant_val(
                    assigned_val,
                    iv_g.limit_val,
                    iv_slot,
                    col_slot,
                    &all_defs,
                    &consts,
                    &escaped,
                    &slot_stores,
                    &addr_local_of,
                    &local_ptr_stored_in_body,
                    0,
                )
            };
            if !exits_immediately {
                continue;
            }
        }

        // Check `dst_base` alignment when `col_u8_limit` is active (`col_0 < limit <= 255`)
        // or when indexing by `iv` directly with a proven constant bound `<= 255`.
        let dst_page_bounded = col_u8_limit.is_some()
            || (col_slot.is_none() && iv_excl_const.is_some_and(|c| (1..=255).contains(&c)));
        let dst_aligned_kind = if dst_page_bounded && dst_extra_off.is_none() {
            fn resolve_aligned256_dst(
                defs: &HashMap<ValueId, IrInst>,
                globals: &[IrGlobal],
                consts: &HashMap<ValueId, i64>,
                mut v: ValueId,
            ) -> Option<&'static str> {
                let mut off = 0u32;
                for _ in 0..8 {
                    match defs.get(&v) {
                        Some(IrInst::ConstInt { val, .. }) => {
                            let addr = ((*val as u16) as u32).checked_add(off)?;
                            return (addr <= 0xFFFF && (addr & 0xFF) == 0).then_some("fixed");
                        }
                        Some(IrInst::AddrGlobal { global, .. }) => {
                            let g = globals.get(*global as usize)?;
                            if let Some(fa) = g.fixed_addr {
                                let addr = (fa as u32).checked_add(off)?;
                                return (addr <= 0xFFFF && (addr & 0xFF) == 0).then_some("fixed");
                            }
                            if !g.in_rom
                                && !g.is_extern
                                && g.fixed_addr.is_none()
                                && g.align >= 256
                                && (off & 0xFF) == 0
                            {
                                return Some("global");
                            }
                            return None;
                        }
                        Some(IrInst::FieldAddr {
                            base, byte_offset, ..
                        }) => {
                            off = off.checked_add(*byte_offset as u32)?;
                            v = *base;
                        }
                        Some(IrInst::Cast {
                            val,
                            from_ty,
                            to_ty,
                            ..
                        }) if matches!(
                            from_ty,
                            IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                        ) && matches!(
                            to_ty,
                            IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                        ) =>
                        {
                            v = *val;
                        }
                        Some(IrInst::BinOp {
                            op: IrBinOp::Add,
                            mode,
                            lhs,
                            rhs,
                            ..
                        }) if *mode != ArithMode::Saturating => {
                            if let Some(&c) = consts.get(rhs) {
                                off = off.checked_add((c as u16) as u32)?;
                                v = *lhs;
                            } else if let Some(&c) = consts.get(lhs) {
                                off = off.checked_add((c as u16) as u32)?;
                                v = *rhs;
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
                None
            }
            resolve_aligned256_dst(&all_defs, globals, &consts, dst_base)
        } else {
            None
        };

        // --- All checks passed! Perform the MIR transformation. ---
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let is_u8_cnt = col_u8_limit.is_some()
            || iv_ty == u8t
            || iv_excl_const.is_some_and(|c| (1..=255).contains(&c));
        let cnt_ty = if is_u8_cnt { u8t.clone() } else { u16t.clone() };

        let mut next_block_id: BlockId = func.blocks.iter().map(|b| b.id + 1).max().unwrap_or(1);
        let mut alloc_block = || {
            let id = next_block_id;
            next_block_id += 1;
            id
        };
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };
        let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
        let mut alloc_slot = |prefix: &str, ty: IrType| -> SlotId {
            let id = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id,
                name: format!("{prefix}_{id}"),
                ty,
                mutable: true,
            });
            id
        };

        let src_slot = alloc_slot("__bcl_src", u16t.clone());
        let dst_slot_prefix = match dst_aligned_kind {
            Some("fixed") => "__bcl_dst256_fixed",
            Some("global") => "__bcl_dst256_global",
            _ => "__bcl_dst",
        };
        let dst_slot = alloc_slot(dst_slot_prefix, u16t.clone());
        let cnt_slot = alloc_slot("__bcl_cnt", cnt_ty.clone());

        // Split preheader edge if `pre_or_guard_id` ends in a Branch.
        let pre_id = match &mut func.blocks[pg_idx].term {
            Terminator::Goto(t) if *t == header => pre_or_guard_id,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                let pid = alloc_block();
                if *then_bb == header {
                    *then_bb = pid;
                } else {
                    *else_bb = pid;
                }
                func.blocks.push(BasicBlock {
                    id: pid,
                    insts: Vec::new(),
                    term: Terminator::Goto(header),
                });
                pid
            }
            _ => unreachable!(),
        };

        let mut new_blocks: Vec<BasicBlock> = Vec::new();
        let mut pre_val_map: HashMap<ValueId, ValueId> = HashMap::new();
        fn mat_in_pre(
            v: ValueId,
            body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
            val_map: &mut HashMap<ValueId, ValueId>,
            out: &mut Vec<IrInst>,
            alloc_val: &mut dyn FnMut() -> ValueId,
        ) -> ValueId {
            if let Some(&mapped) = val_map.get(&v) {
                return mapped;
            }
            let Some((_, _, inst)) = body_inst_by_dst.get(&v) else {
                return v;
            };
            let cloned = inst.clone();
            let mut deps = Vec::new();
            cloned.for_each_use(|u| deps.push(u));
            for u in deps {
                let mu = mat_in_pre(u, body_inst_by_dst, val_map, out, alloc_val);
                val_map.insert(u, mu);
            }
            let out_inst = clone_pure_inst_remapped(&cloned, val_map, alloc_val);
            let nd = out_inst.dst().unwrap();
            out.push(out_inst);
            nd
        }

        let mut pre_insts: Vec<IrInst> = Vec::new();
        let m_src_base = mat_in_pre(
            src_base,
            &body_inst_by_dst,
            &mut pre_val_map,
            &mut pre_insts,
            &mut alloc_val,
        );
        let src_init_v = if let Some(extra) = src_extra_off {
            let m_ex = mat_in_pre(
                extra,
                &body_inst_by_dst,
                &mut pre_val_map,
                &mut pre_insts,
                &mut alloc_val,
            );
            let sum = alloc_val();
            pre_insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: m_src_base,
                rhs: m_ex,
                site_id: 0,
            });
            sum
        } else {
            m_src_base
        };

        let m_dst_base = mat_in_pre(
            dst_base,
            &body_inst_by_dst,
            &mut pre_val_map,
            &mut pre_insts,
            &mut alloc_val,
        );
        let dst_base_full = if let Some(extra) = dst_extra_off {
            let m_ex = mat_in_pre(
                extra,
                &body_inst_by_dst,
                &mut pre_val_map,
                &mut pre_insts,
                &mut alloc_val,
            );
            let sum = alloc_val();
            pre_insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: m_dst_base,
                rhs: m_ex,
                site_id: 0,
            });
            sum
        } else {
            m_dst_base
        };

        let col0_u8_opt: Option<ValueId> = if let Some(cs) = col_slot {
            let c0 = alloc_val();
            let cty = func.locals[cs as usize].ty.clone();
            pre_insts.push(IrInst::LoadLocal {
                dst: c0,
                slot: cs,
                ty: cty.clone(),
            });
            Some(c0)
        } else {
            None
        };
        let dst_init_v = if let Some(c0) = col0_u8_opt {
            let cty = func.locals[col_slot.unwrap() as usize].ty.clone();
            let c0_u16 = if cty == u16t {
                c0
            } else {
                let w = alloc_val();
                pre_insts.push(IrInst::Cast {
                    dst: w,
                    val: c0,
                    from_ty: cty,
                    to_ty: u16t.clone(),
                });
                w
            };
            let sum = alloc_val();
            pre_insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: dst_base_full,
                rhs: c0_u16,
                site_id: 0,
            });
            sum
        } else {
            dst_base_full
        };

        let m_len_raw = mat_in_pre(
            iv_g.limit_val,
            &body_inst_by_dst,
            &mut pre_val_map,
            &mut pre_insts,
            &mut alloc_val,
        );
        let len_v = if iv_g.inclusive {
            let c = iv_excl_const.unwrap();
            let cv = alloc_val();
            pre_insts.push(IrInst::ConstInt {
                dst: cv,
                ty: iv_ty.clone(),
                val: c,
            });
            cv
        } else {
            m_len_raw
        };

        let hdr_id = alloc_block();
        let step_id = if sentinel_info.is_some() {
            alloc_block()
        } else {
            hdr_id
        };
        let enter_id = alloc_block();

        // Optional exit trampolines if `col_slot` is live-out after the loop.
        let mut mk_col_tramp = |real_exit: BlockId| -> BlockId {
            if !col_live_out {
                return real_exit;
            }
            let cs = col_slot.unwrap();
            let cty = func.locals[cs as usize].ty.clone();
            let tid = alloc_block();
            let p_end = alloc_val();
            let diff = alloc_val();
            let col_res = if cty == u16t {
                diff
            } else {
                alloc_val()
            };
            let mut t_insts = vec![
                IrInst::LoadLocal {
                    dst: p_end,
                    slot: dst_slot,
                    ty: u16t.clone(),
                },
                IrInst::BinOp {
                    dst: diff,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: p_end,
                    rhs: dst_base_full,
                    site_id: 0,
                },
            ];
            if cty != u16t {
                t_insts.push(IrInst::Cast {
                    dst: col_res,
                    val: diff,
                    from_ty: u16t.clone(),
                    to_ty: cty.clone(),
                });
            }
            t_insts.push(IrInst::StoreLocal {
                slot: cs,
                val: col_res,
                ty: cty,
            });
            new_blocks.push(BasicBlock {
                id: tid,
                insts: t_insts,
                term: Terminator::Goto(real_exit),
            });
            tid
        };

        let exit_bound_tgt = mk_col_tramp(exit_bound_bb);
        let sentinel_tgt = sentinel_info.map(|(sval, exit_on_eq, es)| {
            let etgt = if es == exit_bound_bb {
                exit_bound_tgt
            } else {
                mk_col_tramp(es)
            };
            (sval, exit_on_eq, etgt)
        });

        // Build preheader entry guard + count calculation.
        let pre_idx = func.blocks.iter().position(|b| b.id == pre_id).unwrap();
        func.blocks[pre_idx].insts.extend(pre_insts);

        if let Some(lim) = col_u8_limit {
            let c0 = col0_u8_opt.unwrap();
            let lim_c = alloc_val();
            let col_ok = alloc_val();
            let len_chk_id = alloc_block();
            func.blocks[pre_idx].insts.extend([
                IrInst::ConstInt {
                    dst: lim_c,
                    ty: u8t.clone(),
                    val: lim as i64,
                },
                IrInst::BinOp {
                    dst: col_ok,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: c0,
                    rhs: lim_c,
                    site_id: 0,
                },
            ]);
            func.blocks[pre_idx].term = Terminator::Branch {
                cond: col_ok,
                then_bb: len_chk_id,
                else_bb: exit_bound_bb,
            };

            let rem_col = alloc_val();
            let mut lc_insts = vec![IrInst::BinOp {
                dst: rem_col,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: lim_c,
                rhs: c0,
                site_id: 0,
            }];

            let min_id = if iv_excl_const.is_some_and(|c| c > 0) {
                len_chk_id
            } else {
                let mid = alloc_block();
                let z_len = alloc_val();
                let len_nz = alloc_val();
                lc_insts.extend([
                    IrInst::ConstInt {
                        dst: z_len,
                        ty: iv_ty.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: len_nz,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: iv_ty.clone(),
                        lhs: len_v,
                        rhs: z_len,
                        site_id: 0,
                    },
                ]);
                new_blocks.push(BasicBlock {
                    id: len_chk_id,
                    insts: std::mem::take(&mut lc_insts),
                    term: Terminator::Branch {
                        cond: len_nz,
                        then_bb: mid,
                        else_bb: exit_bound_bb,
                    },
                });
                mid
            };

            let rem_w = if iv_ty == u8t {
                rem_col
            } else {
                let w = alloc_val();
                lc_insts.push(IrInst::Cast {
                    dst: w,
                    val: rem_col,
                    from_ty: u8t.clone(),
                    to_ty: iv_ty.clone(),
                });
                w
            };
            let use_len = alloc_val();
            lc_insts.push(IrInst::BinOp {
                dst: use_len,
                op: IrBinOp::Lt,
                mode: ArithMode::Wrapping,
                ty: iv_ty.clone(),
                lhs: len_v,
                rhs: rem_w,
                site_id: 0,
            });
            let arm_len_id = alloc_block();
            let arm_rem_id = alloc_block();
            new_blocks.push(BasicBlock {
                id: min_id,
                insts: lc_insts,
                term: Terminator::Branch {
                    cond: use_len,
                    then_bb: arm_len_id,
                    else_bb: arm_rem_id,
                },
            });
            let len_u8 = if iv_ty == u8t {
                len_v
            } else {
                let trunc_v = alloc_val();
                new_blocks.push(BasicBlock {
                    id: arm_len_id,
                    insts: vec![
                        IrInst::Cast {
                            dst: trunc_v,
                            val: len_v,
                            from_ty: iv_ty.clone(),
                            to_ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: cnt_slot,
                            val: trunc_v,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(enter_id),
                });
                trunc_v
            };
            if iv_ty == u8t {
                new_blocks.push(BasicBlock {
                    id: arm_len_id,
                    insts: vec![IrInst::StoreLocal {
                        slot: cnt_slot,
                        val: len_u8,
                        ty: u8t.clone(),
                    }],
                    term: Terminator::Goto(enter_id),
                });
            }
            new_blocks.push(BasicBlock {
                id: arm_rem_id,
                insts: vec![IrInst::StoreLocal {
                    slot: cnt_slot,
                    val: rem_col,
                    ty: u8t.clone(),
                }],
                term: Terminator::Goto(enter_id),
            });
            new_blocks.push(BasicBlock {
                id: enter_id,
                insts: vec![
                    IrInst::StoreLocal {
                        slot: src_slot,
                        val: src_init_v,
                        ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: dst_slot,
                        val: dst_init_v,
                        ty: u16t.clone(),
                    },
                ],
                term: Terminator::Goto(hdr_id),
            });
        } else {
            let cnt_init_v = if is_u8_cnt && iv_ty != u8t {
                let c_u8 = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::Cast {
                    dst: c_u8,
                    val: len_v,
                    from_ty: iv_ty.clone(),
                    to_ty: u8t.clone(),
                });
                c_u8
            } else {
                len_v
            };
            if iv_excl_const.is_some_and(|c| c > 0) {
                func.blocks[pre_idx].insts.extend([
                    IrInst::StoreLocal {
                        slot: src_slot,
                        val: src_init_v,
                        ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: dst_slot,
                        val: dst_init_v,
                        ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: cnt_slot,
                        val: cnt_init_v,
                        ty: cnt_ty.clone(),
                    },
                ]);
                func.blocks[pre_idx].term = Terminator::Goto(hdr_id);
            } else {
                let z_len = alloc_val();
                let len_nz = alloc_val();
                func.blocks[pre_idx].insts.extend([
                    IrInst::ConstInt {
                        dst: z_len,
                        ty: iv_ty.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: len_nz,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: iv_ty.clone(),
                        lhs: len_v,
                        rhs: z_len,
                        site_id: 0,
                    },
                ]);
                func.blocks[pre_idx].term = Terminator::Branch {
                    cond: len_nz,
                    then_bb: enter_id,
                    else_bb: exit_bound_bb,
                };
                new_blocks.push(BasicBlock {
                    id: enter_id,
                    insts: vec![
                        IrInst::StoreLocal {
                            slot: src_slot,
                            val: src_init_v,
                            ty: u16t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: dst_slot,
                            val: dst_init_v,
                            ty: u16t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: cnt_slot,
                            val: cnt_init_v,
                            ty: cnt_ty.clone(),
                        },
                    ],
                    term: Terminator::Goto(hdr_id),
                });
            }
        }

        // Build canonical `hdr_id` and `step_id` loop blocks.
        let p_src = alloc_val();
        let ch = alloc_val();
        let p_dst = alloc_val();
        let s1 = alloc_val();
        let o1 = alloc_val();
        let sn = alloc_val();
        let d1 = alloc_val();
        let o2 = alloc_val();
        let dn = alloc_val();
        let c1 = alloc_val();
        let o3 = alloc_val();
        let cn = alloc_val();
        let z0 = alloc_val();
        let cnz = alloc_val();

        let step_insts = vec![
            IrInst::LoadLocal {
                dst: p_dst,
                slot: dst_slot,
                ty: u16t.clone(),
            },
            IrInst::StorePtr {
                addr: p_dst,
                val: ch,
                ty: store_ty,
                volatile: false,
            },
            IrInst::LoadLocal {
                dst: s1,
                slot: src_slot,
                ty: u16t.clone(),
            },
            IrInst::ConstInt {
                dst: o1,
                ty: u16t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: sn,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: s1,
                rhs: o1,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: src_slot,
                val: sn,
                ty: u16t.clone(),
            },
            IrInst::LoadLocal {
                dst: d1,
                slot: dst_slot,
                ty: u16t.clone(),
            },
            IrInst::ConstInt {
                dst: o2,
                ty: u16t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: dn,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: d1,
                rhs: o2,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: dst_slot,
                val: dn,
                ty: u16t.clone(),
            },
            IrInst::LoadLocal {
                dst: c1,
                slot: cnt_slot,
                ty: cnt_ty.clone(),
            },
            IrInst::ConstInt {
                dst: o3,
                ty: cnt_ty.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: cn,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: cnt_ty.clone(),
                lhs: c1,
                rhs: o3,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: cnt_slot,
                val: cn,
                ty: cnt_ty.clone(),
            },
            IrInst::ConstInt {
                dst: z0,
                ty: cnt_ty.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: cnz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: cnt_ty,
                lhs: cn,
                rhs: z0,
                site_id: 0,
            },
        ];

        let mut hdr_insts = vec![
            IrInst::LoadLocal {
                dst: p_src,
                slot: src_slot,
                ty: u16t.clone(),
            },
            IrInst::LoadPtr {
                dst: ch,
                addr: p_src,
                ty: load_ty.clone(),
                volatile: false,
            },
        ];
        if let Some((sval, exit_on_eq, etgt)) = sentinel_tgt {
            let cs = alloc_val();
            let cmp = alloc_val();
            let cmp_ty = if load_ty == IrType::Bool {
                u8t.clone()
            } else {
                load_ty
            };
            hdr_insts.extend([
                IrInst::ConstInt {
                    dst: cs,
                    ty: cmp_ty.clone(),
                    val: sval as i64,
                },
                IrInst::BinOp {
                    dst: cmp,
                    op: if exit_on_eq { IrBinOp::Eq } else { IrBinOp::Ne },
                    mode: ArithMode::Wrapping,
                    ty: cmp_ty,
                    lhs: ch,
                    rhs: cs,
                    site_id: 0,
                },
            ]);
            new_blocks.push(BasicBlock {
                id: hdr_id,
                insts: hdr_insts,
                term: Terminator::Branch {
                    cond: cmp,
                    then_bb: etgt,
                    else_bb: step_id,
                },
            });
            new_blocks.push(BasicBlock {
                id: step_id,
                insts: step_insts,
                term: Terminator::Branch {
                    cond: cnz,
                    then_bb: hdr_id,
                    else_bb: exit_bound_tgt,
                },
            });
        } else {
            hdr_insts.extend(step_insts);
            new_blocks.push(BasicBlock {
                id: hdr_id,
                insts: hdr_insts,
                term: Terminator::Branch {
                    cond: cnz,
                    then_bb: hdr_id,
                    else_bb: exit_bound_tgt,
                },
            });
        }

        func.blocks.retain(|b| !body.contains(&b.id));
        func.blocks.extend(new_blocks);
        if let Some(bound) = func.loop_bounds.remove(&header) {
            func.loop_bounds.insert(hdr_id, bound);
        }
        func.next_val = next_val;
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}

pub(super) fn find_loop_iv_init(
    func: &IrFunction,
    cfg: &Cfg,
    preheader_id: BlockId,
    iv_slot: SlotId,
    consts: &HashMap<ValueId, i64>,
) -> Option<i64> {
    let bb_idx_map: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let mut cur = preheader_id;
    for _ in 0..3 {
        let idx = *bb_idx_map.get(&cur)?;
        for inst in func.blocks[idx].insts.iter().rev() {
            if let IrInst::StoreLocal { slot, val, .. } = inst
                && *slot == iv_slot
            {
                return consts.get(val).copied();
            }
        }
        let preds = cfg.preds(cur);
        if preds.len() == 1 {
            cur = preds[0];
        } else {
            break;
        }
    }
    None
}

/// Whether the loop is only entered while `iv_slot < x` holds, for any `x`. With a step of
/// one the induction variable then never wraps, so a pointer advanced beside it stays equal
/// to `base + iv * stride` whatever the starting value was.
pub(super) fn loop_header_guards_iv_below(
    func: &IrFunction,
    header_id: BlockId,
    loop_body: &BTreeSet<BlockId>,
    iv_slot: SlotId,
) -> bool {
    let Some(hdr) = func.blocks.iter().find(|b| b.id == header_id) else {
        return false;
    };
    let Terminator::Branch { cond, then_bb, else_bb } = hdr.term else {
        return false;
    };
    if !(loop_body.contains(&then_bb) && !loop_body.contains(&else_bb)) {
        return false;
    }
    let mut iv_values: HashSet<ValueId> = HashSet::new();
    hdr.insts.iter().any(|inst| match inst {
        IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
            iv_values.insert(*dst);
            false
        }
        IrInst::BinOp {
            dst,
            op: IrBinOp::Lt,
            ty: IrType::Int(IntType::U8 | IntType::U16),
            lhs,
            ..
        } => *dst == cond && iv_values.contains(lhs),
        _ => false,
    })
}

pub(super) fn find_loop_iv_upper_bound(
    func: &IrFunction,
    header_id: BlockId,
    loop_body: &BTreeSet<BlockId>,
    iv_slot: SlotId,
    consts: &HashMap<ValueId, i64>,
) -> Option<i64> {
    let hdr = func.blocks.iter().find(|b| b.id == header_id)?;
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = hdr.term
    else {
        return None;
    };
    if !(loop_body.contains(&then_bb) && !loop_body.contains(&else_bb)) {
        return None;
    }
    let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
    for inst in &hdr.insts {
        match inst {
            IrInst::LoadLocal { dst, slot, .. } => {
                local_loads.insert(*dst, *slot);
            }
            IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::Lt | IrBinOp::Le),
                ty,
                lhs,
                rhs,
                ..
            } if *dst == cond
                && matches!(ty, IrType::Int(IntType::U8 | IntType::U16))
                && local_loads.get(lhs) == Some(&iv_slot) =>
            {
                let bound = consts.get(rhs).copied()?;
                return Some(if *op == IrBinOp::Lt {
                    bound
                } else {
                    bound.checked_add(1)?
                });
            }
            _ => {}
        }
    }
    None
}

pub(super) fn remove_dead_pure_insts(func: &mut IrFunction) {
    loop {
        let mut uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| *uses.entry(v).or_insert(0) += 1);
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *uses.entry(v).or_insert(0) += 1;
                }
                _ => {}
            }
        }
        let mut changed = false;
        for bb in &mut func.blocks {
            let before = bb.insts.len();
            bb.insts.retain(|inst| {
                let is_pure = matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::LoadLocal { .. }
                        | IrInst::AddrLocal { .. }
                        | IrInst::AddrGlobal { .. }
                        | IrInst::FieldAddr { .. }
                        | IrInst::SlicePtr { .. }
                        | IrInst::SliceLen { .. }
                        | IrInst::LoadPtr { volatile: false, .. }
                        | IrInst::Cast { .. }
                ) || matches!(
                    inst,
                    IrInst::UnOp { mode, .. } if *mode != ArithMode::Checked
                ) || matches!(
                    inst,
                    IrInst::BinOp { op, mode, .. }
                        if *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
                );
                if is_pure && let Some(d) = inst.dst() {
                    return uses.get(&d).copied().unwrap_or(0) > 0;
                }
                true
            });
            if bb.insts.len() != before {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Strength-reduces loop `IndexAddr` instructions indexed by a constant-step induction
/// variable (`base + iv * elem_size`) into an incrementally stepped 16-bit pointer local.
pub fn reduce_loop_index_addrs(func: &mut IrFunction, is_release: bool) -> bool {
    reduce_loop_index_addrs_with_globals(func, &[], is_release)
}

pub fn reduce_loop_index_addrs_with_globals(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();
    const MAX_OSR_PTRS_PER_LOOP: usize = 3;

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let Some(&pre_idx) = bb_idx_map.get(&preheader_id) else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut addr_global_of: HashMap<ValueId, u32> = HashMap::new();
        let mut addr_local_of: HashMap<ValueId, SlotId> = HashMap::new();
        let mut field_addr_of: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bb.id);
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        addr_global_of.insert(*dst, *global);
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        addr_local_of.insert(*dst, *slot);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        field_addr_of.insert(*dst, (*base, *byte_offset));
                    }
                    _ => {}
                }
            }
        }

        // Find single-update non-escaped integer induction variable inside `body`:
        // exactly one `StoreLocal(iv_slot, iv_next)` in `body`, located in `latch`,
        // where `iv_next = LoadLocal(iv_slot) + const_step` with `const_step > 0`.
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if let IrInst::StoreLocal { slot, val, .. } = inst {
                    slot_stores.entry(*slot).or_default().push((bid, ii, *val));
                }
            }
        }

        let mut iv_candidates: HashMap<SlotId, (usize, i64)> = HashMap::new(); // iv_slot -> (latch_store_idx, step)
        if let Some(&latch_idx) = bb_idx_map.get(&latch) {
            let latch_bb = &func.blocks[latch_idx];
            let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
            let mut add_defs: HashMap<ValueId, (IrType, ValueId, ValueId)> = HashMap::new();
            for inst in &latch_bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        local_loads.insert(*dst, *slot);
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if matches!(ty, IrType::Int(IntType::U8 | IntType::U16)) => {
                        add_defs.insert(*dst, (ty.clone(), *lhs, *rhs));
                    }
                    _ => {}
                }
            }
            for (&slot, stores) in &slot_stores {
                if stores.len() != 1 || (slot as usize) < escaped.len() && escaped[slot as usize] {
                    continue;
                }
                let (s_bid, s_ii, next_val) = stores[0];
                if s_bid != latch {
                    continue;
                }
                let Some((_, lhs, rhs)) = add_defs.get(&next_val) else {
                    continue;
                };
                let step = if local_loads.get(lhs) == Some(&slot) {
                    consts.get(rhs).copied()
                } else if local_loads.get(rhs) == Some(&slot) {
                    consts.get(lhs).copied()
                } else {
                    None
                };
                if let Some(step) = step
                    && step > 0
                {
                    iv_candidates.insert(slot, (s_ii, step));
                }
            }
        }
        if iv_candidates.is_empty() {
            continue;
        }

        // Collect all IndexAddr inside `body` matching `(base_key, iv_slot, elem_size)`
        // strictly before any `latch` IV store.
        let mut init_cache: HashMap<SlotId, Option<i64>> = HashMap::new();
        let mut bound_cache: HashMap<SlotId, Option<i64>> = HashMap::new();

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum OsrBaseKey {
            Val(ValueId),
            Global(u32),
            GlobalField(u32, u16),
            Slice(SlotId),
            LocalPtr(SlotId),
            BodyExpr(ValueId),
        }

        struct OsrGroup {
            base_key: OsrBaseKey,
            base_val: ValueId,
            is_runtime_ptr: bool,
            iv_slot: SlotId,
            elem_size: u16,
            /// `None` when only known at run time; the preheader then scales the IV.
            init: Option<i64>,
            step: i64,
            /// `(block, inst_idx, dst, field_disp)` where `field_disp <= 127` is a constant
            /// byte offset peeled from `FieldAddr` so sibling array fields share one pointer.
            sites: Vec<(BlockId, usize, ValueId, u16)>,
        }
        let mut groups: Vec<OsrGroup> = Vec::new();
        let mut group_idx_map: HashMap<(OsrBaseKey, SlotId, u16), usize> = HashMap::new();

        let mut body_inst_by_dst: HashMap<ValueId, (BlockId, usize, IrInst)> = HashMap::new();
        let mut local_ptr_stored_in_body: HashSet<SlotId> = HashSet::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    if let Some(d) = inst.dst() {
                        body_inst_by_dst.insert(d, (bid, ii, inst.clone()));
                    }
                    if let IrInst::StorePtr { addr, .. } = inst
                        && let Some(&slot) = addr_local_of.get(addr)
                    {
                        local_ptr_stored_in_body.insert(slot);
                    }
                }
            }
        }

        let global_offset_of = |mut v: ValueId| -> Option<(u32, u16)> {
            let mut off = 0u16;
            loop {
                if let Some(&gid) = addr_global_of.get(&v) {
                    return Some((gid, off));
                }
                if let Some(&(inner, foff)) = field_addr_of.get(&v) {
                    off = off.checked_add(foff)?;
                    v = inner;
                } else {
                    return None;
                }
            }
        };

        let can_materialize_osr_base = |root_v: ValueId| -> Option<(OsrBaseKey, bool)> {
            if let Some((gid, off)) = global_offset_of(root_v) {
                return Some(if off == 0 {
                    (OsrBaseKey::Global(gid), false)
                } else {
                    (OsrBaseKey::GlobalField(gid, off), false)
                });
            }
            if def_block
                .get(&root_v)
                .is_some_and(|db| !body.contains(db) && cfg.dominates(*db, preheader_id))
            {
                return Some((OsrBaseKey::Val(root_v), true));
            }
            // Check pure loop-invariant expressions inside `body` (e.g. SlicePtr(LoadLocal(s)), FieldAddr(AddrGlobal(g), off)).
            fn check_inv(
                v: ValueId,
                body: &BTreeSet<BlockId>,
                preheader_id: BlockId,
                cfg: &Cfg,
                def_block: &HashMap<ValueId, BlockId>,
                body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
                escaped: &[bool],
                slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
                addr_local_of: &HashMap<ValueId, SlotId>,
                local_ptr_stored_in_body: &HashSet<SlotId>,
            ) -> bool {
                if def_block
                    .get(&v)
                    .is_some_and(|db| !body.contains(db) && cfg.dominates(*db, preheader_id))
                {
                    return true;
                }
                let Some((_, _, inst)) = body_inst_by_dst.get(&v) else {
                    return false;
                };
                match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrGlobal { .. } => true,
                    IrInst::AddrLocal { .. } => true,
                    IrInst::LoadLocal { slot, .. } => {
                        ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                            && !slot_stores.contains_key(slot)
                    }
                    IrInst::LoadPtr {
                        addr,
                        volatile: false,
                        ..
                    } => {
                        if let Some(&slot) = addr_local_of.get(addr) {
                            ((slot as usize) >= escaped.len() || !escaped[slot as usize])
                                && !slot_stores.contains_key(&slot)
                                && !local_ptr_stored_in_body.contains(&slot)
                                && check_inv(
                                    *addr,
                                    body,
                                    preheader_id,
                                    cfg,
                                    def_block,
                                    body_inst_by_dst,
                                    escaped,
                                    slot_stores,
                                    addr_local_of,
                                    local_ptr_stored_in_body,
                                )
                        } else {
                            false
                        }
                    }
                    IrInst::FieldAddr { base, .. } => check_inv(
                        *base,
                        body,
                        preheader_id,
                        cfg,
                        def_block,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    ),
                    IrInst::SlicePtr { slice, .. } => check_inv(
                        *slice,
                        body,
                        preheader_id,
                        cfg,
                        def_block,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    ),
                    IrInst::Cast {
                        val,
                        from_ty,
                        to_ty,
                        ..
                    } if matches!(
                        from_ty,
                        IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                    ) && matches!(
                        to_ty,
                        IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                    ) =>
                    {
                        check_inv(
                            *val,
                            body,
                            preheader_id,
                            cfg,
                            def_block,
                            body_inst_by_dst,
                            escaped,
                            slot_stores,
                            addr_local_of,
                            local_ptr_stored_in_body,
                        )
                    }
                    _ => false,
                }
            }

            if !check_inv(
                root_v,
                &body,
                preheader_id,
                &cfg,
                &def_block,
                &body_inst_by_dst,
                &escaped,
                &slot_stores,
                &addr_local_of,
                &local_ptr_stored_in_body,
            ) {
                return None;
            }
            match body_inst_by_dst.get(&root_v).map(|(_, _, i)| i) {
                Some(IrInst::SlicePtr { slice, .. }) => {
                    if let Some((_, _, IrInst::LoadLocal { slot, .. })) =
                        body_inst_by_dst.get(slice)
                    {
                        Some((OsrBaseKey::Slice(*slot), true))
                    } else if let Some((_, _, IrInst::LoadPtr { addr, .. })) =
                        body_inst_by_dst.get(slice)
                        && let Some(&slot) = addr_local_of.get(addr)
                    {
                        Some((OsrBaseKey::Slice(slot), true))
                    } else {
                        Some((OsrBaseKey::BodyExpr(root_v), true))
                    }
                }
                Some(IrInst::FieldAddr {
                    base, byte_offset, ..
                }) => {
                    if let Some(&gid) = addr_global_of.get(base) {
                        Some((OsrBaseKey::GlobalField(gid, *byte_offset), false))
                    } else {
                        Some((OsrBaseKey::BodyExpr(root_v), true))
                    }
                }
                Some(IrInst::LoadLocal { slot, .. }) => {
                    Some((OsrBaseKey::LocalPtr(*slot), true))
                }
                Some(IrInst::LoadPtr {
                    addr,
                    volatile: false,
                    ..
                }) if addr_local_of.contains_key(addr) => {
                    Some((OsrBaseKey::LocalPtr(addr_local_of[addr]), true))
                }
                _ => Some((OsrBaseKey::BodyExpr(root_v), true)),
            }
        };

        let mut val_iv: HashMap<ValueId, SlotId> = HashMap::new();
        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if iv_candidates.contains_key(slot) => {
                        let (latch_store_ii, _) = iv_candidates[slot];
                        if bid != latch || ii < latch_store_ii {
                            val_iv.insert(*dst, *slot);
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Int(IntType::U8),
                        to_ty: IrType::Int(IntType::U16),
                    } => {
                        if let Some(&slot) = val_iv.get(val) {
                            val_iv.insert(*dst, slot);
                        }
                    }
                    _ => {}
                }
            }
        }

        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            let bb = &func.blocks[bi];
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } = inst
                    && *elem_size >= 1
                {
                    let Some(&iv_slot) = val_iv.get(index) else {
                        continue;
                    };
                    let (latch_store_ii, step) = iv_candidates[&iv_slot];
                    if bid == latch && ii >= latch_store_ii {
                        continue;
                    }
                    // Peel constant `FieldAddr` offsets (`<= 127` bytes so they fit Z80 `(ix+d)`)
                    // off a runtime/hoisted base pointer so sibling array fields like
                    // `T[p].pal_rb[i]` and `T[p].pal_g[i]` share a single stepped pointer (#116).
                    // Do not peel off `AddrGlobal`: `Global + off` is already a free constant
                    // symbol address (`GlobalField`) and peeling would break `ptr_in_ix` ABI.
                    let mut root_base = *base;
                    let mut field_disp = 0u16;
                    while let Some(&(inner, off)) = field_addr_of.get(&root_base) {
                        if !addr_global_of.contains_key(&inner)
                            && let Some(sum) = field_disp.checked_add(off)
                            && sum <= 127
                            && can_materialize_osr_base(inner).is_some()
                        {
                            root_base = inner;
                            field_disp = sum;
                        } else {
                            break;
                        }
                    }
                    let Some((base_key, is_runtime_ptr)) = can_materialize_osr_base(root_base)
                    else {
                        continue;
                    };
                    let init_opt = *init_cache
                        .entry(iv_slot)
                        .or_insert_with(|| find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts));
                    match init_opt {
                        Some(init) if init < 0 => continue,
                        Some(_) => {}
                        None => {
                            let unsigned_iv = func.locals.iter().any(|l| {
                                l.id == iv_slot
                                    && matches!(l.ty, IrType::Int(IntType::U8 | IntType::U16))
                            });
                            let bounded_fixed_arr = is_release && *len > 0 && *len <= 255;
                            if step != 1
                                || !unsigned_iv
                                || (!loop_header_guards_iv_below(func, header, &body, iv_slot)
                                    && !bounded_fixed_arr)
                            {
                                continue;
                            }
                        }
                    }
                    if !is_release && *len > 0 {
                        let bound_opt = *bound_cache.entry(iv_slot).or_insert_with(|| {
                            find_loop_iv_upper_bound(func, header, &body, iv_slot, &consts)
                        });
                        let Some(excl_bound) = bound_opt else {
                            continue;
                        };
                        if excl_bound < 0 || excl_bound > *len as i64 {
                            continue;
                        }
                    }
                    let key = (base_key.clone(), iv_slot, *elem_size);
                    if let Some(&gi) = group_idx_map.get(&key) {
                        groups[gi].sites.push((bid, ii, *dst, field_disp));
                    } else {
                        let gi = groups.len();
                        group_idx_map.insert(key, gi);
                        groups.push(OsrGroup {
                            base_key,
                            base_val: root_base,
                            is_runtime_ptr,
                            iv_slot,
                            elem_size: *elem_size,
                            init: init_opt,
                            step,
                            sites: vec![(bid, ii, *dst, field_disp)],
                        });
                    }
                }
            }
        }

        // Coalesce sibling fixed-offset array fields of the same static global (e.g.
        // `P.kind[pi]`, `P.sx[pi]`, `P.vy[pi]`) sharing `(gid, iv_slot, elem_size, init, step)`
        // into one stepped base pointer with constant `(ix + d)` displacements (#185).
        {
            type GlobalClusterKey = (u32, SlotId, u16, Option<i64>, i64);
            let mut global_buckets: HashMap<GlobalClusterKey, Vec<(u16, usize, OsrGroup)>> =
                HashMap::new();
            let mut merged: Vec<(usize, OsrGroup)> = Vec::new();
            for (orig_idx, g) in groups.into_iter().enumerate() {
                let goff = match g.base_key {
                    OsrBaseKey::Global(gid) => Some((gid, 0u16)),
                    OsrBaseKey::GlobalField(gid, off) => Some((gid, off)),
                    _ => None,
                };
                if let Some((gid, off)) = goff {
                    global_buckets
                        .entry((gid, g.iv_slot, g.elem_size, g.init, g.step))
                        .or_default()
                        .push((off, orig_idx, g));
                } else {
                    merged.push((orig_idx, g));
                }
            }
            for ((gid, _, elem_size, _, _), mut entries) in global_buckets {
                entries.sort_by_key(|(off, orig_idx, _)| (*off, *orig_idx));
                let max_disp = 127u16.saturating_sub(elem_size.saturating_sub(1));
                let mut cur_cluster: Option<(u16, usize, OsrGroup)> = None;
                for (off, orig_idx, g) in entries {
                    let can_merge = cur_cluster.as_ref().is_some_and(|(anchor_off, _, _)| {
                        let Some(delta) = off.checked_sub(*anchor_off) else {
                            return false;
                        };
                        g.sites.iter().all(|&(_, _, _, fd)| {
                            fd.checked_add(delta).is_some_and(|sum| sum <= max_disp)
                        })
                    });
                    if can_merge {
                        let (anchor_off, cur_idx, cur_g) = cur_cluster.as_mut().unwrap();
                        let delta = off - *anchor_off;
                        *cur_idx = (*cur_idx).min(orig_idx);
                        for (bid, ii, dst, fd) in g.sites {
                            cur_g.sites.push((bid, ii, dst, fd + delta));
                        }
                    } else {
                        if let Some((_, cur_idx, cur_g)) = cur_cluster.take() {
                            merged.push((cur_idx, cur_g));
                        }
                        let mut g = g;
                        g.base_key = if off == 0 {
                            OsrBaseKey::Global(gid)
                        } else {
                            OsrBaseKey::GlobalField(gid, off)
                        };
                        cur_cluster = Some((off, orig_idx, g));
                    }
                }
                if let Some((_, cur_idx, cur_g)) = cur_cluster {
                    merged.push((cur_idx, cur_g));
                }
            }
            merged.sort_by_key(|(orig_idx, _)| *orig_idx);
            if merged.len() > MAX_OSR_PTRS_PER_LOOP {
                merged.sort_by_key(|(orig_idx, g)| {
                    (
                        std::cmp::Reverse(g.sites.len()),
                        std::cmp::Reverse(g.elem_size),
                        *orig_idx,
                    )
                });
                merged.truncate(MAX_OSR_PTRS_PER_LOOP);
                merged.sort_by_key(|(orig_idx, _)| *orig_idx);
            }
            groups = merged.into_iter().map(|(_, g)| g).collect();
        }

        let group_site_set: HashSet<(BlockId, usize)> = groups
            .iter()
            .flat_map(|g| g.sites.iter().map(|&(bid, ii, _, _)| (bid, ii)))
            .collect();
        let has_inner_loop = cfg
            .natural_loops()
            .iter()
            .any(|nl| nl.header != header && body.contains(&nl.header));
        let has_call = body.iter().filter_map(|bid| bb_idx_map.get(bid)).any(|&bi| {
            func.blocks[bi]
                .insts
                .iter()
                .any(|inst| matches!(inst, IrInst::Call { .. } | IrInst::ExternCall { .. }))
        });
        let iv_dead_after_osr = |iv_slot: SlotId| -> bool {
            if has_inner_loop || has_call {
                return false;
            }
            let iv_ty = func
                .locals
                .iter()
                .find(|l| l.id == iv_slot)
                .map(|l| &l.ty);
            let is_u8_iv = matches!(iv_ty, Some(IrType::Int(IntType::U8)));
            let is_u16_iv = matches!(iv_ty, Some(IrType::Int(IntType::U16)));
            if !is_u16_iv && !is_u8_iv {
                return false;
            }
            if is_u8_iv {
                // Secondary `u8` cursor (e.g. `LINE[p] = ...; p = p +% 1u8;`): only dead after
                // OSR if not read in the loop header or after the loop.
                if let Some(&hdr_bi) = bb_idx_map.get(&header)
                    && func.blocks[hdr_bi]
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                {
                    return false;
                }
                for bb in &func.blocks {
                    if !body.contains(&bb.id)
                        && bb.id != preheader_id
                        && !cfg.dominates(bb.id, preheader_id)
                        && bb
                            .insts
                            .iter()
                            .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                    {
                        return false;
                    }
                }
            }
            let (latch_store_ii, _) = iv_candidates[&iv_slot];
            let latch_add_val = match &func.blocks[bb_idx_map[&latch]].insts[latch_store_ii] {
                IrInst::StoreLocal { val, .. } => *val,
                _ => return false,
            };
            let mut iv_loads_in_body: Vec<(BlockId, ValueId)> = Vec::new();
            for &bid in &body {
                if bid == header {
                    continue;
                }
                let Some(&bi) = bb_idx_map.get(&bid) else {
                    continue;
                };
                for inst in &func.blocks[bi].insts {
                    if let IrInst::LoadLocal { dst, slot, .. } = inst
                        && *slot == iv_slot
                    {
                        iv_loads_in_body.push((bid, *dst));
                    }
                }
            }
            for (lbid, lval) in iv_loads_in_body {
                for &bid in &body {
                    let Some(&bi) = bb_idx_map.get(&bid) else {
                        continue;
                    };
                    let bb = &func.blocks[bi];
                    if matches!(
                        bb.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == lval
                    ) {
                        return false;
                    }
                    for (ii, inst) in bb.insts.iter().enumerate() {
                        if !inst.uses_val(lval) {
                            continue;
                        }
                        if bid == latch && inst.dst() == Some(latch_add_val) && lbid == latch {
                            continue;
                        }
                        if group_site_set.contains(&(bid, ii)) {
                            continue;
                        }
                        return false;
                    }
                }
            }
            true
        };
        let is_aligned256_u8_global = |g: &OsrGroup| -> bool {
            if g.elem_size != 1 {
                return false;
            }
            let is_u8 = func
                .locals
                .iter()
                .any(|l| l.id == g.iv_slot && l.ty == IrType::Int(IntType::U8));
            if !is_u8 {
                return false;
            }
            let gid = match g.base_key {
                OsrBaseKey::Global(gid) | OsrBaseKey::GlobalField(gid, _) => Some(gid),
                OsrBaseKey::Val(v) | OsrBaseKey::BodyExpr(v) => {
                    // Check `FieldAddr(AddrGlobal(gid), off)` chains (e.g. `G_HUD.line[c]`).
                    let mut cur = v;
                    loop {
                        if let Some(&gid) = addr_global_of.get(&cur) {
                            break Some(gid);
                        } else if let Some(&(inner, _)) = field_addr_of.get(&cur) {
                            cur = inner;
                        } else {
                            break None;
                        }
                    }
                }
                _ => None,
            };
            gid.is_some_and(|id| globals.get(id as usize).is_some_and(|gd| gd.align >= 256))
        };
        let u8_countdown_iv_body_dead = |iv_slot: SlotId| -> bool {
            if has_inner_loop || has_call {
                return false;
            }
            if !func
                .locals
                .iter()
                .any(|l| l.id == iv_slot && l.ty == IrType::Int(IntType::U8))
            {
                return false;
            }
            if init_cache.get(&iv_slot).copied().flatten() != Some(0)
                || iv_candidates.get(&iv_slot).map(|&(_, s)| s) != Some(1)
            {
                return false;
            }
            let Some(ub) = find_loop_iv_upper_bound(func, header, &body, iv_slot, &consts) else {
                return false;
            };
            if !(2..=255).contains(&ub) {
                return false;
            }
            // Must not be read after the loop.
            for bb in &func.blocks {
                if !body.contains(&bb.id)
                    && bb.id != preheader_id
                    && !cfg.dominates(bb.id, preheader_id)
                    && bb
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                {
                    return false;
                }
            }
            let (latch_store_ii, _) = iv_candidates[&iv_slot];
            let latch_add_val = match &func.blocks[bb_idx_map[&latch]].insts[latch_store_ii] {
                IrInst::StoreLocal { val, .. } => *val,
                _ => return false,
            };
            let mut iv_loads_in_body: Vec<(BlockId, ValueId)> = Vec::new();
            for &bid in &body {
                if bid == header {
                    continue;
                }
                let Some(&bi) = bb_idx_map.get(&bid) else {
                    continue;
                };
                for inst in &func.blocks[bi].insts {
                    if let IrInst::LoadLocal { dst, slot, .. } = inst
                        && *slot == iv_slot
                    {
                        iv_loads_in_body.push((bid, *dst));
                    }
                }
            }
            for (lbid, lval) in iv_loads_in_body {
                for &bid in &body {
                    let Some(&bi) = bb_idx_map.get(&bid) else {
                        continue;
                    };
                    let bb = &func.blocks[bi];
                    if matches!(
                        bb.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == lval
                    ) {
                        return false;
                    }
                    for (ii, inst) in bb.insts.iter().enumerate() {
                        if !inst.uses_val(lval) {
                            continue;
                        }
                        if bid == latch && inst.dst() == Some(latch_add_val) && lbid == latch {
                            continue;
                        }
                        if group_site_set.contains(&(bid, ii)) {
                            continue;
                        }
                        return false;
                    }
                }
            }
            true
        };
        let has_ref_param = func
            .locals
            .iter()
            .take(func.param_count)
            .any(|l| matches!(l.ty, IrType::Ref { .. }));
        let multi_osr_groups = groups.len() >= 2;
        let mut dead_u8_ivs: HashSet<SlotId> = HashSet::new();
        groups.retain(|g| {
            if is_aligned256_u8_global(g) {
                return false;
            }
            let dead = iv_dead_after_osr(g.iv_slot);
            if dead
                && func
                    .locals
                    .iter()
                    .any(|l| l.id == g.iv_slot && l.ty == IrType::Int(IntType::U8))
            {
                dead_u8_ivs.insert(g.iv_slot);
            }
            // A single-site 2-byte static/ROM table lookup when the IV stays live and IX is
            // contested would spill its pointer IV to RAM (`ld hl,(slot); inc hl; inc hl;
            // ld (slot),hl`: 17 B / 60 T vs `add hl,hl; ld de,#T; add hl,de`: 6 B / 36 T) (#194).
            if g.elem_size == 2
                && g.sites.len() == 1
                && !g.is_runtime_ptr
                && !dead
                && (multi_osr_groups || has_ref_param)
            {
                return false;
            }
            g.elem_size >= 2
                || g.sites.len() >= 2
                || g.is_runtime_ptr
                || dead
                || u8_countdown_iv_body_dead(g.iv_slot)
        });
        if groups.is_empty() {
            continue;
        }

        let u16t = IrType::Int(IntType::U16);
        let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };

        fn materialize_in_preheader(
            v: ValueId,
            body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
            val_map: &mut HashMap<ValueId, ValueId>,
            pre_insts: &mut Vec<IrInst>,
            alloc_val: &mut dyn FnMut() -> ValueId,
        ) -> ValueId {
            if let Some(&mapped) = val_map.get(&v) {
                return mapped;
            }
            let Some((_, _, inst)) = body_inst_by_dst.get(&v) else {
                return v;
            };
            let cloned = inst.clone();
            let mut deps = Vec::new();
            cloned.for_each_use(|u| deps.push(u));
            for u in deps {
                let mu = materialize_in_preheader(u, body_inst_by_dst, val_map, pre_insts, alloc_val);
                val_map.insert(u, mu);
            }
            let out_v = clone_pure_inst_remapped(&cloned, val_map, alloc_val);
            let new_dst = out_v.dst().unwrap();
            pre_insts.push(out_v);
            new_dst
        }

        // Track latch pointer increments keyed by `latch_store_ii` so insertions preserve indices.
        let mut latch_appends: HashMap<SlotId, Vec<IrInst>> = HashMap::new();
        let mut pre_val_map: HashMap<ValueId, ValueId> = HashMap::new();
        let mut site_rewrites: HashMap<BlockId, Vec<(usize, SlotId, ValueId, u16)>> =
            HashMap::new();

        for g in &groups {
            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__osr_ptr_{ptr_slot}"),
                ty: u16t.clone(),
                mutable: true,
            });

            let base_val = match &g.base_key {
                OsrBaseKey::Global(gid) => {
                    let bv = alloc_val();
                    func.blocks[pre_idx]
                        .insts
                        .push(IrInst::AddrGlobal { dst: bv, global: *gid });
                    bv
                }
                OsrBaseKey::GlobalField(gid, off) => {
                    let ga = alloc_val();
                    func.blocks[pre_idx]
                        .insts
                        .push(IrInst::AddrGlobal { dst: ga, global: *gid });
                    let bv = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::FieldAddr {
                        dst: bv,
                        base: ga,
                        byte_offset: *off,
                    });
                    bv
                }
                OsrBaseKey::Val(v) => *v,
                OsrBaseKey::Slice(..)
                | OsrBaseKey::LocalPtr(..)
                | OsrBaseKey::BodyExpr(..) => {
                    let mut pre_extra = Vec::new();
                    let bv = materialize_in_preheader(
                        g.base_val,
                        &body_inst_by_dst,
                        &mut pre_val_map,
                        &mut pre_extra,
                        &mut alloc_val,
                    );
                    func.blocks[pre_idx].insts.extend(pre_extra);
                    bv
                }
            };

            let init_ptr_val = if g.init == Some(0) {
                base_val
            } else {
                let off_v = if let Some(init) = g.init {
                    let off_v = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                        dst: off_v,
                        ty: u16t.clone(),
                        val: init.wrapping_mul(g.elem_size as i64),
                    });
                    off_v
                } else {
                    // The preheader already stored the starting value in the IV slot.
                    let iv_ty = func
                        .locals
                        .iter()
                        .find(|l| l.id == g.iv_slot)
                        .map_or_else(|| u16t.clone(), |l| l.ty.clone());
                    let mut start = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::LoadLocal {
                        dst: start,
                        slot: g.iv_slot,
                        ty: iv_ty.clone(),
                    });
                    if iv_ty != u16t {
                        let wide = alloc_val();
                        func.blocks[pre_idx].insts.push(IrInst::Cast {
                            dst: wide,
                            val: start,
                            from_ty: iv_ty,
                            to_ty: u16t.clone(),
                        });
                        start = wide;
                    }
                    if g.elem_size == 1 {
                        start
                    } else {
                        let stride = alloc_val();
                        let scaled = alloc_val();
                        func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                            dst: stride,
                            ty: u16t.clone(),
                            val: i64::from(g.elem_size),
                        });
                        func.blocks[pre_idx].insts.push(IrInst::BinOp {
                            dst: scaled,
                            op: IrBinOp::Mul,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: start,
                            rhs: stride,
                            site_id: 0,
                        });
                        scaled
                    }
                };
                let sum_v = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::BinOp {
                    dst: sum_v,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: base_val,
                    rhs: off_v,
                    site_id: 0,
                });
                sum_v
            };
            func.blocks[pre_idx].insts.push(IrInst::StoreLocal {
                slot: ptr_slot,
                val: init_ptr_val,
                ty: u16t.clone(),
            });

            for &(bid, ii, dst, field_disp) in &g.sites {
                site_rewrites
                    .entry(bid)
                    .or_default()
                    .push((ii, ptr_slot, dst, field_disp));
            }

            let cur_p = alloc_val();
            let step_c = alloc_val();
            let next_p = alloc_val();
            let inc_insts = latch_appends.entry(g.iv_slot).or_default();
            inc_insts.push(IrInst::LoadLocal {
                dst: cur_p,
                slot: ptr_slot,
                ty: u16t.clone(),
            });
            inc_insts.push(IrInst::ConstInt {
                dst: step_c,
                ty: u16t.clone(),
                val: g.step.wrapping_mul(g.elem_size as i64),
            });
            inc_insts.push(IrInst::BinOp {
                dst: next_p,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: cur_p,
                rhs: step_c,
                site_id: 0,
            });
            inc_insts.push(IrInst::StoreLocal {
                slot: ptr_slot,
                val: next_p,
                ty: u16t.clone(),
            });
        }

        if let Some(&latch_idx) = bb_idx_map.get(&latch) {
            let mut insertions: Vec<(usize, SlotId, Vec<IrInst>)> = latch_appends
                .into_iter()
                .map(|(iv_s, insts)| (iv_candidates[&iv_s].0, iv_s, insts))
                .collect();
            insertions.sort_by_key(|(idx, _, _)| std::cmp::Reverse(*idx));
            for (store_idx, iv_s, insts) in insertions {
                if dead_u8_ivs.contains(&iv_s) {
                    // `iv_s` is completely dead after OSR: replace its latch update instead of keeping it.
                    func.blocks[latch_idx]
                        .insts
                        .splice(store_idx..store_idx + 1, insts);
                } else {
                    let pos = store_idx + 1;
                    func.blocks[latch_idx].insts.splice(pos..pos, insts);
                }
            }
        }

        for (bid, mut rewrites) in site_rewrites {
            let bi = bb_idx_map[&bid];
            rewrites.sort_by_key(|(ii, _, _, _)| std::cmp::Reverse(*ii));
            for (ii, ptr_slot, dst, field_disp) in rewrites {
                if field_disp == 0 {
                    func.blocks[bi].insts[ii] = IrInst::LoadLocal {
                        dst,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    };
                } else {
                    let base_v = alloc_val();
                    func.blocks[bi].insts[ii] = IrInst::FieldAddr {
                        dst,
                        base: base_v,
                        byte_offset: field_disp,
                    };
                    func.blocks[bi].insts.insert(
                        ii,
                        IrInst::LoadLocal {
                            dst: base_v,
                            slot: ptr_slot,
                            ty: u16t.clone(),
                        },
                    );
                }
            }
        }

        func.next_val = next_val;
        any_changed = true;
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Hoists loop-invariant `&STATIC_GLOBAL[.field*][idx]` `IndexAddr` computations out of
/// natural loops into the loop preheader in release mode so `detect_ix_static_elem` can
/// promote the hoisted element pointer to `IX` across the entire loop body.
pub fn hoist_invariant_static_index_addrs(func: &mut IrFunction, is_release: bool) -> bool {
    if !is_release || func.blocks.is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, _latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let Some(&pre_idx) = bb_idx_map.get(&preheader_id) else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut modified_in_body: HashSet<SlotId> = HashSet::new();
        let mut store_blocks_outside: HashMap<SlotId, Vec<BlockId>> = HashMap::new();
        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut consts: HashSet<ValueId> = HashSet::new();
        let mut static_bases: HashMap<ValueId, (u32, u16)> = HashMap::new();
        let mut local_loads: HashMap<ValueId, (SlotId, IrType)> = HashMap::new();
        let mut widening_casts: HashMap<ValueId, (ValueId, IrType, IrType)> = HashMap::new();

        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            let in_b = body.contains(&bb.id);
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bb.id);
                }
                match inst {
                    IrInst::ConstInt { dst, .. } => {
                        consts.insert(*dst);
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        if in_b {
                            modified_in_body.insert(*slot);
                        } else {
                            store_blocks_outside.entry(*slot).or_default().push(bb.id);
                        }
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        static_bases.insert(*dst, (*global, 0));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(gid, off)) = static_bases.get(base)
                            && let Some(new_off) = off.checked_add(*byte_offset)
                        {
                            static_bases.insert(*dst, (gid, new_off));
                        }
                    }
                    IrInst::LoadLocal { dst, slot, ty } => {
                        local_loads.insert(*dst, (*slot, ty.clone()));
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        if matches!(from_ty, IrType::Int(IntType::U8))
                            && matches!(to_ty, IrType::Int(IntType::U16))
                        {
                            widening_casts.insert(*dst, (*val, from_ty.clone(), to_ty.clone()));
                        } else if matches!(from_ty, IrType::Ref { .. })
                            && matches!(to_ty, IrType::Ref { .. })
                            && let Some(&b) = static_bases.get(val)
                        {
                            static_bases.insert(*dst, b);
                        }
                    }
                    _ => {}
                }
            }
        }

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum InvIdx {
            Val(ValueId),
            Slot(SlotId, bool), // (slot, widen_u8_to_u16)
        }

        struct HoistGroup {
            gid: u32,
            base_off: u16,
            idx: InvIdx,
            idx_ty: Option<IrType>,
            elem_size: u16,
            len: u16,
            site_id: u16,
            sites: Vec<(usize, usize, ValueId)>,
        }

        let mut groups: Vec<HoistGroup> = Vec::new();
        let mut group_map: HashMap<(u32, u16, InvIdx, u16), usize> = HashMap::new();

        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                let IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    site_id,
                } = inst
                else {
                    continue;
                };
                if *elem_size == 0 || consts.contains(index) {
                    continue;
                }
                let Some(&(gid, base_off)) = static_bases.get(base) else {
                    continue;
                };

                let (inv_idx, idx_ty) = if let Some(&db) = def_block.get(index)
                    && !body.contains(&db)
                    && cfg.dominates(db, preheader_id)
                {
                    (InvIdx::Val(*index), None)
                } else {
                    let (inner_v, widen) = if let Some((v, _, _)) = widening_casts.get(index) {
                        (*v, true)
                    } else {
                        (*index, false)
                    };
                    let Some((slot, slot_ty)) = local_loads.get(&inner_v) else {
                        continue;
                    };
                    let s = *slot as usize;
                    if s >= escaped.len()
                        || escaped[s]
                        || modified_in_body.contains(slot)
                        || !(s < func.param_count
                            || store_blocks_outside
                                .get(slot)
                                .is_some_and(|bs| bs.iter().any(|&b| cfg.dominates(b, preheader_id))))
                    {
                        continue;
                    }
                    (InvIdx::Slot(*slot, widen), Some(slot_ty.clone()))
                };

                let key = (gid, base_off, inv_idx.clone(), *elem_size);
                if let Some(&gi) = group_map.get(&key) {
                    groups[gi].sites.push((bi, ii, *dst));
                } else {
                    let gi = groups.len();
                    group_map.insert(key, gi);
                    groups.push(HoistGroup {
                        gid,
                        base_off,
                        idx: inv_idx,
                        idx_ty,
                        elem_size: *elem_size,
                        len: *len,
                        site_id: *site_id,
                        sites: vec![(bi, ii, *dst)],
                    });
                }
            }
        }

        if groups.is_empty() {
            continue;
        }

        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };
        let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
        let mut to_remove: HashSet<(usize, usize)> = HashSet::new();

        for g in groups {
            let gv = alloc_val();
            func.blocks[pre_idx]
                .insts
                .push(IrInst::AddrGlobal { dst: gv, global: g.gid });
            let base_v = if g.base_off == 0 {
                gv
            } else {
                let fv = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::FieldAddr {
                    dst: fv,
                    base: gv,
                    byte_offset: g.base_off,
                });
                fv
            };
            let idx_v = match g.idx {
                InvIdx::Val(v) => v,
                InvIdx::Slot(slot, widen) => {
                    let lv = alloc_val();
                    let lty = g.idx_ty.unwrap_or(IrType::Int(IntType::U16));
                    func.blocks[pre_idx].insts.push(IrInst::LoadLocal {
                        dst: lv,
                        slot,
                        ty: lty.clone(),
                    });
                    if widen {
                        let cv = alloc_val();
                        func.blocks[pre_idx].insts.push(IrInst::Cast {
                            dst: cv,
                            val: lv,
                            from_ty: lty,
                            to_ty: IrType::Int(IntType::U16),
                        });
                        cv
                    } else {
                        lv
                    }
                }
            };
            let dst_v = alloc_val();
            func.blocks[pre_idx].insts.push(IrInst::IndexAddr {
                dst: dst_v,
                base: base_v,
                index: idx_v,
                elem_size: g.elem_size,
                len: g.len,
                site_id: g.site_id,
            });
            for (bi, ii, old_dst) in g.sites {
                remap.insert(old_dst, dst_v);
                to_remove.insert((bi, ii));
            }
        }

        func.next_val = next_val;
        for (bi, bb) in func.blocks.iter_mut().enumerate() {
            let mut new_insts = Vec::with_capacity(bb.insts.len());
            for (ii, mut inst) in bb.insts.drain(..).enumerate() {
                if to_remove.contains(&(bi, ii)) {
                    continue;
                }
                inst.for_each_use_mut(|v| {
                    if let Some(&nv) = remap.get(v) {
                        *v = nv;
                    }
                });
                new_insts.push(inst);
            }
            bb.insts = new_insts;
            match &mut bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&nv) = remap.get(v) {
                        *v = nv;
                    }
                }
                _ => {}
            }
        }
        any_changed = true;
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

pub(super) fn clone_pure_inst_remapped(
    inst: &IrInst,
    val_map: &mut HashMap<ValueId, ValueId>,
    alloc_val: &mut dyn FnMut() -> ValueId,
) -> IrInst {
    let mut cloned = inst.clone();
    cloned.for_each_use_mut(|v| {
        if let Some(&mv) = val_map.get(v) {
            *v = mv;
        }
    });
    if let Some(d) = cloned.dst_mut() {
        let orig = *d;
        let nd = *val_map.entry(orig).or_insert_with(alloc_val);
        *d = nd;
    }
    cloned
}

/// Rotates top-tested natural loops whose header contains only pure compare instructions
/// into bottom-tested do-while form by cloning the exit test into the single latch.
pub fn rotate_counted_loops(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        if header == latch {
            continue;
        }
        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let (Some(&hdr_idx), Some(&latch_idx), Some(&pre_idx)) = (
            bb_idx_map.get(&header),
            bb_idx_map.get(&latch),
            bb_idx_map.get(&preheader_id),
        ) else {
            continue;
        };
        if !matches!(func.blocks[latch_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }

        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[hdr_idx].term
        else {
            continue;
        };
        if !(body.contains(&then_bb) && !body.contains(&else_bb)) {
            continue;
        }
        if func.blocks[hdr_idx].insts.len() > 6 {
            continue;
        }
        let hdr_all_pure = func.blocks[hdr_idx].insts.iter().all(|inst| {
            matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::Cast { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge,
                        ..
                    }
            )
        });
        if !hdr_all_pure {
            continue;
        }

        // Check whether any SSA value defined inside `header` is used outside `header`.
        let mut hdr_defs: HashSet<ValueId> = HashSet::new();
        for inst in &func.blocks[hdr_idx].insts {
            if let Some(d) = inst.dst() {
                hdr_defs.insert(d);
            }
        }
        let mut hdr_used_outside = false;
        for bb in &func.blocks {
            if bb.id == header {
                continue;
            }
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if hdr_defs.contains(&v) {
                        hdr_used_outside = true;
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if hdr_defs.contains(&v) {
                        hdr_used_outside = true;
                    }
                }
                _ => {}
            }
        }

        let hdr_insts = &func.blocks[hdr_idx].insts;
        let mut entry_ok = false;
        if !hdr_used_outside {
            let mut consts: HashMap<ValueId, i64> = HashMap::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrInst::ConstInt { dst, val, .. } = inst {
                        consts.insert(*dst, *val);
                    }
                }
            }
            let mut hdr_loads: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in hdr_insts {
                if let IrInst::LoadLocal { dst, slot, .. } = inst {
                    hdr_loads.insert(*dst, *slot);
                }
            }
            if let Some(IrInst::BinOp {
                dst,
                op: cmp_op @ (IrBinOp::Lt | IrBinOp::Le),
                ty: IrType::Int(IntType::U8 | IntType::U16),
                lhs,
                rhs,
                ..
            }) = hdr_insts.last()
                && *dst == cond
                && let Some(&iv_slot) = hdr_loads.get(lhs)
                && let Some(bound) = consts.get(rhs).copied()
                && let Some(init) = find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts)
            {
                entry_ok = if *cmp_op == IrBinOp::Lt {
                    init >= 0 && init < bound
                } else {
                    init >= 0 && init <= bound
                };
            }
        }
        let should_rotate = (!hdr_used_outside && entry_ok)
            || (hdr_insts.len() <= 3 && body.len() <= 3);
        if !should_rotate {
            continue;
        }

        // Clone `header` test instructions into `latch` and make `latch` jump straight to `then_bb`.
        let mut next_val = func.next_val;
        let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
        let hdr_insts = func.blocks[hdr_idx].insts.clone();
        let mut cloned_insts = Vec::with_capacity(hdr_insts.len());
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };
        for inst in &hdr_insts {
            cloned_insts.push(clone_pure_inst_remapped(inst, &mut val_map, &mut alloc_val));
        }
        let cloned_cond = *val_map.get(&cond).unwrap_or(&cond);
        func.blocks[latch_idx].insts.extend(cloned_insts);
        func.blocks[latch_idx].term = Terminator::Branch {
            cond: cloned_cond,
            then_bb,
            else_bb,
        };

        if !hdr_used_outside && entry_ok {
            func.blocks[pre_idx].term = Terminator::Goto(then_bb);
            if let Some(bound) = func.loop_bounds.remove(&header) {
                func.loop_bounds.entry(then_bb).or_insert(bound);
            }
        } else if let Some(&bound) = func.loop_bounds.get(&header) {
            func.loop_bounds.entry(then_bb).or_insert(bound);
        }

        func.next_val = next_val;
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
    }
    any_changed
}

pub(super) fn remove_dead_unreachable_blocks(func: &mut IrFunction) {
    if func.blocks.is_empty() {
        return;
    }
    let cfg = Cfg::build(func);
    func.blocks.retain(|bb| cfg.is_reachable(bb.id));
}

pub(super) fn slot_live_out_at_exit(
    func: &IrFunction,
    cfg: &Cfg,
    exit_bb: BlockId,
    slot: SlotId,
) -> bool {
    let bb_idx_map: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let mut visited: HashSet<BlockId> = HashSet::new();
    let mut stack = vec![exit_bb];
    while let Some(bid) = stack.pop() {
        if !visited.insert(bid) {
            continue;
        }
        let Some(&bi) = bb_idx_map.get(&bid) else {
            continue;
        };
        let mut overwritten = false;
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::LoadLocal { slot: s, .. } if *s == slot => {
                    return true;
                }
                IrInst::StoreLocal { slot: s, .. } if *s == slot => {
                    overwritten = true;
                    break;
                }
                _ => {}
            }
        }
        if !overwritten {
            for &succ in cfg.succs(bid) {
                if !visited.contains(&succ) {
                    stack.push(succ);
                }
            }
        }
    }
    false
}

pub(super) fn collect_loop_exit_blocks(cfg: &Cfg, body: &BTreeSet<BlockId>) -> Vec<BlockId> {
    let mut exits = Vec::new();
    for &bid in body {
        for &succ in cfg.succs(bid) {
            if !body.contains(&succ) && !exits.contains(&succ) {
                exits.push(succ);
            }
        }
    }
    exits
}

pub(super) fn slot_live_out_at_any_exit(
    func: &IrFunction,
    cfg: &Cfg,
    body: &BTreeSet<BlockId>,
    slot: SlotId,
) -> bool {
    collect_loop_exit_blocks(cfg, body)
        .into_iter()
        .any(|eb| slot_live_out_at_exit(func, cfg, eb, slot))
}

/// Converts rotated single-latch count-up `u8` trip counters (`iv += 1; iv < bound`)
/// whose index variable is otherwise dead into `u8` countdowns (`iv -= 1; iv != 0`)
/// so Z80 codegen can lower the backedge to `djnz` / `dec r; jp nz`.
pub fn convert_trip_counters_to_countdown(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre_or_guard_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let Some(&latch_idx) = bb_idx_map.get(&latch) else {
            continue;
        };
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[latch_idx].term
        else {
            continue;
        };
        if !(then_bb == header && !body.contains(&else_bb)) {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
            }
        }

        // Match count-up +1 store and cloned test in `latch`.
        let latch_bb = &func.blocks[latch_idx];
        let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
        let mut add1_defs: HashMap<ValueId, SlotId> = HashMap::new();
        let mut cmp_info: Option<(SlotId, ValueId, IrBinOp)> = None;
        for inst in &latch_bb.insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    local_loads.insert(*dst, *slot);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } => {
                    if let Some(&s) = local_loads.get(lhs)
                        && consts.get(rhs) == Some(&1)
                    {
                        add1_defs.insert(*dst, s);
                    } else if let Some(&s) = local_loads.get(rhs)
                        && consts.get(lhs) == Some(&1)
                    {
                        add1_defs.insert(*dst, s);
                    }
                }
                IrInst::BinOp {
                    dst,
                    op: op @ (IrBinOp::Lt | IrBinOp::Le),
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } if *dst == cond => {
                    if let Some(&s) = local_loads.get(lhs) {
                        cmp_info = Some((s, *rhs, *op));
                    }
                }
                _ => {}
            }
        }
        let Some((iv_slot, bound_val, cmp_op)) = cmp_info else {
            continue;
        };
        if (iv_slot as usize) < escaped.len() && escaped[iv_slot as usize] {
            continue;
        }
        if func.locals.get(iv_slot as usize).map(|l| &l.ty) != Some(&IrType::Int(IntType::U8))
            && !func
                .locals
                .iter()
                .any(|l| l.id == iv_slot && l.ty == IrType::Int(IntType::U8))
        {
            continue;
        }

        // Ensure `iv_slot` has a unique store in `body` (at `latch_store_idx`),
        // no reads in dominating hot blocks of `body` besides `latch` (+1 & latch test),
        // and no uses of the post-store latch test outside `cond`.
        // Reads inside guarded cold blocks of `body` (`!cfg.dominates(bid, latch)`) are
        // allowed when `excl_bound <= 255` and rewritten later as `(excl_bound as u8) - rem`.
        let mut store_pos: Option<usize> = None;
        let mut abort = false;
        let mut other_loads_in_latch: Vec<ValueId> = Vec::new();
        let mut guarded_loads_in_body: Vec<(usize, usize, ValueId)> = Vec::new();
        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                abort = true;
                break;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => {
                        if bid != latch || store_pos.is_some() || add1_defs.get(val) != Some(&iv_slot) {
                            abort = true;
                            break;
                        }
                        store_pos = Some(ii);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                        if bid == latch {
                            other_loads_in_latch.push(*dst);
                        } else if !cfg.dominates(bid, latch) && !cfg.dominates(latch, bid) {
                            guarded_loads_in_body.push((bi, ii, *dst));
                        } else {
                            abort = true;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if abort {
                break;
            }
        }
        let Some(latch_store_idx) = store_pos else {
            continue;
        };
        if abort || other_loads_in_latch.len() != 2 {
            continue;
        }
        let exit_bbs = collect_loop_exit_blocks(&cfg, &body);
        // Any block outside `body` reachable from a post-loop `StoreLocal(iv_slot)` is poisoned
        // (e.g. a subsequent loop updating `iv_slot`), so loads in or after it cannot use `N - rem`.
        let mut reachable_outside: HashSet<BlockId> = HashSet::new();
        let mut rstack = exit_bbs.clone();
        while let Some(bid) = rstack.pop() {
            if body.contains(&bid) || !reachable_outside.insert(bid) {
                continue;
            }
            for &succ in cfg.succs(bid) {
                if !body.contains(&succ) && !reachable_outside.contains(&succ) {
                    rstack.push(succ);
                }
            }
        }
        let mut poisoned_by_post_store: HashSet<BlockId> = HashSet::new();
        let mut pstack: Vec<BlockId> = Vec::new();
        for &bid in &reachable_outside {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            if func.blocks[bi]
                .insts
                .iter()
                .any(|inst| matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot))
            {
                for &succ in cfg.succs(bid) {
                    if !body.contains(&succ) && poisoned_by_post_store.insert(succ) {
                        pstack.push(succ);
                    }
                }
            }
        }
        while let Some(bid) = pstack.pop() {
            for &succ in cfg.succs(bid) {
                if !body.contains(&succ) && poisoned_by_post_store.insert(succ) {
                    pstack.push(succ);
                }
            }
        }
        let mut visited_exits: HashSet<BlockId> = HashSet::new();
        let mut exit_stack = exit_bbs;
        while let Some(bid) = exit_stack.pop() {
            if body.contains(&bid) || !visited_exits.insert(bid) {
                continue;
            }
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            let mut loads_here: Vec<(usize, ValueId)> = Vec::new();
            let mut overwritten = false;
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                        loads_here.push((ii, *dst));
                    }
                    IrInst::StoreLocal { slot, .. } if *slot == iv_slot => {
                        overwritten = true;
                        break;
                    }
                    _ => {}
                }
            }
            if !loads_here.is_empty() {
                if !cfg.dominates(header, bid) || poisoned_by_post_store.contains(&bid) {
                    abort = true;
                    break;
                }
                for (ii, dst) in loads_here {
                    guarded_loads_in_body.push((bi, ii, dst));
                }
            }
            if !overwritten {
                for &succ in cfg.succs(bid) {
                    if !body.contains(&succ) && !visited_exits.contains(&succ) {
                        exit_stack.push(succ);
                    }
                }
            }
        }
        if abort {
            continue;
        }

        // Verify `pre_or_guard_id` initializes `iv_slot = init` (preheader -> Goto(header))
        // with `0 <= init < bound <= 255`. (Handle either direct preheader or preheader->guard.)
        let bound_const_opt = consts.get(&bound_val).copied().map(|b| {
            if cmp_op == IrBinOp::Lt { b } else { b + 1 }
        });
        let Some(excl_bound) = bound_const_opt else {
            continue;
        };
        if excl_bound <= 0 || excl_bound > 255 {
            continue;
        }

        let Some(&pg_idx) = bb_idx_map.get(&pre_or_guard_id) else {
            continue;
        };
        let mut init_store_loc: Option<(usize, usize, i64)> = None;
        if matches!(func.blocks[pg_idx].term, Terminator::Goto(t) if t == header) {
            for (ii, inst) in func.blocks[pg_idx].insts.iter().enumerate().rev() {
                if let IrInst::StoreLocal { slot, val, .. } = inst
                    && *slot == iv_slot
                    && let Some(&init_v) = consts.get(val)
                {
                    init_store_loc = Some((pg_idx, ii, init_v));
                    break;
                }
            }
        } else if matches!(func.blocks[pg_idx].term, Terminator::Branch { then_bb: t, else_bb: e, .. } if t == header && e == else_bb)
            && cfg.preds(pre_or_guard_id).len() == 1
        {
            let pre_id = cfg.preds(pre_or_guard_id)[0];
            if let Some(&p_idx) = bb_idx_map.get(&pre_id)
                && matches!(func.blocks[p_idx].term, Terminator::Goto(t) if t == pre_or_guard_id)
            {
                for (ii, inst) in func.blocks[p_idx].insts.iter().enumerate().rev() {
                    if let IrInst::StoreLocal { slot, val, .. } = inst
                        && *slot == iv_slot
                        && let Some(&init_v) = consts.get(val)
                    {
                        init_store_loc = Some((p_idx, ii, init_v));
                        break;
                    }
                }
            }
        }
        let Some((init_bb_idx, init_inst_idx, init_v)) = init_store_loc else {
            continue;
        };
        if init_v < 0 || init_v >= excl_bound {
            continue;
        }
        let trip_count = excl_bound - init_v;
        if !(1..=255).contains(&trip_count) {
            continue;
        }

        // Check all preconditions before allocating ValueIds or mutating any block.
        let mut bypass_guard = false;
        if pre_or_guard_id != func.blocks[init_bb_idx].id {
            let mut pg_defs: HashSet<ValueId> = HashSet::new();
            for inst in &func.blocks[pg_idx].insts {
                if let Some(d) = inst.dst() {
                    pg_defs.insert(d);
                }
            }
            let mut used_out = false;
            for (bi, bb) in func.blocks.iter().enumerate() {
                if bi == pg_idx {
                    continue;
                }
                for inst in &bb.insts {
                    inst.for_each_use(|v| {
                        if pg_defs.contains(&v) {
                            used_out = true;
                        }
                    });
                }
            }
            if used_out {
                continue;
            }
            bypass_guard = true;
        }

        let (v_cur_load, v_cmp_load) = (other_loads_in_latch[0], other_loads_in_latch[1]);
        let old_add_val = match &func.blocks[latch_idx].insts[latch_store_idx] {
            IrInst::StoreLocal { val, .. } => *val,
            _ => unreachable!(),
        };
        let drop_vals: HashSet<ValueId> = [v_cur_load, old_add_val, v_cmp_load, cond]
            .into_iter()
            .collect();
        // Check none of `drop_vals` are used outside `latch` or in other insts in `latch`!
        let mut extra_use = false;
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                let is_self_pat = bi == latch_idx
                    && (ii == latch_store_idx
                        || inst.dst().is_some_and(|d| drop_vals.contains(&d)));
                if !is_self_pat {
                    inst.for_each_use(|v| {
                        if drop_vals.contains(&v) {
                            extra_use = true;
                        }
                    });
                }
            }
            if bi != latch_idx {
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        if drop_vals.contains(&v) {
                            extra_use = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if extra_use {
            continue;
        }

        // Preserve any unrelated instructions (e.g. OSR pointer updates) in `latch` and emit the
        // countdown `iv -= 1; iv != 0` at the end of `latch` so flags and counter match `djnz`.
        let u8t = IrType::Int(IntType::U8);
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };
        let count_c = alloc_val();
        // Drop the now-overwritten initial store (e.g. `i = 0u8`) when nothing in the
        // preheader reads `iv_slot` between it and the new countdown init (#127).
        let init_read_after = func.blocks[init_bb_idx].insts[init_inst_idx + 1..]
            .iter()
            .any(|inst| {
                matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. } if *slot == iv_slot
                )
            });
        if !init_read_after {
            func.blocks[init_bb_idx].insts.remove(init_inst_idx);
        }
        func.blocks[init_bb_idx].insts.push(IrInst::ConstInt {
            dst: count_c,
            ty: u8t.clone(),
            val: trip_count,
        });
        func.blocks[init_bb_idx].insts.push(IrInst::StoreLocal {
            slot: iv_slot,
            val: count_c,
            ty: u8t.clone(),
        });
        if bypass_guard {
            func.blocks[init_bb_idx].term = Terminator::Goto(header);
        }

        func.blocks[latch_idx].insts.retain(|inst| {
            !matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                && !inst.dst().is_some_and(|d| drop_vals.contains(&d))
        });

        // Rewrite guarded reads `k` inside conditional body blocks as `(excl_bound as u8) - rem`.
        guarded_loads_in_body.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (bi, ii, old_dst) in guarded_loads_in_body {
            let v_rem = alloc_val();
            let v_excl = alloc_val();
            func.blocks[bi].insts[ii] = IrInst::LoadLocal {
                dst: v_rem,
                slot: iv_slot,
                ty: u8t.clone(),
            };
            func.blocks[bi].insts.insert(
                ii + 1,
                IrInst::ConstInt {
                    dst: v_excl,
                    ty: u8t.clone(),
                    val: excl_bound,
                },
            );
            func.blocks[bi].insts.insert(
                ii + 2,
                IrInst::BinOp {
                    dst: old_dst,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: v_excl,
                    rhs: v_rem,
                    site_id: 0,
                },
            );
        }

        let c_load = alloc_val();
        let c_1 = alloc_val();
        let c_dec = alloc_val();
        let c_0 = alloc_val();
        let c_nz = alloc_val();
        func.blocks[latch_idx].insts.extend([
            IrInst::LoadLocal {
                dst: c_load,
                slot: iv_slot,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: c_1,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: c_dec,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: c_load,
                rhs: c_1,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: iv_slot,
                val: c_dec,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: c_0,
                ty: u8t,
                val: 0,
            },
            IrInst::BinOp {
                dst: c_nz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(IntType::U8),
                lhs: c_dec,
                rhs: c_0,
                site_id: 0,
            },
        ]);
        func.blocks[latch_idx].term = Terminator::Branch {
            cond: c_nz,
            then_bb,
            else_bb,
        };
        func.next_val = next_val;
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Computes a conservative unsigned `[lo, hi]` range for a `u16` SSA value using local
/// definitions (constants, `u8 -> u16` casts, masks, remainders, right shifts, and
/// `end - start` differences).
pub(super) fn prove_u16_val_range(
    func: &IrFunction,
    v: ValueId,
    defs: &HashMap<ValueId, IrInst>,
    consts: &HashMap<ValueId, i64>,
    depth: u8,
) -> (u32, u32) {
    if depth > 6 {
        return (0, 65535);
    }
    if let Some(&c) = consts.get(&v) {
        let u = (c as u16) as u32;
        return (u, u);
    }
    let Some(inst) = defs.get(&v) else {
        return (0, 65535);
    };
    match inst {
        IrInst::ConstInt { val, .. } => {
            let u = (*val as u16) as u32;
            (u, u)
        }
        IrInst::Cast {
            from_ty: IrType::Int(IntType::U8),
            to_ty: IrType::Int(IntType::U16),
            ..
        } => (0, 255),
        IrInst::BinOp {
            op: IrBinOp::BitAnd,
            lhs,
            rhs,
            ..
        } => {
            let (l_lo, l_hi) = prove_u16_val_range(func, *lhs, defs, consts, depth + 1);
            let (r_lo, r_hi) = prove_u16_val_range(func, *rhs, defs, consts, depth + 1);
            let _ = (l_lo, r_lo);
            (0, l_hi.min(r_hi))
        }
        IrInst::BinOp {
            op: IrBinOp::Sub,
            mode: ArithMode::Saturating,
            ty: IrType::Int(IntType::U16),
            lhs,
            ..
        } => (0, prove_u16_val_range(func, *lhs, defs, consts, depth + 1).1),
        IrInst::BinOp {
            op: IrBinOp::Rem,
            rhs,
            ..
        } => {
            let (_, r_hi) = prove_u16_val_range(func, *rhs, defs, consts, depth + 1);
            if r_hi > 0 {
                (0, r_hi - 1)
            } else {
                (0, 65535)
            }
        }
        IrInst::BinOp {
            op: IrBinOp::Shr,
            lhs,
            rhs,
            ..
        } => {
            if let Some(&s) = consts.get(rhs)
                && (0..16).contains(&s)
            {
                let (l_lo, l_hi) = prove_u16_val_range(func, *lhs, defs, consts, depth + 1);
                return (l_lo >> (s as u32), l_hi >> (s as u32));
            }
            (0, 65535)
        }
        IrInst::LoadLocal { slot, .. } => {
            // If every store to this non-escaping local has a proven range, take their union.
            if (*slot as usize) < func.param_count as usize {
                return (0, 65535);
            }
            let escaped = func.escaped_locals();
            if escaped.get(*slot as usize).copied().unwrap_or(false) {
                return (0, 65535);
            }
            let mut found = false;
            let mut lo = u32::MAX;
            let mut hi = 0u32;
            for bb in &func.blocks {
                for i in &bb.insts {
                    if let IrInst::StoreLocal { slot: s, val, .. } = i
                        && *s == *slot
                    {
                        found = true;
                        let (slo, shi) = prove_u16_val_range(func, *val, defs, consts, depth + 1);
                        lo = lo.min(slo);
                        hi = hi.max(shi);
                    }
                }
            }
            if found { (lo, hi) } else { (0, 65535) }
        }
        _ => (0, 65535),
    }
}

/// Narrows a `u16` countdown to `u8` when its initial trip count is proven to fit:
/// - Constant `1..=256` (256 encoded as `0u8` with wrapping decrement),
/// - Runtime `end -% start` guarded by `start < end` with proven `end <= 256` (so `1..=256`),
/// - Runtime `0..=255` (e.g. `u8 as u16`, masked `<= 255`) when the only extra load is a
///   preheader `slot != 0` empty-range guard (rewritten to `u8 != 0`).
pub fn narrow_constant_countdowns(func: &mut IrFunction) -> bool {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let escaped = func.escaped_locals();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                defs.insert(d, inst.clone());
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            inst.for_each_use(|v| *uses.entry(v).or_insert(0) += 1);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            *uses.entry(v).or_insert(0) += 1;
        }
    }

    // (slot, latch block, [load, sub, store, ne] instruction indices)
    let mut latches: Vec<(SlotId, usize, [usize; 4])> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let Terminator::Branch { cond, .. } = bb.term else {
            continue;
        };
        let tail: Vec<usize> = (0..bb.insts.len())
            .filter(|&i| !matches!(bb.insts[i], IrInst::ConstInt { .. }))
            .collect();
        let [.., load, dec, store, test] = tail[..] else {
            continue;
        };
        let (
            IrInst::LoadLocal { dst: old, slot, .. },
            IrInst::BinOp { dst: new, op: IrBinOp::Sub, ty: sty, lhs, rhs, .. },
            IrInst::StoreLocal { slot: stored, val, .. },
            IrInst::BinOp { dst: ne, op: IrBinOp::Ne, lhs: tested, rhs: zero, .. },
        ) = (&bb.insts[load], &bb.insts[dec], &bb.insts[store], &bb.insts[test])
        else {
            continue;
        };
        if *sty == u16t
            && lhs == old
            && consts.get(rhs) == Some(&1)
            && stored == slot
            && val == new
            && tested == new
            && consts.get(zero) == Some(&0)
            && *ne == cond
            && uses.get(old) == Some(&1)
            && uses.get(new) == Some(&2)
            && !escaped.get(*slot as usize).copied().unwrap_or(false)
            && *slot as usize >= func.param_count as usize
        {
            latches.push((*slot, bi, [load, dec, store, test]));
        }
    }

    let mut changed = false;
    for (slot, latch, [load, dec, store, test]) in latches {
        // Every other access must be either:
        // - an initialisation StoreLocal whose value fits in `1..=256` (or `0..=255` if guarded), or
        // - a single preheader `slot != 0` guard load (`LoadLocal` + `BinOp::Ne(_, 0)` feeding `Branch`).
        enum InitSrc {
            Const(i64),
            Runtime(ValueId),
            /// `trip = end -% start` in a block whose terminator guards `start < end`
            /// with proven `end <= end_hi <= 256` (so `1 <= trip <= end_hi`).
            GuardedSub(ValueId, u32),
        }
        let mut inits: Vec<(usize, usize, InitSrc)> = Vec::new();
        // (guard_bb, load_ii, ne_ii)
        let mut guard_ne: Option<(usize, usize, usize)> = None;
        let mut other = false;
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { dst: ldst, slot: s, .. } if *s == slot => {
                        if (bi, ii) == (latch, load) {
                            continue;
                        }
                        // Allow one preheader `slot != 0` guard load when it feeds `Branch`.
                        let is_guard = guard_ne.is_none()
                            && uses.get(ldst) == Some(&1)
                            && matches!(bb.term, Terminator::Branch { .. })
                            && bb.insts[ii + 1..].iter().enumerate().find_map(|(off, ni)| {
                                if let IrInst::BinOp {
                                    dst: cdst,
                                    op: IrBinOp::Ne,
                                    ty: cty,
                                    lhs,
                                    rhs,
                                    ..
                                } = ni
                                    && *cty == u16t
                                    && lhs == ldst
                                    && consts.get(rhs) == Some(&0)
                                    && matches!(bb.term, Terminator::Branch { cond, .. } if cond == *cdst)
                                {
                                    Some(ii + 1 + off)
                                } else {
                                    None
                                }
                            }).is_some_and(|ne_ii| {
                                guard_ne = Some((bi, ii, ne_ii));
                                true
                            });
                        if !is_guard {
                            other = true;
                        }
                    }
                    IrInst::StoreLocal { slot: s, val, .. }
                        if *s == slot && (bi, ii) != (latch, store) =>
                    {
                        if let Some(&c) = consts.get(val) {
                            if (1..=256).contains(&c) {
                                inits.push((bi, ii, InitSrc::Const(c)));
                            } else {
                                other = true;
                            }
                        } else {
                            // Check if `val` is a proven-range runtime expression.
                            let (_lo, hi) = prove_u16_val_range(func, *val, &defs, &consts, 0);
                            if hi <= 255 {
                                // Fits in u8; if `lo == 0`, requires a `slot != 0` guard!
                                inits.push((bi, ii, InitSrc::Runtime(*val)));
                            } else if let Some(IrInst::BinOp {
                                op: IrBinOp::Sub,
                                lhs: end_v,
                                rhs: start_v,
                                ..
                            }) = defs.get(val)
                            {
                                // Check for `trip = end -% start` in a block whose terminator
                                // guards `start < end` with proven `end <= 256` (so `1 <= trip <= 256`).
                                let (_, end_hi) =
                                    prove_u16_val_range(func, *end_v, &defs, &consts, 0);
                                let guarded_lt = matches!(
                                    bb.term,
                                    Terminator::Branch { cond, .. }
                                        if matches!(
                                            defs.get(&cond),
                                            Some(IrInst::BinOp {
                                                op: IrBinOp::Lt,
                                                ty: cty,
                                                lhs: gl,
                                                rhs: gr,
                                                ..
                                            }) if *cty == u16t && gl == start_v && gr == end_v
                                        )
                                );
                                if guarded_lt && end_hi <= 256 {
                                    inits.push((bi, ii, InitSrc::GuardedSub(*val, end_hi)));
                                } else {
                                    other = true;
                                }
                            } else {
                                other = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if other || inits.is_empty() {
            continue;
        }
        // Soundness check for 0 vs 256:
        // - If `guard_ne.is_some()`, the guard tests `slot != 0` on the narrowed `u8`, so
        //   every init MUST have `hi <= 255` (never 256, which truncates to `0u8`).
        // - If `guard_ne.is_none()`, every init MUST be `>= 1` (never 0, which would run 256x).
        let range_ok = if guard_ne.is_some() {
            inits.iter().all(|(_, _, src)| match src {
                InitSrc::Const(c) => (0..=255).contains(c),
                InitSrc::Runtime(v) => prove_u16_val_range(func, *v, &defs, &consts, 0).1 <= 255,
                InitSrc::GuardedSub(_, end_hi) => *end_hi <= 255,
            })
        } else {
            inits.iter().all(|(_, _, src)| match src {
                InitSrc::Const(c) => (1..=256).contains(c),
                InitSrc::Runtime(v) => {
                    let (lo, hi) = prove_u16_val_range(func, *v, &defs, &consts, 0);
                    lo >= 1 && hi <= 256
                }
                InitSrc::GuardedSub(_, end_hi) => *end_hi <= 256,
            })
        };
        if !range_ok {
            continue;
        }

        if let Some(local) = func.locals.iter_mut().find(|l| l.id == slot) {
            local.ty = u8t.clone();
        }
        let one = func.next_val;
        let zero = one + 1;
        let mut next_val = zero + 1;
        let bb = &mut func.blocks[latch];
        if let IrInst::LoadLocal { ty, .. } = &mut bb.insts[load] {
            *ty = u8t.clone();
        }
        if let IrInst::BinOp { ty, rhs, mode, .. } = &mut bb.insts[dec] {
            *ty = u8t.clone();
            *rhs = one;
            // Original initial values are positive; only the narrowed 256
            // encoding underflows, intentionally, on its first decrement.
            *mode = ArithMode::Wrapping;
        }
        if let IrInst::StoreLocal { ty, .. } = &mut bb.insts[store] {
            *ty = u8t.clone();
        }
        if let IrInst::BinOp { ty, rhs, .. } = &mut bb.insts[test] {
            *ty = u8t.clone();
            *rhs = zero;
        }
        bb.insts.insert(load, IrInst::ConstInt { dst: zero, ty: u8t.clone(), val: 0 });
        bb.insts.insert(load, IrInst::ConstInt { dst: one, ty: u8t.clone(), val: 1 });

        if let Some((g_bi, mut g_load, mut g_ne)) = guard_ne {
            if g_bi == latch && g_load > load {
                g_load += 2;
                g_ne += 2;
            }
            let g_zero = next_val;
            next_val += 1;
            let gbb = &mut func.blocks[g_bi];
            if let IrInst::LoadLocal { ty, .. } = &mut gbb.insts[g_load] {
                *ty = u8t.clone();
            }
            if let IrInst::BinOp { ty, rhs, .. } = &mut gbb.insts[g_ne] {
                *ty = u8t.clone();
                *rhs = g_zero;
            }
            gbb.insts.insert(
                g_ne,
                IrInst::ConstInt {
                    dst: g_zero,
                    ty: u8t.clone(),
                    val: 0,
                },
            );
            // Adjust any init in `g_bi` after `g_ne`.
            for (bi, ii, _) in &mut inits {
                if *bi == g_bi && *ii >= g_ne {
                    *ii += 1;
                }
            }
        }

        // Initialisations never share the latch's rewritten indices: insert from the back.
        inits.sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        for (bi, mut ii, src) in inits {
            if bi == latch && ii > load {
                ii += 2;
            }
            match src {
                InitSrc::Const(c) => {
                    let narrow = next_val;
                    next_val += 1;
                    if let IrInst::StoreLocal { val, ty, .. } = &mut func.blocks[bi].insts[ii] {
                        *val = narrow;
                        *ty = u8t.clone();
                    }
                    func.blocks[bi].insts.insert(
                        ii,
                        IrInst::ConstInt {
                            dst: narrow,
                            ty: u8t.clone(),
                            val: c & 0xff,
                        },
                    );
                }
                InitSrc::Runtime(rv) | InitSrc::GuardedSub(rv, _) => {
                    // Unwrap redundant `u8 -> u16` cast when the source is already `u8`.
                    if let Some(IrInst::Cast {
                        val: u8_src,
                        from_ty: IrType::Int(IntType::U8),
                        to_ty: IrType::Int(IntType::U16),
                        ..
                    }) = defs.get(&rv)
                    {
                        if let IrInst::StoreLocal { val, ty, .. } = &mut func.blocks[bi].insts[ii] {
                            *val = *u8_src;
                            *ty = u8t.clone();
                        }
                    } else if let Some(IrInst::BinOp {
                        op: IrBinOp::Sub,
                        mode: ArithMode::Saturating,
                        lhs,
                        rhs,
                        ..
                    }) = defs.get(&rv)
                        && prove_u16_val_range(func, *lhs, &defs, &consts, 0).1 <= 255
                        && prove_u16_val_range(func, *rhs, &defs, &consts, 0).1 <= 255
                    {
                        // `limit -| start` with byte-sized operands is a byte subtraction.
                        let (l8, r8, d8) = (next_val, next_val + 1, next_val + 2);
                        next_val += 3;
                        if let IrInst::StoreLocal { val, ty, .. } = &mut func.blocks[bi].insts[ii] {
                            *val = d8;
                            *ty = u8t.clone();
                        }
                        let narrow = |dst, v| IrInst::Cast {
                            dst,
                            val: v,
                            from_ty: u16t.clone(),
                            to_ty: u8t.clone(),
                        };
                        let sub = IrInst::BinOp {
                            dst: d8,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Saturating,
                            ty: u8t.clone(),
                            lhs: l8,
                            rhs: r8,
                            site_id: 0,
                        };
                        let (lhs, rhs) = (*lhs, *rhs);
                        let block = &mut func.blocks[bi].insts;
                        block.insert(ii, sub);
                        block.insert(ii, narrow(r8, rhs));
                        block.insert(ii, narrow(l8, lhs));
                    } else {
                        let narrow = next_val;
                        next_val += 1;
                        if let IrInst::StoreLocal { val, ty, .. } = &mut func.blocks[bi].insts[ii] {
                            *val = narrow;
                            *ty = u8t.clone();
                        }
                        func.blocks[bi].insts.insert(
                            ii,
                            IrInst::Cast {
                                dst: narrow,
                                val: rv,
                                from_ty: u16t.clone(),
                                to_ty: u8t.clone(),
                            },
                        );
                    }
                }
            }
        }
        func.next_val = next_val;
        changed = true;
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Converts dead count-up `u16` induction variables (`i = start; i < limit; i += 1`) into
/// `u16` countdowns (`rem = limit -| start; rem != 0; rem -= 1`) so Z80 codegen keeps `rem`
/// in `BC` (`dec bc; ld a, b; or c; jp nz`) without reloading `limit` (e.g. `s.len()`) per
/// iteration. Unrotated loops are rotated so the latch tests the count and the header only
/// guards entry, letting `narrow_constant_countdowns` turn byte-sized counts into `dec b`.
pub fn convert_u16_countup_to_countdown(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();
    let u16t = IrType::Int(IntType::U16);

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre_or_guard_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let (Some(&hdr_idx), Some(&latch_idx), Some(&pg_idx)) = (
            bb_idx_map.get(&header),
            bb_idx_map.get(&latch),
            bb_idx_map.get(&pre_or_guard_id),
        ) else {
            continue;
        };

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                }
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_insert(0) += 1;
            }
        }

        let mut body_slot_stores: HashSet<SlotId> = HashSet::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for inst in &func.blocks[bi].insts {
                    if let IrInst::StoreLocal { slot, .. } = inst {
                        body_slot_stores.insert(*slot);
                    }
                }
            }
        }

        let is_u16_slot = |slot: SlotId| -> bool {
            func.locals
                .iter()
                .any(|l| l.id == slot && l.ty == u16t)
        };

        // Case A: Unrotated `header -> Branch(iv < limit, then_bb, exit_bb)` with `latch -> Goto(header)`.
        if header != latch
            && matches!(func.blocks[pg_idx].term, Terminator::Goto(t) if t == header)
            && let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = func.blocks[hdr_idx].term
            && body.contains(&then_bb)
            && !body.contains(&else_bb)
            && matches!(func.blocks[latch_idx].term, Terminator::Goto(t) if t == header)
        {
            let hdr_insts = &func.blocks[hdr_idx].insts;
            let hdr_pure = hdr_insts.iter().all(|inst| {
                matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::LoadLocal { .. }
                        | IrInst::SliceLen { .. }
                        | IrInst::Cast { .. }
                        | IrInst::BinOp {
                            op: IrBinOp::Lt,
                            ..
                        }
                )
            });
            if !hdr_pure {
                continue;
            }
            let hdr_defs: HashSet<ValueId> =
                hdr_insts.iter().filter_map(|i| i.dst()).collect();
            let hdr_used_outside = func.blocks.iter().any(|bb| {
                bb.id != header
                    && (bb.insts.iter().any(|inst| {
                        let mut hit = false;
                        inst.for_each_use(|v| {
                            if hdr_defs.contains(&v) {
                                hit = true;
                            }
                        });
                        hit
                    }) || matches!(
                        bb.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if hdr_defs.contains(&v)
                    ))
            });
            if hdr_used_outside {
                continue;
            }
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op: IrBinOp::Lt,
                ty,
                lhs,
                rhs,
                ..
            }) = hdr_insts.last()
            else {
                continue;
            };
            if *cmp_dst != cond || *ty != u16t {
                continue;
            }
            let mut hdr_by_dst: HashMap<ValueId, IrInst> = HashMap::new();
            for inst in hdr_insts {
                if let Some(d) = inst.dst() {
                    hdr_by_dst.insert(d, inst.clone());
                }
            }
            let Some(IrInst::LoadLocal { slot: iv_slot, .. }) = hdr_by_dst.get(lhs) else {
                continue;
            };
            let iv_slot = *iv_slot;
            if ((iv_slot as usize) < escaped.len() && escaped[iv_slot as usize])
                || !is_u16_slot(iv_slot)
                || slot_live_out_at_any_exit(func, &cfg, &body, iv_slot)
            {
                continue;
            }
            // Any other start counts `limit -| start` times: the saturating difference is zero
            // exactly when `start >= limit` would skip the loop.
            let starts_at_zero =
                find_loop_iv_init(func, &cfg, pre_or_guard_id, iv_slot, &consts) == Some(0);

            // Check `limit` (`rhs`) can be materialized in `pre_or_guard_id`.
            fn can_inv_hdr(
                v: ValueId,
                header: BlockId,
                pre_id: BlockId,
                iv_slot: SlotId,
                cfg: &Cfg,
                def_bb: &HashMap<ValueId, BlockId>,
                hdr_by_dst: &HashMap<ValueId, IrInst>,
                escaped: &[bool],
                body_slot_stores: &HashSet<SlotId>,
            ) -> bool {
                if def_bb.get(&v).copied() != Some(header) {
                    return def_bb
                        .get(&v)
                        .is_some_and(|db| cfg.dominates(*db, pre_id));
                }
                match hdr_by_dst.get(&v) {
                    Some(IrInst::ConstInt { .. } | IrInst::ConstBool { .. }) => true,
                    Some(IrInst::LoadLocal { slot, .. }) => {
                        *slot != iv_slot
                            && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                            && !body_slot_stores.contains(slot)
                    }
                    Some(IrInst::SliceLen { slice, .. }) => can_inv_hdr(
                        *slice,
                        header,
                        pre_id,
                        iv_slot,
                        cfg,
                        def_bb,
                        hdr_by_dst,
                        escaped,
                        body_slot_stores,
                    ),
                    Some(IrInst::Cast { val, .. }) => can_inv_hdr(
                        *val,
                        header,
                        pre_id,
                        iv_slot,
                        cfg,
                        def_bb,
                        hdr_by_dst,
                        escaped,
                        body_slot_stores,
                    ),
                    _ => false,
                }
            }
            if !can_inv_hdr(
                *rhs,
                header,
                pre_or_guard_id,
                iv_slot,
                &cfg,
                &def_bb,
                &hdr_by_dst,
                &escaped,
                &body_slot_stores,
            ) {
                continue;
            }

            // Verify `iv_slot` has only 1 store in `body` (at `latch`: `iv = iv + 1`) and 2 loads total.
            let mut iv_loads_body = 0usize;
            let mut latch_add_info: Option<(usize, usize, ValueId, ValueId, ValueId)> = None;
            let mut bad_iv = false;
            for &bid in &body {
                let bi = bb_idx_map[&bid];
                let mut local_loads: HashMap<ValueId, usize> = HashMap::new();
                let mut add1s: HashMap<ValueId, (usize, ValueId, ValueId)> = HashMap::new();
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                            iv_loads_body += 1;
                            local_loads.insert(*dst, ii);
                        }
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Add,
                            ty,
                            lhs: al,
                            rhs: ar,
                            ..
                        } if *ty == u16t => {
                            if local_loads.contains_key(al) && consts.get(ar) == Some(&1) {
                                add1s.insert(*dst, (ii, *al, *ar));
                            } else if local_loads.contains_key(ar) && consts.get(al) == Some(&1) {
                                add1s.insert(*dst, (ii, *ar, *al));
                            }
                        }
                        IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => {
                            if bid != latch || latch_add_info.is_some() {
                                bad_iv = true;
                                break;
                            }
                            if let Some(&(add_ii, l_v, one_v)) = add1s.get(val)
                                && val_uses.get(val).copied() == Some(1)
                                && val_uses.get(&l_v).copied() == Some(1)
                            {
                                latch_add_info = Some((ii, add_ii, *val, l_v, one_v));
                            } else {
                                bad_iv = true;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                if bad_iv {
                    break;
                }
            }
            let Some((latch_store_ii, latch_add_ii, latch_new_v, l_v, one_v)) = latch_add_info
            else {
                continue;
            };
            if bad_iv || iv_loads_body != 2 || val_uses.get(lhs).copied() != Some(1) {
                continue;
            }

            let mut next_val = func.next_val;
            let mut alloc_val = || {
                let v = next_val;
                next_val += 1;
                v
            };
            let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
            let mut pre_extra: Vec<IrInst> = Vec::new();
            fn emit_hdr_val(
                v: ValueId,
                header: BlockId,
                def_bb: &HashMap<ValueId, BlockId>,
                hdr_by_dst: &HashMap<ValueId, IrInst>,
                val_map: &mut HashMap<ValueId, ValueId>,
                out: &mut Vec<IrInst>,
                alloc_val: &mut dyn FnMut() -> ValueId,
            ) -> ValueId {
                if let Some(&m) = val_map.get(&v) {
                    return m;
                }
                if def_bb.get(&v).copied() != Some(header) {
                    return v;
                }
                let inst = hdr_by_dst[&v].clone();
                let mut deps = Vec::new();
                inst.for_each_use(|u| deps.push(u));
                for u in deps {
                    let mu = emit_hdr_val(u, header, def_bb, hdr_by_dst, val_map, out, alloc_val);
                    val_map.insert(u, mu);
                }
                let cloned = clone_pure_inst_remapped(&inst, val_map, alloc_val);
                let d = cloned.dst().unwrap();
                out.push(cloned);
                d
            }
            let pre_limit_v = emit_hdr_val(
                *rhs,
                header,
                &def_bb,
                &hdr_by_dst,
                &mut val_map,
                &mut pre_extra,
                &mut alloc_val,
            );
            let pre_count_v = if starts_at_zero {
                pre_limit_v
            } else {
                let start = alloc_val();
                let count = alloc_val();
                pre_extra.push(IrInst::LoadLocal {
                    dst: start,
                    slot: iv_slot,
                    ty: u16t.clone(),
                });
                pre_extra.push(IrInst::BinOp {
                    dst: count,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Saturating,
                    ty: u16t.clone(),
                    lhs: pre_limit_v,
                    rhs: start,
                    site_id: 0,
                });
                count
            };
            // Replace trailing `iv_slot = 0` store in preheader if nothing after it reads `iv_slot`.
            let pre_insts = &mut func.blocks[pg_idx].insts;
            if starts_at_zero
                && let Some(pos) = pre_insts.iter().rposition(
                    |i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot),
                )
                && !pre_insts[pos + 1..]
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
            {
                pre_insts.remove(pos);
            }
            pre_insts.extend(pre_extra);
            // A nonzero start is read from `iv_slot` above, so the count gets a slot of its own
            // whose only other reads are the entry guard and the latch.
            let cnt_slot = if starts_at_zero {
                iv_slot
            } else {
                let id = func.locals.len() as SlotId;
                func.locals.push(LocalSlot {
                    id,
                    name: format!("__cd_{id}"),
                    ty: u16t.clone(),
                    mutable: true,
                });
                id
            };
            let pre_insts = &mut func.blocks[pg_idx].insts;
            pre_insts.push(IrInst::StoreLocal {
                slot: cnt_slot,
                val: pre_count_v,
                ty: u16t.clone(),
            });

            let h_cur = alloc_val();
            let h_zero = alloc_val();
            let h_nz = alloc_val();
            func.blocks[hdr_idx].insts = vec![
                IrInst::LoadLocal {
                    dst: h_cur,
                    slot: cnt_slot,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: h_zero,
                    ty: u16t.clone(),
                    val: 0,
                },
                IrInst::BinOp {
                    dst: h_nz,
                    op: IrBinOp::Ne,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: h_cur,
                    rhs: h_zero,
                    site_id: 0,
                },
            ];
            func.blocks[hdr_idx].term = Terminator::Branch {
                cond: h_nz,
                then_bb,
                else_bb,
            };
            if let IrInst::BinOp { op, lhs: al, rhs: ar, .. } = &mut func.blocks[latch_idx].insts[latch_add_ii] {
                *op = IrBinOp::Sub;
                *al = l_v;
                *ar = one_v;
            }
            // Rotate: the latch tests the decremented count itself and the header only guards
            // entry, which is the shape `narrow_constant_countdowns` and `djnz` lowering expect.
            // The counter update moves to the end of the latch; nothing else reads `iv_slot`.
            let latch_insts = &mut func.blocks[latch_idx].insts;
            let latch_load_ii = latch_insts
                .iter()
                .position(|i| matches!(i, IrInst::LoadLocal { dst, .. } if *dst == l_v))
                .expect("latch counter load");
            let mut moved: Vec<IrInst> = Vec::new();
            let mut idxs = [latch_load_ii, latch_add_ii, latch_store_ii];
            idxs.sort_unstable();
            for &i in idxs.iter().rev() {
                moved.push(latch_insts.remove(i));
            }
            moved.reverse();
            for inst in &mut moved {
                if let IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } = inst {
                    *slot = cnt_slot;
                }
            }
            latch_insts.extend(moved);
            let l_zero = alloc_val();
            let l_nz = alloc_val();
            latch_insts.push(IrInst::ConstInt {
                dst: l_zero,
                ty: u16t.clone(),
                val: 0,
            });
            latch_insts.push(IrInst::BinOp {
                dst: l_nz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: latch_new_v,
                rhs: l_zero,
                site_id: 0,
            });
            func.blocks[latch_idx].term = Terminator::Branch {
                cond: l_nz,
                then_bb,
                else_bb,
            };
            func.next_val = next_val;
            any_changed = true;
            continue;
        }

        // Case B: Rotated `latch -> Branch(iv < limit, header, else_bb)` with guard/preheader `pg_idx`.
        if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[latch_idx].term
            && then_bb == header
            && !body.contains(&else_bb)
        {
            let latch_insts = &func.blocks[latch_idx].insts;
            let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
            let mut add1_defs: HashMap<ValueId, SlotId> = HashMap::new();
            let mut cmp_info: Option<(SlotId, ValueId)> = None;
            for inst in latch_insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        local_loads.insert(*dst, *slot);
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *ty == u16t => {
                        if let Some(&s) = local_loads.get(lhs)
                            && consts.get(rhs) == Some(&1)
                        {
                            add1_defs.insert(*dst, s);
                        } else if let Some(&s) = local_loads.get(rhs)
                            && consts.get(lhs) == Some(&1)
                        {
                            add1_defs.insert(*dst, s);
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Lt,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *dst == cond && *ty == u16t => {
                        if let Some(&s) = local_loads.get(lhs) {
                            cmp_info = Some((s, *rhs));
                        }
                    }
                    _ => {}
                }
            }
            let Some((iv_slot, bound_val)) = cmp_info else {
                continue;
            };
            if ((iv_slot as usize) < escaped.len() && escaped[iv_slot as usize])
                || !is_u16_slot(iv_slot)
                || slot_live_out_at_any_exit(func, &cfg, &body, iv_slot)
            {
                continue;
            }
            // Verify single store and 2 loads of `iv_slot` in `body`, all in `latch`.
            let mut store_pos: Option<usize> = None;
            let mut other_loads: Vec<ValueId> = Vec::new();
            let mut bad_iv = false;
            for &bid in &body {
                let bi = bb_idx_map[&bid];
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => {
                            if bid != latch || store_pos.is_some() || add1_defs.get(val) != Some(&iv_slot) {
                                bad_iv = true;
                                break;
                            }
                            store_pos = Some(ii);
                        }
                        IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                            if bid != latch {
                                bad_iv = true;
                                break;
                            }
                            other_loads.push(*dst);
                        }
                        _ => {}
                    }
                }
                if bad_iv {
                    break;
                }
            }
            let Some(latch_store_idx) = store_pos else {
                continue;
            };
            if bad_iv || other_loads.len() != 2 {
                continue;
            }
            let old_add_val = match &latch_insts[latch_store_idx] {
                IrInst::StoreLocal { val, .. } => *val,
                _ => unreachable!(),
            };
            let drop_vals: HashSet<ValueId> =
                [other_loads[0], old_add_val, other_loads[1], cond].into_iter().collect();
            let extra_use = func.blocks.iter().enumerate().any(|(bi, bb)| {
                bb.insts.iter().enumerate().any(|(ii, inst)| {
                    let is_self = bi == latch_idx
                        && (ii == latch_store_idx
                            || inst.dst().is_some_and(|d| drop_vals.contains(&d)));
                    if is_self {
                        return false;
                    }
                    let mut hit = false;
                    inst.for_each_use(|v| {
                        if drop_vals.contains(&v) {
                            hit = true;
                        }
                    });
                    hit
                }) || (bi != latch_idx
                    && matches!(
                        bb.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if drop_vals.contains(&v)
                    ))
            });
            if extra_use {
                continue;
            }

            // Identify `limit` kind: either constant `bound_c`, or unmodified non-escaped `end_slot`.
            let bound_const = consts.get(&bound_val).copied();
            let bound_slot = latch_insts.iter().rev().find_map(|inst| match inst {
                IrInst::LoadLocal { dst, slot, .. }
                    if *dst == bound_val
                        && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                        && !body_slot_stores.contains(slot) =>
                {
                    Some(*slot)
                }
                _ => None,
            });
            if bound_const.is_none() && bound_slot.is_none() {
                continue;
            }

            // Validate `pg_idx` is either `Goto(header)` with const `bound_c > 0`,
            // or a guard `Branch(iv < limit, header, else_bb)` whose limit matches `bound_const` / `bound_slot`.
            enum PgKind {
                UncondConst(i64),
                Guard {
                    init_bb_idx: usize,
                    cmp_inst_idx: usize,
                    cmp_lhs_load: ValueId,
                },
                GuardRange {
                    cmp_lhs_load: ValueId,
                    cmp_rhs_val: ValueId,
                },
            }
            let pg_kind = if matches!(func.blocks[pg_idx].term, Terminator::Goto(t) if t == header) {
                let Some(bc) = bound_const else {
                    continue;
                };
                let Some(start_c) = find_loop_iv_init(func, &cfg, pre_or_guard_id, iv_slot, &consts) else {
                    continue;
                };
                if start_c < 0 || bc <= start_c {
                    continue;
                }
                PgKind::UncondConst(bc - start_c)
            } else if let Terminator::Branch {
                cond: g_cond,
                then_bb: g_then,
                else_bb: g_else,
            } = func.blocks[pg_idx].term
                && g_then == header
                && g_else == else_bb
                && val_uses.get(&g_cond).copied() == Some(1)
            {
                let mut init_bb_opt: Option<usize> = None;
                let mut g_loads: HashMap<ValueId, SlotId> = HashMap::new();
                for inst in &func.blocks[pg_idx].insts {
                    if let IrInst::LoadLocal { dst, slot, .. } = inst {
                        g_loads.insert(*dst, *slot);
                    }
                    if let IrInst::StoreLocal { slot, val, .. } = inst
                        && *slot == iv_slot
                        && consts.get(val) == Some(&0)
                    {
                        init_bb_opt = Some(pg_idx);
                    }
                }
                if init_bb_opt.is_none() && cfg.preds(pre_or_guard_id).len() == 1 {
                    let pid = cfg.preds(pre_or_guard_id)[0];
                    if let Some(&pidx) = bb_idx_map.get(&pid)
                        && matches!(func.blocks[pidx].term, Terminator::Goto(t) if t == pre_or_guard_id)
                        && find_loop_iv_init(func, &cfg, pid, iv_slot, &consts) == Some(0)
                    {
                        init_bb_opt = Some(pidx);
                    }
                }
                let pg_insts = &func.blocks[pg_idx].insts;
                let Some(IrInst::BinOp {
                    dst: g_dst,
                    op: IrBinOp::Lt,
                    ty: g_ty,
                    lhs: g_lhs,
                    rhs: g_rhs,
                    ..
                }) = pg_insts.last()
                else {
                    continue;
                };
                if *g_dst != g_cond || *g_ty != u16t || g_loads.get(g_lhs) != Some(&iv_slot) {
                    continue;
                }
                let limit_matches = match (bound_const, bound_slot) {
                    (Some(bc), _) => consts.get(g_rhs) == Some(&bc),
                    (None, Some(es)) => g_loads.get(g_rhs) == Some(&es),
                    _ => false,
                };
                if !limit_matches || val_uses.get(g_lhs).copied() != Some(1) {
                    continue;
                }
                if let Some(init_bb_idx) = init_bb_opt {
                    PgKind::Guard {
                        init_bb_idx,
                        cmp_inst_idx: pg_insts.len() - 1,
                        cmp_lhs_load: *g_lhs,
                    }
                } else {
                    // Runtime or non-zero loop-invariant `start`: keep the `start < limit`
                    // guard intact and initialize `iv_slot = limit -% start` (guaranteed >= 1
                    // on the taken edge; `iv_slot` is dead on `else_bb`).
                    PgKind::GuardRange {
                        cmp_lhs_load: *g_lhs,
                        cmp_rhs_val: *g_rhs,
                    }
                }
            } else {
                continue;
            };

            let mut next_val = func.next_val;
            let mut alloc_val = || {
                let v = next_val;
                next_val += 1;
                v
            };

            // For `GuardRange`, use a dedicated countdown slot so `iv_slot`'s pre-loop
            // initialization and guard load do not prevent `narrow_constant_countdowns`
            // from narrowing `trip = end -% start` to `u8` (#125).
            let cd_slot = if matches!(pg_kind, PgKind::GuardRange { .. }) {
                let s = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
                func.locals.push(LocalSlot {
                    id: s,
                    name: format!("__cd_{s}"),
                    ty: u16t.clone(),
                    mutable: true,
                });
                s
            } else {
                iv_slot
            };
            match pg_kind {
                PgKind::UncondConst(bc) => {
                    let pre_insts = &mut func.blocks[pg_idx].insts;
                    if let Some(pos) = pre_insts.iter().rposition(
                        |i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot),
                    ) && !pre_insts[pos + 1..]
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                    {
                        pre_insts.remove(pos);
                    }
                    let cv = alloc_val();
                    pre_insts.push(IrInst::ConstInt {
                        dst: cv,
                        ty: u16t.clone(),
                        val: bc,
                    });
                    pre_insts.push(IrInst::StoreLocal {
                        slot: iv_slot,
                        val: cv,
                        ty: u16t.clone(),
                    });
                }
                PgKind::Guard {
                    init_bb_idx,
                    cmp_inst_idx,
                    cmp_lhs_load,
                } => {
                    let init_insts = &mut func.blocks[init_bb_idx].insts;
                    if let Some(pos) = init_insts.iter().rposition(
                        |i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot),
                    ) && !init_insts[pos + 1..]
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                    {
                        init_insts.remove(pos);
                    }
                    let g_limit_v = if let Some(bc) = bound_const {
                        let cv = alloc_val();
                        func.blocks[init_bb_idx].insts.push(IrInst::ConstInt {
                            dst: cv,
                            ty: u16t.clone(),
                            val: bc,
                        });
                        cv
                    } else {
                        let lv = alloc_val();
                        func.blocks[init_bb_idx].insts.push(IrInst::LoadLocal {
                            dst: lv,
                            slot: bound_slot.unwrap(),
                            ty: u16t.clone(),
                        });
                        lv
                    };
                    func.blocks[init_bb_idx].insts.push(IrInst::StoreLocal {
                        slot: iv_slot,
                        val: g_limit_v,
                        ty: u16t.clone(),
                    });
                    // Replace `pg_idx`'s `iv < limit` with `iv != 0`.
                    let g_cur = alloc_val();
                    let g_zero = alloc_val();
                    let g_nz = alloc_val();
                    let pg_insts = &mut func.blocks[pg_idx].insts;
                    pg_insts.truncate(cmp_inst_idx);
                    pg_insts.retain(|i| i.dst() != Some(cmp_lhs_load));
                    pg_insts.extend([
                        IrInst::LoadLocal {
                            dst: g_cur,
                            slot: iv_slot,
                            ty: u16t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: g_zero,
                            ty: u16t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: g_nz,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: g_cur,
                            rhs: g_zero,
                            site_id: 0,
                        },
                    ]);
                    func.blocks[pg_idx].term = Terminator::Branch {
                        cond: g_nz,
                        then_bb: header,
                        else_bb,
                    };
                }
                PgKind::GuardRange {
                    cmp_lhs_load,
                    cmp_rhs_val,
                } => {
                    let trip = alloc_val();
                    func.blocks[pg_idx].insts.extend([
                        IrInst::BinOp {
                            dst: trip,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: cmp_rhs_val,
                            rhs: cmp_lhs_load,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: cd_slot,
                            val: trip,
                            ty: u16t.clone(),
                        },
                    ]);
                }
            }

            func.blocks[latch_idx].insts.retain(|inst| {
                !matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                    && !inst.dst().is_some_and(|d| drop_vals.contains(&d))
            });
            let c_load = alloc_val();
            let c_1 = alloc_val();
            let c_dec = alloc_val();
            let c_0 = alloc_val();
            let c_nz = alloc_val();
            func.blocks[latch_idx].insts.extend([
                IrInst::LoadLocal {
                    dst: c_load,
                    slot: cd_slot,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: c_1,
                    ty: u16t.clone(),
                    val: 1,
                },
                IrInst::BinOp {
                    dst: c_dec,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: c_load,
                    rhs: c_1,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    slot: cd_slot,
                    val: c_dec,
                    ty: u16t.clone(),
                },
                IrInst::ConstInt {
                    dst: c_0,
                    ty: u16t.clone(),
                    val: 0,
                },
                IrInst::BinOp {
                    dst: c_nz,
                    op: IrBinOp::Ne,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: c_dec,
                    rhs: c_0,
                    site_id: 0,
                },
            ]);
            func.blocks[latch_idx].term = Terminator::Branch {
                cond: c_nz,
                then_bb,
                else_bb,
            };
            func.next_val = next_val;
            any_changed = true;
        }
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Narrows a live count-up `u16` induction variable in an already-rotated, innermost,
/// call-free loop (`for i in start..limit` where `i` is still used in the loop body) when
/// `limit` is proven `<= 256` (#125).
///
/// The pre-guard already ensures `start < limit`, so we initialize a `u8` countdown
/// `rem = (limit -% start) as u8` (encoding 256 as `0u8`) alongside a narrowed `u8` index
/// `iv8 = start as u8`, and the latch emits `iv8 += 1u8; rem -= 1u8; if rem != 0u8 goto header`,
/// allowing Z80 codegen to keep `rem` in `B` (`djnz`) and `iv8` in `C` (`inc c`).
pub fn narrow_live_u8_ranged_u16_ivs(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let all_nat_loops = cfg.natural_loops();
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in all_nat_loops {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        // Restrict to innermost, call-free loops so `rem` and `iv8` stay in registers (`B`/`C`)
        // rather than increasing spill/save pressure across calls or nested loops.
        let has_inner_loop = all_nat_loops
            .iter()
            .any(|nl| nl.header != header && body.contains(&nl.header));
        let has_call = body.iter().filter_map(|bid| bb_idx_map.get(bid)).any(|&bi| {
            func.blocks[bi]
                .insts
                .iter()
                .any(|inst| matches!(inst, IrInst::Call { .. } | IrInst::ExternCall { .. }))
        });
        if has_inner_loop || has_call {
            continue;
        }

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pg_id = outside_preds[0];
        let (Some(&latch_idx), Some(&pg_idx)) = (bb_idx_map.get(&latch), bb_idx_map.get(&pg_id))
        else {
            continue;
        };

        // Rotated latch must terminate in `if iv < lim goto header else else_bb`.
        let Terminator::Branch {
            cond: l_cond,
            then_bb,
            else_bb,
        } = func.blocks[latch_idx].term
        else {
            continue;
        };
        if then_bb != header || body.contains(&else_bb) {
            continue;
        }

        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut defs: HashMap<ValueId, IrInst> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    defs.insert(d, inst.clone());
                    def_bb.insert(d, bb.id);
                }
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_insert(0) += 1;
            }
        }

        let Some(IrInst::BinOp {
            op: IrBinOp::Lt,
            ty: l_ty,
            lhs: l_lhs,
            rhs: l_rhs,
            ..
        }) = defs.get(&l_cond)
        else {
            continue;
        };
        if *l_ty != u16t || def_bb.get(&l_cond) != Some(&latch) {
            continue;
        }
        let (_, lim_hi) = prove_u16_val_range(func, *l_rhs, &defs, &consts, 0);
        if lim_hi > 256 {
            continue;
        }

        // Identify the `u16` induction variable `iv_slot` incremented by `+ 1` in `latch`.
        let latch_insts = &func.blocks[latch_idx].insts;
        let Some((iv_slot, latch_store_ii, latch_add_val, latch_inc_load, latch_cmp_load_ii)) =
            (|| {
                let (iv_slot, cmp_load_ii) = match defs.get(l_lhs) {
                    Some(IrInst::LoadLocal { slot, .. }) => {
                        let ii = latch_insts.iter().position(|i| i.dst() == Some(*l_lhs))?;
                        (*slot, Some(ii))
                    }
                    _ => {
                        let store_ii = latch_insts.iter().rposition(|i| {
                            matches!(i, IrInst::StoreLocal { val, .. } if val == l_lhs)
                        })?;
                        let IrInst::StoreLocal { slot, .. } = latch_insts[store_ii] else {
                            return None;
                        };
                        (slot, None)
                    }
                };
                let store_ii = latch_insts.iter().rposition(|i| {
                    matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                })?;
                if let Some(cl_ii) = cmp_load_ii
                    && cl_ii < store_ii
                {
                    return None;
                }
                let IrInst::StoreLocal { val: add_val, .. } = latch_insts[store_ii] else {
                    return None;
                };
                let IrInst::BinOp {
                    op: IrBinOp::Add,
                    ty,
                    lhs,
                    rhs,
                    ..
                } = defs.get(&add_val)?
                else {
                    return None;
                };
                if *ty != u16t || def_bb.get(&add_val) != Some(&latch) {
                    return None;
                }
                let inc_load = if consts.get(rhs) == Some(&1) {
                    *lhs
                } else if consts.get(lhs) == Some(&1) {
                    *rhs
                } else {
                    return None;
                };
                if !matches!(defs.get(&inc_load), Some(IrInst::LoadLocal { slot, .. }) if *slot == iv_slot)
                {
                    return None;
                }
                Some((iv_slot, store_ii, add_val, inc_load, cmp_load_ii))
            })()
        else {
            continue;
        };

        let escaped = func.escaped_locals();
        if ((iv_slot as usize) < escaped.len() && escaped[iv_slot as usize])
            || !func.locals.iter().any(|l| l.id == iv_slot && l.ty == u16t)
            || slot_live_out_at_any_exit(func, &cfg, &body, iv_slot)
        {
            continue;
        }

        // `iv_slot` must not be stored anywhere else in `body`, and `add_val` must only feed
        // the latch store (and optionally `l_lhs`).
        let mut stores_in_body = 0usize;
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for inst in &func.blocks[bi].insts {
                    if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot) {
                        stores_in_body += 1;
                    }
                }
            }
        }
        if stores_in_body != 1 {
            continue;
        }
        let add_allowed_uses = if latch_cmp_load_ii.is_none() { 2 } else { 1 };
        if val_uses.get(&latch_add_val).copied().unwrap_or(0) > add_allowed_uses {
            continue;
        }

        // Verify `l_rhs` is loop-invariant.
        let lim_const = consts.get(l_rhs).copied();
        let lim_slot = match defs.get(l_rhs) {
            Some(IrInst::LoadLocal { slot, .. }) => Some(*slot),
            _ => None,
        };
        let lim_invariant = if lim_const.is_some() {
            true
        } else if let Some(ls) = lim_slot {
            ((ls as usize) >= escaped.len() || !escaped[ls as usize])
                && !body.iter().filter_map(|b| bb_idx_map.get(b)).any(|&bi| {
                    func.blocks[bi]
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == ls))
                })
        } else {
            def_bb.get(l_rhs).is_some_and(|b| !body.contains(b))
        };
        if !lim_invariant {
            continue;
        }

        // Match pre-guard `pg_id`: either `Branch(start < lim, header, else_bb)` or constant
        // `Goto(header)` with `0 <= start_c < end_c <= 256`.
        enum PgInit {
            Guarded { start_v: ValueId, end_v: ValueId },
            Const { start_c: i64, end_c: i64 },
        }
        let pg_init = match func.blocks[pg_idx].term {
            Terminator::Branch {
                cond: pg_cond,
                then_bb: pg_then,
                else_bb: pg_else,
            } if pg_then == header && pg_else == else_bb => {
                let Some(IrInst::BinOp {
                    op: IrBinOp::Lt,
                    ty: pg_ty,
                    lhs: pg_lhs,
                    rhs: pg_rhs,
                    ..
                }) = defs.get(&pg_cond)
                else {
                    continue;
                };
                if *pg_ty != u16t || def_bb.get(&pg_cond) != Some(&pg_id) {
                    continue;
                }
                let lhs_ok = matches!(
                    defs.get(pg_lhs),
                    Some(IrInst::LoadLocal { slot, .. }) if *slot == iv_slot
                ) || func.blocks[pg_idx].insts.iter().any(|i| {
                    matches!(i, IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot && val == pg_lhs)
                });
                let rhs_ok = if let Some(lc) = lim_const {
                    consts.get(pg_rhs) == Some(&lc)
                } else if let Some(ls) = lim_slot {
                    matches!(defs.get(pg_rhs), Some(IrInst::LoadLocal { slot, .. }) if *slot == ls)
                } else {
                    pg_rhs == l_rhs
                };
                if !lhs_ok || !rhs_ok {
                    continue;
                }
                PgInit::Guarded {
                    start_v: *pg_lhs,
                    end_v: *pg_rhs,
                }
            }
            Terminator::Goto(t) if t == header => {
                let Some(end_c) = lim_const else {
                    continue;
                };
                let Some(start_v) = func.blocks[pg_idx].insts.iter().rev().find_map(|i| {
                    if let IrInst::StoreLocal { slot, val, .. } = i
                        && *slot == iv_slot
                    {
                        Some(*val)
                    } else {
                        None
                    }
                }) else {
                    continue;
                };
                let Some(&start_c) = consts.get(&start_v) else {
                    continue;
                };
                if !(0 <= start_c && start_c < end_c && end_c <= 256) {
                    continue;
                }
                PgInit::Const { start_c, end_c }
            }
            _ => continue,
        };

        // Allocate `rem_slot: u8` and `iv8_slot: u8`.
        let next_slot = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
        let rem_slot = next_slot;
        let iv8_slot = next_slot + 1;
        func.locals.push(LocalSlot {
            id: rem_slot,
            name: format!("__rem8_{rem_slot}"),
            ty: u8t.clone(),
            mutable: true,
        });
        func.locals.push(LocalSlot {
            id: iv8_slot,
            name: format!("__iv8_{iv8_slot}"),
            ty: u8t.clone(),
            mutable: true,
        });
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };

        // Initialize `rem_slot` and `iv8_slot` at the end of `pg_id`.
        match pg_init {
            PgInit::Guarded { start_v, end_v } => {
                let v_rem16 = alloc_val();
                let v_rem8 = alloc_val();
                let v_iv8 = alloc_val();
                func.blocks[pg_idx].insts.extend([
                    IrInst::BinOp {
                        dst: v_rem16,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: end_v,
                        rhs: start_v,
                        site_id: 0,
                    },
                    IrInst::Cast {
                        dst: v_rem8,
                        val: v_rem16,
                        from_ty: u16t.clone(),
                        to_ty: u8t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: rem_slot,
                        val: v_rem8,
                        ty: u8t.clone(),
                    },
                    IrInst::Cast {
                        dst: v_iv8,
                        val: start_v,
                        from_ty: u16t.clone(),
                        to_ty: u8t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: iv8_slot,
                        val: v_iv8,
                        ty: u8t.clone(),
                    },
                ]);
            }
            PgInit::Const { start_c, end_c } => {
                let v_rem8 = alloc_val();
                let v_iv8 = alloc_val();
                func.blocks[pg_idx].insts.extend([
                    IrInst::ConstInt {
                        dst: v_rem8,
                        ty: u8t.clone(),
                        val: (end_c - start_c) & 0xff,
                    },
                    IrInst::StoreLocal {
                        slot: rem_slot,
                        val: v_rem8,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: v_iv8,
                        ty: u8t.clone(),
                        val: start_c & 0xff,
                    },
                    IrInst::StoreLocal {
                        slot: iv8_slot,
                        val: v_iv8,
                        ty: u8t.clone(),
                    },
                ]);
            }
        }

        // Rewrite body loads of `iv_slot` to `LoadLocal(iv8_slot) as u16`, and drop the
        // old `u16` increment store and latch compare.
        let drop_inc_load = val_uses.get(&latch_inc_load).copied().unwrap_or(0) <= 1;
        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            let mut new_insts = Vec::with_capacity(func.blocks[bi].insts.len() + 8);
            for (ii, inst) in func.blocks[bi].insts.drain(..).enumerate() {
                if bid == latch
                    && (ii == latch_store_ii
                        || latch_cmp_load_ii == Some(ii)
                        || inst.dst() == Some(l_cond)
                        || inst.dst() == Some(latch_add_val)
                        || (drop_inc_load && inst.dst() == Some(latch_inc_load)))
                {
                    continue;
                }
                if let IrInst::LoadLocal { dst, slot, .. } = &inst
                    && *slot == iv_slot
                {
                    let tmp8 = alloc_val();
                    new_insts.push(IrInst::LoadLocal {
                        dst: tmp8,
                        slot: iv8_slot,
                        ty: u8t.clone(),
                    });
                    new_insts.push(IrInst::Cast {
                        dst: *dst,
                        val: tmp8,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                    });
                } else {
                    new_insts.push(inst);
                }
            }
            func.blocks[bi].insts = new_insts;
        }

        // Append `iv8 += 1u8; rem -= 1u8; if rem != 0u8 goto header else else_bb` to `latch`.
        let v_i8 = alloc_val();
        let v_1i = alloc_val();
        let v_i8_next = alloc_val();
        let v_r = alloc_val();
        let v_1r = alloc_val();
        let v_r_next = alloc_val();
        let v_0 = alloc_val();
        let v_nz = alloc_val();
        func.blocks[latch_idx].insts.extend([
            IrInst::LoadLocal {
                dst: v_i8,
                slot: iv8_slot,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: v_1i,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: v_i8_next,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: v_i8,
                rhs: v_1i,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: iv8_slot,
                val: v_i8_next,
                ty: u8t.clone(),
            },
            IrInst::LoadLocal {
                dst: v_r,
                slot: rem_slot,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: v_1r,
                ty: u8t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: v_r_next,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: v_r,
                rhs: v_1r,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: rem_slot,
                val: v_r_next,
                ty: u8t.clone(),
            },
            IrInst::ConstInt {
                dst: v_0,
                ty: u8t.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: v_nz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: v_r_next,
                rhs: v_0,
                site_id: 0,
            },
        ]);
        func.blocks[latch_idx].term = Terminator::Branch {
            cond: v_nz,
            then_bb: header,
            else_bb,
        };
        func.next_val = next_val;
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}
