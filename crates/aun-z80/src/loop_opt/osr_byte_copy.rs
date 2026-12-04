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

