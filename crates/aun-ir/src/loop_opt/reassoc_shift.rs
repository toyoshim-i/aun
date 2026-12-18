use super::*;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Reassociates `(root + const_k) + var_idx` into `FieldAddr(root + var_idx, const_k)` (on
/// 16-bit pointer targets) or `(root + var_idx) +% const_k` (on 32/64-bit pointer targets, where
/// `FieldAddr` widens to pointer width and would corrupt `u16` arithmetic) when `root + const_k`
/// has no other uses and multiple offsets share `(root, var_idx)`.
pub fn reassociate_base_disp(func: &mut IrFunction) -> bool {
    reassociate_base_disp_with_ptr_size(func, 2)
}

pub fn reassociate_base_disp_with_ptr_size(func: &mut IrFunction, pointer_bytes: u16) -> bool {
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
                insert_before
                    .entry(first_ii)
                    .or_default()
                    .push(IrInst::BinOp {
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
                if pointer_bytes == 2 {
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
                } else if c.const_k == 0 {
                    if c.dst != p_val {
                        replace_inst.insert(
                            c.ii,
                            IrInst::Cast {
                                dst: c.dst,
                                val: p_val,
                                from_ty: u16t.clone(),
                                to_ty: u16t.clone(),
                            },
                        );
                    }
                } else {
                    let kv = next_val;
                    next_val += 1;
                    insert_before
                        .entry(c.ii)
                        .or_default()
                        .push(IrInst::ConstInt {
                            dst: kv,
                            val: c.const_k as i64,
                            ty: u16t.clone(),
                        });
                    replace_inst.insert(
                        c.ii,
                        IrInst::BinOp {
                            dst: c.dst,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: p_val,
                            rhs: kv,
                            site_id: 0,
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
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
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

/// Maximum value of an unsigned index type supported by affine index-offset hoisting.
fn unsigned_idx_max(ty: &IrType, pointer_bytes: u16) -> Option<u64> {
    match ty {
        IrType::Int(IntType::U8) => Some(u8::MAX as u64),
        IrType::Int(IntType::U16) => Some(u16::MAX as u64),
        IrType::Int(IntType::U32) if pointer_bytes >= 4 => Some(u32::MAX as u64),
        _ => None,
    }
}

fn unsigned_int_bits(it: IntType) -> Option<u32> {
    match it {
        IntType::U8 => Some(8),
        IntType::U16 => Some(16),
        IntType::U32 => Some(32),
        _ => None,
    }
}

/// Computes a conservative unsigned upper bound for `v` by tracing pure zero-extending casts,
/// masks, shifts, and wrapping adds (depth-bounded). Returns `None` if unbounded.
fn unsigned_upper_bound(
    v: ValueId,
    all_defs: &HashMap<ValueId, IrInst>,
    consts: &HashMap<ValueId, i64>,
    single_store_slot: &HashMap<SlotId, ValueId>,
    depth: u8,
) -> Option<u32> {
    if depth == 0 {
        return None;
    }
    if let Some(&c) = consts.get(&v) {
        return u32::try_from(c).ok();
    }
    match all_defs.get(&v)? {
        IrInst::ConstInt { val, ty, .. } => {
            let mask: u64 = match ty {
                IrType::Int(IntType::U8) => 0xFF,
                IrType::Int(IntType::U16) => 0xFFFF,
                IrType::Int(IntType::U32) => 0xFFFF_FFFF,
                _ => return None,
            };
            Some(((*val as u64) & mask) as u32)
        }
        IrInst::Cast {
            val,
            from_ty: IrType::Int(from_it),
            to_ty: IrType::Int(to_it),
            ..
        } => {
            let from_bits = unsigned_int_bits(*from_it)?;
            let to_bits = unsigned_int_bits(*to_it)?;
            if from_bits > to_bits {
                return None;
            }
            let from_max = ((1u64 << from_bits) - 1) as u32;
            let inner = unsigned_upper_bound(*val, all_defs, consts, single_store_slot, depth - 1);
            if from_bits < 32 {
                Some(inner.map_or(from_max, |b| b.min(from_max)))
            } else {
                inner
            }
        }
        IrInst::LoadLocal { slot, ty, .. } => {
            if let Some(&sv) = single_store_slot.get(slot)
                && let Some(b) =
                    unsigned_upper_bound(sv, all_defs, consts, single_store_slot, depth - 1)
            {
                return Some(b);
            }
            match ty {
                IrType::Int(IntType::U8) => Some(0xFF),
                IrType::Int(IntType::U16) => Some(0xFFFF),
                _ => None,
            }
        }
        IrInst::LoadPtr { ty, .. } => match ty {
            IrType::Int(IntType::U8) => Some(0xFF),
            IrType::Int(IntType::U16) => Some(0xFFFF),
            _ => None,
        },
        IrInst::BinOp {
            op: IrBinOp::BitAnd,
            ty: IrType::Int(it),
            lhs,
            rhs,
            ..
        } if unsigned_int_bits(*it).is_some() => {
            let lb = unsigned_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1);
            let rb = unsigned_upper_bound(*rhs, all_defs, consts, single_store_slot, depth - 1);
            match (lb, rb) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        IrInst::BinOp {
            op: IrBinOp::Shl,
            ty: IrType::Int(it),
            lhs,
            rhs,
            ..
        } => {
            let bits = unsigned_int_bits(*it)?;
            let k = consts.get(rhs).copied()?;
            if !(0..i64::from(bits)).contains(&k) {
                return None;
            }
            let lb = unsigned_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1)?;
            let shifted = (lb as u64).checked_shl(k as u32)?;
            let ty_max = (1u64 << bits) - 1;
            if shifted > ty_max {
                return None;
            }
            u32::try_from(shifted).ok()
        }
        IrInst::BinOp {
            op: IrBinOp::Shr,
            ty: IrType::Int(it),
            lhs,
            rhs,
            ..
        } => {
            let bits = unsigned_int_bits(*it)?;
            let k = consts.get(rhs).copied()?;
            if !(0..i64::from(bits)).contains(&k) {
                return None;
            }
            let ty_max = ((1u64 << bits) - 1) as u32;
            let lb = unsigned_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1)
                .unwrap_or(ty_max);
            Some(lb >> (k as u32))
        }
        IrInst::BinOp {
            op: IrBinOp::Add,
            ty: IrType::Int(it),
            lhs,
            rhs,
            ..
        } => {
            let bits = unsigned_int_bits(*it)?;
            let ty_max = (1u64 << bits) - 1;
            let lb = unsigned_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1)?;
            let rb = unsigned_upper_bound(*rhs, all_defs, consts, single_store_slot, depth - 1)?;
            let sum = (lb as u64) + (rb as u64);
            (sum <= ty_max).then_some(sum as u32)
        }
        _ => None,
    }
}

/// Returns `true` if no `StoreLocal` to `slot` in `body` can execute before `(bid, ii)` within
/// the same loop iteration (i.e., without crossing the back-edge into `header`).
fn load_is_before_body_stores(
    bid: BlockId,
    ii: usize,
    stores_in_body: &[(BlockId, usize)],
    header: BlockId,
    body: &BTreeSet<BlockId>,
    cfg: &Cfg,
) -> bool {
    for &(s_bid, s_ii) in stores_in_body {
        if s_bid == bid {
            if s_ii < ii {
                return false;
            }
            continue;
        }
        // Check if `bid` is reachable from `s_bid` within `body` without passing `header`.
        let mut stack = vec![s_bid];
        let mut visited: HashSet<BlockId> = HashSet::new();
        visited.insert(s_bid);
        while let Some(cur) = stack.pop() {
            for &succ in cfg.succs(cur) {
                if succ == header || !body.contains(&succ) {
                    continue;
                }
                if succ == bid {
                    return false;
                }
                if visited.insert(succ) {
                    stack.push(succ);
                }
            }
        }
    }
    true
}

/// Hoists loop-invariant unsigned base offsets out of `IndexAddr(base, inv_off +% var_idx, elem_size)`
/// into the loop preheader (`p0 = IndexAddr(base, inv_off, elem_size)`, rewriting the in-loop site
/// to `IndexAddr(p0, var_idx, elem_size)`) whenever `inv_off + var_idx` is proven not to wrap the
/// index type (#634, #643). This exposes `var_idx` directly to `reduce_loop_index_addrs_with_config`,
/// collapsing `(base, inv_off, k)` into a single stepped pointer per array.
pub fn hoist_loop_invariant_index_offsets(
    func: &mut IrFunction,
    is_release: bool,
    pointer_bytes: u16,
) -> bool {
    if !is_release || !matches!(pointer_bytes, 2 | 4) || func.blocks.is_empty() {
        return false;
    }
    let ptr_max: u64 = if pointer_bytes == 2 {
        u16::MAX as u64
    } else {
        u32::MAX as u64
    };

    let cfg = Cfg::build(func);
    let Some(entry_id) = cfg.entry_block() else {
        return false;
    };
    let bb_idx_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    let mut all_defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    let mut def_pos: HashMap<ValueId, (BlockId, usize)> = HashMap::new();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
    let escaped = collect_escaped_slots(func);
    let is_escaped = |s: SlotId| (s as usize) < escaped.len() && escaped[s as usize];

    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                all_defs.insert(d, inst.clone());
                def_block.insert(d, bb.id);
                def_pos.insert(d, (bb.id, ii));
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            if let IrInst::StoreLocal { slot, val, .. } = inst
                && !is_escaped(*slot)
            {
                slot_stores
                    .entry(*slot)
                    .or_default()
                    .push((bb.id, ii, *val));
            }
        }
    }
    let single_store_slot: HashMap<SlotId, ValueId> = slot_stores
        .iter()
        .filter_map(|(&s, vs)| {
            ((s as usize) >= func.param_count && vs.len() == 1).then_some((s, vs[0].2))
        })
        .collect();

    // Group natural loops by header.
    let mut by_header: HashMap<BlockId, BTreeSet<BlockId>> = HashMap::new();
    for nl in cfg.natural_loops() {
        by_header
            .entry(nl.header)
            .or_default()
            .extend(nl.body.iter().copied());
    }
    if by_header.is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut headers: Vec<BlockId> = by_header.keys().copied().collect();
    headers.sort_unstable();

    for header in headers {
        let body = &by_header[&header];
        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p) && cfg.is_reachable(*p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre_id = outside_preds[0];
        if pre_id == entry_id && !cfg.dominates(pre_id, header) {
            continue;
        }
        if !cfg.dominates(pre_id, header) {
            continue;
        }
        let Some(&pre_idx) = bb_idx_map.get(&pre_id) else {
            continue;
        };
        if pointer_bytes <= 2
            && !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header)
        {
            continue;
        }

        // Track per-slot stores inside `body` so we know which locals are loop-invariant and
        // which IV loads occur before the IV update in each iteration.
        let mut body_slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        for (&slot, stores) in &slot_stores {
            for &(s_bid, s_ii, s_val) in stores {
                if body.contains(&s_bid) {
                    body_slot_stores
                        .entry(slot)
                        .or_default()
                        .push((s_bid, s_ii, s_val));
                }
            }
        }
        let slot_written_in_body = |slot: SlotId| -> bool { body_slot_stores.contains_key(&slot) };

        // Collect upper bounds for bounded unsigned loop IV loads and `iv +% c` inside `body`,
        // plus which header slots have an `< rhs` guard and the unconditional straight-line entry
        // prefix of the loop body (for `IndexAddr.len`-based non-wrapping proofs).
        let mut iv_val_max: HashMap<ValueId, u32> = HashMap::new();
        let mut iv_load_slot: HashMap<ValueId, SlotId> = HashMap::new();
        let mut bounded_slots: HashMap<SlotId, u32> = HashMap::new();
        let mut lt_guarded_slots: HashSet<SlotId> = HashSet::new();
        let mut uncond_prefix_limit: HashMap<BlockId, usize> = HashMap::new();
        if let Some(&hdr_idx) = bb_idx_map.get(&header) {
            let hdr = &func.blocks[hdr_idx];
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = hdr.term
                && body.contains(&then_bb)
                && !body.contains(&else_bb)
            {
                let mut hdr_loads: HashMap<ValueId, SlotId> = HashMap::new();
                for inst in &hdr.insts {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if !is_escaped(*slot) => {
                            hdr_loads.insert(*dst, *slot);
                        }
                        IrInst::BinOp {
                            dst,
                            op: op @ (IrBinOp::Lt | IrBinOp::Le),
                            ty,
                            lhs,
                            rhs,
                            ..
                        } if *dst == cond && unsigned_idx_max(ty, pointer_bytes).is_some() => {
                            if let Some(&slot) = hdr_loads.get(lhs) {
                                if *op == IrBinOp::Lt {
                                    lt_guarded_slots.insert(slot);
                                }
                                if let Some(&bound) = consts.get(rhs)
                                    && bound >= 0
                                {
                                    let max_in_body = if *op == IrBinOp::Lt {
                                        if bound == 0 {
                                            continue;
                                        }
                                        bound - 1
                                    } else {
                                        bound
                                    };
                                    if let Ok(b32) = u32::try_from(max_in_body) {
                                        bounded_slots.insert(slot, b32);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // Walk the unconditional straight-line chain starting at `then_bb` (no branches,
                // calls, inline asm, or asserts before an instruction).
                let mut cur = then_bb;
                let mut seen: HashSet<BlockId> = HashSet::new();
                while seen.insert(cur) && body.contains(&cur) {
                    let Some(&ci) = bb_idx_map.get(&cur) else {
                        break;
                    };
                    let bb = &func.blocks[ci];
                    let first_barrier = bb
                        .insts
                        .iter()
                        .position(|i| {
                            matches!(
                                i,
                                IrInst::Call { .. }
                                    | IrInst::ExternCall { .. }
                                    | IrInst::CallIndirect { .. }
                                    | IrInst::InlineAsm { .. }
                                    | IrInst::Assert { .. }
                            )
                        })
                        .unwrap_or(bb.insts.len());
                    uncond_prefix_limit.insert(cur, first_barrier);
                    if first_barrier < bb.insts.len() {
                        break;
                    }
                    if let Terminator::Goto(next) = bb.term
                        && next != header
                    {
                        cur = next;
                    } else {
                        break;
                    }
                }
            }
        }

        // Identify single-store `+1` IVs starting at 0 in `pre_id` for runtime-bounded loops.
        let mut zero_init_slots: HashSet<SlotId> = HashSet::new();
        let mut unit_step_slots: HashSet<SlotId> = HashSet::new();
        for (&slot, stores) in &body_slot_stores {
            let store_locs: Vec<(BlockId, usize)> =
                stores.iter().map(|&(b, i, _)| (b, i)).collect();
            if super::iv_reduce::find_loop_iv_init(func, &cfg, pre_id, slot, &consts) == Some(0) {
                zero_init_slots.insert(slot);
            }
            if stores.len() == 1 {
                let (s_bid, s_ii, s_val) = stores[0];
                if let Some(IrInst::BinOp {
                    op: IrBinOp::Add,
                    ty,
                    lhs,
                    rhs,
                    ..
                }) = all_defs.get(&s_val)
                    && unsigned_idx_max(ty, pointer_bytes).is_some()
                {
                    let step_src = if consts.get(rhs) == Some(&1) {
                        Some(*lhs)
                    } else if consts.get(lhs) == Some(&1) {
                        Some(*rhs)
                    } else {
                        None
                    };
                    if let Some(src) = step_src
                        && let Some(IrInst::LoadLocal { slot: lslot, .. }) = all_defs.get(&src)
                        && *lslot == slot
                        && let Some(&(l_bid, l_ii)) = def_pos.get(&src)
                        && (l_bid != s_bid || l_ii < s_ii)
                        && load_is_before_body_stores(l_bid, l_ii, &store_locs, header, body, &cfg)
                    {
                        unit_step_slots.insert(slot);
                    }
                }
            }
        }

        for &bid in body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if let IrInst::LoadLocal { dst, slot, ty, .. } = inst
                    && unsigned_idx_max(ty, pointer_bytes).is_some()
                    && !is_escaped(*slot)
                {
                    let before_store = body_slot_stores.get(slot).is_none_or(|stores| {
                        let locs: Vec<(BlockId, usize)> =
                            stores.iter().map(|&(b, i, _)| (b, i)).collect();
                        load_is_before_body_stores(bid, ii, &locs, header, body, &cfg)
                    });
                    if before_store {
                        if bounded_slots.contains_key(slot) || lt_guarded_slots.contains(slot) {
                            iv_load_slot.insert(*dst, *slot);
                        }
                        if let Some(&ub) = bounded_slots.get(slot) {
                            iv_val_max.insert(*dst, ub);
                        }
                    }
                } else if let IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(from_it),
                    to_ty: IrType::Int(to_it),
                } = inst
                    && unsigned_int_bits(*from_it).is_some()
                    && unsigned_int_bits(*to_it).is_some()
                    && unsigned_int_bits(*from_it) <= unsigned_int_bits(*to_it)
                {
                    if let Some(&slot) = iv_load_slot.get(val) {
                        iv_load_slot.insert(*dst, slot);
                    }
                    if let Some(&ub) = iv_val_max.get(val) {
                        iv_val_max.insert(*dst, ub);
                    }
                } else if let IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    ty,
                    lhs,
                    rhs,
                    ..
                } = inst
                    && let Some(ty_max) = unsigned_idx_max(ty, pointer_bytes)
                {
                    if let (Some(&ub), Some(&c)) = (iv_val_max.get(lhs), consts.get(rhs))
                        && (0..=255).contains(&c)
                        && let Some(sum) = (ub as u64).checked_add(c as u64)
                        && sum <= ty_max
                    {
                        iv_val_max.insert(*dst, sum as u32);
                    } else if let (Some(&ub), Some(&c)) = (iv_val_max.get(rhs), consts.get(lhs))
                        && (0..=255).contains(&c)
                        && let Some(sum) = (ub as u64).checked_add(c as u64)
                        && sum <= ty_max
                    {
                        iv_val_max.insert(*dst, sum as u32);
                    }
                }
            }
        }

        let is_inv_val = |v: ValueId| -> bool {
            def_block
                .get(&v)
                .is_some_and(|db| !body.contains(db) && cfg.dominates(*db, pre_id))
        };

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum InvKey {
            Val(ValueId),
            Slot(SlotId),
            CastVal(ValueId, IntType, IntType),
            CastSlot(SlotId, IntType, IntType),
        }
        let resolve_inv_off = |v: ValueId| -> Option<(InvKey, Option<IrType>, ValueId)> {
            if is_inv_val(v) {
                return Some((InvKey::Val(v), None, v));
            }
            if let Some(IrInst::LoadLocal { slot, ty, .. }) = all_defs.get(&v)
                && !is_escaped(*slot)
            {
                if let Some(&sv) = single_store_slot.get(slot)
                    && is_inv_val(sv)
                {
                    return Some((InvKey::Val(sv), None, sv));
                }
                if !slot_written_in_body(*slot) {
                    return Some((InvKey::Slot(*slot), Some(ty.clone()), v));
                }
            }
            if let Some(IrInst::Cast {
                val,
                from_ty: IrType::Int(from_it),
                to_ty: IrType::Int(to_it),
                ..
            }) = all_defs.get(&v)
                && unsigned_int_bits(*from_it).is_some()
                && unsigned_int_bits(*to_it).is_some()
                && unsigned_int_bits(*from_it) <= unsigned_int_bits(*to_it)
            {
                if is_inv_val(*val) {
                    return Some((InvKey::CastVal(*val, *from_it, *to_it), None, v));
                }
                if let Some(IrInst::LoadLocal { slot, .. }) = all_defs.get(val)
                    && !is_escaped(*slot)
                {
                    if let Some(&sv) = single_store_slot.get(slot)
                        && is_inv_val(sv)
                    {
                        return Some((InvKey::CastVal(sv, *from_it, *to_it), None, v));
                    }
                    if !slot_written_in_body(*slot) {
                        return Some((InvKey::CastSlot(*slot, *from_it, *to_it), None, v));
                    }
                }
            }
            None
        };

        #[derive(Clone, PartialEq, Eq, Hash)]
        enum BaseKey {
            Global(u32),
            GlobalField(u32, u16),
            AddrLocal(SlotId),
            Val(ValueId),
            LocalSlot(SlotId),
            SliceSlot(SlotId),
        }
        let mut hoisted_ptrs: HashMap<(BaseKey, InvKey, u16), ValueId> = HashMap::new();
        let mut pre_new_insts: Vec<IrInst> = Vec::new();
        let mut rewrites: Vec<(usize, usize, ValueId, ValueId)> = Vec::new();

        for &bid in body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                let IrInst::IndexAddr {
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } = inst
                else {
                    continue;
                };
                if *elem_size == 0 {
                    continue;
                }
                let (base_key, base_ty_opt) = match all_defs.get(base) {
                    Some(IrInst::AddrGlobal { global, .. }) => (BaseKey::Global(*global), None),
                    Some(IrInst::FieldAddr {
                        base: inner,
                        byte_offset,
                        ..
                    }) if matches!(all_defs.get(inner), Some(IrInst::AddrGlobal { .. })) => {
                        let Some(IrInst::AddrGlobal { global, .. }) = all_defs.get(inner) else {
                            continue;
                        };
                        (BaseKey::GlobalField(*global, *byte_offset), None)
                    }
                    Some(IrInst::AddrLocal { slot, .. }) => (BaseKey::AddrLocal(*slot), None),
                    _ if is_inv_val(*base) => (BaseKey::Val(*base), None),
                    Some(IrInst::LoadLocal { slot, ty, .. })
                        if !is_escaped(*slot) && !slot_written_in_body(*slot) =>
                    {
                        (BaseKey::LocalSlot(*slot), Some((ty.clone(), None)))
                    }
                    Some(IrInst::SlicePtr { slice, ty, .. }) => {
                        let Some(IrInst::LoadLocal {
                            slot, ty: slice_ty, ..
                        }) = all_defs.get(slice)
                        else {
                            continue;
                        };
                        if is_escaped(*slot) || slot_written_in_body(*slot) {
                            continue;
                        }
                        (
                            BaseKey::SliceSlot(*slot),
                            Some((slice_ty.clone(), Some(ty.clone()))),
                        )
                    }
                    _ => continue,
                };

                // Peel an optional widening unsigned cast on `index` (e.g. `(base +% i) as u16`).
                let add_val = match all_defs.get(index) {
                    Some(IrInst::Cast {
                        val,
                        from_ty: IrType::Int(from_it),
                        to_ty: IrType::Int(to_it),
                        ..
                    }) if unsigned_int_bits(*from_it).is_some()
                        && unsigned_int_bits(*to_it).is_some()
                        && unsigned_int_bits(*from_it) <= unsigned_int_bits(*to_it) =>
                    {
                        *val
                    }
                    _ => *index,
                };
                let Some(IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping | ArithMode::Checked,
                    ty,
                    lhs,
                    rhs,
                    ..
                }) = all_defs.get(&add_val)
                else {
                    continue;
                };
                let Some(idx_ty_max) = unsigned_idx_max(ty, pointer_bytes) else {
                    continue;
                };
                if !def_block.get(&add_val).is_some_and(|db| body.contains(db)) {
                    continue;
                }
                let (inv_key, inv_ty_opt, inv_bound_val, var_idx) = if let Some((ik, ito, bv)) =
                    resolve_inv_off(*lhs)
                    && resolve_inv_off(*rhs).is_none()
                {
                    (ik, ito, bv, *rhs)
                } else if let Some((ik, ito, bv)) = resolve_inv_off(*rhs)
                    && resolve_inv_off(*lhs).is_none()
                {
                    (ik, ito, bv, *lhs)
                } else {
                    continue;
                };

                // On 16-bit targets (Z80), only hoist when `var_idx` is a loop IV (or `iv + c`)
                // so `reduce_loop_index_addrs_with_config` will eliminate the in-loop multiply.
                if pointer_bytes <= 2
                    && !iv_val_max.contains_key(&var_idx)
                    && !iv_load_slot.contains_key(&var_idx)
                {
                    continue;
                }

                // Prove `inv_off + var_idx` cannot wrap `ty` and `(inv_off + var_idx) * elem_size <= ptr_max`.
                // For byte arrays (`elem_size == 1`) with pointer-width unsigned index arithmetic
                // (e.g. `u16` on Z80), `(base +% (inv_off +% var_idx)) == ((base +% inv_off) +% var_idx)`
                // holds unconditionally by associativity of modular addition (#679).
                let mut non_wrapping = *elem_size == 1 && idx_ty_max == ptr_max;
                if let Some(max_inv) =
                    unsigned_upper_bound(inv_bound_val, &all_defs, &consts, &single_store_slot, 8)
                    && let Some(max_var) = iv_val_max.get(&var_idx).copied().or_else(|| {
                        unsigned_upper_bound(var_idx, &all_defs, &consts, &single_store_slot, 8)
                    })
                {
                    let sum = (max_inv as u64) + (max_var as u64);
                    if sum <= idx_ty_max && sum * (*elem_size as u64) <= ptr_max {
                        non_wrapping = true;
                    }
                }
                if !non_wrapping
                    && *len > 0
                    && uncond_prefix_limit.get(&bid).is_some_and(|&lim| ii < lim)
                    && let Some(&iv_slot) = iv_load_slot.get(&var_idx)
                    && zero_init_slots.contains(&iv_slot)
                {
                    let len_u64 = *len as u64;
                    let max_inv_from_len = len_u64 - 1;
                    if let Some(&max_var) = iv_val_max.get(&var_idx) {
                        let sum = max_inv_from_len + (max_var as u64);
                        if sum <= idx_ty_max && sum * (*elem_size as u64) <= ptr_max {
                            non_wrapping = true;
                        }
                    } else if unit_step_slots.contains(&iv_slot)
                        && lt_guarded_slots.contains(&iv_slot)
                        && len_u64 <= idx_ty_max
                        && max_inv_from_len * (*elem_size as u64) <= ptr_max
                    {
                        non_wrapping = true;
                    }
                }
                if !non_wrapping {
                    continue;
                }

                let p0 = *hoisted_ptrs
                    .entry((base_key.clone(), inv_key.clone(), *elem_size))
                    .or_insert_with(|| {
                        let pre_base = match base_key {
                            BaseKey::Global(gid) => {
                                let g_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::AddrGlobal {
                                    dst: g_v,
                                    global: gid,
                                });
                                g_v
                            }
                            BaseKey::GlobalField(gid, off) => {
                                let g_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::AddrGlobal {
                                    dst: g_v,
                                    global: gid,
                                });
                                let f_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::FieldAddr {
                                    dst: f_v,
                                    base: g_v,
                                    byte_offset: off,
                                });
                                f_v
                            }
                            BaseKey::AddrLocal(slot) => {
                                let a_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::AddrLocal { dst: a_v, slot });
                                a_v
                            }
                            BaseKey::Val(bv) => bv,
                            BaseKey::LocalSlot(slot) => {
                                let l_v = func.next_val;
                                func.next_val += 1;
                                let ty = base_ty_opt
                                    .as_ref()
                                    .map(|(t, _)| t.clone())
                                    .unwrap_or(IrType::Int(IntType::U16));
                                pre_new_insts.push(IrInst::LoadLocal { dst: l_v, slot, ty });
                                l_v
                            }
                            BaseKey::SliceSlot(slot) => {
                                let l_v = func.next_val;
                                func.next_val += 1;
                                let (slice_ty, ptr_ty) = match base_ty_opt {
                                    Some((st, Some(pt))) => (st, pt),
                                    _ => (IrType::Int(IntType::U16), IrType::Int(IntType::U16)),
                                };
                                pre_new_insts.push(IrInst::LoadLocal {
                                    dst: l_v,
                                    slot,
                                    ty: slice_ty,
                                });
                                let sp_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::SlicePtr {
                                    dst: sp_v,
                                    slice: l_v,
                                    ty: ptr_ty,
                                });
                                sp_v
                            }
                        };
                        let pre_inv = match inv_key {
                            InvKey::Val(iv) => iv,
                            InvKey::Slot(slot) => {
                                let l_v = func.next_val;
                                func.next_val += 1;
                                let ty = inv_ty_opt.unwrap_or(IrType::Int(IntType::U8));
                                pre_new_insts.push(IrInst::LoadLocal { dst: l_v, slot, ty });
                                l_v
                            }
                            InvKey::CastVal(iv, from_it, to_it) => {
                                let c_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::Cast {
                                    dst: c_v,
                                    val: iv,
                                    from_ty: IrType::Int(from_it),
                                    to_ty: IrType::Int(to_it),
                                });
                                c_v
                            }
                            InvKey::CastSlot(slot, from_it, to_it) => {
                                let l_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::LoadLocal {
                                    dst: l_v,
                                    slot,
                                    ty: IrType::Int(from_it),
                                });
                                let c_v = func.next_val;
                                func.next_val += 1;
                                pre_new_insts.push(IrInst::Cast {
                                    dst: c_v,
                                    val: l_v,
                                    from_ty: IrType::Int(from_it),
                                    to_ty: IrType::Int(to_it),
                                });
                                c_v
                            }
                        };
                        let p_v = func.next_val;
                        func.next_val += 1;
                        pre_new_insts.push(IrInst::IndexAddr {
                            dst: p_v,
                            base: pre_base,
                            index: pre_inv,
                            elem_size: *elem_size,
                            len: 0,
                            site_id: 0,
                        });
                        p_v
                    });
                rewrites.push((bi, ii, p0, var_idx));
            }
        }

        if !rewrites.is_empty() {
            func.blocks[pre_idx].insts.extend(pre_new_insts);
            for (bi, ii, p0, var_idx) in rewrites {
                if let IrInst::IndexAddr {
                    base, index, len, ..
                } = &mut func.blocks[bi].insts[ii]
                {
                    *base = p0;
                    *index = var_idx;
                    *len = 0;
                }
            }
            any_changed = true;
        }
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_u8_affine_loop_fn(len: u32, conditional_index: bool) -> IrFunction {
        let u8t = IrType::Int(IntType::U8);
        let i16t = IrType::Int(IntType::I16);
        let mut func = IrFunction {
            id: 0,
            name: "affine_u8".to_string(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "base".to_string(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "i".to_string(),
                    ty: u8t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 2,
                    name: "sum".to_string(),
                    ty: i16t.clone(),
                    mutable: true,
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
            blocks: vec![],
            next_val: 0,
        };
        // bb0: preheader -> i = 0; sum = 0; goto bb1
        let bb0 = BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: u8t.clone(),
                    val: 0,
                },
                IrInst::StoreLocal {
                    slot: 1,
                    val: 0,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 1,
                    ty: i16t.clone(),
                    val: 0,
                },
                IrInst::StoreLocal {
                    slot: 2,
                    val: 1,
                    ty: i16t.clone(),
                },
            ],
            term: Terminator::Goto(1),
        };
        // bb1: header -> if i < 3 { goto bb2 } else { goto bb4 }
        let bb1 = BasicBlock {
            id: 1,
            insts: vec![
                IrInst::LoadLocal {
                    dst: 2,
                    slot: 1,
                    ty: u8t.clone(),
                },
                IrInst::ConstInt {
                    dst: 3,
                    ty: u8t.clone(),
                    val: 3,
                },
                IrInst::BinOp {
                    dst: 4,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: 2,
                    rhs: 3,
                    site_id: 0,
                },
            ],
            term: Terminator::Branch {
                cond: 4,
                then_bb: 2,
                else_bb: 4,
            },
        };
        if conditional_index {
            // bb2: if i != 0 { goto bb5 } else { goto bb3 }
            let bb2 = BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 6,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 5,
                        rhs: 6,
                        site_id: 0,
                    },
                ],
                term: Terminator::Branch {
                    cond: 7,
                    then_bb: 5,
                    else_bb: 3,
                },
            };
            // bb5: conditional EDGES[base +% i]
            let bb5 = BasicBlock {
                id: 5,
                insts: vec![
                    IrInst::AddrGlobal { dst: 8, global: 0 },
                    IrInst::LoadLocal {
                        dst: 9,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 10,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 9,
                        rhs: 10,
                        site_id: 0,
                    },
                    IrInst::IndexAddr {
                        dst: 12,
                        base: 8,
                        index: 11,
                        elem_size: 12,
                        len,
                        site_id: 0,
                    },
                    IrInst::LoadPtr {
                        dst: 13,
                        addr: 12,
                        ty: i16t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 14,
                        slot: 2,
                        ty: i16t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 15,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: i16t.clone(),
                        lhs: 14,
                        rhs: 13,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 15,
                        ty: i16t.clone(),
                    },
                ],
                term: Terminator::Goto(3),
            };
            // bb3: latch -> i = i +% 1; goto bb1
            let bb3 = BasicBlock {
                id: 3,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 16,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 17,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 18,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 16,
                        rhs: 17,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 18,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            };
            let bb4 = BasicBlock {
                id: 4,
                insts: vec![IrInst::LoadLocal {
                    dst: 19,
                    slot: 2,
                    ty: i16t.clone(),
                }],
                term: Terminator::Return(Some(19)),
            };
            func.blocks = vec![bb0, bb1, bb2, bb5, bb3, bb4];
            func.next_val = 20;
        } else {
            // bb2: unconditional EDGES[base +% i] + i = i +% 1; goto bb1
            let bb2 = BasicBlock {
                id: 2,
                insts: vec![
                    IrInst::AddrGlobal { dst: 5, global: 0 },
                    IrInst::LoadLocal {
                        dst: 6,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 7,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 7,
                        site_id: 0,
                    },
                    IrInst::IndexAddr {
                        dst: 9,
                        base: 5,
                        index: 8,
                        elem_size: 12,
                        len,
                        site_id: 0,
                    },
                    IrInst::LoadPtr {
                        dst: 10,
                        addr: 9,
                        ty: i16t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 11,
                        slot: 2,
                        ty: i16t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 12,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: i16t.clone(),
                        lhs: 11,
                        rhs: 10,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 2,
                        val: 12,
                        ty: i16t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 13,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 14,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 15,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 13,
                        rhs: 14,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 15,
                        ty: u8t.clone(),
                    },
                ],
                term: Terminator::Goto(1),
            };
            let bb4 = BasicBlock {
                id: 4,
                insts: vec![IrInst::LoadLocal {
                    dst: 16,
                    slot: 2,
                    ty: i16t.clone(),
                }],
                term: Terminator::Return(Some(16)),
            };
            func.blocks = vec![bb0, bb1, bb2, bb4];
            func.next_val = 17;
        }
        func
    }

    #[test]
    fn hoist_affine_u8_param_offset_for_16bit_target() {
        let mut func = mk_u8_affine_loop_fn(6, false);
        assert!(hoist_loop_invariant_index_offsets(&mut func, true, 2));
        // Preheader (bb0) must now contain the hoisted `IndexAddr(EDGES, base, 12)`.
        let hoisted_p0 = func.blocks[0].insts.iter().find_map(|inst| match inst {
            IrInst::IndexAddr { dst, elem_size, .. } if *elem_size == 12 => Some(*dst),
            _ => None,
        });
        let p0 = hoisted_p0.expect("preheader must contain hoisted IndexAddr");
        // Body (bb2) `IndexAddr` must now index off `p0` directly by IV load `v7`.
        let body_idx = func.blocks[2].insts.iter().find_map(|inst| match inst {
            IrInst::IndexAddr {
                base,
                index,
                elem_size,
                ..
            } if *elem_size == 12 => Some((*base, *index)),
            _ => None,
        });
        assert_eq!(body_idx, Some((p0, 7)));
    }

    #[test]
    fn hoist_affine_u8_conditional_index_preserves_wrapping() {
        let mut func = mk_u8_affine_loop_fn(6, true);
        assert!(
            !hoist_loop_invariant_index_offsets(&mut func, true, 2),
            "must not hoist when IndexAddr is skipped on i == 0 (base = 255 wraps 255 +% 1 == 0)"
        );
    }

    #[test]
    fn hoist_affine_u8_full_range_len_preserves_wrapping() {
        let mut func = mk_u8_affine_loop_fn(256, false);
        assert!(
            !hoist_loop_invariant_index_offsets(&mut func, true, 2),
            "must not hoist when (len - 1) + max_var > u8::MAX (base = 254, i = 2 wraps)"
        );
    }
}
