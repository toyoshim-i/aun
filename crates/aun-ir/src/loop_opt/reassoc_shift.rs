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

/// Computes a conservative `u32` upper bound for `v` by tracing pure zero-extending casts,
/// masks, shifts, and wrapping adds (depth-bounded). Returns `None` if unbounded.
fn u32_upper_bound(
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
            from_ty,
            to_ty: IrType::Int(IntType::U32),
            ..
        } => match from_ty {
            IrType::Int(IntType::U8) => Some(
                u32_upper_bound(*val, all_defs, consts, single_store_slot, depth - 1)
                    .map_or(0xFF, |b| b.min(0xFF)),
            ),
            IrType::Int(IntType::U16) => Some(
                u32_upper_bound(*val, all_defs, consts, single_store_slot, depth - 1)
                    .map_or(0xFFFF, |b| b.min(0xFFFF)),
            ),
            IrType::Int(IntType::U32) => {
                u32_upper_bound(*val, all_defs, consts, single_store_slot, depth - 1)
            }
            _ => None,
        },
        IrInst::LoadLocal { slot, ty, .. } => match ty {
            IrType::Int(IntType::U8) => Some(0xFF),
            IrType::Int(IntType::U16) => Some(0xFFFF),
            IrType::Int(IntType::U32) => single_store_slot.get(slot).and_then(|&sv| {
                u32_upper_bound(sv, all_defs, consts, single_store_slot, depth - 1)
            }),
            _ => None,
        },
        IrInst::LoadPtr { ty, .. } => match ty {
            IrType::Int(IntType::U8) => Some(0xFF),
            IrType::Int(IntType::U16) => Some(0xFFFF),
            _ => None,
        },
        IrInst::BinOp {
            op: IrBinOp::BitAnd,
            ty: IrType::Int(IntType::U32),
            lhs,
            rhs,
            ..
        } => {
            let lb = u32_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1);
            let rb = u32_upper_bound(*rhs, all_defs, consts, single_store_slot, depth - 1);
            match (lb, rb) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        IrInst::BinOp {
            op: IrBinOp::Shl,
            ty: IrType::Int(IntType::U32),
            lhs,
            rhs,
            ..
        } => {
            let k = consts.get(rhs).copied()?;
            if !(0..=31).contains(&k) {
                return None;
            }
            let lb = u32_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1)?;
            let shifted = (lb as u64).checked_shl(k as u32)?;
            u32::try_from(shifted).ok()
        }
        IrInst::BinOp {
            op: IrBinOp::Shr,
            ty: IrType::Int(IntType::U32),
            lhs,
            rhs,
            ..
        } => {
            let k = consts.get(rhs).copied()?;
            if !(0..=31).contains(&k) {
                return None;
            }
            let lb = u32_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1)?;
            Some(lb >> (k as u32))
        }
        IrInst::BinOp {
            op: IrBinOp::Add,
            ty: IrType::Int(IntType::U32),
            lhs,
            rhs,
            ..
        } => {
            let lb = u32_upper_bound(*lhs, all_defs, consts, single_store_slot, depth - 1)?;
            let rb = u32_upper_bound(*rhs, all_defs, consts, single_store_slot, depth - 1)?;
            lb.checked_add(rb)
        }
        _ => None,
    }
}

/// Hoists loop-invariant `u32` base offsets out of `IndexAddr(base, inv_off +% var_idx, elem_size)`
/// into the loop preheader (`p0 = IndexAddr(base, inv_off, elem_size)`, rewriting the in-loop site
/// to `IndexAddr(p0, var_idx, elem_size)`) whenever `inv_off + var_idx` is proven not to wrap `u32`
/// (#634). This exposes `var_idx` directly to `reduce_loop_index_addrs_with_config`, collapsing
/// `(base, inv_off, k)` into a single stepped pointer per array.
pub fn hoist_loop_invariant_index_offsets(
    func: &mut IrFunction,
    is_release: bool,
    pointer_bytes: u16,
) -> bool {
    if !is_release || pointer_bytes != 4 || func.blocks.is_empty() {
        return false;
    }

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
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut slot_stores: HashMap<SlotId, Vec<(BlockId, ValueId)>> = HashMap::new();
    let escaped = collect_escaped_slots(func);
    let is_escaped = |s: SlotId| (s as usize) < escaped.len() && escaped[s as usize];

    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                all_defs.insert(d, inst.clone());
                def_block.insert(d, bb.id);
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            if let IrInst::StoreLocal { slot, val, .. } = inst
                && !is_escaped(*slot)
            {
                slot_stores.entry(*slot).or_default().push((bb.id, *val));
            }
        }
    }
    let single_store_slot: HashMap<SlotId, ValueId> = slot_stores
        .iter()
        .filter_map(|(&s, vs)| (vs.len() == 1).then_some((s, vs[0].1)))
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

        // Collect upper bounds for bounded `u32` loop IV loads and `iv +% c` inside `body`.
        let mut iv_val_max: HashMap<ValueId, u32> = HashMap::new();
        let mut bounded_slots: HashMap<SlotId, u32> = HashMap::new();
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
                        IrInst::LoadLocal { dst, slot, .. } => {
                            hdr_loads.insert(*dst, *slot);
                        }
                        IrInst::BinOp {
                            dst,
                            op: op @ (IrBinOp::Lt | IrBinOp::Le),
                            ty: IrType::Int(IntType::U32),
                            lhs,
                            rhs,
                            ..
                        } if *dst == cond => {
                            if let (Some(&slot), Some(&bound)) =
                                (hdr_loads.get(lhs), consts.get(rhs))
                                && bound >= 0
                                && let Ok(b32) = u32::try_from(if *op == IrBinOp::Lt {
                                    bound
                                } else {
                                    bound.saturating_add(1)
                                })
                            {
                                bounded_slots.insert(slot, b32);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for &bid in body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for inst in &func.blocks[bi].insts {
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && let Some(&ub) = bounded_slots.get(slot)
                {
                    iv_val_max.insert(*dst, ub);
                } else if let IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    ty: IrType::Int(IntType::U32),
                    lhs,
                    rhs,
                    ..
                } = inst
                {
                    if let (Some(&ub), Some(&c)) = (iv_val_max.get(lhs), consts.get(rhs))
                        && (0..=255).contains(&c)
                        && let Some(sum) = ub.checked_add(c as u32)
                    {
                        iv_val_max.insert(*dst, sum);
                    } else if let (Some(&ub), Some(&c)) = (iv_val_max.get(rhs), consts.get(lhs))
                        && (0..=255).contains(&c)
                        && let Some(sum) = ub.checked_add(c as u32)
                    {
                        iv_val_max.insert(*dst, sum);
                    }
                }
            }
        }

        let is_inv_val = |v: ValueId| -> bool {
            def_block
                .get(&v)
                .is_some_and(|db| !body.contains(db) && cfg.dominates(*db, pre_id))
        };
        let resolve_inv_val = |v: ValueId| -> Option<ValueId> {
            if is_inv_val(v) {
                return Some(v);
            }
            if let Some(IrInst::LoadLocal { slot, .. }) = all_defs.get(&v)
                && let Some(&sv) = single_store_slot.get(slot)
                && is_inv_val(sv)
            {
                return Some(sv);
            }
            None
        };

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum BaseKey {
            Global(u32),
            Val(ValueId),
        }
        let mut hoisted_ptrs: HashMap<(BaseKey, ValueId, u16), ValueId> = HashMap::new();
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
                    ..
                } = inst
                else {
                    continue;
                };
                if *elem_size == 0 {
                    continue;
                }
                let base_key = match all_defs.get(base) {
                    Some(IrInst::AddrGlobal { global, .. }) => BaseKey::Global(*global),
                    _ if is_inv_val(*base) => BaseKey::Val(*base),
                    _ => continue,
                };
                let Some(IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U32),
                    lhs,
                    rhs,
                    ..
                }) = all_defs.get(index)
                else {
                    continue;
                };
                if !def_block.get(index).is_some_and(|db| body.contains(db)) {
                    continue;
                }
                let (inv_off, var_idx) = if let Some(iv) = resolve_inv_val(*lhs)
                    && resolve_inv_val(*rhs).is_none()
                {
                    (iv, *rhs)
                } else if let Some(iv) = resolve_inv_val(*rhs)
                    && resolve_inv_val(*lhs).is_none()
                {
                    (iv, *lhs)
                } else {
                    continue;
                };
                let Some(max_inv) =
                    u32_upper_bound(inv_off, &all_defs, &consts, &single_store_slot, 8)
                else {
                    continue;
                };
                let Some(max_var) = iv_val_max.get(&var_idx).copied().or_else(|| {
                    u32_upper_bound(var_idx, &all_defs, &consts, &single_store_slot, 8)
                }) else {
                    continue;
                };
                let sum = (max_inv as u64) + (max_var as u64);
                if sum > u32::MAX as u64 || sum * (*elem_size as u64) > u32::MAX as u64 {
                    continue;
                }
                let p0 = *hoisted_ptrs
                    .entry((base_key, inv_off, *elem_size))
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
                            BaseKey::Val(bv) => bv,
                        };
                        let p_v = func.next_val;
                        func.next_val += 1;
                        pre_new_insts.push(IrInst::IndexAddr {
                            dst: p_v,
                            base: pre_base,
                            index: inv_off,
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
