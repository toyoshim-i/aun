use super::iv_reduce::remove_dead_pure_insts;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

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
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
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
            len: u32,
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
                            || store_blocks_outside.get(slot).is_some_and(|bs| {
                                bs.iter().any(|&b| cfg.dominates(b, preheader_id))
                            }))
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
            func.blocks[pre_idx].insts.push(IrInst::AddrGlobal {
                dst: gv,
                global: g.gid,
            });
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
            bb.term.remap_uses(|v| remap.get(&v).copied().unwrap_or(v));
        }
        any_changed = true;
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Biases a non-escaped `u16` local index variable (such as an outer-loop `row` offset)
/// by the base address of a global byte array (`AddrGlobal(gid)`) when every non-stepping
/// use of the local indexes that same global via an unchecked `IndexAddr(..., elem_size=1, len=0)`.
///
/// For example, in a 2D VRAM fill loop:
/// ```text
///   row = gvram_off(x, y);        // -> row = &GVRAM_ALU[gvram_off(x, y)]
///   for _ in 0..h {
///       ptr = &GVRAM_ALU[row];    // -> ptr = row  (no `+ 0xC000` per row!)
///       ...
///       row = row +% 80;          // unchanged
///   }
/// ```
/// Wrapping 16-bit addition is associative, so `(base +% row) +% stride == base +% (row +% stride)`
/// and `(base +% row) +% k == base +% (row +% k)`. (#817)
pub fn bias_global_array_index_slots(
    func: &mut IrFunction,
    is_release: bool,
    allow_offset_index: bool,
    pointer_bytes: u16,
) -> bool {
    if !is_release || func.blocks.is_empty() {
        return false;
    }
    let ptr_int_ty = match pointer_bytes {
        2 => IntType::U16,
        4 => IntType::U32,
        _ => return false,
    };
    let ptr_ir_ty = IrType::Int(ptr_int_ty);

    let cfg = Cfg::build(func);
    let mut loop_depth: HashMap<BlockId, usize> = HashMap::new();
    for lp in cfg.natural_loops() {
        for &b in &lp.body {
            *loop_depth.entry(b).or_insert(0) += 1;
        }
    }

    let escaped = func.escaped_locals();
    // Collect global address definitions and value use sites across the function.
    let mut addr_globals: HashMap<ValueId, u32> = HashMap::new();
    let mut def_site: HashMap<ValueId, (usize, usize)> = HashMap::new();
    let mut use_sites: HashMap<ValueId, Vec<(usize, Option<usize>)>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_site.insert(d, (bi, ii));
            }
            if let IrInst::AddrGlobal { dst, global } = inst {
                addr_globals.insert(*dst, *global);
            }
            inst.for_each_use(|v| {
                use_sites.entry(v).or_default().push((bi, Some(ii)));
            });
        }
        bb.term.for_each_use(|v| {
            use_sites.entry(v).or_default().push((bi, None));
        });
    }

    // Collect candidate non-escaped pointer-width local slots (excluding parameters) and group them
    // into connected components linked by direct copies (`p = row`) or additive transfers
    // (`p = row +%/ -% step`) so multi-slot chains like `row -> p -> GVRAM_ALU[p +% x]`
    // hoist `+ base` once before the outer loop (#823, #1006).
    let mut cand_slots: HashSet<SlotId> = HashSet::new();
    for (slot_idx, local) in func.locals.iter().enumerate() {
        if slot_idx >= func.param_count
            && !escaped.get(slot_idx).copied().unwrap_or(true)
            && local.ty == ptr_ir_ty
        {
            cand_slots.insert(slot_idx as SlotId);
        }
    }
    let mut val_to_cand_slot: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && cand_slots.contains(slot)
            {
                val_to_cand_slot.insert(*dst, *slot);
            }
        }
    }
    let mut adj: HashMap<SlotId, Vec<SlotId>> = HashMap::new();
    for &s in &cand_slots {
        adj.entry(s).or_default();
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal {
                slot: dst_s, val, ..
            } = inst
                && cand_slots.contains(dst_s)
            {
                let mut link_src: Option<SlotId> = None;
                if let Some(&src_s) = val_to_cand_slot.get(val) {
                    link_src = Some(src_s);
                } else if let Some(&(dbi, dii)) = def_site.get(val)
                    && let IrInst::BinOp {
                        op: IrBinOp::Add | IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } = &func.blocks[dbi].insts[dii]
                    && *ty == ptr_ir_ty
                {
                    let ls = val_to_cand_slot.get(lhs).copied();
                    let rs = val_to_cand_slot.get(rhs).copied();
                    let is_add = matches!(
                        func.blocks[dbi].insts[dii],
                        IrInst::BinOp {
                            op: IrBinOp::Add,
                            ..
                        }
                    );
                    if ls.is_some() && rs.is_none() {
                        link_src = ls;
                    } else if is_add && ls.is_none() && rs.is_some() {
                        link_src = rs;
                    }
                }
                if let Some(src_s) = link_src
                    && src_s != *dst_s
                {
                    adj.entry(*dst_s).or_default().push(src_s);
                    adj.entry(src_s).or_default().push(*dst_s);
                }
            }
        }
    }

    let mut visited_slots: HashSet<SlotId> = HashSet::new();
    let mut sorted_cands: Vec<SlotId> = cand_slots.iter().copied().collect();
    sorted_cands.sort_unstable();

    let mut any_changed = false;
    let mut next_val = func.next_val;
    let mut init_rewrites: HashMap<(usize, usize), u32> = HashMap::new();
    let mut index_removals: HashSet<(usize, usize)> = HashSet::new();
    let mut value_remap: HashMap<ValueId, ValueId> = HashMap::new();

    for start_slot in sorted_cands {
        if !visited_slots.insert(start_slot) {
            continue;
        }
        let mut group: HashSet<SlotId> = HashSet::new();
        let mut stack = vec![start_slot];
        group.insert(start_slot);
        while let Some(s) = stack.pop() {
            if let Some(nbrs) = adj.get(&s) {
                for &nb in nbrs {
                    if visited_slots.insert(nb) {
                        group.insert(nb);
                        stack.push(nb);
                    }
                }
            }
        }

        let mut load_vals: HashSet<ValueId> = HashSet::new();
        let mut store_sites: Vec<(usize, usize, ValueId)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { dst, slot: s, .. } if group.contains(s) => {
                        load_vals.insert(*dst);
                    }
                    IrInst::StoreLocal { slot: s, val, .. } if group.contains(s) => {
                        store_sites.push((bi, ii, *val));
                    }
                    _ => {}
                }
            }
        }
        if load_vals.is_empty() || store_sites.is_empty() {
            continue;
        }

        // Classify every store to any slot in `group` as an internal copy (`p = row`),
        // an internal additive update (`p = p +%/ -% step`), or an external init store.
        let mut copy_store_sites: HashSet<(usize, usize)> = HashSet::new();
        let mut init_stores: Vec<(usize, usize)> = Vec::new();
        let mut store_valid = true;
        for &(bi, ii, val) in &store_sites {
            if load_vals.contains(&val) {
                copy_store_sites.insert((bi, ii));
                continue;
            }
            if let Some(&(dbi, dii)) = def_site.get(&val)
                && let IrInst::BinOp {
                    dst: _,
                    op: IrBinOp::Add | IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty,
                    lhs,
                    rhs,
                    ..
                } = &func.blocks[dbi].insts[dii]
                && *ty == ptr_ir_ty
            {
                let lhs_is_self = load_vals.contains(lhs);
                let rhs_is_self = load_vals.contains(rhs);
                let is_add = matches!(
                    func.blocks[dbi].insts[dii],
                    IrInst::BinOp {
                        op: IrBinOp::Add,
                        ..
                    }
                );
                if lhs_is_self && rhs_is_self {
                    // `slot = slot +% slot` is not invariant under base biasing.
                    store_valid = false;
                    break;
                }
                if lhs_is_self || (is_add && rhs_is_self) {
                    // Internal update; the `'loads` loop verifies all uses of `dst` are
                    // either stores into `group` or unchecked byte `IndexAddr`s on `gid`.
                    continue;
                }
            }
            init_stores.push((bi, ii));
        }
        if !store_valid || init_stores.is_empty() {
            continue;
        }

        // Verify every use of every `LoadLocal(s)` (`s in group`) is either:
        // 0. An internal copy `StoreLocal { slot in group, val: lv }`,
        // 1. An internal additive update in `update_binop_vals`,
        // 2. Direct `IndexAddr { base: AddrGlobal(gid), index: v, elem_size: 1, len: 0 }`, or
        // 3. `off = v +%/ -% k` whose only uses are `IndexAddr { base: AddrGlobal(gid), index: off, elem_size: 1, len: 0 }`.
        let mut target_global: Option<u32> = None;
        let mut index_sites: Vec<(usize, usize, ValueId, ValueId)> = Vec::new();
        let mut all_uses_ok = true;

        'loads: for &lv in &load_vals {
            let Some(uses) = use_sites.get(&lv) else {
                continue;
            };
            for &(ubi, uii_opt) in uses {
                let Some(uii) = uii_opt else {
                    all_uses_ok = false;
                    break 'loads;
                };
                if copy_store_sites.contains(&(ubi, uii)) {
                    continue;
                }
                match &func.blocks[ubi].insts[uii] {
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size: 1,
                        ..
                    } if *index == lv => {
                        let Some(&gid) = addr_globals.get(base) else {
                            all_uses_ok = false;
                            break 'loads;
                        };
                        if let Some(prev) = target_global
                            && prev != gid
                        {
                            all_uses_ok = false;
                            break 'loads;
                        }
                        target_global = Some(gid);
                        index_sites.push((ubi, uii, *dst, lv));
                    }
                    IrInst::BinOp {
                        dst,
                        op,
                        mode: ArithMode::Wrapping,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if matches!(op, IrBinOp::Add | IrBinOp::Sub) && *ty == ptr_ir_ty => {
                        let lhs_is_self = load_vals.contains(lhs);
                        let rhs_is_self = load_vals.contains(rhs);
                        if lhs_is_self && rhs_is_self {
                            all_uses_ok = false;
                            break 'loads;
                        }
                        if !(lhs_is_self || (matches!(op, IrBinOp::Add) && rhs_is_self)) {
                            all_uses_ok = false;
                            break 'loads;
                        }
                        // Every use of `dst` must be either a store back into `group` or
                        // (when `allow_offset_index` is true) an unchecked byte `IndexAddr`
                        // on the same global (#823).
                        let off_uses = use_sites.get(dst).map(Vec::as_slice).unwrap_or(&[]);
                        if off_uses.is_empty() {
                            continue;
                        }
                        for &(obi, oii_opt) in off_uses {
                            let Some(oii) = oii_opt else {
                                all_uses_ok = false;
                                break 'loads;
                            };
                            match &func.blocks[obi].insts[oii] {
                                IrInst::StoreLocal { slot, val, .. }
                                    if group.contains(slot) && *val == *dst => {}
                                IrInst::IndexAddr {
                                    dst: idst,
                                    base,
                                    index,
                                    elem_size: 1,
                                    ..
                                } if allow_offset_index && *index == *dst => {
                                    let Some(&gid) = addr_globals.get(base) else {
                                        all_uses_ok = false;
                                        break 'loads;
                                    };
                                    if let Some(prev) = target_global
                                        && prev != gid
                                    {
                                        all_uses_ok = false;
                                        break 'loads;
                                    }
                                    target_global = Some(gid);
                                    index_sites.push((obi, oii, *idst, *dst));
                                }
                                _ => {
                                    all_uses_ok = false;
                                    break 'loads;
                                }
                            }
                        }
                    }
                    _ => {
                        all_uses_ok = false;
                        break 'loads;
                    }
                }
            }
        }

        let Some(gid) = target_global else {
            continue;
        };
        if !all_uses_ok || index_sites.is_empty() {
            continue;
        }
        // Skip groups whose indexed addresses feed a direct byte-copy `LoadPtr -> StorePtr`
        // (directly or via an OSR pointer slot) so `lower_volatile_copies` / `nested_ldir`
        // (`VRAM[dst] = VRAM[src]`) still see the `IndexAddr(AddrGlobal, ...)` pattern (#823).
        // Read-modify-write loops (`VRAM[p] = VRAM[p] ^ mask`, #827) DO benefit from hoisting!
        let mut copy_load_dsts: HashSet<ValueId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::StorePtr { val, .. } = inst {
                    copy_load_dsts.insert(*val);
                }
            }
        }
        let mut ptr_slots_reading_copy_load: HashSet<SlotId> = HashSet::new();
        for bb in &func.blocks {
            let mut slot_loads: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in &bb.insts {
                if let IrInst::LoadLocal { dst, slot, .. } = inst {
                    slot_loads.insert(*dst, *slot);
                } else if let IrInst::LoadPtr { dst, addr, .. } = inst
                    && copy_load_dsts.contains(dst)
                    && let Some(&s) = slot_loads.get(addr)
                {
                    ptr_slots_reading_copy_load.insert(s);
                }
            }
        }
        let any_feeds_copy_load = index_sites.iter().any(|&(_, _, idst, _)| {
            use_sites.get(&idst).is_some_and(|uses| {
                uses.iter().any(|&(ubi, uii_opt)| {
                    uii_opt.is_some_and(|uii| match &func.blocks[ubi].insts[uii] {
                        IrInst::LoadPtr { dst, .. } => copy_load_dsts.contains(dst),
                        IrInst::StoreLocal { slot, .. } => {
                            ptr_slots_reading_copy_load.contains(slot)
                        }
                        _ => false,
                    })
                })
            })
        });
        if any_feeds_copy_load {
            continue;
        }

        // Profitable if any `IndexAddr` is at a deeper loop nesting than all init stores,
        // or if we replace more `IndexAddr`s than we introduce at init stores.
        let max_init_depth = init_stores
            .iter()
            .map(|&(bi, _)| loop_depth.get(&func.blocks[bi].id).copied().unwrap_or(0))
            .max()
            .unwrap_or(0);
        let max_index_depth = index_sites
            .iter()
            .map(|&(bi, _, _, _)| loop_depth.get(&func.blocks[bi].id).copied().unwrap_or(0))
            .max()
            .unwrap_or(0);
        if max_index_depth <= max_init_depth && index_sites.len() <= init_stores.len() {
            continue;
        }

        for &(bi, ii) in &init_stores {
            init_rewrites.insert((bi, ii), gid);
        }
        for &(bi, ii, old_dst, new_val) in &index_sites {
            index_removals.insert((bi, ii));
            value_remap.insert(old_dst, new_val);
        }
        any_changed = true;
    }

    if !any_changed {
        return false;
    }

    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut new_insts = Vec::with_capacity(bb.insts.len() + 2);
        for (ii, mut inst) in bb.insts.drain(..).enumerate() {
            if index_removals.contains(&(bi, ii)) {
                continue;
            }
            inst.for_each_use_mut(|v| {
                if let Some(&nv) = value_remap.get(v) {
                    *v = nv;
                }
            });
            if let Some(&gid) = init_rewrites.get(&(bi, ii))
                && let IrInst::StoreLocal { slot, val, ty } = inst
            {
                let base_v = next_val;
                next_val += 1;
                let init_v = next_val;
                next_val += 1;
                new_insts.push(IrInst::AddrGlobal {
                    dst: base_v,
                    global: gid,
                });
                new_insts.push(IrInst::IndexAddr {
                    dst: init_v,
                    base: base_v,
                    index: val,
                    elem_size: 1,
                    len: 0,
                    site_id: 0,
                });
                new_insts.push(IrInst::StoreLocal {
                    slot,
                    val: init_v,
                    ty,
                });
            } else {
                new_insts.push(inst);
            }
        }
        bb.insts = new_insts;
        bb.term
            .remap_uses(|v| value_remap.get(&v).copied().unwrap_or(v));
    }
    func.next_val = next_val;
    remove_dead_pure_insts(func);
    true
}

#[cfg(test)]
mod tests {
    use super::bias_global_array_index_slots;
    use crate::*;

    fn make_index_loop_fn(idx_ty: IntType) -> IrFunction {
        let ty = IrType::Int(idx_ty);
        let u8t = IrType::Int(IntType::U8);
        IrFunction {
            id: 0,
            name: "fill_loop".into(),
            param_count: 1,
            locals: vec![
                LocalSlot::new(0, "cnt".into(), u8t.clone(), true),
                LocalSlot::new(1, "idx".into(), ty.clone(), true),
            ],
            ret_ty: IrType::Unit,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: ty.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 0,
                            ty: ty.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: ty.clone(),
                        },
                        IrInst::AddrGlobal { dst: 2, global: 0 },
                        IrInst::IndexAddr {
                            dst: 3,
                            base: 2,
                            index: 1,
                            elem_size: 1,
                            len: 0,
                            site_id: 0,
                        },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u8t.clone(),
                            val: 0xAA,
                        },
                        IrInst::StorePtr {
                            addr: 3,
                            val: 4,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: ty.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: 1,
                            rhs: 5,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 6,
                            ty,
                        },
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 8,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 9,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 7,
                            rhs: 8,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 9,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 10,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 11,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: u8t,
                            lhs: 9,
                            rhs: 10,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 11,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 12,
            ..Default::default()
        }
    }

    #[test]
    fn cross_block_index_update_keeps_its_biased_value() {
        for ty in [IntType::U16, IntType::U32] {
            let mut f = make_index_loop_fn(ty);
            let store = f.blocks[1].insts.remove(7);
            for dst in [12, 13] {
                f.blocks[1].insts.push(IrInst::IndexAddr {
                    dst,
                    base: 2,
                    index: 1,
                    elem_size: 1,
                    len: 0,
                    site_id: 0,
                });
            }
            f.next_val = 14;
            assert!(matches!(store, IrInst::StoreLocal { val: 6, .. }));
            f.blocks.push(BasicBlock {
                id: 3,
                insts: vec![store],
                term: Terminator::Goto(1),
            });
            if let Terminator::Branch { then_bb, .. } = &mut f.blocks[1].term {
                *then_bb = 3;
            }
            assert!(bias_global_array_index_slots(
                &mut f,
                true,
                true,
                if ty == IntType::U16 { 2 } else { 4 }
            ));
            assert!(matches!(
                f.blocks[3].insts.as_slice(),
                [IrInst::StoreLocal { val: 6, .. }]
            ));
        }
    }

    #[test]
    fn issue1006_bias_global_array_index_respects_pointer_bytes() {
        let mut f_u16_on_32bit = make_index_loop_fn(IntType::U16);
        assert!(
            !bias_global_array_index_slots(&mut f_u16_on_32bit, true, true, 4),
            "must NOT bias u16 index slot into 32-bit pointer target"
        );

        let mut f_u16_on_16bit = make_index_loop_fn(IntType::U16);
        assert!(
            bias_global_array_index_slots(&mut f_u16_on_16bit, true, true, 2),
            "u16 index slot should bias on 16-bit pointer target"
        );

        let mut f_u32_on_32bit = make_index_loop_fn(IntType::U32);
        assert!(
            bias_global_array_index_slots(&mut f_u32_on_32bit, true, true, 4),
            "u32 index slot should bias on 32-bit pointer target"
        );

        let mut f_u32_on_64bit = make_index_loop_fn(IntType::U32);
        assert!(
            !bias_global_array_index_slots(&mut f_u32_on_64bit, true, true, 8),
            "must NOT bias u32 index slot on 64-bit pointer target"
        );
    }
}
