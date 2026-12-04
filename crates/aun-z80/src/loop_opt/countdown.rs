use super::*;
use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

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
