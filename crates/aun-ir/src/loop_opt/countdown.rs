use super::*;
use crate::cfg::Cfg;
use crate::*;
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
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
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
        if !body.contains(&then_bb) || body.contains(&else_bb) {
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

        // Distinguish two uses of header-defined SSA values outside `header`:
        // - `hdr_any_used_outside`: any value (including constants) used outside `header`;
        //   forbids deleting `header` via `preheader -> then_bb`.
        // - `hdr_nonconst_used_outside`: any non-constant value (e.g. `LoadLocal`) used
        //   outside `header`; forbids rotating the backedge past `header` because subsequent
        //   iterations would read stale values from iteration 0.
        let mut hdr_all_defs: HashSet<ValueId> = HashSet::new();
        let mut hdr_nonconst_defs: HashSet<ValueId> = HashSet::new();
        for inst in &func.blocks[hdr_idx].insts {
            if let Some(d) = inst.dst() {
                hdr_all_defs.insert(d);
                if !matches!(inst, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }) {
                    hdr_nonconst_defs.insert(d);
                }
            }
        }
        let mut hdr_any_used_outside = false;
        let mut hdr_nonconst_used_outside = false;
        for bb in &func.blocks {
            if bb.id == header {
                continue;
            }
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if hdr_all_defs.contains(&v) {
                        hdr_any_used_outside = true;
                    }
                    if hdr_nonconst_defs.contains(&v) {
                        hdr_nonconst_used_outside = true;
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if hdr_all_defs.contains(&v) {
                        hdr_any_used_outside = true;
                    }
                    if hdr_nonconst_defs.contains(&v) {
                        hdr_nonconst_used_outside = true;
                    }
                }
                _ => {}
            }
        }

        let hdr_insts = &func.blocks[hdr_idx].insts;
        let mut entry_ok = false;
        if !hdr_any_used_outside {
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
        let should_rotate = !hdr_nonconst_used_outside
            && ((!hdr_any_used_outside && entry_ok) || (hdr_insts.len() <= 3 && body.len() <= 3));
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

        if !hdr_any_used_outside && entry_ok {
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

pub fn remove_dead_unreachable_blocks(func: &mut IrFunction) {
    if func.blocks.is_empty() {
        return;
    }
    let cfg = Cfg::build(func);
    func.blocks.retain(|bb| cfg.is_reachable(bb.id));
}

pub fn slot_live_out_at_exit(func: &IrFunction, cfg: &Cfg, exit_bb: BlockId, slot: SlotId) -> bool {
    let bb_idx_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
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

pub fn collect_loop_exit_blocks(cfg: &Cfg, body: &BTreeSet<BlockId>) -> Vec<BlockId> {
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

pub fn slot_live_out_at_any_exit(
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
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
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
        if then_bb != header || body.contains(&else_bb) {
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
                        if bid != latch
                            || store_pos.is_some()
                            || add1_defs.get(val) != Some(&iv_slot)
                        {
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
        let bound_const_opt = consts
            .get(&bound_val)
            .copied()
            .map(|b| if cmp_op == IrBinOp::Lt { b } else { b + 1 });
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
pub fn prove_u16_val_range(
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
        } => (
            0,
            prove_u16_val_range(func, *lhs, defs, consts, depth + 1).1,
        ),
        IrInst::BinOp {
            op: IrBinOp::Rem,
            rhs,
            ..
        } => {
            let (_, r_hi) = prove_u16_val_range(func, *rhs, defs, consts, depth + 1);
            if r_hi > 0 { (0, r_hi - 1) } else { (0, 65535) }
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
            if (*slot as usize) < func.param_count {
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
            IrInst::BinOp {
                dst: new,
                op: IrBinOp::Sub,
                ty: sty,
                lhs,
                rhs,
                ..
            },
            IrInst::StoreLocal {
                slot: stored, val, ..
            },
            IrInst::BinOp {
                dst: ne,
                op: IrBinOp::Ne,
                lhs: tested,
                rhs: zero,
                ..
            },
        ) = (
            &bb.insts[load],
            &bb.insts[dec],
            &bb.insts[store],
            &bb.insts[test],
        )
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
            && *slot as usize >= func.param_count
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
                    IrInst::LoadLocal {
                        dst: ldst, slot: s, ..
                    } if *s == slot => {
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
        bb.insts.insert(
            load,
            IrInst::ConstInt {
                dst: zero,
                ty: u8t.clone(),
                val: 0,
            },
        );
        bb.insts.insert(
            load,
            IrInst::ConstInt {
                dst: one,
                ty: u8t.clone(),
                val: 1,
            },
        );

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
