//! Interprocedural unmodified global load rematerialization (#303).
//!
//! On register-starved targets with `rematerialize_local_loads` (e.g. Z80),
//! cross-block SSA values loaded from a static global (like `let force = G_HUD.force_all;`
//! or `let mult = G_CAMPAIGN.mult;`) get demoted into local Uchiguri spill slots
//! (`ld a, (__aun_ram + 392); ld (__aun_ram + 886), a`) and reloaded from the spill slot
//! instead of the original static address.
//!
//! When whole-program mod-ref analysis proves that global `g` is never modified along any
//! path from the initial `LoadPtr(AddrGlobal(g) + off)` to any `LoadLocal(slot)` (including
//! across intervening calls that do not write `g`, or when `g` is only written at function
//! exit after the last read), this pass rematerializes the direct static load at each use
//! and eliminates the spill slot and entry copy.

mod late_loads;
mod mod_ref;
#[cfg(test)]
mod tests;

use crate::{BlockId, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator, ValueId};
use mod_ref::{GlobalEffects, WriteQuery, scalar_type_size};
use std::collections::{HashMap, HashSet, VecDeque};

/// Rematerializes single-def local slots initialized from unmodified static globals directly
/// at each `LoadLocal` site across `program`. Returns `true` if any slot was rematerialized.
pub(super) fn rematerialize_unmodified_global_locals(program: &mut IrProgram) -> bool {
    let env = GlobalEffects::compute(program);

    let mut any_changed = false;
    for func in &mut program.functions {
        any_changed |= late_loads::load_after_calls(func, &env);
    }
    for func in &mut program.functions {
        if func.blocks.len() < 2 {
            continue;
        }
        for _ in 0..3 {
            if rematerialize_in_fn(func, &env) {
                any_changed = true;
            } else {
                break;
            }
        }
    }
    any_changed
}

/// Moves loads of globals below calls that do not write them. Returns `true` on a change.
pub(crate) fn load_globals_after_calls(program: &mut IrProgram) -> bool {
    let env = GlobalEffects::compute(program);
    let mut changed = false;
    for func in &mut program.functions {
        changed |= late_loads::load_after_calls(func, &env);
    }
    changed
}

fn rematerialize_in_fn(func: &mut IrFunction, env: &GlobalEffects) -> bool {
    let global_is_volatile = &env.global_is_volatile;
    let n_slots = func.locals.len();
    let n_bbs = func.blocks.len();
    let fn_has_ptr_param = func.locals.iter().take(func.param_count).any(|l| {
        matches!(
            l.ty,
            IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::Slice { .. }
        )
    });

    let mut addr_taken = vec![false; n_slots];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    // Maps pointer SSA values to `(global_id, Option<exact_byte_offset>)`.
    // `None` means a dynamic offset within that specific global (never aliasing other globals).
    let mut ptr_global_off: HashMap<ValueId, (u32, Option<u16>)> = HashMap::new();
    let mut local_ptr: HashSet<ValueId> = HashSet::new();
    // Map `LoadPtr` dst -> `(global_id, byte_offset, ty, def_bb_idx, def_inst_idx)`
    let mut global_loads: HashMap<ValueId, (u32, u16, IrType, usize, usize)> = HashMap::new();
    let mut slot_writes: HashMap<SlotId, Vec<(usize, usize, ValueId, IrType)>> = HashMap::new();
    let mut slot_reads: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(f) = addr_taken.get_mut(*slot as usize) {
                        *f = true;
                    }
                    local_ptr.insert(*dst);
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    ptr_global_off.insert(*dst, (*global, Some(0)));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(g, off_opt)) = ptr_global_off.get(base) {
                        ptr_global_off
                            .insert(*dst, (g, off_opt.and_then(|o| o.checked_add(*byte_offset))));
                    } else if local_ptr.contains(base) {
                        local_ptr.insert(*dst);
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(g, off_opt)) = ptr_global_off.get(base) {
                        let new_off = off_opt.and_then(|off| {
                            let k = *const_ints.get(index)?;
                            if k < 0 {
                                return None;
                            }
                            let delta = (k as u32).checked_mul(u32::from(*elem_size))?;
                            let delta16 = u16::try_from(delta).ok()?;
                            off.checked_add(delta16)
                        });
                        ptr_global_off.insert(*dst, (g, new_off));
                    } else if local_ptr.contains(base) {
                        local_ptr.insert(*dst);
                    }
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } => {
                    if let Some(&(g, Some(off))) = ptr_global_off.get(addr)
                        && ty.is_scalar()
                        && !global_is_volatile.get(g as usize).copied().unwrap_or(true)
                    {
                        global_loads.insert(*dst, (g, off, ty.clone(), bi, ii));
                    }
                }
                IrInst::StoreLocal { slot, val, ty } => {
                    slot_writes
                        .entry(*slot)
                        .or_default()
                        .push((bi, ii, *val, ty.clone()));
                }
                IrInst::LoadLocal { slot, .. } => {
                    slot_reads.entry(*slot).or_default().push((bi, ii));
                }
                _ => {}
            }
        }
    }

    // Build predecessor lists for backward reachability from reads to def.
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    for (bi, bb) in func.blocks.iter().enumerate() {
        match bb.term {
            Terminator::Goto(t) => {
                if let Some(&ti) = id_to_idx.get(&t) {
                    preds[ti].push(bi);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if let Some(&ti) = id_to_idx.get(&then_bb) {
                    preds[ti].push(bi);
                }
                if else_bb != then_bb
                    && let Some(&ei) = id_to_idx.get(&else_bb)
                {
                    preds[ei].push(bi);
                }
            }
            _ => {}
        }
    }

    let writes = WriteQuery {
        effects: env,
        ptr_global_off: &ptr_global_off,
        local_ptr: &local_ptr,
        fn_has_ptr_param,
    };

    let cfg = crate::cfg::Cfg::build(func);
    let mut loop_depth = vec![0usize; n_bbs];
    let mut bb_in_call_loop = vec![false; n_bbs];
    for lp in cfg.natural_loops() {
        let loop_has_call = lp.body.iter().any(|bid| {
            id_to_idx.get(bid).is_some_and(|&bi| {
                func.blocks[bi].insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::Call { .. }
                            | IrInst::CallIndirect { .. }
                            | IrInst::ExternCall { .. }
                            | IrInst::InlineAsm(_)
                            | IrInst::StateDispatch { .. }
                            | IrInst::StateTransition { .. }
                    )
                })
            })
        });
        for &bid in &lp.body {
            if let Some(&bi) = id_to_idx.get(&bid) {
                loop_depth[bi] += 1;
                if loop_has_call {
                    bb_in_call_loop[bi] = true;
                }
            }
        }
    }

    let is_unmodified_to = |load_bb: usize,
                            load_ii: usize,
                            g: u32,
                            off: u16,
                            load_sz: u16,
                            targets: &[(usize, Option<usize>)]|
     -> bool {
        let load_bid = func.blocks[load_bb].id;
        let mut live_in = vec![false; n_bbs];
        let mut live_out = vec![false; n_bbs];
        let mut q: VecDeque<usize> = VecDeque::new();
        for &(tb, opt_ri) in targets {
            if !cfg.dominates(load_bid, func.blocks[tb].id) {
                return false;
            }
            match opt_ri {
                Some(_) => {
                    if tb != load_bb && !live_in[tb] {
                        live_in[tb] = true;
                        q.push_back(tb);
                    }
                }
                None => {
                    for &p in &preds[tb] {
                        live_out[p] = true;
                        if p != load_bb && !live_in[p] {
                            live_in[p] = true;
                            q.push_back(p);
                        }
                    }
                }
            }
        }
        while let Some(b) = q.pop_front() {
            for &p in &preds[b] {
                live_out[p] = true;
                if p != load_bb && !live_in[p] {
                    live_in[p] = true;
                    q.push_back(p);
                }
            }
        }

        for (bi, bb) in func.blocks.iter().enumerate() {
            if bi == load_bb {
                let end_i = if live_out[load_bb] {
                    bb.insts.len()
                } else {
                    targets
                        .iter()
                        .filter(|&&(tb, _)| tb == load_bb)
                        .filter_map(|&(_, ri)| ri)
                        .max()
                        .unwrap_or(0)
                };
                if end_i > load_ii + 1
                    && bb.insts[load_ii + 1..end_i]
                        .iter()
                        .any(|inst| writes.may_write(inst, g, off, load_sz))
                {
                    return false;
                }
            } else if live_out[bi] {
                if bb
                    .insts
                    .iter()
                    .any(|inst| writes.may_write(inst, g, off, load_sz))
                {
                    return false;
                }
            } else if live_in[bi] {
                let end_i = targets
                    .iter()
                    .filter(|&&(tb, _)| tb == bi)
                    .filter_map(|&(_, ri)| ri)
                    .max()
                    .unwrap_or(0);
                if bb.insts[..end_i]
                    .iter()
                    .any(|inst| writes.may_write(inst, g, off, load_sz))
                {
                    return false;
                }
            }
        }
        true
    };

    // Identify rematerializable slots:
    // 1. Full rematerialization when global `(g, off, sz)` is unmodified up to EVERY read.
    // 2. Prefix rematerialization + LCA sinking past early-return guards (#561): when a slow
    //    path call/write prevents full rematerialization, rematerialize reads whose paths from
    //    `load_bb` are unmodified (at `loop_depth <= loop_depth[load_bb]`) and sink the
    //    remaining `LoadPtr + StoreLocal` down to the dominator-tree LCA of remaining reads.
    let mut remat_slots: HashMap<SlotId, (u32, u16, IrType)> = HashMap::new();
    let mut partial_remat_reads: HashMap<(usize, usize), (u32, u16)> = HashMap::new();
    let mut sink_slot_stores: HashMap<SlotId, (usize, u32, u16, IrType)> = HashMap::new();
    let mut slot_keys: Vec<SlotId> = slot_writes.keys().copied().collect();
    slot_keys.sort_unstable();
    for slot in slot_keys {
        let writes = &slot_writes[&slot];
        let si = slot as usize;
        if si < func.param_count || si >= n_slots || addr_taken[si] || writes.len() != 1 {
            continue;
        }
        let Some(reads) = slot_reads.get(&slot) else {
            continue;
        };
        if reads.is_empty() {
            continue;
        }
        let (store_bb, _store_ii, store_val, ref store_ty) = writes[0];
        let Some(&(g, off, ref load_ty, load_bb, load_ii)) = global_loads.get(&store_val) else {
            continue;
        };
        if load_ty != store_ty || load_bb != store_bb {
            continue;
        }
        let load_sz = scalar_type_size(load_ty, env.ptr_sz).max(1);
        let has_cross_bb_read = reads.iter().any(|&(rb, _)| rb != load_bb);
        if !has_cross_bb_read {
            continue;
        }

        let all_targets: Vec<(usize, Option<usize>)> =
            reads.iter().map(|&(rb, ri)| (rb, Some(ri))).collect();
        if reads
            .iter()
            .all(|&(rb, _)| loop_depth[rb] <= loop_depth[load_bb] || bb_in_call_loop[rb])
            && is_unmodified_to(load_bb, load_ii, g, off, load_sz, &all_targets)
        {
            remat_slots.insert(slot, (g, off, load_ty.clone()));
            continue;
        }

        // Prefix rematerialization + sinking past early-return guards (#561).
        let mut prefix_reads: Vec<(usize, usize)> = Vec::new();
        let mut remaining_reads: Vec<(usize, usize)> = Vec::new();
        for &(rb, ri) in reads {
            let valid_pos = rb != load_bb || ri > load_ii;
            if valid_pos
                && loop_depth[rb] <= loop_depth[load_bb]
                && is_unmodified_to(load_bb, load_ii, g, off, load_sz, &[(rb, Some(ri))])
            {
                prefix_reads.push((rb, ri));
            } else {
                remaining_reads.push((rb, ri));
            }
        }

        if remaining_reads.is_empty() {
            remat_slots.insert(slot, (g, off, load_ty.clone()));
            continue;
        }

        // Compute dominator-tree LCA of remaining reads to see if the entry `StoreLocal` can
        // sink out of `load_bb` (e.g. past an early-return guard chain into the slow path).
        let mut lca_bid = func.blocks[remaining_reads[0].0].id;
        for &(rb, _) in &remaining_reads[1..] {
            let r_bid = func.blocks[rb].id;
            while !cfg.dominates(lca_bid, r_bid) {
                let Some(parent) = cfg.idom(lca_bid) else {
                    break;
                };
                lca_bid = parent;
            }
        }
        // Walk up the dominator tree from `lca_bid` toward `load_bb` to find the deepest
        // dominating block strictly below `load_bb` where the global is still unmodified and
        // not inside a deeper loop (#561, #579). This sinks prologue snapshots past early-return
        // guards even when the remaining post-call reads sit in blocks dominated by `bb3` below
        // the modifying call (e.g. `hud_update_time`).
        // Check if `store_val` (the `LoadPtr` in `load_bb`) is still used by another instruction
        // or terminator in `load_bb` besides `StoreLocal(slot, store_val)`. If so, sinking the
        // `StoreLocal` into a block `sink_bi` that post-dominates `load_bb` (no early-return
        // bypass) would duplicate the `LoadPtr` on 100% of paths (#603).
        let val_used_elsewhere_in_load_bb = {
            let bb = &func.blocks[load_bb];
            let mut other_use = false;
            for (ii, inst) in bb.insts.iter().enumerate() {
                if ii == _store_ii {
                    continue;
                }
                if inst.uses_val(store_val) {
                    other_use = true;
                    break;
                }
            }
            if !other_use {
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if v == store_val =>
                    {
                        other_use = true;
                    }
                    _ => {}
                }
            }
            other_use
        };
        let sink_postdominates_load_bb = |sink_bi: usize| -> bool {
            let mut seen = vec![false; n_bbs];
            let mut q = VecDeque::new();
            seen[load_bb] = true;
            q.push_back(load_bb);
            while let Some(bi) = q.pop_front() {
                if bi == sink_bi {
                    continue;
                }
                let succs = cfg.succs(func.blocks[bi].id);
                if succs.is_empty() {
                    // Found a path to a function exit that bypasses `sink_bi`.
                    return false;
                }
                for &sbid in succs {
                    if let Some(&sbi) = id_to_idx.get(&sbid)
                        && !seen[sbi]
                    {
                        seen[sbi] = true;
                        q.push_back(sbi);
                    }
                }
            }
            true
        };

        let load_bid = func.blocks[load_bb].id;
        let mut cand_bid = lca_bid;
        let mut can_sink_store = None;
        while cand_bid != load_bid {
            if let Some(&sink_bi) = id_to_idx.get(&cand_bid)
                && sink_bi != load_bb
                && cfg.dominates(load_bid, cand_bid)
                && loop_depth[sink_bi] <= loop_depth[load_bb]
                && is_unmodified_to(load_bb, load_ii, g, off, load_sz, &[(sink_bi, None)])
                && !(val_used_elsewhere_in_load_bb && sink_postdominates_load_bb(sink_bi))
            {
                can_sink_store = Some(sink_bi);
                break;
            }
            let Some(parent) = cfg.idom(cand_bid) else {
                break;
            };
            if parent == cand_bid {
                break;
            }
            cand_bid = parent;
        }

        // Apply prefix rematerialization whenever it either allows sinking the prologue spill
        // out of `load_bb` or avoids reloading from a spill slot in an early-return guard.
        if !prefix_reads.is_empty() || can_sink_store.is_some() {
            for &(rb, ri) in &prefix_reads {
                partial_remat_reads.insert((rb, ri), (g, off));
            }
            if let Some(sink_bi) = can_sink_store {
                sink_slot_stores.insert(slot, (sink_bi, g, off, load_ty.clone()));
            }
        }
    }

    if remat_slots.is_empty() && partial_remat_reads.is_empty() && sink_slot_stores.is_empty() {
        return false;
    }

    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    let mut sunk_by_bb: HashMap<usize, Vec<(SlotId, u32, u16, IrType)>> = HashMap::new();
    let mut sink_keys: Vec<SlotId> = sink_slot_stores.keys().copied().collect();
    sink_keys.sort_unstable();
    for slot in sink_keys {
        let (sink_bi, g, off, ty) = sink_slot_stores[&slot].clone();
        sunk_by_bb
            .entry(sink_bi)
            .or_default()
            .push((slot, g, off, ty));
    }

    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old.len() + 8);
        let mut sunk_inserted = false;
        let sunk_here = sunk_by_bb.remove(&bi);
        let emit_sunk = |out: &mut Vec<IrInst>,
                         items: &[(SlotId, u32, u16, IrType)],
                         alloc: &mut dyn FnMut() -> ValueId| {
            for (slot, g, off, ty) in items {
                let a0 = alloc();
                out.push(IrInst::AddrGlobal {
                    dst: a0,
                    global: *g,
                });
                let addr = if *off != 0 {
                    let a1 = alloc();
                    out.push(IrInst::FieldAddr {
                        dst: a1,
                        base: a0,
                        byte_offset: *off,
                    });
                    a1
                } else {
                    a0
                };
                let lv = alloc();
                out.push(IrInst::LoadPtr {
                    dst: lv,
                    addr,
                    ty: ty.clone(),
                    volatile: false,
                });
                out.push(IrInst::StoreLocal {
                    slot: *slot,
                    val: lv,
                    ty: ty.clone(),
                });
            }
        };
        for (ii, inst) in old.into_iter().enumerate() {
            if !sunk_inserted
                && !matches!(inst, IrInst::Phi { .. })
                && let Some(ref items) = sunk_here
            {
                emit_sunk(&mut new_insts, items, &mut alloc_val);
                sunk_inserted = true;
            }
            match inst {
                IrInst::StoreLocal { slot, .. }
                    if remat_slots.contains_key(&slot) || sink_slot_stores.contains_key(&slot) =>
                {
                    // Drop the entry spill store; original LoadPtr becomes dead for DCE.
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if remat_slots.contains_key(&slot)
                        || partial_remat_reads.contains_key(&(bi, ii)) =>
                {
                    let (g, off) = if let Some(&(g, off, _)) = remat_slots.get(&slot) {
                        (g, off)
                    } else {
                        partial_remat_reads[&(bi, ii)]
                    };
                    let a0 = alloc_val();
                    new_insts.push(IrInst::AddrGlobal { dst: a0, global: g });
                    let addr = if off != 0 {
                        let a1 = alloc_val();
                        new_insts.push(IrInst::FieldAddr {
                            dst: a1,
                            base: a0,
                            byte_offset: off,
                        });
                        a1
                    } else {
                        a0
                    };
                    new_insts.push(IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    });
                }
                other => new_insts.push(other),
            }
        }
        if !sunk_inserted && let Some(ref items) = sunk_here {
            emit_sunk(&mut new_insts, items, &mut alloc_val);
        }
        bb.insts = new_insts;
    }
    func.next_val = next_val;
    true
}
