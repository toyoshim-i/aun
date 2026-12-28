use super::*;
use crate::*;
use std::collections::{HashMap, HashSet, VecDeque};

pub(super) fn forward_and_coalesce_locals(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    if n_slots == 0 {
        return false;
    }
    let mut changed = false;

    let mut addr_taken = vec![false; n_slots];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst
                && let Some(f) = addr_taken.get_mut(*slot as usize)
            {
                *f = true;
            }
        }
    }

    // 1. Intra-BB `StoreLocal(s, v)` -> `LoadLocal(dst, s)` forwarding + same-BB dead overwrite
    let mut val_remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut defined_in_bb: HashSet<ValueId> = HashSet::new();
        let mut last_val: HashMap<SlotId, ValueId> = HashMap::new();
        let mut last_store_idx: HashMap<SlotId, usize> = HashMap::new();
        let mut drop = vec![false; bb.insts.len()];

        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                defined_in_bb.insert(d);
            }
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        if last_val.get(slot) == Some(val) {
                            drop[ii] = true;
                            changed = true;
                            continue;
                        }
                        if let Some(prev_si) = last_store_idx.insert(*slot, ii) {
                            drop[prev_si] = true;
                            changed = true;
                        }
                        if defined_in_bb.contains(val) {
                            last_val.insert(*slot, *val);
                        } else {
                            last_val.remove(slot);
                        }
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        if let Some(&pv) = last_val.get(slot) {
                            val_remap.insert(*dst, pv);
                            drop[ii] = true;
                            changed = true;
                        } else {
                            // `slot` was read before any subsequent overwrite
                            last_store_idx.remove(slot);
                            last_val.insert(*slot, *dst);
                        }
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut keep_idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[keep_idx];
                keep_idx += 1;
                keep
            });
        }
    }
    if !val_remap.is_empty() {
        apply_val_remap(func, &val_remap);
    }

    // 2. Copy-coalesce single-read non-escaping temporaries (`tmp -> dst`) directly in MIR
    for _ in 0..n_slots {
        let mut read_locs: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();
        let mut write_locs: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                inst.for_each_use(|v| *val_uses.entry(v).or_default() += 1);
                match inst {
                    IrInst::LoadLocal { slot, .. } => {
                        read_locs.entry(*slot).or_default().push((bi, ii));
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        write_locs.entry(*slot).or_default().push((bi, ii));
                    }
                    _ => {}
                }
            }
            bb.term.for_each_use(|v| {
                *val_uses.entry(v).or_default() += 1;
            });
        }

        let mut coalesce_pair: Option<(SlotId, SlotId, usize, usize)> = None;
        for s in func.param_count..n_slots {
            let tmp = s as SlotId;
            if addr_taken[s] {
                continue;
            }
            let Some(rlocs) = read_locs.get(&tmp) else {
                continue;
            };
            if rlocs.len() != 1 {
                continue;
            }
            let (rb, ri) = rlocs[0];
            let bb = &func.blocks[rb];
            let IrInst::LoadLocal { dst: v, .. } = bb.insts[ri] else {
                continue;
            };
            let Some(IrInst::StoreLocal {
                slot: dst_slot,
                val: v2,
                ..
            }) = bb.insts.get(ri + 1)
            else {
                continue;
            };
            if *v2 != v
                || *dst_slot == tmp
                || (*dst_slot as usize) < func.param_count
                || addr_taken.get(*dst_slot as usize).copied().unwrap_or(true)
                || val_uses.get(&v).copied() != Some(1)
            {
                continue;
            }
            let dst_only_written_here = write_locs
                .get(dst_slot)
                .is_some_and(|wl| wl.len() == 1 && wl[0] == (rb, ri + 1));
            let dst_read_before = read_locs.get(dst_slot).is_some_and(|dlocs| {
                dlocs
                    .iter()
                    .any(|&(db, di)| db < rb || (db == rb && di <= ri))
            });
            // Soundness: ensure NO `StoreLocal(tmp, ...)` can execute while `dst_slot` is live!
            // Compute blocks from which a `LoadLocal(dst_slot)` is reachable without first passing
            // through `rb` (the unique write of `dst_slot`), and also check `rb` after `ri + 1`.
            let tmp_clobbers_live_dst = if dst_only_written_here && !dst_read_before {
                let id_to_idx: HashMap<BlockId, usize> = func
                    .blocks
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (b.id, i))
                    .collect();
                let mut preds: Vec<Vec<usize>> = vec![Vec::new(); func.blocks.len()];
                for (bi, b) in func.blocks.iter().enumerate() {
                    match b.term {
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
                            if let Some(&ei) = id_to_idx.get(&else_bb) {
                                preds[ei].push(bi);
                            }
                        }
                        _ => {}
                    }
                }
                let mut dst_live_in = vec![false; func.blocks.len()];
                let mut dst_live_out = vec![false; func.blocks.len()];
                let mut q: VecDeque<usize> = VecDeque::new();
                if let Some(dlocs) = read_locs.get(dst_slot) {
                    for &(db, _) in dlocs {
                        if db != rb && !dst_live_in[db] {
                            dst_live_in[db] = true;
                            q.push_back(db);
                        }
                    }
                }
                while let Some(b) = q.pop_front() {
                    for &p in &preds[b] {
                        dst_live_out[p] = true;
                        if p != rb && !dst_live_in[p] {
                            dst_live_in[p] = true;
                            q.push_back(p);
                        }
                    }
                }
                write_locs.get(&tmp).is_some_and(|wlocs| {
                    wlocs.iter().any(|&(wb, wi)| {
                        if wb == rb {
                            wi > ri + 1
                                && (dst_live_out[rb]
                                    || read_locs.get(dst_slot).is_some_and(|dl| {
                                        dl.iter().any(|&(db, di)| db == rb && di > wi)
                                    }))
                        } else {
                            dst_live_out[wb]
                                || read_locs.get(dst_slot).is_some_and(|dl| {
                                    dl.iter().any(|&(db, di)| db == wb && di > wi)
                                })
                        }
                    })
                })
            } else {
                true
            };
            if dst_only_written_here && !dst_read_before && !tmp_clobbers_live_dst {
                coalesce_pair = Some((tmp, *dst_slot, rb, ri));
                break;
            }
        }
        let Some((tmp, dst_slot, rb, ri)) = coalesce_pair else {
            break;
        };
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let IrInst::StoreLocal { slot, .. } = inst
                    && *slot == tmp
                {
                    *slot = dst_slot;
                }
            }
        }
        func.blocks[rb].insts.remove(ri + 1);
        func.blocks[rb].insts.remove(ri);
        changed = true;
    }

    // 2c. Multi-read spill-to-spill copy coalescing (#303):
    // If non-param, non-escaped `dst_slot` has a single `StoreLocal(dst_slot, v)` at `(wb, wi)`
    // where `v = LoadLocal(src_slot)` in the same block `wb`, `src_slot` is non-escaped with the
    // same type, `src_slot` is not written between `li` and `wi`, `dst_slot` is not read before
    // `(wb, wi)`, and `src_slot` is never written while `dst_slot` is live, rewrite all
    // `LoadLocal(dst_slot)` -> `src_slot` and drop the copy `StoreLocal(dst_slot, v)`.
    for _ in 0..n_slots {
        let mut read_locs: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();
        let mut write_locs: HashMap<SlotId, Vec<(usize, usize)>> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { slot, .. } => {
                        read_locs.entry(*slot).or_default().push((bi, ii));
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        write_locs.entry(*slot).or_default().push((bi, ii));
                    }
                    _ => {}
                }
            }
        }
        let mut found: Option<(SlotId, SlotId, usize, usize)> = None;
        for d in func.param_count..n_slots {
            let dst_slot = d as SlotId;
            if addr_taken[d] {
                continue;
            }
            let Some(wlocs) = write_locs.get(&dst_slot) else {
                continue;
            };
            if wlocs.len() != 1 {
                continue;
            }
            let (wb, wi) = wlocs[0];
            let IrInst::StoreLocal { val: v, .. } = func.blocks[wb].insts[wi] else {
                continue;
            };
            let Some((li, src_slot)) = func.blocks[wb].insts[..wi]
                .iter()
                .enumerate()
                .rev()
                .find_map(|(idx, inst)| match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *dst == v => Some((idx, *slot)),
                    _ => None,
                })
            else {
                continue;
            };
            let s = src_slot as usize;
            if src_slot == dst_slot
                || s >= n_slots
                || addr_taken[s]
                || func.locals[s].ty != func.locals[d].ty
            {
                continue;
            }
            // No write to `src_slot` between `li` and `wi` in `wb`.
            let src_written_between = func.blocks[wb].insts[li + 1..wi]
                .iter()
                .any(|inst| matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == src_slot));
            if src_written_between {
                continue;
            }
            // `dst_slot` must not be read before `(wb, wi)` in `wb`, nor live-in to `wb`
            // (which is checked via backward liveness below).
            let dst_read_before_in_wb = read_locs
                .get(&dst_slot)
                .is_some_and(|dl| dl.iter().any(|&(db, di)| db == wb && di < wi));
            if dst_read_before_in_wb {
                continue;
            }
            let id_to_idx: HashMap<BlockId, usize> = func
                .blocks
                .iter()
                .enumerate()
                .map(|(i, b)| (b.id, i))
                .collect();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); func.blocks.len()];
            for (bi, b) in func.blocks.iter().enumerate() {
                match b.term {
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
                        if let Some(&ei) = id_to_idx.get(&else_bb) {
                            preds[ei].push(bi);
                        }
                    }
                    _ => {}
                }
            }
            let mut dst_live_in = vec![false; func.blocks.len()];
            let mut dst_live_out = vec![false; func.blocks.len()];
            let mut q: VecDeque<usize> = VecDeque::new();
            if let Some(dlocs) = read_locs.get(&dst_slot) {
                for &(db, _) in dlocs {
                    if db != wb && !dst_live_in[db] {
                        dst_live_in[db] = true;
                        q.push_back(db);
                    }
                }
            }
            while let Some(b) = q.pop_front() {
                for &p in &preds[b] {
                    dst_live_out[p] = true;
                    if p != wb && !dst_live_in[p] {
                        dst_live_in[p] = true;
                        q.push_back(p);
                    }
                }
            }
            // If `dst_slot` can be read on a path not dominated by `wb`, skip.
            if dst_live_in[0] {
                continue;
            }
            // Only coalesce when `src_slot` is already live everywhere `dst_slot` is live across
            // blocks, so coalescing never expands `src_slot`'s live range (preserving Z80 param/
            // local register allocation and Uchiguri RAM overlay sharing).
            {
                let mut src_live_in = vec![false; func.blocks.len()];
                let mut src_live_out = vec![false; func.blocks.len()];
                let mut sq: VecDeque<usize> = VecDeque::new();
                let src_def_bbs: HashSet<usize> = write_locs
                    .get(&src_slot)
                    .map(|wl| wl.iter().map(|&(b, _)| b).collect())
                    .unwrap_or_default();
                if let Some(slocs) = read_locs.get(&src_slot) {
                    for &(sb, si) in slocs {
                        let written_before = write_locs
                            .get(&src_slot)
                            .is_some_and(|wl| wl.iter().any(|&(swb, swi)| swb == sb && swi < si));
                        if !written_before && !src_live_in[sb] {
                            src_live_in[sb] = true;
                            sq.push_back(sb);
                        }
                    }
                }
                while let Some(b) = sq.pop_front() {
                    for &p in &preds[b] {
                        src_live_out[p] = true;
                        if !src_def_bbs.contains(&p) && !src_live_in[p] {
                            src_live_in[p] = true;
                            sq.push_back(p);
                        }
                    }
                }
                let expands_live_range = (0..func.blocks.len()).any(|bi| {
                    (dst_live_in[bi] && !src_live_in[bi]) || (dst_live_out[bi] && !src_live_out[bi])
                });
                if expands_live_range {
                    continue;
                }
            }
            let src_clobbers_live_dst = write_locs.get(&src_slot).is_some_and(|swlocs| {
                swlocs.iter().any(|&(swb, swi)| {
                    if swb == wb {
                        swi > wi
                            && (dst_live_out[wb]
                                || read_locs.get(&dst_slot).is_some_and(|dl| {
                                    dl.iter().any(|&(db, di)| db == wb && di > swi)
                                }))
                    } else {
                        dst_live_out[swb]
                            || read_locs
                                .get(&dst_slot)
                                .is_some_and(|dl| dl.iter().any(|&(db, di)| db == swb && di > swi))
                    }
                })
            });
            if !src_clobbers_live_dst {
                found = Some((src_slot, dst_slot, wb, wi));
                break;
            }
        }
        let Some((src_slot, dst_slot, wb, wi)) = found else {
            break;
        };
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let IrInst::LoadLocal { slot, .. } = inst
                    && *slot == dst_slot
                {
                    *slot = src_slot;
                }
            }
        }
        func.blocks[wb].insts.remove(wi);
        changed = true;
    }

    // 2b. Tail-return forwarding: if non-entry `bb` is `[v = LoadLocal(tmp); Return(Some(v))]`
    //     and `tmp` is only read there, forward predecessor `StoreLocal(tmp, val); Goto(bb)`
    //     directly into `Return(Some(val))`. Unreachable `bb` is later removed by `simplify_cfg`.
    let mut read_counts = vec![0usize; n_slots];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(c) = read_counts.get_mut(*slot as usize)
            {
                *c += 1;
            }
        }
    }
    let mut tail_candidates: Vec<(BlockId, SlotId)> = Vec::new();
    for bb in func.blocks.iter().skip(1) {
        if bb.insts.len() != 1 {
            continue;
        }
        let IrInst::LoadLocal {
            dst: v, slot: tmp, ..
        } = bb.insts[0]
        else {
            continue;
        };
        let ts = tmp as usize;
        if ts >= func.param_count
            && ts < n_slots
            && !addr_taken[ts]
            && read_counts[ts] == 1
            && matches!(bb.term, Terminator::Return(Some(rv)) if rv == v)
        {
            tail_candidates.push((bb.id, tmp));
        }
    }
    for (target_bb, tmp) in tail_candidates {
        for pbb in &mut func.blocks {
            if matches!(pbb.term, Terminator::Goto(t) if t == target_bb)
                && matches!(pbb.insts.last(), Some(IrInst::StoreLocal { slot, .. }) if *slot == tmp)
                && let Some(IrInst::StoreLocal { val, .. }) = pbb.insts.pop()
            {
                pbb.term = Terminator::Return(Some(val));
                changed = true;
            }
        }
    }

    // 3. Exact CFG Global Local DSE: backward liveness over non-escaping locals across blocks.
    let cfg = crate::cfg::Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (bi, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, bi);
    }
    let mut use_sets: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    let mut def_sets: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] && !def_sets[bi].contains(&s) {
                        use_sets[bi].insert(s);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        def_sets[bi].insert(s);
                    }
                }
                _ => {}
            }
        }
    }
    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); func.blocks.len()];
    loop {
        let mut df_changed = false;
        for &bi in cfg.rpo_indices().iter().rev() {
            let mut out = HashSet::new();
            for &succ_id in cfg.succs(func.blocks[bi].id) {
                if let Some(&sbi) = id_to_idx.get(&succ_id) {
                    out.extend(live_in[sbi].iter().copied());
                }
            }
            let mut in_set = use_sets[bi].clone();
            for &s in &out {
                if !def_sets[bi].contains(&s) {
                    in_set.insert(s);
                }
            }
            if out != live_out[bi] {
                live_out[bi] = out;
                df_changed = true;
            }
            if in_set != live_in[bi] {
                live_in[bi] = in_set;
                df_changed = true;
            }
        }
        if !df_changed {
            break;
        }
    }
    for &bi in cfg.rpo_indices() {
        let bb = &mut func.blocks[bi];
        let mut live = live_out[bi].clone();
        let mut drop = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        if !live.contains(&s) {
                            drop[ii] = true;
                            changed = true;
                        } else {
                            live.remove(&s);
                        }
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < n_slots && !addr_taken[s] {
                        live.insert(s);
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
    }

    changed
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum MemBase {
    Global(u32),
    Local(u32),
}

pub(super) fn scalar_mem_size(ty: &IrType, layout: DataLayout) -> u16 {
    match ty {
        IrType::Bool | IrType::Handle(_) => 1,
        IrType::Int(it) | IrType::Fixed { base: it, .. } => it.byte_size(),
        IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::FnPtr(_) => layout.pointer_bytes,
        _ => 0,
    }
}

pub(super) fn mem_ranges_overlap(o0: u16, s0: u16, o1: u16, s1: u16) -> bool {
    (o0 as u32) < (o1 as u32 + s1 as u32) && (o1 as u32) < (o0 as u32 + s0 as u32)
}

/// Hoists identical non-volatile scalar `LoadPtr` reads from the same `(MemBase::Global(g), off)`
/// at the start of both arms of a conditional branch (`then_bb` and `else_bb`, each with a single
/// predecessor) into the branch block so the hoisted value dominates both arms and any join (#603).
fn hoist_branch_arm_global_loads(func: &mut IrFunction, layout: DataLayout) -> HashSet<ValueId> {
    let mut hoisted_vals = HashSet::new();
    if func.blocks.len() < 3 {
        return hoisted_vals;
    }
    let cfg = crate::cfg::Cfg::build(func);
    let mut ptr_map: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    ptr_map.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(g, off)) = ptr_map.get(base)
                        && let Some(noff) = off.checked_add(*byte_offset)
                    {
                        ptr_map.insert(*dst, (g, noff));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    if let Some(&(g, off)) = ptr_map.get(base)
                        && let Some(&c_idx) = const_vals.get(index)
                        && (*len == 0 || (c_idx >= 0 && (c_idx as u32) < *len))
                        && let Some(ioff) = u16::try_from(c_idx)
                            .ok()
                            .and_then(|i| i.checked_mul(*elem_size))
                        && let Some(noff) = off.checked_add(ioff)
                    {
                        ptr_map.insert(*dst, (g, noff));
                    }
                }
                _ => {}
            }
        }
    }

    let first_global_load = |bb: &BasicBlock| -> Option<(usize, ValueId, u32, u16, IrType)> {
        for (idx, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } => {
                    let sz = scalar_mem_size(ty, layout);
                    if sz == 1
                        && let Some(&(g, off)) = ptr_map.get(addr)
                    {
                        return Some((idx, *dst, g, off, ty.clone()));
                    }
                    return None;
                }
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. } => {}
                _ => return None,
            }
        }
        None
    };

    let mut bb_idx: HashMap<BlockId, usize> = HashMap::new();
    for (i, bb) in func.blocks.iter().enumerate() {
        bb_idx.insert(bb.id, i);
    }

    struct HoistWork {
        bi: usize,
        ti: usize,
        t_idx: usize,
        ei: usize,
        e_idx: usize,
        t_dst: ValueId,
        e_dst: ValueId,
        g: u32,
        off: u16,
        ty: IrType,
    }
    let mut work: Vec<HoistWork> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let Terminator::Branch {
            then_bb, else_bb, ..
        } = bb.term
        else {
            continue;
        };
        if then_bb == else_bb {
            continue;
        }
        let (Some(&ti), Some(&ei)) = (bb_idx.get(&then_bb), bb_idx.get(&else_bb)) else {
            continue;
        };
        if cfg.reachable_preds(then_bb).len() != 1 || cfg.reachable_preds(else_bb).len() != 1 {
            continue;
        }
        let (Some((t_idx, t_dst, tg, toff, tty)), Some((e_idx, e_dst, eg, eoff, ety))) = (
            first_global_load(&func.blocks[ti]),
            first_global_load(&func.blocks[ei]),
        ) else {
            continue;
        };
        if tg == eg && toff == eoff && tty == ety {
            work.push(HoistWork {
                bi,
                ti,
                t_idx,
                ei,
                e_idx,
                t_dst,
                e_dst,
                g: tg,
                off: toff,
                ty: tty,
            });
        }
    }

    if work.is_empty() {
        return hoisted_vals;
    }

    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut drop_at: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut next_val = func.next_val;
    for HoistWork {
        bi,
        ti,
        t_idx,
        ei,
        e_idx,
        t_dst,
        e_dst,
        g,
        off,
        ty,
    } in work
    {
        // Insert before the pure condition-producing instruction (e.g. `Cmp`) immediately
        // feeding `Terminator::Branch { cond }` so backends like Z80 keep `Cmp + Branch`
        // adjacent for flag fusion (#898).
        let mut ins_pos = func.blocks[bi].insts.len();
        if let Terminator::Branch { cond, .. } = func.blocks[bi].term
            && let Some(last) = func.blocks[bi].insts.last()
            && last.dst() == Some(cond)
            && matches!(last, IrInst::BinOp { .. } | IrInst::UnOp { .. })
        {
            ins_pos -= 1;
        }
        let mut hoisted_insts = Vec::with_capacity(3);
        let addr_v = next_val;
        next_val += 1;
        hoisted_insts.push(IrInst::AddrGlobal {
            dst: addr_v,
            global: g,
        });
        let load_addr = if off == 0 {
            addr_v
        } else {
            let f_v = next_val;
            next_val += 1;
            hoisted_insts.push(IrInst::FieldAddr {
                dst: f_v,
                base: addr_v,
                byte_offset: off,
            });
            f_v
        };
        let hoisted_v = next_val;
        next_val += 1;
        hoisted_insts.push(IrInst::LoadPtr {
            dst: hoisted_v,
            addr: load_addr,
            ty,
            volatile: false,
        });
        func.blocks[bi]
            .insts
            .splice(ins_pos..ins_pos, hoisted_insts);
        drop_at.entry(ti).or_default().insert(t_idx);
        drop_at.entry(ei).or_default().insert(e_idx);
        remap.insert(t_dst, hoisted_v);
        remap.insert(e_dst, hoisted_v);
        hoisted_vals.insert(hoisted_v);
    }
    func.next_val = next_val;
    for (bi, idxs) in drop_at {
        let mut cur = 0usize;
        func.blocks[bi].insts.retain(|_| {
            let keep = !idxs.contains(&cur);
            cur += 1;
            keep
        });
    }
    apply_val_remap(func, &remap);
    hoisted_vals
}

/// Scalar store-to-load forwarding and redundant load elimination on `AddrGlobal`/`AddrLocal`
/// derived pointers. Never caches raw `ConstInt` pointers, preserving MMIO semantics.
pub(super) fn forward_memory_loads(func: &mut IrFunction, layout: DataLayout) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let hoisted_vals = hoist_branch_arm_global_loads(func, layout);
    let hoisted = !hoisted_vals.is_empty();
    let cfg = crate::cfg::Cfg::build(func);
    let rpo_indices = cfg.rpo_indices();
    if rpo_indices.is_empty() {
        return false;
    }
    let escaped_locals = func.escaped_locals();

    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut is_const_val: HashSet<ValueId> = HashSet::new();
    let mut ptr_map: HashMap<ValueId, (MemBase, u16)> = HashMap::new();
    // Maps pointer SSA values to `(root_base_val, const_byte_offset)` through `FieldAddr` chains
    // so intra-BB dead-store elimination can identify identical or provably-disjoint struct fields
    // on arbitrary base pointers (e.g. `&mut T` parameters in `#625`).
    let mut field_origin: HashMap<ValueId, (ValueId, u16)> = HashMap::new();

    for &bi in rpo_indices {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                    is_const_val.insert(*dst);
                }
                IrInst::ConstBool { dst, .. } => {
                    is_const_val.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global } => {
                    ptr_map.insert(*dst, (MemBase::Global(*global), 0));
                }
                IrInst::AddrLocal { dst, slot } => {
                    ptr_map.insert(*dst, (MemBase::Local(*slot), 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(b, off)) = ptr_map.get(base)
                        && let Some(noff) = off.checked_add(*byte_offset)
                    {
                        ptr_map.insert(*dst, (b, noff));
                    }
                    let (root, base_off) = field_origin.get(base).copied().unwrap_or((*base, 0));
                    if let Some(noff) = base_off.checked_add(*byte_offset) {
                        field_origin.insert(*dst, (root, noff));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    if let Some(&(b, off)) = ptr_map.get(base)
                        && let Some(&c_idx) = const_vals.get(index)
                        && (*len == 0 || (c_idx >= 0 && (c_idx as u32) < *len))
                        && let Some(ioff) = u16::try_from(c_idx)
                            .ok()
                            .and_then(|i| i.checked_mul(*elem_size))
                        && let Some(noff) = off.checked_add(ioff)
                    {
                        ptr_map.insert(*dst, (b, noff));
                    }
                }
                _ => {}
            }
        }
    }

    type MemState = HashMap<(MemBase, u16), (IrType, ValueId, u16)>;
    type ExactFieldState = HashMap<(ValueId, u16), (IrType, ValueId)>;
    let resolve = |mut v: ValueId, remap: &HashMap<ValueId, ValueId>| -> ValueId {
        let mut hops = 0;
        while let Some(&next) = remap.get(&v) {
            if next == v || hops > 16 {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    };

    let mut out_states: HashMap<BlockId, MemState> = HashMap::new();
    let mut out_exact_states: HashMap<BlockId, ExactFieldState> = HashMap::new();
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut drop_blocks: HashMap<usize, Vec<bool>> = HashMap::new();
    let mut changed = false;

    for &bi in rpo_indices {
        let bb = &func.blocks[bi];
        let preds = cfg.reachable_preds(bb.id);
        let mut state: MemState = if preds.len() == 1
            && preds[0] != bb.id
            && let Some(p_state) = out_states.get(&preds[0])
        {
            p_state
                .iter()
                .filter(|&(_, (_, v, _))| is_const_val.contains(v) || hoisted_vals.contains(v))
                .map(|(&k, v)| (k, v.clone()))
                .collect()
        } else if preds.len() >= 2 && preds.iter().all(|p| out_states.contains_key(p)) {
            let first = &out_states[&preds[0]];
            first
                .iter()
                .filter(|&(&(base, off), (ty, v, sz))| {
                    (is_const_val.contains(v) || hoisted_vals.contains(v))
                        && preds[1..].iter().all(|p| {
                            out_states[p]
                                .get(&(base, off))
                                .is_some_and(|(pt, pv, psz)| pt == ty && pv == v && psz == sz)
                        })
                })
                .map(|(&k, v)| (k, v.clone()))
                .collect()
        } else {
            HashMap::new()
        };

        let mut exact_state: ExactFieldState = if preds.len() == 1
            && let Some(p_exact) = out_exact_states.get(&preds[0])
        {
            p_exact.clone()
        } else {
            HashMap::new()
        };
        let mut drops = vec![false; bb.insts.len()];
        // Intra-BB dead `StorePtr` tracking (#625): stores that have not been observed by any
        // aliasing load, call, barrier, or trap instruction since they were issued.
        let mut pending_base: HashMap<(MemBase, u16), (usize, u16)> = HashMap::new();
        let mut pending_field: HashMap<(ValueId, u16), (usize, u16)> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile,
                } => {
                    let sz = scalar_mem_size(ty, layout);
                    if sz > 0
                        && let Some(&(base, off)) = ptr_map.get(addr)
                    {
                        if *volatile {
                            state.retain(|&(b, o), &mut (_, _, esz)| {
                                b != base || !mem_ranges_overlap(o, esz, off, sz)
                            });
                            exact_state.clear();
                            pending_base.clear();
                            pending_field.clear();
                        } else if let Some((cty, cval, _)) = state.get(&(base, off))
                            && cty == ty
                        {
                            remap.insert(*dst, *cval);
                            drops[ii] = true;
                            changed = true;
                        } else {
                            state.insert((base, off), (ty.clone(), *dst, sz));
                            let load_local_unaliased = matches!(
                                base,
                                MemBase::Local(s)
                                    if !escaped_locals.get(s as usize).copied().unwrap_or(true)
                            );
                            pending_base.retain(|&(b, o), &mut (_, psz)| {
                                if b == base {
                                    !mem_ranges_overlap(o, psz, off, sz)
                                } else {
                                    load_local_unaliased
                                        || matches!(
                                            (base, b),
                                            (MemBase::Global(_), MemBase::Global(_))
                                        )
                                        || matches!(
                                            b,
                                            MemBase::Local(s)
                                                if !escaped_locals
                                                    .get(s as usize)
                                                    .copied()
                                                    .unwrap_or(true)
                                        )
                                }
                            });
                            if !load_local_unaliased {
                                pending_field.clear();
                            }
                        }
                    } else if sz > 0 && !is_const_val.contains(addr) {
                        // Exact-field-origin intra-BB store-to-load / load-to-load forwarding
                        // for dynamic `IndexAddr` and `FieldAddr` chains (#361, #962).
                        // Never forward raw `ConstInt` MMIO addresses.
                        let fkey = field_origin.get(addr).copied().unwrap_or((*addr, 0));
                        if *volatile {
                            exact_state.clear();
                            pending_base.clear();
                            pending_field.clear();
                        } else if let Some((cty, cval)) = exact_state.get(&fkey)
                            && cty == ty
                        {
                            remap.insert(*dst, *cval);
                            drops[ii] = true;
                            changed = true;
                        } else {
                            exact_state.insert(fkey, (ty.clone(), *dst));
                            pending_base.retain(|&(b, _), _| {
                                matches!(
                                    b,
                                    MemBase::Local(s)
                                        if !escaped_locals.get(s as usize).copied().unwrap_or(true)
                                )
                            });
                            let (lroot, loff) = fkey;
                            pending_field.retain(|&(proot, poff), &mut (_, psz)| {
                                proot == lroot && !mem_ranges_overlap(poff, psz, loff, sz)
                            });
                        }
                    } else {
                        pending_base.clear();
                        pending_field.clear();
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } => {
                    let fkey_opt = (!is_const_val.contains(addr))
                        .then(|| field_origin.get(addr).copied().unwrap_or((*addr, 0)));
                    // #785: Drop redundant non-volatile self-copy `StorePtr(p, LoadPtr(p))`
                    // when `exact_state` still proves `*addr` holds `val` with matching `ty`.
                    if !*volatile
                        && let Some(fkey) = fkey_opt
                        && exact_state
                            .get(&fkey)
                            .is_some_and(|(cty, cval)| cty == ty && cval == val)
                    {
                        drops[ii] = true;
                        changed = true;
                        continue;
                    }
                    let sz = scalar_mem_size(ty, layout);
                    exact_state.clear();
                    if *volatile {
                        pending_base.clear();
                        pending_field.clear();
                    } else if sz > 0
                        && let Some(&(base, off)) = ptr_map.get(addr)
                    {
                        if let Some(&(prev_ii, prev_sz)) = pending_base.get(&(base, off))
                            && prev_sz <= sz
                        {
                            drops[prev_ii] = true;
                            changed = true;
                        }
                        pending_base.insert((base, off), (ii, sz));
                    } else if sz > 0
                        && let Some(fkey) = fkey_opt
                    {
                        if let Some(&(prev_ii, prev_sz)) = pending_field.get(&fkey)
                            && prev_sz <= sz
                        {
                            drops[prev_ii] = true;
                            changed = true;
                        }
                        pending_field.insert(fkey, (ii, sz));
                    } else {
                        pending_base.clear();
                        pending_field.clear();
                    }
                    if sz > 0
                        && let Some(&(base, off)) = ptr_map.get(addr)
                    {
                        state.retain(|&(b, o), &mut (_, _, esz)| {
                            if b == base {
                                !mem_ranges_overlap(o, esz, off, sz)
                            } else {
                                !matches!((base, b), (MemBase::Global(_), MemBase::Global(_)))
                            }
                        });
                        if !*volatile {
                            let resolved_val = resolve(*val, &remap);
                            state.insert((base, off), (ty.clone(), resolved_val, sz));
                        }
                    } else {
                        state.retain(|&(b, _), _| {
                            matches!(
                                b,
                                MemBase::Local(s)
                                    if !escaped_locals.get(s as usize).copied().unwrap_or(true)
                            )
                        });
                        if sz > 0
                            && !*volatile
                            && let Some(fkey) = fkey_opt
                        {
                            let resolved_val = resolve(*val, &remap);
                            exact_state.insert(fkey, (ty.clone(), resolved_val));
                        }
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    pending_base.retain(|&(b, _), _| b != MemBase::Local(*slot));
                    if escaped_locals.get(*slot as usize).copied().unwrap_or(true) {
                        pending_field.clear();
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    state.retain(|&(b, _), _| b != MemBase::Local(*slot));
                    pending_base.retain(|&(b, _), _| b != MemBase::Local(*slot));
                    if escaped_locals.get(*slot as usize).copied().unwrap_or(true) {
                        exact_state.clear();
                    }
                }
                IrInst::Phi { .. }
                | IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::AddrFn { .. }
                | IrInst::MakeSlice { .. }
                | IrInst::SlicePtr { .. }
                | IrInst::SliceLen { .. }
                | IrInst::Select { .. }
                | IrInst::FixedInt { .. }
                | IrInst::Cast { .. } => {}
                IrInst::BinOp { op, mode, .. }
                    if *mode != ArithMode::Checked
                        && !matches!(op, IrBinOp::Div | IrBinOp::Rem) => {}
                IrInst::UnOp { mode, .. } if *mode != ArithMode::Checked => {}
                IrInst::BcdRight { .. }
                | IrInst::BcdFromInt { .. }
                | IrInst::BcdChain { .. }
                | IrInst::BcdChainConst { .. }
                | IrInst::BcdShiftByte { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit
                | IrInst::DelayCycles { .. } => {
                    exact_state.clear();
                    pending_base.clear();
                    pending_field.clear();
                    state.retain(|&(b, _), _| {
                        matches!(
                            b,
                            MemBase::Local(s)
                                if !escaped_locals.get(s as usize).copied().unwrap_or(true)
                        )
                    });
                }
                IrInst::InlineAsm(_) => {
                    exact_state.clear();
                    state.clear();
                    pending_base.clear();
                    pending_field.clear();
                }
                _ => {
                    pending_base.clear();
                    pending_field.clear();
                }
            }
        }
        drop_blocks.insert(bi, drops);
        out_states.insert(bb.id, state);
        if layout.pointer_bytes <= 2 {
            exact_state.retain(|_, (ty, _)| scalar_mem_size(ty, layout) <= 1);
        }
        out_exact_states.insert(bb.id, exact_state);
    }

    if changed {
        for (bi, drops) in drop_blocks {
            if drops.iter().any(|&d| d) {
                let mut idx = 0usize;
                func.blocks[bi].insts.retain(|_| {
                    let keep = !drops[idx];
                    idx += 1;
                    keep
                });
            }
        }
        apply_val_remap(func, &remap);
    }

    changed || hoisted
}

fn decode_int_le(bytes: &[u8], off: usize, it: IntType) -> Option<i64> {
    match it {
        IntType::U8 => bytes.get(off).map(|&b| i64::from(b)),
        IntType::I8 => bytes.get(off).map(|&b| i64::from(b as i8)),
        IntType::U16 => bytes
            .get(off..off.checked_add(2)?)
            .map(|s| i64::from(u16::from_le_bytes([s[0], s[1]]))),
        IntType::I16 => bytes
            .get(off..off.checked_add(2)?)
            .map(|s| i64::from(i16::from_le_bytes([s[0], s[1]]))),
        IntType::U32 => bytes
            .get(off..off.checked_add(4)?)
            .map(|s| i64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))),
        IntType::I32 => bytes
            .get(off..off.checked_add(4)?)
            .map(|s| i64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))),
    }
}

/// Constant-folds non-volatile scalar `LoadPtr` reads from immutable ROM globals (`const`
/// aggregates / struct arrays / nested arrays) when the element/field byte offset is statically
/// known (#563).
pub(crate) fn fold_const_rom_loads(program: &mut IrProgram, cfg: &OptConfig) -> bool {
    let globals = &program.globals;
    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    const_ints.insert(*dst, *val);
                }
            }
        }
        let mut rom_addr: HashMap<ValueId, (u32, usize)> = HashMap::new();
        for _ in 0..8 {
            let before = rom_addr.len();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::AddrGlobal { dst, global } => {
                            if let Some(g) = globals.get(*global as usize)
                                && g.in_rom
                                && !g.mutable
                                && !g.volatile
                                && !g.is_extern
                                && g.fixed_addr.is_none()
                                && !g.init.is_empty()
                            {
                                rom_addr.insert(*dst, (*global, 0));
                            }
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&(gid, off)) = rom_addr.get(base)
                                && let Some(noff) = off.checked_add(*byte_offset as usize)
                            {
                                rom_addr.insert(*dst, (gid, noff));
                            }
                        }
                        IrInst::IndexAddr {
                            dst,
                            base,
                            index,
                            elem_size,
                            len,
                            ..
                        } => {
                            if let Some(&(gid, off)) = rom_addr.get(base)
                                && let Some(&idx) = const_ints.get(index)
                                && idx >= 0
                                && (idx as u64) < u64::from(*len)
                                && let Some(delta) = (idx as usize).checked_mul(*elem_size as usize)
                                && let Some(noff) = off.checked_add(delta)
                            {
                                rom_addr.insert(*dst, (gid, noff));
                            }
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } if matches!(from_ty, IrType::Ref { .. })
                            && matches!(to_ty, IrType::Ref { .. }) =>
                        {
                            if let Some(&ra) = rom_addr.get(val) {
                                rom_addr.insert(*dst, ra);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if rom_addr.len() == before {
                break;
            }
        }
        if rom_addr.is_empty() {
            continue;
        }
        let mut fn_changed = false;
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                let IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } = inst
                else {
                    continue;
                };
                let Some(&(gid, off)) = rom_addr.get(addr) else {
                    continue;
                };
                let bytes = &globals[gid as usize].init;
                let replacement = match ty {
                    IrType::Int(it)
                    | IrType::Fixed { base: it, .. }
                    | IrType::Enum { repr: it, .. } => {
                        decode_int_le(bytes, off, *it).map(|val| IrInst::ConstInt {
                            dst: *dst,
                            ty: ty.clone(),
                            val,
                        })
                    }
                    IrType::Bool => bytes.get(off).map(|&b| IrInst::ConstBool {
                        dst: *dst,
                        val: b != 0,
                    }),
                    IrType::Handle(_) => bytes.get(off).map(|&b| IrInst::ConstInt {
                        dst: *dst,
                        ty: ty.clone(),
                        val: i64::from(b),
                    }),
                    _ => None,
                };
                if let Some(new_inst) = replacement {
                    *inst = new_inst;
                    fn_changed = true;
                }
            }
        }
        if fn_changed {
            run_cleanup_loop(func, cfg);
            any_changed = true;
        }
    }
    any_changed
}

#[cfg(test)]
mod soundness_tests {
    use super::*;

    fn make_fn(
        locals: Vec<LocalSlot>,
        ret_ty: IrType,
        blocks: Vec<BasicBlock>,
        next_val: ValueId,
    ) -> IrFunction {
        IrFunction {
            id: 0,
            name: "f".into(),
            is_pub: false,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals,
            ret_ty,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
            ..Default::default()
        }
    }

    #[test]
    fn forward_memory_loads_invalidates_addr_local_on_store_local() {
        let u8t = IrType::Int(IntType::U8);
        let mut func = make_fn(
            vec![LocalSlot::new(0, "x".into(), u8t.clone(), true)],
            u8t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 2,
                    },
                    IrInst::AddrLocal { dst: 2, slot: 0 },
                    IrInst::StorePtr {
                        addr: 2,
                        val: 0,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadPtr {
                        dst: 3,
                        addr: 2,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            4,
        );
        assert!(
            !forward_memory_loads(&mut func, TargetArch::Z80.data_layout()),
            "LoadPtr after direct StoreLocal to the same slot must not forward stale pre-store value"
        );
        assert!(matches!(func.blocks[0].term, Terminator::Return(Some(3))));
    }

    #[test]
    fn forward_memory_loads_respects_m68k_4byte_pointer_overlap() {
        let u8t = IrType::Int(IntType::U8);
        let ptr_ty = IrType::Ref {
            mutable: false,
            inner: Box::new(u8t.clone()),
        };
        let mut func = make_fn(
            vec![],
            u8t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 2,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 0,
                        ty: ptr_ty,
                        volatile: false,
                    },
                    IrInst::LoadPtr {
                        dst: 3,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            4,
        );
        assert!(
            !forward_memory_loads(&mut func, TargetArch::M68k.data_layout()),
            "4-byte pointer StorePtr at offset 0 must invalidate cached byte load at offset 2 on M68k"
        );
    }

    #[test]
    fn issue361_forwards_dynamic_index_addr_store_to_load() {
        let i32t = IrType::Int(IntType::I32);
        let u32t = IrType::Int(IntType::U32);
        let mut func = make_fn(
            vec![LocalSlot::new(0, "idx".into(), u32t.clone(), false)],
            i32t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: u32t,
                    },
                    IrInst::IndexAddr {
                        dst: 2,
                        base: 0,
                        index: 1,
                        elem_size: 4,
                        len: 8,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: i32t.clone(),
                        val: 42,
                    },
                    IrInst::StorePtr {
                        addr: 2,
                        val: 3,
                        ty: i32t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 2,
                        ty: i32t,
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(4)),
            }],
            5,
        );
        assert!(
            forward_memory_loads(&mut func, TargetArch::Arm.data_layout()),
            "issue #361: StorePtr followed by LoadPtr on identical dynamic IndexAddr should forward"
        );
        assert!(matches!(func.blocks[0].term, Terminator::Return(Some(3))));
    }

    #[test]
    fn issue625_eliminates_dead_store_ptr_and_preserves_volatile_or_observed() {
        let u8t = IrType::Int(IntType::U8);
        let ptr_t = IrType::Ref {
            inner: Box::new(u8t.clone()),
            mutable: true,
        };
        let make_pair = |volatile: bool, with_call: bool| {
            let mut insts = vec![
                IrInst::LoadLocal {
                    dst: 0,
                    slot: 0,
                    ty: ptr_t.clone(),
                },
                IrInst::FieldAddr {
                    dst: 1,
                    base: 0,
                    byte_offset: 4,
                },
                IrInst::ConstInt {
                    dst: 2,
                    ty: u8t.clone(),
                    val: 0x08,
                },
                IrInst::StorePtr {
                    addr: 1,
                    val: 2,
                    ty: u8t.clone(),
                    volatile,
                },
            ];
            if with_call {
                insts.push(IrInst::Call {
                    dst: None,
                    func: 0,
                    args: vec![],
                    site_id: None,
                });
            }
            insts.extend([
                IrInst::FieldAddr {
                    dst: 3,
                    base: 0,
                    byte_offset: 4,
                },
                IrInst::ConstInt {
                    dst: 4,
                    ty: u8t.clone(),
                    val: 0x18,
                },
                IrInst::StorePtr {
                    addr: 3,
                    val: 4,
                    ty: u8t.clone(),
                    volatile,
                },
            ]);
            make_fn(
                vec![LocalSlot::new(0, "sl".into(), ptr_t.clone(), false)],
                IrType::Unit,
                vec![BasicBlock {
                    id: 0,
                    insts,
                    term: Terminator::Return(None),
                }],
                5,
            )
        };

        let mut f_dead = make_pair(false, false);
        assert!(forward_memory_loads(
            &mut f_dead,
            TargetArch::Z80.data_layout()
        ));
        let stores = f_dead.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::StorePtr { .. }))
            .count();
        assert_eq!(stores, 1, "expected dead overwritten StorePtr eliminated");

        let mut f_vol = make_pair(true, false);
        assert!(!forward_memory_loads(
            &mut f_vol,
            TargetArch::Z80.data_layout()
        ));

        let mut f_call = make_pair(false, true);
        assert!(!forward_memory_loads(
            &mut f_call,
            TargetArch::Z80.data_layout()
        ));
    }

    #[test]
    fn issue603_hoists_branch_arm_global_loads_and_eliminates_join_reload() {
        // Diamond CFG: bb0 branches to bb1/bb2, both load non-volatile global 0 (u8),
        // then join at bb3 which reloads global 0 a 3rd time. All 3 loads must collapse to 1.
        let u8t = IrType::Int(IntType::U8);
        let mut func = make_fn(
            vec![LocalSlot::new(0, "cond".into(), IrType::Bool, false)],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Bool,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 1, global: 0 },
                        IrInst::LoadPtr {
                            dst: 2,
                            addr: 1,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 3, global: 0 },
                        IrInst::LoadPtr {
                            dst: 4,
                            addr: 3,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::Phi {
                            dst: 5,
                            ty: u8t.clone(),
                            incoming: vec![(1, 2), (2, 4)],
                        },
                        IrInst::AddrGlobal { dst: 6, global: 0 },
                        IrInst::LoadPtr {
                            dst: 7,
                            addr: 6,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 5,
                            rhs: 7,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(8)),
                },
            ],
            9,
        );
        assert!(forward_memory_loads(
            &mut func,
            TargetArch::Z80.data_layout()
        ));
        let total_loads: usize = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .count();
        assert_eq!(
            total_loads, 1,
            "issue #603: expected branch-arm hoisting + join CSE to leave 1 LoadPtr"
        );
    }

    #[test]
    fn issue962_forwards_distinct_field_addr_rmw_and_drops_dead_first_store() {
        let u8t = IrType::Int(IntType::U8);
        let ptr_t = IrType::Ref {
            inner: Box::new(u8t.clone()),
            mutable: true,
        };
        let mut func = make_fn(
            vec![LocalSlot::new(0, "p".into(), ptr_t.clone(), false)],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ptr_t,
                    },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 1,
                    },
                    IrInst::LoadPtr {
                        dst: 2,
                        addr: 1,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 0xFE,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::StorePtr {
                        addr: 1,
                        val: 4,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    // Separate FieldAddr ValueId (5) for the same `(0, 1)` byte.
                    IrInst::FieldAddr {
                        dst: 5,
                        base: 0,
                        byte_offset: 1,
                    },
                    IrInst::LoadPtr {
                        dst: 6,
                        addr: 5,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 0xFD,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 7,
                        site_id: 0,
                    },
                    IrInst::StorePtr {
                        addr: 5,
                        val: 8,
                        ty: u8t,
                        volatile: false,
                    },
                ],
                term: Terminator::Return(None),
            }],
            9,
        );
        assert!(forward_memory_loads(
            &mut func,
            TargetArch::Z80.data_layout()
        ));
        let loads = func.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
            .count();
        let stores = func.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::StorePtr { .. }))
            .count();
        assert_eq!(loads, 1, "expected second FieldAddr LoadPtr forwarded");
        assert_eq!(stores, 1, "expected first dead StorePtr eliminated");
    }
}
