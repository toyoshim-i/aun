//! Dominating nonzero-guard propagation (`#733`).
//!
//! Loop rotation (`rotate_counted_loops`) and countdown conversion insert fresh
//! pre-loop zero-trip guards (`if n == 0 { goto exit }`) after VRP has already
//! run. When an earlier dominating check (e.g. `if w == 0 || h == 0 { return; }`)
//! already proved the underlying immutable slot non-zero — including across
//! single-assignment widening/narrowing copies like `let n: u16 = w as u16` —
//! this pass folds the redundant zero-trip guards away and exposes
//! [`is_slot_proven_nonzero_at`] for backend loop passes such as `nested_ldir`.

use crate::cfg::Cfg;
use crate::*;
use std::collections::{HashMap, HashSet};

/// Traces `slot` backwards through single-def immutable copies / integer casts
/// (`slot = LoadLocal(src)` or `slot = Cast(LoadLocal(src))`) and returns all
/// equivalent ancestor slots (including `slot` itself) whose non-zero-ness
/// implies `slot != 0`.
///
/// A cast `from_ty -> to_ty` preserves non-zero-ness when `to_ty` is at least
/// as wide as `from_ty` (widening / same-width cast), OR when `slot` is a
/// narrowing of a value that itself was widened from `to_ty` (e.g. `u8 -> u16 -> u8`).
fn collect_nonzero_equivalent_slots(func: &IrFunction, start_slot: SlotId) -> Vec<SlotId> {
    let escaped = func.escaped_locals();
    // Count writes per slot across the function.
    let mut store_sites: HashMap<SlotId, Vec<(usize, usize, ValueId)>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, val, .. } = inst {
                store_sites.entry(*slot).or_default().push((bi, ii, *val));
            }
        }
    }

    let mut result = Vec::new();
    let mut visited = HashSet::new();
    let mut cur = start_slot;
    loop {
        if !visited.insert(cur) {
            break;
        }
        let is_param = (cur as usize) < func.param_count;
        let writes = store_sites.get(&cur).map(Vec::as_slice).unwrap_or(&[]);
        let immutable_after_def = !escaped.get(cur as usize).copied().unwrap_or(true)
            && if is_param {
                writes.is_empty()
            } else {
                writes.len() == 1
            };
        if immutable_after_def {
            result.push(cur);
        }
        // Only follow a single-def non-parameter slot back to its source slot.
        if is_param || writes.len() != 1 || escaped.get(cur as usize).copied().unwrap_or(true) {
            break;
        }
        let (bi, ii, val) = writes[0];
        let bb = &func.blocks[bi];
        let Some(next_slot) = resolve_nonzero_preserving_source(func, bb, ii, val) else {
            break;
        };
        cur = next_slot;
    }
    result
}

/// If `val` in `bb.insts[..limit]` is `LoadLocal(src)` or a non-zero-preserving
/// `Cast(LoadLocal(src))`, returns `Some(src)`.
///
/// Widening / same-width integer casts always preserve non-zero-ness. Narrowing
/// casts (e.g. `u16 -> u8` introduced by `narrow_u16_countup_ivs`) also preserve
/// non-zero-ness when the input was itself widened from a type no wider than `to_ty`
/// (either in the same block or via a single-def immutable slot like `let n: u16 = w as u16`).
fn resolve_nonzero_preserving_source(
    func: &IrFunction,
    bb: &BasicBlock,
    limit: usize,
    val: ValueId,
) -> Option<SlotId> {
    let mut cur_val = val;
    let mut cur_limit = limit;
    let mut depth = 0usize;
    while depth < 6 {
        depth += 1;
        let (def_idx, def) = bb.insts[..cur_limit]
            .iter()
            .enumerate()
            .rev()
            .find(|(_, i)| i.dst() == Some(cur_val))?;
        match def {
            IrInst::LoadLocal { slot, .. } => {
                // If this slot was just assigned in the same block (e.g. a countdown
                // counter initialized from an immutable `w` or `n = w as u16` right
                // before the zero-trip guard), forward through that store.
                if let Some((st_idx, IrInst::StoreLocal { val: st_val, .. })) =
                    bb.insts[..def_idx].iter().enumerate().rev().find(
                        |(_, i)| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == *slot),
                    )
                {
                    cur_val = *st_val;
                    cur_limit = st_idx;
                    continue;
                }
                return Some(*slot);
            }
            IrInst::Cast {
                val: inner,
                from_ty,
                to_ty,
                ..
            } => {
                if let (IrType::Int(f_int), IrType::Int(t_int)) = (from_ty, to_ty) {
                    if t_int.byte_size() >= f_int.byte_size() {
                        cur_val = *inner;
                        cur_limit = def_idx;
                        continue;
                    }
                    // Narrowing cast (e.g. u16 -> u8): check if `inner` was widened from
                    // a type <= `t_int` in the same block or via a single-def slot.
                    if let Some((in_idx, inner_def)) = bb.insts[..def_idx]
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, i)| i.dst() == Some(*inner))
                    {
                        match inner_def {
                            IrInst::Cast {
                                val: orig,
                                from_ty: IrType::Int(o_int),
                                ..
                            } if o_int.byte_size() <= t_int.byte_size() => {
                                cur_val = *orig;
                                cur_limit = in_idx;
                                continue;
                            }
                            IrInst::LoadLocal { slot: mid_slot, .. } => {
                                if let Some(orig_slot) =
                                    slot_widened_from_at_most(func, *mid_slot, t_int.byte_size())
                                {
                                    return Some(orig_slot);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Returns `Some(orig_slot)` if `mid_slot` is a non-escaped single-def local whose
/// sole assignment is a widening `Cast(LoadLocal(orig_slot), o_int -> _)` with
/// `o_int.byte_size() <= max_bytes`.
fn slot_widened_from_at_most(
    func: &IrFunction,
    mid_slot: SlotId,
    max_bytes: u16,
) -> Option<SlotId> {
    if (mid_slot as usize) < func.param_count {
        return None;
    }
    let escaped = func.escaped_locals();
    if escaped.get(mid_slot as usize).copied().unwrap_or(true) {
        return None;
    }
    let mut def_site: Option<(usize, usize, ValueId)> = None;
    for (bi, b) in func.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, val, .. } = inst
                && *slot == mid_slot
            {
                if def_site.is_some() {
                    return None;
                }
                def_site = Some((bi, ii, *val));
            }
        }
    }
    let (bi, ii, val) = def_site?;
    let b = &func.blocks[bi];
    let def = b.insts[..ii].iter().rev().find(|i| i.dst() == Some(val))?;
    if let IrInst::Cast {
        val: inner,
        from_ty: IrType::Int(o_int),
        ..
    } = def
        && o_int.byte_size() <= max_bytes
        && let Some(IrInst::LoadLocal { slot: orig, .. }) =
            b.insts[..ii].iter().rev().find(|i| i.dst() == Some(*inner))
    {
        return Some(*orig);
    }
    None
}

/// Matches a zero-test condition `cond` in `bb`:
/// returns `Some((slot, true_means_nonzero))` when `cond` is a comparison of
/// an integer `LoadLocal(slot)` (optionally widened) against constant `0`.
fn match_zero_cmp_in_bb(
    func: &IrFunction,
    bb: &BasicBlock,
    cond: ValueId,
) -> Option<(SlotId, bool)> {
    // Seed with function-wide `ConstInt`s so `ConstInt(0)` hoisted to an entry/dominating
    // block is still recognized when matching `if n != 0` inside a loop body (#823).
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
        }
    }
    let mut slot_consts: HashMap<SlotId, i64> = HashMap::new();
    let mut cmp_idx = None;
    let mut cmp_info = None;
    for (ii, inst) in bb.insts.iter().enumerate() {
        match inst {
            IrInst::ConstInt { dst, val, .. } => {
                consts.insert(*dst, *val);
            }
            IrInst::StoreLocal { slot, val, .. } => {
                if let Some(&c) = consts.get(val) {
                    slot_consts.insert(*slot, c);
                } else {
                    slot_consts.remove(slot);
                }
            }
            IrInst::LoadLocal { dst, slot, .. } => {
                if let Some(&c) = slot_consts.get(slot) {
                    consts.insert(*dst, c);
                }
            }
            IrInst::Cast { dst, val, .. } => {
                if let Some(&c) = consts.get(val) {
                    consts.insert(*dst, c);
                }
            }
            IrInst::BinOp {
                dst, op, lhs, rhs, ..
            } if *dst == cond => {
                cmp_idx = Some(ii);
                cmp_info = Some((*op, *lhs, *rhs));
            }
            _ => {}
        }
    }
    let (ii, (op, lhs, rhs)) = (cmp_idx?, cmp_info?);
    let (val_op, true_means_nonzero, needs_unsigned) = if consts.get(&rhs) == Some(&0) {
        match op {
            IrBinOp::Ne => (lhs, true, false),
            IrBinOp::Eq => (lhs, false, false),
            IrBinOp::Gt => (lhs, true, true),
            IrBinOp::Le => (lhs, false, true),
            _ => return None,
        }
    } else if consts.get(&lhs) == Some(&0) {
        match op {
            IrBinOp::Ne => (rhs, true, false),
            IrBinOp::Eq => (rhs, false, false),
            IrBinOp::Lt => (rhs, true, true),
            IrBinOp::Ge => (rhs, false, true),
            _ => return None,
        }
    } else {
        return None;
    };
    if let Some(slot) = resolve_nonzero_preserving_source(func, bb, ii, val_op) {
        if needs_unsigned {
            let is_unsigned = matches!(
                func.locals.get(slot as usize).map(|l| &l.ty),
                Some(IrType::Int(i)) if !i.is_signed()
            );
            if !is_unsigned {
                return None;
            }
        }
        return Some((slot, true_means_nonzero));
    }
    None
}

fn collect_func_consts(func: &IrFunction) -> HashMap<ValueId, (i64, IrType)> {
    let mut consts = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, ty } = inst {
                consts.insert(*dst, (*val, ty.clone()));
            }
        }
    }
    consts
}

/// Maps every non-volatile `LoadPtr` whose address is a static `AddrGlobal + FieldAddr*`
/// chain to `(global_id, byte_offset, ty, def_bb, def_inst_idx)`.
fn collect_static_global_loads(
    func: &IrFunction,
) -> HashMap<ValueId, (u32, u16, IrType, BlockId, usize)> {
    let mut g_addr: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut loads = HashMap::new();
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    g_addr.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(g, off)) = g_addr.get(base)
                        && let Some(noff) = off.checked_add(*byte_offset)
                    {
                        g_addr.insert(*dst, (g, noff));
                    }
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } => {
                    if let Some(&(g, off)) = g_addr.get(addr) {
                        loads.insert(*dst, (g, off, ty.clone(), bb.id, ii));
                    }
                }
                _ => {}
            }
        }
    }
    loads
}

fn inst_may_modify_global_mem(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::InlineAsm { .. }
            | IrInst::StateTransition { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
    )
}

/// Returns `true` when `(from_bb, from_ii)` dominates `(to_bb, to_ii)` and no CFG path
/// from `(from_bb, from_ii)` to `(to_bb, to_ii)` executes a potentially memory-modifying
/// instruction.
fn is_global_unmodified_between(
    func: &IrFunction,
    cfg: &Cfg,
    id_to_idx: &HashMap<BlockId, usize>,
    from_bb: BlockId,
    from_ii: usize,
    to_bb: BlockId,
    to_ii: usize,
) -> bool {
    if !cfg.dominates(from_bb, to_bb) {
        return false;
    }
    let (Some(&from_idx), Some(&to_idx)) = (id_to_idx.get(&from_bb), id_to_idx.get(&to_bb)) else {
        return false;
    };
    if from_bb == to_bb {
        return to_ii > from_ii
            && !func.blocks[from_idx].insts[from_ii + 1..to_ii]
                .iter()
                .any(inst_may_modify_global_mem);
    }
    if func.blocks[to_idx].insts[..to_ii]
        .iter()
        .any(inst_may_modify_global_mem)
    {
        return false;
    }
    let mut visited: HashSet<BlockId> = HashSet::new();
    let mut worklist: Vec<BlockId> = cfg.preds(to_bb).to_vec();
    if worklist.is_empty() {
        return false;
    }
    while let Some(pred) = worklist.pop() {
        if pred == from_bb {
            if func.blocks[from_idx].insts[from_ii + 1..]
                .iter()
                .any(inst_may_modify_global_mem)
            {
                return false;
            }
            continue;
        }
        if !visited.insert(pred) {
            continue;
        }
        if !cfg.dominates(from_bb, pred) {
            return false;
        }
        let Some(&pi) = id_to_idx.get(&pred) else {
            return false;
        };
        if func.blocks[pi].insts.iter().any(inst_may_modify_global_mem) {
            return false;
        }
        let ps = cfg.preds(pred);
        if ps.is_empty() {
            return false;
        }
        worklist.extend_from_slice(ps);
    }
    true
}

fn vals_equal_or_same_unmodified_global(
    func: &IrFunction,
    cfg: &Cfg,
    id_to_idx: &HashMap<BlockId, usize>,
    global_loads: &HashMap<ValueId, (u32, u16, IrType, BlockId, usize)>,
    dom_val: ValueId,
    use_val: ValueId,
) -> bool {
    if dom_val == use_val {
        return true;
    }
    let (Some((dg, doff, dty, dbb, dii)), Some((ug, uoff, uty, ubb, uii))) =
        (global_loads.get(&dom_val), global_loads.get(&use_val))
    else {
        return false;
    };
    dg == ug
        && doff == uoff
        && dty == uty
        && is_global_unmodified_between(func, cfg, id_to_idx, *dbb, *dii, *ubb, *uii)
}

/// Like `match_zero_cmp_in_bb`, but returns the raw SSA `ValueId` operand even when it
/// does not originate from a local slot (e.g. `w = op.w` via `LoadPtr`, #817), tracing
/// through same-block `StoreLocal` -> `LoadLocal` forwarding (e.g. rotated countdown loops).
fn match_zero_cmp_val_in_bb(
    bb: &BasicBlock,
    cond: ValueId,
    consts: &HashMap<ValueId, (i64, IrType)>,
) -> Option<(ValueId, bool)> {
    let mut last_store: HashMap<SlotId, ValueId> = HashMap::new();
    let mut load_fwd: HashMap<ValueId, ValueId> = HashMap::new();
    let mut cmp_info: Option<(IrBinOp, IrType, ValueId, ValueId)> = None;
    for inst in &bb.insts {
        match inst {
            IrInst::StoreLocal { slot, val, .. } => {
                let src = load_fwd.get(val).copied().unwrap_or(*val);
                last_store.insert(*slot, src);
            }
            IrInst::LoadLocal { dst, slot, .. } => {
                if let Some(&src) = last_store.get(slot) {
                    load_fwd.insert(*dst, src);
                }
            }
            IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            } if *dst == cond => {
                cmp_info = Some((*op, ty.clone(), *lhs, *rhs));
            }
            _ => {}
        }
    }
    let (op, ty, lhs, rhs) = cmp_info?;
    let resolve = |v: ValueId| load_fwd.get(&v).copied().unwrap_or(v);
    if let Some((0, cty)) = consts.get(&rhs) {
        let is_unsigned = matches!(cty, IrType::Int(i) if !i.is_signed())
            || matches!(ty, IrType::Int(i) if !i.is_signed());
        match op {
            IrBinOp::Ne => Some((resolve(lhs), true)),
            IrBinOp::Eq => Some((resolve(lhs), false)),
            IrBinOp::Gt if is_unsigned => Some((resolve(lhs), true)),
            IrBinOp::Le if is_unsigned => Some((resolve(lhs), false)),
            _ => None,
        }
    } else if let Some((0, cty)) = consts.get(&lhs) {
        let is_unsigned = matches!(cty, IrType::Int(i) if !i.is_signed())
            || matches!(ty, IrType::Int(i) if !i.is_signed());
        match op {
            IrBinOp::Ne => Some((resolve(rhs), true)),
            IrBinOp::Eq => Some((resolve(rhs), false)),
            IrBinOp::Lt if is_unsigned => Some((resolve(rhs), true)),
            IrBinOp::Ge if is_unsigned => Some((resolve(rhs), false)),
            _ => None,
        }
    } else {
        None
    }
}

fn is_val_proven_nonzero_at(
    func: &IrFunction,
    cfg: &Cfg,
    id_to_idx: &HashMap<BlockId, usize>,
    consts: &HashMap<ValueId, (i64, IrType)>,
    global_loads: &HashMap<ValueId, (u32, u16, IrType, BlockId, usize)>,
    target_bb: BlockId,
    val: ValueId,
) -> bool {
    let mut cur = target_bb;
    let mut seen = HashSet::new();
    while let Some(dom) = cfg.idom(cur) {
        if dom == cur || !seen.insert(dom) {
            break;
        }
        if let Some(&dom_idx) = id_to_idx.get(&dom) {
            let dom_bb = &func.blocks[dom_idx];
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = dom_bb.term
                && let Some((tested_val, true_means_nonzero)) =
                    match_zero_cmp_val_in_bb(dom_bb, cond, consts)
                && vals_equal_or_same_unmodified_global(
                    func,
                    cfg,
                    id_to_idx,
                    global_loads,
                    tested_val,
                    val,
                )
            {
                let nonzero_edge = if true_means_nonzero { then_bb } else { else_bb };
                let zero_edge = if true_means_nonzero { else_bb } else { then_bb };
                if nonzero_edge != zero_edge
                    && cfg.dominates(nonzero_edge, target_bb)
                    && cfg.preds(nonzero_edge) == [dom]
                {
                    return true;
                }
            }
        }
        cur = dom;
    }
    false
}

/// Returns `true` if `slot` is provably non-zero upon entering `target_bb`
/// because a strictly dominating conditional branch already filtered out `0`
/// on `slot` (or on an immutable source slot from which `slot` was copied/widened).
pub fn is_slot_proven_nonzero_at(
    func: &IrFunction,
    cfg: &Cfg,
    target_bb: BlockId,
    slot: SlotId,
) -> bool {
    let escaped = func.escaped_locals();
    let slot_escaped = escaped.get(slot as usize).copied().unwrap_or(true);
    let equiv_slots = collect_nonzero_equivalent_slots(func, slot);
    if equiv_slots.is_empty() && slot_escaped {
        return false;
    }
    let equiv_set: HashSet<SlotId> = equiv_slots.into_iter().collect();
    // #817: Also collect SSA values stored into single-store non-escaped slots in `equiv_set`
    // (e.g. `v_w = LoadPtr(&op.w); StoreLocal(w, v_w); if v_w == 0 { return; }`), so a
    // dominating check on `v_w` proves `LoadLocal(w)` non-zero downstream.
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut single_store_val: HashMap<SlotId, ValueId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot: s, val, .. } = inst
                && equiv_set.contains(s)
                && !escaped.get(*s as usize).copied().unwrap_or(false)
            {
                *store_counts.entry(*s).or_insert(0) += 1;
                single_store_val.insert(*s, *val);
            }
        }
    }
    let equiv_vals: HashSet<ValueId> = single_store_val
        .into_iter()
        .filter(|(s, _)| store_counts.get(s) == Some(&1))
        .map(|(_, v)| v)
        .collect();
    let consts = collect_func_consts(func);
    let global_loads = collect_static_global_loads(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Walk strict dominators of `target_bb`.
    let mut cur = target_bb;
    let mut seen = HashSet::new();
    while let Some(dom) = cfg.idom(cur) {
        if dom == cur || !seen.insert(dom) {
            break;
        }
        if let Some(&dom_idx) = id_to_idx.get(&dom) {
            let dom_bb = &func.blocks[dom_idx];
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = dom_bb.term
            {
                let matched_tmn = match_zero_cmp_in_bb(func, dom_bb, cond)
                    .filter(|(s, _)| equiv_set.contains(s))
                    .map(|(_, tmn)| tmn)
                    .or_else(|| {
                        match_zero_cmp_val_in_bb(dom_bb, cond, &consts)
                            .filter(|(v, _)| {
                                equiv_vals.contains(v)
                                    || equiv_vals.iter().any(|&ev| {
                                        vals_equal_or_same_unmodified_global(
                                            func,
                                            cfg,
                                            &id_to_idx,
                                            &global_loads,
                                            *v,
                                            ev,
                                        )
                                    })
                            })
                            .map(|(_, tmn)| tmn)
                    });
                if let Some(true_means_nonzero) = matched_tmn {
                    let nonzero_edge = if true_means_nonzero { then_bb } else { else_bb };
                    let zero_edge = if true_means_nonzero { else_bb } else { then_bb };
                    if nonzero_edge != zero_edge
                        && cfg.dominates(nonzero_edge, target_bb)
                        && cfg.preds(nonzero_edge) == [dom]
                    {
                        return true;
                    }
                } else if !slot_escaped
                    && let Some((tested_slot, true_means_nonzero)) =
                        match_zero_cmp_in_bb(func, dom_bb, cond)
                    && tested_slot == slot
                {
                    // #863: Multi-write non-escaped local (e.g. clamped `fill_w`) checked `!= 0`
                    // at `dom_bb`: valid whenever `slot` is never written after the compare in
                    // `dom_bb` or anywhere in the region dominated by `nonzero_edge`.
                    let nonzero_edge = if true_means_nonzero { then_bb } else { else_bb };
                    let zero_edge = if true_means_nonzero { else_bb } else { then_bb };
                    if nonzero_edge != zero_edge
                        && cfg.dominates(nonzero_edge, target_bb)
                        && cfg.preds(nonzero_edge) == [dom]
                    {
                        let cmp_pos = dom_bb
                            .insts
                            .iter()
                            .rposition(|i| i.dst() == Some(cond))
                            .unwrap_or(0);
                        let written_after_cmp = dom_bb.insts[cmp_pos + 1..]
                            .iter()
                            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot));
                        let written_in_dom_region = func.blocks.iter().any(|b| {
                            cfg.dominates(nonzero_edge, b.id)
                                && b.insts.iter().any(|i| {
                                    matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot)
                                })
                        });
                        if !written_after_cmp && !written_in_dom_region {
                            return true;
                        }
                    }
                }
            }
        }
        cur = dom;
    }
    false
}

fn is_slot_ranged_nonzero(
    func: &IrFunction,
    slot: SlotId,
    local_ranges: &HashMap<(u32, SlotId), (i64, i64)>,
) -> bool {
    if local_ranges.is_empty() {
        return false;
    }
    collect_nonzero_equivalent_slots(func, slot)
        .into_iter()
        .any(|s| {
            local_ranges
                .get(&(func.id, s))
                .is_some_and(|&(lo, hi)| lo >= 1 || hi < 0)
        })
}

/// Returns `true` when `hdr_insts` checks unsigned `0 < bound` (`init == 0`, `cmp_op == Lt`,
/// unsigned `u8`/`u16`, `rhs` loaded from a local slot or unmodified static global) and a
/// dominating check or declared range already proves `bound != 0` at `header`, so the loop is
/// guaranteed to execute at least once (`entry_ok`, #951).
pub(super) fn is_zero_init_lt_proven_entered(
    func: &IrFunction,
    cfg: &Cfg,
    header: BlockId,
    hdr_insts: &[IrInst],
    rhs: ValueId,
    local_ranges: &HashMap<(u32, SlotId), (i64, i64)>,
) -> bool {
    if let Some(bound_slot) = hdr_insts.iter().rev().find_map(|i| match i {
        IrInst::LoadLocal { dst, slot, .. } if *dst == rhs => Some(*slot),
        _ => None,
    }) {
        return is_slot_proven_nonzero_at(func, cfg, header, bound_slot)
            || is_slot_ranged_nonzero(func, bound_slot, local_ranges);
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let consts = collect_func_consts(func);
    let global_loads = collect_static_global_loads(func);
    is_val_proven_nonzero_at(func, cfg, &id_to_idx, &consts, &global_loads, header, rhs)
}

/// Folds `Branch` terminators that test `slot == 0` / `slot != 0` / `0 < slot`
/// when a dominating branch already proved `slot` (or its immutable source) non-zero.
#[cfg(test)]
pub(super) fn fold_dominated_nonzero_guards(func: &mut IrFunction) -> bool {
    fold_dominated_nonzero_guards_with_ranges(func, &HashMap::new())
}

/// Like [`fold_dominated_nonzero_guards`], also using declared parameter/local ranges
/// (`local_ranges`, e.g. `w: u8 in 1..=8`) to elide redundant zero-trip guards (#787).
pub(super) fn fold_dominated_nonzero_guards_with_ranges(
    func: &mut IrFunction,
    local_ranges: &HashMap<(u32, SlotId), (i64, i64)>,
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let cfg = Cfg::build(func);
    let consts = collect_func_consts(func);
    let global_loads = collect_static_global_loads(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut updates: Vec<(usize, BlockId)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
            && let Some((mut slot, true_means_nonzero)) = match_zero_cmp_in_bb(func, bb, cond)
        {
            // If `bb` has a sole predecessor `pred` that initialized `slot` right before
            // jumping to `bb` (e.g. a rotated loop preheader storing `cnt = w` then
            // `goto guard_bb`), forward `slot` through that store.
            let mut proven = is_slot_proven_nonzero_at(func, &cfg, bb.id, slot)
                || is_slot_ranged_nonzero(func, slot, local_ranges);
            if !proven && let Some((val, _)) = match_zero_cmp_val_in_bb(bb, cond, &consts) {
                proven = is_val_proven_nonzero_at(
                    func,
                    &cfg,
                    &id_to_idx,
                    &consts,
                    &global_loads,
                    bb.id,
                    val,
                );
            }
            if !proven
                && let [pred_id] = cfg.preds(bb.id)
                && let Some(&pred_idx) = id_to_idx.get(pred_id)
            {
                let pred_bb = &func.blocks[pred_idx];
                if let Some((st_idx, IrInst::StoreLocal { val: st_val, .. })) =
                    pred_bb.insts.iter().enumerate().rev().find(
                        |(_, i)| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot),
                    )
                    && let Some(src_slot) =
                        resolve_nonzero_preserving_source(func, pred_bb, st_idx, *st_val)
                {
                    slot = src_slot;
                    proven = is_slot_proven_nonzero_at(func, &cfg, bb.id, slot)
                        || is_slot_ranged_nonzero(func, slot, local_ranges);
                } else if let Some((_, IrInst::StoreLocal { val: st_val, .. })) =
                    pred_bb.insts.iter().enumerate().rev().find(
                        |(_, i)| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot),
                    )
                {
                    proven = is_val_proven_nonzero_at(
                        func,
                        &cfg,
                        &id_to_idx,
                        &consts,
                        &global_loads,
                        bb.id,
                        *st_val,
                    );
                }
            }
            if proven {
                let target = if true_means_nonzero { then_bb } else { else_bb };
                // Preserve the zero-trip guard block for self-looping volatile copy
                // bodies so `lower_volatile_copies` + `optimize_nested_ldir_row_loop`
                // can match the `guard -> body -> exit` pattern and then elide the
                // guard itself via `is_slot_proven_nonzero_at`.
                let target_is_volatile_loop = id_to_idx.get(&target).is_some_and(|&ti| {
                    let tb = &func.blocks[ti];
                    matches!(tb.term, Terminator::Branch { then_bb: loop_t, .. } if loop_t == tb.id)
                        && tb
                            .insts
                            .iter()
                            .any(|i| matches!(i, IrInst::LoadPtr { volatile: true, .. }))
                });
                if !target_is_volatile_loop {
                    updates.push((bi, target));
                }
            }
        } else if let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
            && let Some((val, true_means_nonzero)) = match_zero_cmp_val_in_bb(bb, cond, &consts)
            && is_val_proven_nonzero_at(func, &cfg, &id_to_idx, &consts, &global_loads, bb.id, val)
        {
            let target = if true_means_nonzero { then_bb } else { else_bb };
            let target_is_volatile_loop = id_to_idx.get(&target).is_some_and(|&ti| {
                let tb = &func.blocks[ti];
                matches!(tb.term, Terminator::Branch { then_bb: loop_t, .. } if loop_t == tb.id)
                    && tb
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadPtr { volatile: true, .. }))
            });
            if !target_is_volatile_loop {
                updates.push((bi, target));
            }
        }
    }
    if updates.is_empty() {
        return false;
    }
    for (bi, target) in updates {
        func.blocks[bi].term = Terminator::Goto(target);
    }
    crate::opt::simplify_cfg(func);
    crate::opt::dce(func);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_zero_trip_guard_dominated_by_early_return() {
        // bb0: if w == 0 { goto bb1 } else { goto bb2 }
        // bb1: return
        // bb2: n = w as u16; if (n as u8) != 0 { goto bb3 } else { goto bb4 }
        // bb3: return
        // bb4: return
        let mut f = IrFunction {
            id: 0,
            name: "f".to_string(),
            is_pub: true,
            inline_hint: InlineHint::default(),
            is_hot: false,
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "w".to_string(),
                    ty: IrType::Int(IntType::U8),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "n".to_string(),
                    ty: IrType::Int(IntType::U16),
                    mutable: false,
                },
            ],
            ret_ty: IrType::Unit,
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
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: IrType::Int(IntType::U8),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 3,
                            slot: 0,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::Cast {
                            dst: 4,
                            val: 3,
                            from_ty: IrType::Int(IntType::U8),
                            to_ty: IrType::Int(IntType::U16),
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 4,
                            ty: IrType::Int(IntType::U16),
                        },
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 1,
                            ty: IrType::Int(IntType::U16),
                        },
                        IrInst::Cast {
                            dst: 6,
                            val: 5,
                            from_ty: IrType::Int(IntType::U16),
                            to_ty: IrType::Int(IntType::U8),
                        },
                        IrInst::ConstInt {
                            dst: 7,
                            ty: IrType::Int(IntType::U8),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            lhs: 6,
                            rhs: 7,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 8,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 9,
        };
        assert!(fold_dominated_nonzero_guards(&mut f));
        assert!(matches!(
            f.blocks.iter().find(|b| b.id == 2).map(|b| &b.term),
            Some(Terminator::Goto(3)) | Some(Terminator::Return(None))
        ));
    }

    #[test]
    fn folds_zero_trip_guard_after_sunk_unmodified_global_load() {
        // bb0: v2 = LoadPtr(FieldAddr(AddrGlobal(0), 0)); if v2 == 0 { goto bb1 } else { goto bb2 }
        // bb1: return
        // bb2: v10 = LoadPtr(AddrGlobal(0)); StoreLocal(s0, v10); StorePtr(AddrGlobal(0), 0); goto bb3
        // bb3: v12 = LoadLocal(s0); if v12 != 0 { goto bb4 } else { goto bb5 }
        let mut f = IrFunction {
            id: 0,
            name: "flush".to_string(),
            is_pub: true,
            inline_hint: InlineHint::default(),
            is_hot: false,
            param_count: 0,
            locals: vec![LocalSlot {
                id: 0,
                name: "n".to_string(),
                ty: IrType::Int(IntType::U8),
                mutable: false,
            }],
            ret_ty: IrType::Unit,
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
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 0, global: 0 },
                        IrInst::FieldAddr {
                            dst: 1,
                            base: 0,
                            byte_offset: 0,
                        },
                        IrInst::LoadPtr {
                            dst: 2,
                            addr: 1,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: IrType::Int(IntType::U8),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(IntType::U8),
                            lhs: 2,
                            rhs: 3,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 5, global: 0 },
                        IrInst::LoadPtr {
                            dst: 6,
                            addr: 5,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 6,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::StorePtr {
                            addr: 1,
                            val: 3,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 0,
                            ty: IrType::Int(IntType::U8),
                        },
                        IrInst::ConstInt {
                            dst: 8,
                            ty: IrType::Int(IntType::U8),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 9,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(IntType::U8),
                            lhs: 7,
                            rhs: 8,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 9,
                        then_bb: 4,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 10,
        };
        assert!(fold_dominated_nonzero_guards(&mut f));
        assert!(
            f.blocks.iter().all(|b| b.id != 5),
            "dead zero-trip target bb5 should be folded away: {:?}",
            f.blocks
        );
    }
}
