use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

pub fn find_loop_iv_init(
    func: &IrFunction,
    cfg: &Cfg,
    preheader_id: BlockId,
    iv_slot: SlotId,
    consts: &HashMap<ValueId, i64>,
) -> Option<i64> {
    let bb_idx_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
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
pub fn loop_header_guards_iv_below(
    func: &IrFunction,
    header_id: BlockId,
    loop_body: &BTreeSet<BlockId>,
    iv_slot: SlotId,
) -> bool {
    let Some(hdr) = func.blocks.iter().find(|b| b.id == header_id) else {
        return false;
    };
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = hdr.term
    else {
        return false;
    };
    if !loop_body.contains(&then_bb) || loop_body.contains(&else_bb) {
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
            ty: IrType::Int(IntType::U8 | IntType::U16 | IntType::U32),
            lhs,
            ..
        } => *dst == cond && iv_values.contains(lhs),
        _ => false,
    })
}

pub fn find_loop_iv_upper_bound(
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
    if !loop_body.contains(&then_bb) || loop_body.contains(&else_bb) {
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

pub fn remove_dead_pure_insts(func: &mut IrFunction) {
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
                        | IrInst::LoadPtr {
                            volatile: false,
                            ..
                        }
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
    /// `(block, inst_idx, dst, field_disp, after_store)` where `field_disp` is a signed
    /// byte offset relative to `base + iv * elem_size` (e.g. `-1` for pre-decrement `arr[j - 1]`,
    /// `+3` for `arr[(j - 1) + 4]`).
    sites: Vec<(BlockId, usize, ValueId, i32, bool)>,
}

#[derive(Clone, Copy)]
struct IvCandidate {
    store_bid: BlockId,
    store_ii: usize,
    step: i64,
    step_val: ValueId,
    /// Optional 1-hop demoted SSA copy slot (`c_slot = iv ± step` in `c_bid`, then `iv = c_slot` in `latch`).
    copy_slot: Option<(SlotId, BlockId, usize)>,
}

#[allow(clippy::too_many_arguments)]
fn find_latch_iv_candidates(
    func: &IrFunction,
    cfg: &Cfg,
    bb_idx_map: &HashMap<BlockId, usize>,
    header: BlockId,
    latch: BlockId,
    body: &BTreeSet<BlockId>,
    escaped: &[bool],
    consts: &HashMap<ValueId, i64>,
    slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
) -> HashMap<SlotId, IvCandidate> {
    let mut iv_candidates: HashMap<SlotId, IvCandidate> = HashMap::new();
    let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
    let mut step_defs: HashMap<ValueId, (BlockId, IrBinOp, IrType, ValueId, ValueId)> =
        HashMap::new();
    // On register-allocating targets (`demote_cross_block_ssa == false`, e.g. ARM),
    // the header's `LoadLocal(iv_slot)` is reused directly in `latch` without a second
    // `LoadLocal` in `latch` (#349.2). Scan all blocks in `body` for `LoadLocal`s and
    // step definitions in blocks that dominate `latch`.
    for &bid in body {
        if let Some(&bi) = bb_idx_map.get(&bid) {
            let dom_latch = bid == latch || (bid != header && cfg.dominates(bid, latch));
            for inst in &func.blocks[bi].insts {
                if let IrInst::LoadLocal { dst, slot, .. } = inst {
                    local_loads.insert(*dst, *slot);
                } else if dom_latch
                    && let IrInst::BinOp {
                        dst,
                        op: op @ (IrBinOp::Add | IrBinOp::Sub),
                        ty,
                        lhs,
                        rhs,
                        ..
                    } = inst
                    && matches!(
                        ty,
                        IrType::Int(IntType::U8 | IntType::U16 | IntType::U32 | IntType::I32)
                    )
                {
                    step_defs.insert(*dst, (bid, *op, ty.clone(), *lhs, *rhs));
                }
            }
        }
    }
    let resolve_step = |slot: SlotId, val: ValueId, req_bid: BlockId| -> Option<i64> {
        let (def_bid, op, _, lhs, rhs) = step_defs.get(&val)?;
        if *def_bid != req_bid {
            return None;
        }
        match *op {
            IrBinOp::Add => {
                if local_loads.get(lhs) == Some(&slot) {
                    consts.get(rhs).copied().filter(|&s| s > 0)
                } else if local_loads.get(rhs) == Some(&slot) {
                    consts.get(lhs).copied().filter(|&s| s > 0)
                } else {
                    None
                }
            }
            IrBinOp::Sub => {
                if local_loads.get(lhs) == Some(&slot) {
                    consts
                        .get(rhs)
                        .copied()
                        .filter(|&s| s > 0)
                        .and_then(|s| s.checked_neg())
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    for (&slot, stores) in slot_stores {
        if stores.len() != 1 || (slot as usize) < escaped.len() && escaped[slot as usize] {
            continue;
        }
        let (s_bid, s_ii, next_val) = stores[0];
        if s_bid != latch && (s_bid == header || !cfg.dominates(s_bid, latch)) {
            continue;
        }
        if let Some(step) = resolve_step(slot, next_val, s_bid) {
            iv_candidates.insert(
                slot,
                IvCandidate {
                    store_bid: s_bid,
                    store_ii: s_ii,
                    step,
                    step_val: next_val,
                    copy_slot: None,
                },
            );
            continue;
        }
        // 1-hop demoted SSA copy slot: `c_slot = iv ± step` in `c_bid` (dominating `latch`),
        // then `iv = LoadLocal(c_slot)` in `latch` (#416).
        if s_bid == latch
            && let Some(&c_slot) = local_loads.get(&next_val)
            && c_slot != slot
            && ((c_slot as usize) >= escaped.len() || !escaped[c_slot as usize])
            && let Some(c_stores) = slot_stores.get(&c_slot)
            && c_stores.len() == 1
        {
            let (c_bid, c_ii, c_val) = c_stores[0];
            if c_bid != header
                && cfg.dominates(c_bid, latch)
                && let Some(step) = resolve_step(slot, c_val, c_bid)
            {
                iv_candidates.insert(
                    slot,
                    IvCandidate {
                        store_bid: s_bid,
                        store_ii: s_ii,
                        step,
                        step_val: c_val,
                        copy_slot: Some((c_slot, c_bid, c_ii)),
                    },
                );
            }
        }
    }
    iv_candidates
}

fn merge_and_cap_global_osr_groups(groups: Vec<OsrGroup>, max_ptrs: usize) -> Vec<OsrGroup> {
    type GlobalClusterKey = (u32, SlotId, u16, Option<i64>, i64);
    let mut global_buckets: HashMap<GlobalClusterKey, Vec<(u16, usize, OsrGroup)>> = HashMap::new();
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
                g.sites.iter().all(|&(_, _, _, fd, _)| {
                    fd >= 0
                        && (fd as u16)
                            .checked_add(delta)
                            .is_some_and(|sum| sum <= max_disp)
                })
            });
            if can_merge {
                let (anchor_off, cur_idx, cur_g) = cur_cluster.as_mut().unwrap();
                let delta = off - *anchor_off;
                *cur_idx = (*cur_idx).min(orig_idx);
                for (bid, ii, dst, fd, after_store) in g.sites {
                    cur_g
                        .sites
                        .push((bid, ii, dst, fd + i32::from(delta), after_store));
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
    if merged.len() > max_ptrs {
        merged.sort_by_key(|(orig_idx, g)| {
            (
                std::cmp::Reverse(g.sites.len()),
                std::cmp::Reverse(g.elem_size),
                *orig_idx,
            )
        });
        merged.truncate(max_ptrs);
        merged.sort_by_key(|(orig_idx, _)| *orig_idx);
    }
    merged.into_iter().map(|(_, g)| g).collect()
}

#[allow(clippy::too_many_arguments)]
fn iv_body_loads_only_osr(
    func: &IrFunction,
    bb_idx_map: &HashMap<BlockId, usize>,
    header: BlockId,
    body: &BTreeSet<BlockId>,
    iv_slot: SlotId,
    iv_candidates: &HashMap<SlotId, IvCandidate>,
    group_site_set: &HashSet<(BlockId, usize)>,
    val_iv: &HashMap<ValueId, (SlotId, i32, bool)>,
) -> bool {
    let cand = iv_candidates[&iv_slot];
    let step_val = cand.step_val;
    let copy_slot = cand.copy_slot.map(|(cs, _, _)| cs);
    let hdr_cond = match func.blocks[bb_idx_map[&header]].term {
        Terminator::Branch { cond, .. } => Some(cond),
        _ => None,
    };
    // Collect ALL `LoadLocal(iv_slot)` across `body` INCLUDING `header` (#356): on targets
    // with `demote_cross_block_ssa == false` (ARM), body blocks reuse the header's `LoadLocal`
    // directly across blocks without emitting their own `LoadLocal`. Also include `step_val`
    // (when pre-decremented) and derived `val_iv` offset/cast values for `iv_slot`.
    let mut iv_vals: HashSet<ValueId> = HashSet::new();
    let mut derived_vals: HashSet<ValueId> = HashSet::new();
    for &bid in body {
        let Some(&bi) = bb_idx_map.get(&bid) else {
            continue;
        };
        for inst in &func.blocks[bi].insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && (*slot == iv_slot || copy_slot == Some(*slot))
            {
                iv_vals.insert(*dst);
            }
        }
    }
    iv_vals.insert(step_val);
    for (&v, &(slot, _, _)) in val_iv {
        if slot == iv_slot && !iv_vals.contains(&v) {
            derived_vals.insert(v);
        }
    }
    // Also track widening casts of `iv_vals` / `derived_vals` inside `body`.
    for &bid in body {
        let Some(&bi) = bb_idx_map.get(&bid) else {
            continue;
        };
        for inst in &func.blocks[bi].insts {
            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U8 | IntType::U16),
                to_ty: IrType::Int(IntType::U16 | IntType::U32),
            } = inst
                && (iv_vals.contains(val) || derived_vals.contains(val))
            {
                derived_vals.insert(*dst);
            }
        }
    }
    // Check EVERY block in `func` (not just `body`) so cross-block SSA uses in post-loop exits
    // or non-rewritten array accesses (dropped by `MAX_OSR_PTRS_PER_LOOP`) are never missed (#356).
    for bb in &func.blocks {
        let bid = bb.id;
        if matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                if iv_vals.contains(&v) || derived_vals.contains(&v)
        ) {
            return false;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            let uses_iv = iv_vals.iter().any(|&v| inst.uses_val(v));
            let uses_derived = derived_vals.iter().any(|&v| inst.uses_val(v));
            if !uses_iv && !uses_derived {
                continue;
            }
            if let Some(d) = inst.dst()
                && derived_vals.contains(&d)
            {
                continue;
            }
            if uses_iv && !uses_derived {
                if bid == header
                    && hdr_cond.is_some()
                    && inst.dst() == hdr_cond
                    && matches!(
                        inst,
                        IrInst::BinOp {
                            op: IrBinOp::Lt | IrBinOp::Gt | IrBinOp::Ne,
                            ..
                        }
                    )
                {
                    continue;
                }
                if inst.dst() == Some(step_val) {
                    continue;
                }
                if bid == cand.store_bid
                    && ii == cand.store_ii
                    && matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                {
                    continue;
                }
                if let Some((cs, c_bid, c_ii)) = cand.copy_slot
                    && bid == c_bid
                    && ii == c_ii
                    && matches!(inst, IrInst::StoreLocal { slot, val, .. } if *slot == cs && *val == step_val)
                {
                    continue;
                }
            }
            if group_site_set.contains(&(bid, ii)) {
                continue;
            }
            return false;
        }
    }
    true
}

pub fn reduce_loop_index_addrs_with_globals(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
    reduce_loop_index_addrs_with_ptr_size(func, globals, is_release, 2)
}

pub fn reduce_loop_index_addrs_with_ptr_size(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
    pointer_bytes: u16,
) -> bool {
    reduce_loop_index_addrs_with_config(func, globals, is_release, pointer_bytes, 3, false)
}

pub fn reduce_loop_index_addrs_with_config(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
    pointer_bytes: u16,
    max_osr_ptrs: usize,
    osr_multi_array_unrolled: bool,
) -> bool {
    if func.blocks.is_empty() || pointer_bytes > 4 {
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
        let Some(&pre_idx) = bb_idx_map.get(&preheader_id) else {
            continue;
        };
        let pre_is_goto = matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header);
        let pre_is_single_branch = pointer_bytes >= 4
            && matches!(
                func.blocks[pre_idx].term,
                Terminator::Branch {
                    then_bb,
                    else_bb,
                    ..
                } if (then_bb == header) ^ (else_bb == header)
            );
        if !pre_is_goto && !pre_is_single_branch {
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

        let iv_candidates = find_latch_iv_candidates(
            func,
            &cfg,
            &bb_idx_map,
            header,
            latch,
            &body,
            &escaped,
            &consts,
            &slot_stores,
        );
        if iv_candidates.is_empty() {
            continue;
        }

        // Collect all IndexAddr inside `body` matching `(base_key, iv_slot, elem_size)`
        // strictly before any `latch` IV store.
        let mut init_cache: HashMap<SlotId, Option<i64>> = HashMap::new();
        let mut bound_cache: HashMap<SlotId, Option<i64>> = HashMap::new();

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
                let gid = globals
                    .get(gid as usize)
                    .and_then(|g| g.fixed_addr)
                    .and_then(|a| globals.iter().position(|o| o.fixed_addr == Some(a)))
                    .map_or(gid, |p| p as u32);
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
            struct CheckInvCtx<'a> {
                body: &'a BTreeSet<BlockId>,
                preheader_id: BlockId,
                cfg: &'a Cfg,
                def_block: &'a HashMap<ValueId, BlockId>,
                body_inst_by_dst: &'a HashMap<ValueId, (BlockId, usize, IrInst)>,
                escaped: &'a [bool],
                slot_stores: &'a HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
                addr_local_of: &'a HashMap<ValueId, SlotId>,
                local_ptr_stored_in_body: &'a HashSet<SlotId>,
            }
            fn check_inv(v: ValueId, ctx: &CheckInvCtx<'_>) -> bool {
                if ctx.def_block.get(&v).is_some_and(|db| {
                    !ctx.body.contains(db) && ctx.cfg.dominates(*db, ctx.preheader_id)
                }) {
                    return true;
                }
                let Some((_, _, inst)) = ctx.body_inst_by_dst.get(&v) else {
                    return false;
                };
                match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::AddrLocal { .. } => true,
                    IrInst::LoadLocal { slot, .. } => {
                        ((*slot as usize) >= ctx.escaped.len() || !ctx.escaped[*slot as usize])
                            && !ctx.slot_stores.contains_key(slot)
                    }
                    IrInst::LoadPtr {
                        addr,
                        volatile: false,
                        ..
                    } => {
                        if let Some(&slot) = ctx.addr_local_of.get(addr) {
                            ((slot as usize) >= ctx.escaped.len() || !ctx.escaped[slot as usize])
                                && !ctx.slot_stores.contains_key(&slot)
                                && !ctx.local_ptr_stored_in_body.contains(&slot)
                                && check_inv(*addr, ctx)
                        } else {
                            false
                        }
                    }
                    IrInst::FieldAddr { base, .. } => check_inv(*base, ctx),
                    IrInst::SlicePtr { slice, .. } => check_inv(*slice, ctx),
                    IrInst::Cast {
                        val,
                        from_ty,
                        to_ty,
                        ..
                    } if matches!(
                        from_ty,
                        IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
                            | IrType::Ref { .. }
                    ) && matches!(
                        to_ty,
                        IrType::Int(IntType::U16 | IntType::I16 | IntType::U32 | IntType::I32)
                            | IrType::Ref { .. }
                    ) =>
                    {
                        check_inv(*val, ctx)
                    }
                    _ => false,
                }
            }

            let inv_ctx = CheckInvCtx {
                body: &body,
                preheader_id,
                cfg: &cfg,
                def_block: &def_block,
                body_inst_by_dst: &body_inst_by_dst,
                escaped: &escaped,
                slot_stores: &slot_stores,
                addr_local_of: &addr_local_of,
                local_ptr_stored_in_body: &local_ptr_stored_in_body,
            };
            if !check_inv(root_v, &inv_ctx) {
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
                Some(IrInst::LoadLocal { slot, .. }) => Some((OsrBaseKey::LocalPtr(*slot), true)),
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

        // Map SSA index values in `body` -> `(iv_slot, const_elem_offset, after_store)` so
        // unrolled accesses (`buf[i]`, `buf[i + 1]`, #359) and pre-decrementing loops
        // (`while k > 0 { k -= 1; let idx = k + 4; arr[idx] = ... }`, #402, #416) share one running pointer.
        let is_before_store = |bid: BlockId, ii: usize, s_bid: BlockId, s_ii: usize| -> bool {
            if bid == s_bid {
                ii < s_ii
            } else if s_bid == latch {
                true
            } else {
                cfg.dominates(bid, s_bid)
            }
        };
        let is_after_store = |bid: BlockId, ii: usize, s_bid: BlockId, s_ii: usize| -> bool {
            if bid == s_bid {
                ii > s_ii
            } else {
                bid != header && cfg.dominates(s_bid, bid)
            }
        };
        let mut val_iv: HashMap<ValueId, (SlotId, i32, bool)> = HashMap::new();
        let copy_slot_to_iv: HashMap<SlotId, (SlotId, i64)> = iv_candidates
            .iter()
            .filter_map(|(&iv_s, c)| c.copy_slot.map(|(cs, _, _)| (cs, (iv_s, c.step))))
            .collect();
        for (&iv_s, cand) in &iv_candidates {
            if cand.step == -1 {
                val_iv.insert(cand.step_val, (iv_s, -1, false));
            }
        }
        for &bi in cfg.rpo_indices() {
            let bid = func.blocks[bi].id;
            if !body.contains(&bid) {
                continue;
            }
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if iv_candidates.contains_key(slot) => {
                        let cand = iv_candidates[slot];
                        if is_before_store(bid, ii, cand.store_bid, cand.store_ii) {
                            val_iv.insert(*dst, (*slot, 0, false));
                        } else if cand.step == -1
                            && is_after_store(bid, ii, cand.store_bid, cand.store_ii)
                        {
                            val_iv.insert(*dst, (*slot, 0, true));
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } if copy_slot_to_iv.contains_key(slot) => {
                        let (iv_s, step) = copy_slot_to_iv[slot];
                        let cand = iv_candidates[&iv_s];
                        if step == -1 && is_before_store(bid, ii, cand.store_bid, cand.store_ii) {
                            val_iv.insert(*dst, (iv_s, -1, false));
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } if iv_candidates.contains_key(slot) => {
                        let cand = iv_candidates[slot];
                        if bid == cand.store_bid
                            && ii == cand.store_ii
                            && cand.step == -1
                            && !val_iv.contains_key(val)
                        {
                            val_iv.insert(*val, (*slot, 0, true));
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Int(IntType::U8 | IntType::U16),
                        to_ty: IrType::Int(IntType::U16 | IntType::U32),
                    } => {
                        if let Some(&slot_off) = val_iv.get(val) {
                            val_iv.insert(*dst, slot_off);
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if pointer_bytes >= 4 || is_release => {
                        let pair = if let Some(&(slot, base_off, after_store)) = val_iv.get(lhs) {
                            consts
                                .get(rhs)
                                .copied()
                                .map(|k| (slot, base_off, k, after_store))
                        } else if let Some(&(slot, base_off, after_store)) = val_iv.get(rhs) {
                            consts
                                .get(lhs)
                                .copied()
                                .map(|k| (slot, base_off, k, after_store))
                        } else {
                            None
                        };
                        let max_k = match (pointer_bytes >= 4, ty) {
                            (true, _) => 1023,
                            (false, IrType::Int(it)) if it.byte_size() >= 2 => 127,
                            _ => 4,
                        };
                        if let Some((slot, base_off, k, after_store)) = pair
                            && (1..=max_k).contains(&k)
                            && (-1..=0).contains(&base_off)
                        {
                            let cand = iv_candidates[&slot];
                            let pos_ok = if after_store {
                                is_after_store(bid, ii, cand.store_bid, cand.store_ii)
                            } else {
                                is_before_store(bid, ii, cand.store_bid, cand.store_ii)
                            };
                            if pos_ok {
                                val_iv.insert(*dst, (slot, base_off + k as i32, after_store));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let max_osr_disp: i32 = if pointer_bytes >= 4 { 4095 } else { 127 };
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
                    let Some(&(iv_slot, idx_off, after_store)) = val_iv.get(index) else {
                        continue;
                    };
                    let Some(idx_byte_disp) = idx_off.checked_mul(i32::from(*elem_size)) else {
                        continue;
                    };
                    if !(-max_osr_disp..=max_osr_disp).contains(&idx_byte_disp) {
                        continue;
                    }
                    let cand = iv_candidates[&iv_slot];
                    let step = cand.step;
                    let pos_ok = if after_store {
                        is_after_store(bid, ii, cand.store_bid, cand.store_ii)
                    } else {
                        is_before_store(bid, ii, cand.store_bid, cand.store_ii)
                    };
                    if !pos_ok {
                        continue;
                    }
                    // Peel constant `FieldAddr` offsets (`<= 127` bytes so they fit Z80 `(ix+d)`)
                    // off a runtime/hoisted base pointer so sibling array fields like
                    // `T[p].pal_rb[i]` and `T[p].pal_g[i]` share a single stepped pointer (#116).
                    // Do not peel off `AddrGlobal`: `Global + off` is already a free constant
                    // symbol address (`GlobalField`) and peeling would break `ptr_in_ix` ABI.
                    let mut root_base = *base;
                    let mut field_disp = idx_byte_disp;
                    while let Some(&(inner, off)) = field_addr_of.get(&root_base) {
                        if !addr_global_of.contains_key(&inner)
                            && let Some(sum) = field_disp.checked_add(i32::from(off))
                            && (-max_osr_disp..=max_osr_disp).contains(&sum)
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
                    if step < 0 && !is_release {
                        continue;
                    }
                    let init_opt = *init_cache.entry(iv_slot).or_insert_with(|| {
                        find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts)
                    });
                    match init_opt {
                        Some(init) if init < 0 => continue,
                        Some(_) => {}
                        None => {
                            let iv_ty = func.locals.iter().find(|l| l.id == iv_slot).map(|l| &l.ty);
                            let is_u16 = matches!(iv_ty, Some(IrType::Int(IntType::U16)));
                            if !(is_u16
                                || matches!(iv_ty, Some(IrType::Int(IntType::U8)))
                                || (pointer_bytes >= 4
                                    && matches!(iv_ty, Some(IrType::Int(IntType::U32)))))
                            {
                                continue;
                            }
                            let exact_u16 = *elem_size == 1 && pointer_bytes == 2 && is_u16;
                            let guarded = (is_release && ((*len > 0 && *len <= 256) || exact_u16))
                                || loop_header_guards_iv_below(func, header, &body, iv_slot);
                            let is_inner = exact_u16
                                && !cfg
                                    .natural_loops()
                                    .iter()
                                    .any(|o| o.header != header && body.contains(&o.header));
                            if !((is_release
                                && (pointer_bytes >= 4
                                    || step == -1
                                    || is_inner
                                    || ((2..=4).contains(&step) && guarded)))
                                || (step == 1 && guarded))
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
                        groups[gi]
                            .sites
                            .push((bid, ii, *dst, field_disp, after_store));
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
                            sites: vec![(bid, ii, *dst, field_disp, after_store)],
                        });
                    }
                }
            }
        }

        // Coalesce sibling fixed-offset array fields of the same static global (e.g.
        // `P.kind[pi]`, `P.sx[pi]`, `P.vy[pi]`) sharing `(gid, iv_slot, elem_size, init, step)`
        // into one stepped base pointer with constant `(ix + d)` displacements (#185).
        groups = merge_and_cap_global_osr_groups(groups, max_osr_ptrs);

        let group_site_set: HashSet<(BlockId, usize)> = groups
            .iter()
            .flat_map(|g| g.sites.iter().map(|&(bid, ii, _, _, _)| (bid, ii)))
            .collect();
        let has_inner_loop = cfg
            .natural_loops()
            .iter()
            .any(|nl| nl.header != header && body.contains(&nl.header));
        let has_call = body
            .iter()
            .filter_map(|bid| bb_idx_map.get(bid))
            .any(|&bi| {
                func.blocks[bi]
                    .insts
                    .iter()
                    .any(|inst| matches!(inst, IrInst::Call { .. } | IrInst::ExternCall { .. }))
            });
        let iv_read_after_loop = |iv_slot: SlotId| -> bool {
            let copy_slot = iv_candidates
                .get(&iv_slot)
                .and_then(|c| c.copy_slot.map(|(cs, _, _)| cs));
            super::countdown::slot_live_out_at_any_exit(func, &cfg, &body, iv_slot)
                || copy_slot.is_some_and(|cs| {
                    super::countdown::slot_live_out_at_any_exit(func, &cfg, &body, cs)
                })
        };
        let iv_used_in_header = |iv_slot: SlotId| -> bool {
            bb_idx_map.get(&header).is_some_and(|&hbi| {
                func.blocks[hbi]
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
            })
        };
        let iv_dead_after_osr = |iv_slot: SlotId| -> bool {
            if has_inner_loop || has_call {
                return false;
            }
            let iv_ty = func.locals.iter().find(|l| l.id == iv_slot).map(|l| &l.ty);
            let is_u8_iv = matches!(iv_ty, Some(IrType::Int(IntType::U8)));
            let is_u16_iv = matches!(iv_ty, Some(IrType::Int(IntType::U16)));
            let is_u32_iv = pointer_bytes >= 4 && matches!(iv_ty, Some(IrType::Int(IntType::U32)));
            if !is_u16_iv && !is_u8_iv && !is_u32_iv {
                return false;
            }
            if is_u8_iv && (iv_used_in_header(iv_slot) || iv_read_after_loop(iv_slot)) {
                return false;
            }
            iv_body_loads_only_osr(
                func,
                &bb_idx_map,
                header,
                &body,
                iv_slot,
                &iv_candidates,
                &group_site_set,
                &val_iv,
            )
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
            if iv_read_after_loop(iv_slot) {
                return false;
            }
            let init_v = init_cache.get(&iv_slot).copied().flatten();
            let step_v = iv_candidates.get(&iv_slot).map(|c| c.step);
            let asc_ok = init_v == Some(0)
                && step_v == Some(1)
                && find_loop_iv_upper_bound(func, header, &body, iv_slot, &consts)
                    .is_some_and(|ub| (2..=255).contains(&ub));
            let dec_ok = step_v == Some(-1) && init_v.is_some_and(|v| (2..=255).contains(&v));
            if !asc_ok && !dec_ok {
                return false;
            }
            iv_body_loads_only_osr(
                func,
                &bb_idx_map,
                header,
                &body,
                iv_slot,
                &iv_candidates,
                &group_site_set,
                &val_iv,
            )
        };
        let has_ref_param = func
            .locals
            .iter()
            .take(func.param_count)
            .any(|l| matches!(l.ty, IrType::Ref { .. }));
        let multi_osr_groups = groups.len() >= 2;
        let mut dead_u8_ivs: HashSet<SlotId> = HashSet::new();
        groups.retain(|g| {
            let min_d = g.sites.iter().map(|s| s.3).min().unwrap_or(0);
            let max_d = g.sites.iter().map(|s| s.3).max().unwrap_or(0);
            if max_d.saturating_sub(min_d) > max_osr_disp {
                return false;
            }
            if is_aligned256_u8_global(g) {
                return false;
            }
            let dead = iv_dead_after_osr(g.iv_slot);
            if dead
                && !iv_used_in_header(g.iv_slot)
                && !iv_read_after_loop(g.iv_slot)
                && func.locals.iter().any(|l| {
                    l.id == g.iv_slot && matches!(l.ty, IrType::Int(IntType::U8 | IntType::U16))
                })
            {
                dead_u8_ivs.insert(g.iv_slot);
            }
            // A single-site 2-byte static/ROM table lookup when the IV stays live and IX is
            // contested would spill its pointer IV to RAM (`ld hl,(slot); inc hl; inc hl;
            // ld (slot),hl`: 17 B / 60 T vs `add hl,hl; ld de,#T; add hl,de`: 6 B / 36 T) (#194).
            if pointer_bytes <= 2
                && g.elem_size == 2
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
        // Recompute the exact set of rewritten sites AFTER `groups.retain` so `end_ptr_elig_ivs`
        // only marks an IV dead if EVERY use of that IV is actually rewritten (#356).
        let final_site_set: HashSet<(BlockId, usize)> = groups
            .iter()
            .flat_map(|g| g.sites.iter().map(|&(bid, ii, _, _, _)| (bid, ii)))
            .collect();
        let mut end_ptr_elig_ivs: HashSet<SlotId> = HashSet::new();
        if pointer_bytes >= 4 && !has_inner_loop && !has_call {
            for g in &groups {
                if g.step >= 1
                    && !iv_read_after_loop(g.iv_slot)
                    && iv_body_loads_only_osr(
                        func,
                        &bb_idx_map,
                        header,
                        &body,
                        g.iv_slot,
                        &iv_candidates,
                        &final_site_set,
                        &val_iv,
                    )
                {
                    end_ptr_elig_ivs.insert(g.iv_slot);
                }
            }
        }

        // Pre-decrementing countdown IVs (`while j > 0 { j -= 1; ... }` where every rewritten site
        // is `after_store` and `j` has no remaining body/post-loop uses, #416): sink `j -= 1` and
        // pointer decrements to the end of `latch` and shift initial pointers by `-elem_size` so
        // `rotate_counted_loops` emits a canonical `djnz` countdown latch!
        // Also sink 1-hop demoted SSA copy slots (`c_slot = j - 1` in body_entry -> `j = c_slot`
        // in latch) into `latch` so `j` isn't spilled to `c_slot` across the loop body (#416).
        let mut sink_predec_ivs: HashSet<SlotId> = HashSet::new();
        let mut sink_copy_slot_ivs: HashSet<SlotId> = HashSet::new();
        if !has_inner_loop && !has_call {
            let mut iv_all_after: HashMap<SlotId, bool> = HashMap::new();
            for g in &groups {
                if g.step == -1 {
                    let all_after = g.sites.iter().all(|s| s.4);
                    let entry = iv_all_after.entry(g.iv_slot).or_insert(true);
                    *entry &= all_after;
                }
            }
            for (iv_s, all_after) in iv_all_after {
                if !dead_u8_ivs.contains(&iv_s)
                    && !iv_read_after_loop(iv_s)
                    && iv_body_loads_only_osr(
                        func,
                        &bb_idx_map,
                        header,
                        &body,
                        iv_s,
                        &iv_candidates,
                        &final_site_set,
                        &val_iv,
                    )
                {
                    let cand = iv_candidates[&iv_s];
                    if all_after && cand.copy_slot.is_none() {
                        sink_predec_ivs.insert(iv_s);
                    } else if let Some((c_slot, _, _)) = cand.copy_slot {
                        // Only sink `c_slot` into `latch` if `c_slot` is NEVER loaded anywhere
                        // outside `body` (e.g. early-break exits reading the post-decrement value)
                        // and has no non-OSR loads inside `body` other than `latch`'s copy.
                        let c_slot_read_outside = func.blocks.iter().any(|bb| {
                            !body.contains(&bb.id)
                                && bb.insts.iter().any(|i| {
                                    matches!(i, IrInst::LoadLocal { slot, .. } if *slot == c_slot)
                                })
                        });
                        if !c_slot_read_outside {
                            sink_copy_slot_ivs.insert(iv_s);
                        }
                    }
                }
            }
        }

        // On 32-bit targets (`pointer_bytes >= 4`), hardware scaled indexing `[base, i, lsl #k]`
        // and ARM's shared-base cluster pass (#305) already handle multi-array `step == 1` loops
        // cleanly, and `AddrLocal` arrays should stay intact for SROA (#300, #332). Only keep
        // 32-bit OSR groups that either:
        // (a) eliminate the integer IV completely (`end_ptr_elig_ivs`, #349.2), or
        // (b) step a non-local pointer across an unrolled `step > 1` loop (#359.1).
        if pointer_bytes >= 4 {
            let single_group = groups.len() == 1;
            let unrolled_iv_dead = |g: &OsrGroup| {
                osr_multi_array_unrolled
                    && g.step == 2
                    && g.elem_size >= 2
                    && !has_inner_loop
                    && !has_call
                    && func
                        .locals
                        .iter()
                        .any(|l| l.id == g.iv_slot && l.ty == IrType::Int(IntType::U32))
                    && !iv_read_after_loop(g.iv_slot)
                    && iv_body_loads_only_osr(
                        func,
                        &bb_idx_map,
                        header,
                        &body,
                        g.iv_slot,
                        &iv_candidates,
                        &final_site_set,
                        &val_iv,
                    )
            };
            groups.retain(|g| {
                let is_local_arr = matches!(g.base_key, OsrBaseKey::LocalPtr(_))
                    || addr_local_of.contains_key(&g.base_val);
                if is_local_arr {
                    return false;
                }
                end_ptr_elig_ivs.contains(&g.iv_slot)
                    || (g.step > 1
                        && (g.is_runtime_ptr
                            || unrolled_iv_dead(g)
                            || (single_group && g.sites.len() >= 2)))
            });
            if groups.is_empty() {
                continue;
            }
        }

        let u16t = match pointer_bytes {
            4 => IrType::Int(IntType::U32),
            _ => IrType::Int(IntType::U16),
        };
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
                let mu =
                    materialize_in_preheader(u, body_inst_by_dst, val_map, pre_insts, alloc_val);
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

        // If `preheader_id` ended in a conditional Branch into `header` (#359), split the
        // `preheader_id -> header` edge into a dedicated preheader block so OSR init code
        // executes ONLY when entering the loop (not on the skipped branch!).
        let pre_idx = if !pre_is_goto {
            let new_bid: BlockId = func.blocks.iter().map(|b| b.id + 1).max().unwrap_or(0);
            if let Terminator::Branch {
                then_bb, else_bb, ..
            } = &mut func.blocks[pre_idx].term
            {
                if *then_bb == header {
                    *then_bb = new_bid;
                } else if *else_bb == header {
                    *else_bb = new_bid;
                }
            }
            let new_idx = func.blocks.len();
            func.blocks.push(BasicBlock {
                id: new_bid,
                insts: Vec::new(),
                term: Terminator::Goto(header),
            });
            new_idx
        } else {
            pre_idx
        };

        for g in &groups {
            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__osr_ptr_{ptr_slot}"),
                ty: u16t.clone(),
                mutable: true,
            });

            // If every site in this group shares a common signed displacement (e.g.
            // `G_HUD.score_digits[(j - 1) + 4]` where every access has `field_disp == +3`,
            // or `tmp[j - 1]` where every access has `field_disp == -1`, #416), fold
            // `min_disp` into the preheader pointer initialization so sites have `field_disp == 0`
            // (enabling 1-byte `ld a,(de)` / `ld (de),a` / `ld a,(hl)` instead of `(ix+d)`).
            let min_disp: i32 = g.sites.iter().map(|s| s.3).min().unwrap_or(0);
            let sink_predec = sink_predec_ivs.contains(&g.iv_slot);

            let base_val = match &g.base_key {
                OsrBaseKey::Global(gid) => {
                    let ga = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::AddrGlobal {
                        dst: ga,
                        global: *gid,
                    });
                    ga
                }
                OsrBaseKey::GlobalField(gid, off) => {
                    let ga = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::AddrGlobal {
                        dst: ga,
                        global: *gid,
                    });
                    let bv = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::FieldAddr {
                        dst: bv,
                        base: ga,
                        byte_offset: *off,
                    });
                    bv
                }
                OsrBaseKey::Val(v) => *v,
                OsrBaseKey::Slice(..) | OsrBaseKey::LocalPtr(..) | OsrBaseKey::BodyExpr(..) => {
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

            let eff_init = g.init.map(|v| {
                if sink_predec {
                    v.wrapping_add(g.step)
                } else {
                    v
                }
            });
            let init_ptr_val = if let Some(init) = eff_init {
                let total_byte_off = init
                    .wrapping_mul(i64::from(g.elem_size))
                    .wrapping_add(i64::from(min_disp));
                if total_byte_off == 0 {
                    base_val
                } else if total_byte_off > 0 && total_byte_off <= i64::from(u16::MAX) {
                    let bv = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::FieldAddr {
                        dst: bv,
                        base: base_val,
                        byte_offset: total_byte_off as u16,
                    });
                    bv
                } else {
                    let off_v = alloc_val();
                    let sum_v = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                        dst: off_v,
                        ty: u16t.clone(),
                        val: total_byte_off,
                    });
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
                }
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
                if sink_predec {
                    let one = alloc_val();
                    let dec_start = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                        dst: one,
                        ty: u16t.clone(),
                        val: -g.step,
                    });
                    func.blocks[pre_idx].insts.push(IrInst::BinOp {
                        dst: dec_start,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: start,
                        rhs: one,
                        site_id: 0,
                    });
                    start = dec_start;
                }
                let mut off_v = if g.elem_size == 1 {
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
                };
                if min_disp != 0 {
                    let disp_c = alloc_val();
                    let adj = alloc_val();
                    let (op, mag) = if min_disp < 0 {
                        (IrBinOp::Sub, i64::from(-min_disp))
                    } else {
                        (IrBinOp::Add, i64::from(min_disp))
                    };
                    func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                        dst: disp_c,
                        ty: u16t.clone(),
                        val: mag,
                    });
                    func.blocks[pre_idx].insts.push(IrInst::BinOp {
                        dst: adj,
                        op,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: off_v,
                        rhs: disp_c,
                        site_id: 0,
                    });
                    off_v = adj;
                }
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

            for &(bid, ii, dst, field_disp, _) in &g.sites {
                site_rewrites.entry(bid).or_default().push((
                    ii,
                    ptr_slot,
                    dst,
                    (field_disp - min_disp) as u16,
                ));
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
            let (step_op, step_mag) = if g.step < 0 {
                (IrBinOp::Sub, (-g.step).wrapping_mul(g.elem_size as i64))
            } else {
                (IrBinOp::Add, g.step.wrapping_mul(g.elem_size as i64))
            };
            inc_insts.push(IrInst::ConstInt {
                dst: step_c,
                ty: u16t.clone(),
                val: step_mag,
            });
            inc_insts.push(IrInst::BinOp {
                dst: next_p,
                op: step_op,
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

            // On 32/64-bit targets (#349.2), if `g.iv_slot` is only used by this OSR group,
            // its latch increment (`step == 1`), and the header exit comparison `iv < limit`
            // (with loop-invariant `limit` and no post-loop reads), rewrite the header check
            // to `ptr < base + limit * elem_size` and drop `iv_slot`'s latch update so the IV
            // register (e.g. `r6`) is freed for loop-body values!
            if pointer_bytes >= 4
                && g.step >= 1
                && !dead_u8_ivs.contains(&g.iv_slot)
                && end_ptr_elig_ivs.contains(&g.iv_slot)
                && let Some(&hdr_idx) = bb_idx_map.get(&header)
                && let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } = func.blocks[hdr_idx].term
                && body.contains(&then_bb)
                && !body.contains(&else_bb)
            {
                let hdr_iv_loads: Vec<(usize, ValueId, IrType)> = func.blocks[hdr_idx]
                    .insts
                    .iter()
                    .enumerate()
                    .filter_map(|(i, inst)| match inst {
                        IrInst::LoadLocal { dst, slot, ty } if *slot == g.iv_slot => {
                            Some((i, *dst, ty.clone()))
                        }
                        _ => None,
                    })
                    .collect();
                if hdr_iv_loads.len() == 1 {
                    let (ld_ii, iv_v, iv_ty) = hdr_iv_loads[0].clone();
                    let cmp_match =
                        func.blocks[hdr_idx]
                            .insts
                            .iter()
                            .enumerate()
                            .find_map(|(i, inst)| match inst {
                                IrInst::BinOp {
                                    dst,
                                    op: IrBinOp::Lt,
                                    ty: IrType::Int(IntType::U8 | IntType::U16 | IntType::U32),
                                    lhs,
                                    rhs,
                                    ..
                                } if *dst == cond && *lhs == iv_v => Some((i, *rhs)),
                                _ => None,
                            });
                    if let Some((cmp_ii, limit_v)) = cmp_match {
                        // The latch increment `iv_next = iv_v + 1` may reuse the header's load
                        // instead of reloading the slot. It dies with the dropped IV store, but
                        // every other use of `iv_v` anywhere must block the rewrite (#500 found
                        // a `Checked` increment left reading the removed load).
                        let step_def = iv_candidates.get(&g.iv_slot).map(|c| c.step_val);
                        let is_iv_increment = |inst: &IrInst| {
                            matches!(inst, IrInst::BinOp { dst, op: IrBinOp::Add, lhs, .. }
                                if Some(*dst) == step_def && *lhs == iv_v)
                        };
                        let mut iv_increment: Option<(usize, usize)> = None;
                        let mut iv_other_use = false;
                        for (bi, bb) in func.blocks.iter().enumerate() {
                            for (i, inst) in bb.insts.iter().enumerate() {
                                if (bi == hdr_idx && i == cmp_ii)
                                    || !inst.uses_val(iv_v)
                                    || final_site_set.contains(&(bb.id, i))
                                {
                                    continue;
                                }
                                if iv_increment.is_none() && is_iv_increment(inst) {
                                    iv_increment = Some((bi, i));
                                } else {
                                    iv_other_use = true;
                                }
                            }
                            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } =
                                bb.term
                                && v == iv_v
                            {
                                iv_other_use = true;
                            }
                        }
                        // Check that `limit_v` is loop-invariant (defined outside `body` dominating
                        // `preheader_id`, or a pure `ConstInt` / unmodified `LoadLocal` in `header`).
                        let pre_limit_inst: Option<Option<IrInst>> =
                            if def_block.get(&limit_v).is_some_and(|db| {
                                !body.contains(db) && cfg.dominates(*db, preheader_id)
                            }) {
                                Some(None)
                            } else {
                                func.blocks[hdr_idx]
                                    .insts
                                    .iter()
                                    .find_map(|inst| match inst {
                                        IrInst::ConstInt { dst, val, ty } if *dst == limit_v => {
                                            Some(Some(IrInst::ConstInt {
                                                dst: limit_v,
                                                val: *val,
                                                ty: ty.clone(),
                                            }))
                                        }
                                        IrInst::LoadLocal { dst, slot, ty }
                                            if *dst == limit_v
                                                && ((*slot as usize) >= escaped.len()
                                                    || !escaped[*slot as usize])
                                                && !slot_stores.contains_key(slot) =>
                                        {
                                            Some(Some(IrInst::LoadLocal {
                                                dst: limit_v,
                                                slot: *slot,
                                                ty: ty.clone(),
                                            }))
                                        }
                                        _ => None,
                                    })
                            };
                        if !iv_other_use && let Some(clone_opt) = pre_limit_inst {
                            let mut lim_pre = match clone_opt {
                                None => limit_v,
                                Some(IrInst::ConstInt { val, ty, .. }) => {
                                    let v = alloc_val();
                                    func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                                        dst: v,
                                        val,
                                        ty,
                                    });
                                    v
                                }
                                Some(IrInst::LoadLocal { slot, ty, .. }) => {
                                    let v = alloc_val();
                                    func.blocks[pre_idx].insts.push(IrInst::LoadLocal {
                                        dst: v,
                                        slot,
                                        ty,
                                    });
                                    v
                                }
                                _ => unreachable!(),
                            };
                            if iv_ty != u16t {
                                let wide = alloc_val();
                                func.blocks[pre_idx].insts.push(IrInst::Cast {
                                    dst: wide,
                                    val: lim_pre,
                                    from_ty: iv_ty,
                                    to_ty: u16t.clone(),
                                });
                                lim_pre = wide;
                            }
                            let scaled_lim = if g.elem_size == 1 {
                                lim_pre
                            } else {
                                let stride = alloc_val();
                                let prod = alloc_val();
                                func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                                    dst: stride,
                                    ty: u16t.clone(),
                                    val: i64::from(g.elem_size),
                                });
                                func.blocks[pre_idx].insts.push(IrInst::BinOp {
                                    dst: prod,
                                    op: IrBinOp::Mul,
                                    mode: ArithMode::Wrapping,
                                    ty: u16t.clone(),
                                    lhs: lim_pre,
                                    rhs: stride,
                                    site_id: 0,
                                });
                                prod
                            };
                            // The pointer starts at `base + init * elem_size + min_disp`, so
                            // the end bound carries the same shared displacement.
                            let scaled_lim = if min_disp == 0 {
                                scaled_lim
                            } else {
                                let d = alloc_val();
                                let sum = alloc_val();
                                func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                                    dst: d,
                                    ty: u16t.clone(),
                                    val: i64::from(min_disp),
                                });
                                func.blocks[pre_idx].insts.push(IrInst::BinOp {
                                    dst: sum,
                                    op: IrBinOp::Add,
                                    mode: ArithMode::Wrapping,
                                    ty: u16t.clone(),
                                    lhs: scaled_lim,
                                    rhs: d,
                                    site_id: 0,
                                });
                                sum
                            };
                            let end_ptr = alloc_val();
                            func.blocks[pre_idx].insts.push(IrInst::BinOp {
                                dst: end_ptr,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u16t.clone(),
                                lhs: base_val,
                                rhs: scaled_lim,
                                site_id: 0,
                            });
                            let hdr_ptr_v = alloc_val();
                            func.blocks[hdr_idx].insts[ld_ii] = IrInst::LoadLocal {
                                dst: hdr_ptr_v,
                                slot: ptr_slot,
                                ty: u16t.clone(),
                            };
                            func.blocks[hdr_idx].insts[cmp_ii] = IrInst::BinOp {
                                dst: cond,
                                op: IrBinOp::Lt,
                                mode: ArithMode::Wrapping,
                                ty: u16t.clone(),
                                lhs: hdr_ptr_v,
                                rhs: end_ptr,
                                site_id: 0,
                            };
                            // `iv < limit` held on entry to the body, so `iv + 1` cannot
                            // overflow: let the dead increment go with the dropped IV store.
                            if let Some((bi, i)) = iv_increment
                                && let IrInst::BinOp { mode, .. } = &mut func.blocks[bi].insts[i]
                            {
                                *mode = ArithMode::Wrapping;
                            }
                            dead_u8_ivs.insert(g.iv_slot);
                        }
                    }
                }
            }
        }

        let mut extra_before_store: HashMap<(BlockId, usize), usize> = HashMap::new();
        for (&iv_s, cand) in &iv_candidates {
            if latch_appends.contains_key(&iv_s) {
                let extra = site_rewrites.get(&cand.store_bid).map_or(0, |rs| {
                    rs.iter()
                        .filter(|&&(ii, _, _, fd)| fd > 0 && ii < cand.store_ii)
                        .count()
                });
                extra_before_store.insert((cand.store_bid, cand.store_ii), extra);
                if let Some((_, c_bid, c_ii)) = cand.copy_slot {
                    let c_extra = site_rewrites.get(&c_bid).map_or(0, |rs| {
                        rs.iter()
                            .filter(|&&(ii, _, _, fd)| fd > 0 && ii < c_ii)
                            .count()
                    });
                    extra_before_store.insert((c_bid, c_ii), c_extra);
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

        let mut by_store_block: HashMap<BlockId, Vec<(usize, bool, Vec<IrInst>)>> = HashMap::new();
        let mut sunk_to_latch: Vec<(SlotId, Vec<IrInst>)> = Vec::new();
        for (iv_s, insts) in latch_appends {
            let cand = iv_candidates[&iv_s];
            let adj_ii = cand.store_ii
                + extra_before_store
                    .get(&(cand.store_bid, cand.store_ii))
                    .copied()
                    .unwrap_or(0);
            if sink_predec_ivs.contains(&iv_s) {
                by_store_block
                    .entry(cand.store_bid)
                    .or_default()
                    .push((adj_ii, true, Vec::new()));
                sunk_to_latch.push((iv_s, insts));
            } else if sink_copy_slot_ivs.contains(&iv_s)
                && let Some((_, c_bid, c_ii)) = cand.copy_slot
            {
                // Remove the demoted `StoreLocal(c_slot, iv - 1)` in `c_bid` and replace
                // `StoreLocal(iv_s, LoadLocal(c_slot))` in `latch` with `ptr_insts` +
                // direct `iv_s = iv_s -% 1` so `iv_s` isn't spilled across the loop body (#416).
                let adj_c_ii = c_ii + extra_before_store.get(&(c_bid, c_ii)).copied().unwrap_or(0);
                by_store_block
                    .entry(c_bid)
                    .or_default()
                    .push((adj_c_ii, true, Vec::new()));
                let iv_ty = func
                    .locals
                    .iter()
                    .find(|l| l.id == iv_s)
                    .map_or_else(|| IrType::Int(IntType::U8), |l| l.ty.clone());
                let cur_iv = alloc_val();
                let one_v = alloc_val();
                let next_iv = alloc_val();
                let mut repl = insts;
                repl.push(IrInst::LoadLocal {
                    dst: cur_iv,
                    slot: iv_s,
                    ty: iv_ty.clone(),
                });
                repl.push(IrInst::ConstInt {
                    dst: one_v,
                    ty: iv_ty.clone(),
                    val: 1,
                });
                repl.push(IrInst::BinOp {
                    dst: next_iv,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: iv_ty.clone(),
                    lhs: cur_iv,
                    rhs: one_v,
                    site_id: 0,
                });
                repl.push(IrInst::StoreLocal {
                    slot: iv_s,
                    val: next_iv,
                    ty: iv_ty,
                });
                by_store_block
                    .entry(cand.store_bid)
                    .or_default()
                    .push((adj_ii, true, repl));
            } else {
                by_store_block.entry(cand.store_bid).or_default().push((
                    adj_ii,
                    dead_u8_ivs.contains(&iv_s),
                    insts,
                ));
            }
        }
        for (s_bid, mut insertions) in by_store_block {
            let Some(&s_bi) = bb_idx_map.get(&s_bid) else {
                continue;
            };
            insertions.sort_by_key(|(idx, _, _)| std::cmp::Reverse(*idx));
            for (store_idx, replace_orig, insts) in insertions {
                if replace_orig {
                    func.blocks[s_bi]
                        .insts
                        .splice(store_idx..store_idx + 1, insts);
                } else {
                    let pos = store_idx + 1;
                    func.blocks[s_bi].insts.splice(pos..pos, insts);
                }
            }
        }
        if !sunk_to_latch.is_empty()
            && let Some(&latch_idx) = bb_idx_map.get(&latch)
        {
            for (iv_s, ptr_insts) in sunk_to_latch {
                let iv_ty = func
                    .locals
                    .iter()
                    .find(|l| l.id == iv_s)
                    .map_or_else(|| IrType::Int(IntType::U8), |l| l.ty.clone());
                let cur_iv = alloc_val();
                let one_v = alloc_val();
                let next_iv = alloc_val();
                func.blocks[latch_idx].insts.extend(ptr_insts);
                func.blocks[latch_idx].insts.push(IrInst::LoadLocal {
                    dst: cur_iv,
                    slot: iv_s,
                    ty: iv_ty.clone(),
                });
                func.blocks[latch_idx].insts.push(IrInst::ConstInt {
                    dst: one_v,
                    ty: iv_ty.clone(),
                    val: 1,
                });
                func.blocks[latch_idx].insts.push(IrInst::BinOp {
                    dst: next_iv,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: iv_ty.clone(),
                    lhs: cur_iv,
                    rhs: one_v,
                    site_id: 0,
                });
                func.blocks[latch_idx].insts.push(IrInst::StoreLocal {
                    slot: iv_s,
                    val: next_iv,
                    ty: iv_ty,
                });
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

pub fn clone_pure_inst_remapped(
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
