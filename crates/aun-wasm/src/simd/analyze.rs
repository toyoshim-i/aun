use super::*;

pub(super) fn analyze_simd_loop(
    f: &IrFunction,
    locs: &FnLocals,
    bb_map: &HashMap<BlockId, usize>,
    header: BlockId,
    exit: BlockId,
    body_blocks: &[BlockId],
) -> Option<SimdLoopPlan> {
    if body_blocks.is_empty() || body_blocks.len() > 12 || body_blocks[0] != header {
        return None;
    }
    let loop_bb_set: HashSet<BlockId> = body_blocks.iter().copied().collect();

    // Build value-def map, constant map, and base-provenance map across the whole function.
    let mut def_inst: HashMap<ValueId, &IrInst> = HashMap::new();
    let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut base_keys: HashMap<ValueId, BaseKey> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_inst.insert(d, inst);
                def_bb.insert(d, bb.id);
            }
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    base_keys.insert(*dst, BaseKey::Global(*global, 0));
                }
                IrInst::AddrLocal { dst, slot } => {
                    base_keys.insert(*dst, BaseKey::Local(*slot, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&bk) = base_keys.get(base) {
                        let shifted = match bk {
                            BaseKey::Global(g, o) => {
                                BaseKey::Global(g, o + u32::from(*byte_offset))
                            }
                            BaseKey::Local(s, o) => BaseKey::Local(s, o + u32::from(*byte_offset)),
                            BaseKey::Param(_) => continue,
                        };
                        base_keys.insert(*dst, shifted);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) < f.param_count => {
                    base_keys.insert(*dst, BaseKey::Param(*dst));
                }
                _ => {}
            }
        }
    }

    // Collect pure min/max Phi diamonds inside the loop body (e.g. `if x < lo { lo } else { x }`).
    let phi_minmax = collect_phi_minmax_diamonds(f, bb_map, body_blocks, header, &def_inst);

    // Find the unique backedge latch block in `body_blocks` that branches/gotos back to `header`.
    let mut latches = Vec::new();
    for &bid in body_blocks {
        let bb = &f.blocks[*bb_map.get(&bid)?];
        let back = match bb.term {
            Terminator::Goto(t) => t == header,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => then_bb == header || else_bb == header,
            _ => false,
        };
        if back {
            latches.push(bid);
        }
    }
    if latches.len() != 1 {
        return None;
    }
    let latch_id = latches[0];
    let hdr_bb = &f.blocks[*bb_map.get(&header)?];
    let latch_bb = &f.blocks[*bb_map.get(&latch_id)?];

    // Inspect all Phis in `header`: either a single integer IV phi OR OSR walking-pointer phis!
    let mut iv_phi: Option<ValueId> = None;
    let mut walk_ptrs: Vec<WalkPtr> = Vec::new();
    let mut walk_ptr_map: HashMap<ValueId, (usize, ValueId, BaseKey, u32)> = HashMap::new(); // phi -> (idx, init_base, base_key, elem_bytes)
    let mut walk_step_map: HashMap<ValueId, (ValueId, u32)> = HashMap::new(); // step_val -> (phi, elem_bytes)
    let mut header_phis: HashSet<ValueId> = HashSet::new();

    for inst in &hdr_bb.insts {
        let IrInst::Phi { dst, incoming, .. } = inst else {
            continue;
        };
        header_phis.insert(*dst);
        if incoming.len() != 2 {
            return None;
        }
        let mut init_val = None;
        let mut step_val = None;
        for &(pred, val) in incoming {
            if pred == latch_id {
                step_val = Some(val);
            } else if !loop_bb_set.contains(&pred) {
                init_val = Some(val);
            } else {
                return None;
            }
        }
        let init_v = init_val?;
        let step_v = step_val?;
        let IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: sl,
            rhs: sr,
            ..
        } = def_inst.get(&step_v)?
        else {
            return None;
        };
        let delta = if *sl == *dst {
            *const_vals.get(sr)?
        } else if *sr == *dst {
            *const_vals.get(sl)?
        } else {
            return None;
        };

        if const_vals.get(&init_v) == Some(&0) && delta == 1 {
            if iv_phi.is_some() {
                return None;
            }
            iv_phi = Some(*dst);
        } else if let Some(&bk) = base_keys.get(&init_v)
            && matches!(delta, 1 | 2 | 4)
        {
            let elem_bytes = delta as u32;
            let idx = walk_ptrs.len();
            walk_ptrs.push(WalkPtr::Phi {
                phi_val: *dst,
                elem_bytes,
            });
            walk_ptr_map.insert(*dst, (idx, init_v, bk, elem_bytes));
            walk_step_map.insert(step_v, (*dst, elem_bytes));
        } else {
            return None;
        }
    }

    // Also recognize OSR walking-pointer `LocalSlot`s created by `aun-ir::loop_opt::iv_reduce`:
    //   outside loop: StoreLocal(slot, init_v) where base_keys[init_v] = bk
    //   inside loop:  p = LoadLocal(slot); ...; StoreLocal(slot, p + delta)
    let mut slot_outside_stores: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let mut slot_loop_stores: HashMap<SlotId, Vec<(BlockId, ValueId)>> = HashMap::new();
    let mut slot_loop_loads: HashMap<SlotId, Vec<(BlockId, ValueId)>> = HashMap::new();
    for bb in &f.blocks {
        let in_loop = loop_bb_set.contains(&bb.id);
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    if in_loop {
                        slot_loop_stores
                            .entry(*slot)
                            .or_default()
                            .push((bb.id, *val));
                    } else {
                        slot_outside_stores.entry(*slot).or_default().push(*val);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if in_loop => {
                    slot_loop_loads
                        .entry(*slot)
                        .or_default()
                        .push((bb.id, *dst));
                }
                _ => {}
            }
        }
    }

    let mut walk_slots: HashSet<SlotId> = HashSet::new();
    for (&slot, loop_sts) in &slot_loop_stores {
        if loop_sts.len() != 1 || !locs.slot_local.contains_key(&slot) {
            continue;
        }
        let Some(out_sts) = slot_outside_stores.get(&slot) else {
            continue;
        };
        let Some(&init_v) = out_sts.last() else {
            continue;
        };
        let Some(&bk) = base_keys.get(&init_v) else {
            continue;
        };
        let (_, step_v) = loop_sts[0];
        let Some(IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: sl,
            rhs: sr,
            ..
        }) = def_inst.get(&step_v)
        else {
            continue;
        };
        let loads = slot_loop_loads.get(&slot).map(Vec::as_slice).unwrap_or(&[]);
        let is_slot_load = |v: ValueId| loads.iter().any(|&(_, ld)| ld == v);
        let delta = if is_slot_load(*sl) {
            const_vals.get(sr).copied()
        } else if is_slot_load(*sr) {
            const_vals.get(sl).copied()
        } else {
            None
        };
        let Some(delta) = delta.filter(|&d| matches!(d, 1 | 2 | 4)) else {
            continue;
        };
        let elem_bytes = delta as u32;
        let idx = walk_ptrs.len();
        walk_ptrs.push(WalkPtr::Slot { slot, elem_bytes });
        walk_slots.insert(slot);
        for &(_, ld_v) in loads {
            walk_ptr_map.insert(ld_v, (idx, init_v, bk, elem_bytes));
        }
        if let Some(&(_, first_ld)) = loads.first() {
            walk_step_map.insert(step_v, (first_ld, elem_bytes));
        }
    }

    // Also recognize `LocalSlot`-based integer induction variables (`i = 0; ...; i = i + 1`, #419).
    let mut loop_iv: Option<LoopIv> = iv_phi.map(LoopIv::Phi);
    let mut iv_slot_opt: Option<SlotId> = None;
    let mut iv_vals: HashSet<ValueId> = HashSet::new();
    let mut iv_step_vals: HashSet<ValueId> = HashSet::new();
    if let Some(iv_v) = iv_phi {
        iv_vals.insert(iv_v);
    } else {
        for (&slot, loop_sts) in &slot_loop_stores {
            if walk_slots.contains(&slot)
                || loop_sts.len() != 1
                || !locs.slot_local.contains_key(&slot)
            {
                continue;
            }
            let Some(&init_v) = slot_outside_stores.get(&slot).and_then(|v| v.last()) else {
                continue;
            };
            if const_vals.get(&init_v) != Some(&0) {
                continue;
            }
            let (_, step_v) = loop_sts[0];
            // Unwrap optional narrowing cast on `step_v` (e.g. `u8`/`u16` IV incremented in `u32`).
            let eff_step = match def_inst.get(&step_v) {
                Some(IrInst::Cast { val, .. }) => *val,
                _ => step_v,
            };
            let Some(IrInst::BinOp {
                op: IrBinOp::Add,
                lhs: sl,
                rhs: sr,
                ..
            }) = def_inst.get(&eff_step)
            else {
                continue;
            };
            let loads = slot_loop_loads.get(&slot).map(Vec::as_slice).unwrap_or(&[]);
            let is_slot_iv_val = |v: ValueId| -> bool {
                loads.iter().any(|&(_, ld)| ld == v)
                    || matches!(def_inst.get(&v), Some(IrInst::Cast { val, .. }) if loads.iter().any(|&(_, ld)| ld == *val))
            };
            let is_step_one = (is_slot_iv_val(*sl) && const_vals.get(sr) == Some(&1))
                || (is_slot_iv_val(*sr) && const_vals.get(sl) == Some(&1));
            if !is_step_one {
                continue;
            }
            loop_iv = Some(LoopIv::Slot(slot));
            iv_slot_opt = Some(slot);
            for &(_, ld_v) in loads {
                iv_vals.insert(ld_v);
            }
            iv_step_vals.insert(step_v);
            iv_step_vals.insert(eff_step);
            break;
        }
    }

    // Also recognize `StoreLocal`-based min/max diamonds and inlined 3-arm `sat16` clamp chains.
    let mut phi_minmax = phi_minmax;
    let mut diamond_slots: HashSet<SlotId> = HashSet::new();
    let mut sat16_loads: HashMap<ValueId, ValueId> = HashMap::new();
    collect_slot_minmax_diamonds(
        f,
        bb_map,
        body_blocks,
        &def_inst,
        &const_vals,
        &mut phi_minmax,
        &mut diamond_slots,
        &mut sat16_loads,
    );

    if loop_iv.is_none() && walk_ptrs.is_empty() {
        return None;
    }

    let is_invariant = |v: ValueId| -> bool {
        if locs.fn_consts.contains_key(&v) {
            return true;
        }
        if !def_bb.get(&v).is_some_and(|b| loop_bb_set.contains(b)) {
            return true;
        }
        // A `LoadLocal(slot)` inside the loop is invariant if `slot` is never stored inside the loop.
        matches!(def_inst.get(&v), Some(IrInst::LoadLocal { slot, .. }) if !slot_loop_stores.contains_key(slot))
    };

    // Determine loop exit branch and constant/runtime trip bound.
    let (exit_cond, continue_on_true, is_pretested) = if latch_id == header {
        // Single-block rotated post-tested loop.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = hdr_bb.term
        else {
            return None;
        };
        let cot = if then_bb == header && else_bb == exit {
            true
        } else if else_bb == header && then_bb == exit {
            false
        } else {
            return None;
        };
        (cond, cot, false)
    } else if matches!(latch_bb.term, Terminator::Goto(t) if t == header) {
        // Pre-tested header loop (`header` branches to body or `exit`; `latch` gotos `header`).
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = hdr_bb.term
        else {
            return None;
        };
        let cot = if loop_bb_set.contains(&then_bb) && else_bb == exit {
            true
        } else if loop_bb_set.contains(&else_bb) && then_bb == exit {
            false
        } else {
            return None;
        };
        (cond, cot, true)
    } else {
        // Rotated multi-block loop (e.g. clamp diamond inside rotated loop): `latch` branches to `header` or `exit`.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = latch_bb.term
        else {
            return None;
        };
        let cot = if then_bb == header && else_bb == exit {
            true
        } else if else_bb == header && then_bb == exit {
            false
        } else {
            return None;
        };
        (cond, cot, false)
    };
    // A rotated pointer loop always executes its scalar body at least
    // once. Check that the latch compares the updated pointer and that
    // the end pointer is available before entering the vector prefix.
    let rotated = || {
        if body_blocks.len() != 1 || !continue_on_true || loop_iv.is_some() {
            return None;
        }
        // Only walk independent, statically identified arrays. A pointer
        // reload after its update may be used by the latch, not as a new
        // memory operand within this same iteration.
        let mut bases = HashSet::new();
        for ptr in &walk_ptrs {
            let WalkPtr::Slot { slot, .. } = ptr else {
                return None;
            };
            let [base] = slot_outside_stores.get(slot)?.as_slice() else {
                return None;
            };
            let BaseKey::Global(id, 0) = base_keys.get(base)? else {
                return None;
            };
            if !bases.insert(id) {
                return None;
            }
        }
        let mut advanced = HashSet::new();
        for inst in &hdr_bb.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    advanced.insert(*slot);
                }
                IrInst::LoadLocal { slot, dst, .. }
                    if advanced.contains(slot)
                        && (!def_inst.get(&exit_cond)?.uses_val(*dst)
                            || hdr_bb
                                .insts
                                .iter()
                                .any(|i| i.dst() != Some(exit_cond) && i.uses_val(*dst))) =>
                {
                    return None;
                }
                _ => {}
            }
        }
        let IrInst::BinOp {
            op: IrBinOp::Lt,
            ty: IrType::Int(IntType::U32),
            lhs,
            rhs,
            ..
        } = *def_inst.get(&exit_cond)?
        else {
            return None;
        };
        let &(idx, _, _, _) = walk_ptr_map.get(lhs)?;
        let WalkPtr::Slot { slot, .. } = walk_ptrs[idx] else {
            return None;
        };
        if loop_bb_set.contains(def_bb.get(rhs)?) {
            return None;
        }
        let pos = hdr_bb.insts.iter().position(|i| i.dst() == Some(*lhs))?;
        if !hdr_bb.insts[..pos]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            return None;
        }
        Some(TripBound::Rotated { idx, end: *rhs })
    };
    let trip_bound = extract_any_trip_bound(
        def_inst.get(&exit_cond)?,
        &iv_vals,
        &iv_step_vals,
        &walk_ptr_map,
        &walk_step_map,
        continue_on_true,
        is_pretested,
        &def_inst,
        &const_vals,
        &base_keys,
        &slot_outside_stores,
        &is_invariant,
    )
    .or_else(rotated)?;
    if matches!(trip_bound, TripBound::Const(0)) {
        return None;
    }

    // Ensure no value defined inside the loop (other than header Phis) is used outside the loop.
    for bb in &f.blocks {
        if loop_bb_set.contains(&bb.id) {
            continue;
        }
        let mut escapes = false;
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if !header_phis.contains(&v)
                    && def_bb.get(&v).is_some_and(|b| loop_bb_set.contains(b))
                {
                    escapes = true;
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && !header_phis.contains(&v)
            && def_bb.get(&v).is_some_and(|b| loop_bb_set.contains(b))
        {
            escapes = true;
        }
        if escapes {
            return None;
        }
    }

    // Verify all instructions inside loop blocks have no side effects other than `StorePtr`.
    // Also verify every internal Branch (other than the loop exit branch) is part of a pure min/max diamond.
    let mut stores_raw: Vec<(ValueId, ValueId, &IrType)> = Vec::new();
    for &bid in body_blocks {
        let bb = &f.blocks[*bb_map.get(&bid)?];
        for inst in &bb.insts {
            match inst {
                IrInst::Phi { dst, .. } => {
                    if bid != header && !phi_minmax.contains_key(dst) {
                        return None;
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if !walk_slots.contains(slot)
                        && !diamond_slots.contains(slot)
                        && iv_slot_opt != Some(*slot)
                        && slot_loop_stores.contains_key(slot)
                    {
                        return None;
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if !walk_slots.contains(slot)
                        && !diamond_slots.contains(slot)
                        && iv_slot_opt != Some(*slot)
                    {
                        return None;
                    }
                }
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::LoadPtr {
                    volatile: false, ..
                }
                | IrInst::BinOp { .. }
                | IrInst::UnOp { .. }
                | IrInst::Cast { .. }
                | IrInst::Select { .. } => {}
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    stores_raw.push((*addr, *val, ty));
                }
                _ => return None,
            }
        }
    }
    if stores_raw.is_empty() {
        return None;
    }

    // Match every store and build its `VecExpr` tree.
    // Mixed element widths (e.g. `i32` + `i16` in bus-clear loops, #419) use `step_elems = max(lanes)`
    // and emit `step_elems / store_lanes` consecutive `v128.store` chunks per iteration.
    let mut stores = Vec::with_capacity(stores_raw.len());
    let mut load_keys: Vec<BaseKey> = Vec::new();
    let mut step_elems: u32 = 0;

    for (addr, val, ty) in stores_raw {
        let store_kind = LaneKind::from_ir(ty)?;
        let (dst_base_val, walk_ptr_idx, dst_key) = if let Some(&(wp_i, base_v, bk, esz)) =
            walk_ptr_map.get(&addr)
            && esz == store_kind.elem_bytes()
        {
            (base_v, Some(wp_i), bk)
        } else if !iv_vals.is_empty()
            && let Some((base_v, bk)) = match_indexed_addr(
                addr,
                &iv_vals,
                store_kind.elem_bytes(),
                &def_inst,
                &base_keys,
                &is_invariant,
            )
        {
            (base_v, None, bk)
        } else {
            return None;
        };

        let mut store_read_keys: Vec<BaseKey> = Vec::new();
        let expr = build_vec_expr(
            val,
            store_kind,
            &iv_vals,
            &walk_ptr_map,
            &phi_minmax,
            &sat16_loads,
            &def_inst,
            &const_vals,
            &base_keys,
            &is_invariant,
            &mut store_read_keys,
        )?;
        load_keys.extend_from_slice(&store_read_keys);
        step_elems = step_elems.max(store_kind.lanes());
        stores.push(SimdStore {
            dst_base_val,
            walk_ptr_idx,
            dst_key,
            read_keys: store_read_keys,
            store_kind,
            expr,
        });
    }

    if step_elems == 0 {
        return None;
    }
    let needs_scalar_tail = match trip_bound {
        TripBound::Const(n) => {
            if n < step_elems {
                return None;
            }
            if n.is_multiple_of(step_elems) {
                false
            } else if is_pretested {
                true
            } else {
                return None;
            }
        }
        TripBound::Rotated { .. } => true,
        TripBound::Runtime(_) => {
            if !is_pretested {
                return None;
            }
            true
        }
    };

    // Aliasing check:
    for st in &stores {
        if let BaseKey::Param(_) = st.dst_key {
            for &lk in &load_keys {
                if matches!(lk, BaseKey::Param(_)) && lk != st.dst_key {
                    return None;
                }
            }
            for other in &stores {
                if matches!(other.dst_key, BaseKey::Param(_)) && other.dst_key != st.dst_key {
                    return None;
                }
            }
        }
    }

    // Inter-store RAW hazard ordering: if store `j` reads `stores[k].dst_key` (with `k != j`),
    // `j` must execute BEFORE `k` overwrites it. Also reject duplicate `dst_key` or cycles.
    if stores.len() > 1 {
        let m = stores.len();
        for a in 0..m {
            for b in (a + 1)..m {
                if stores[a].dst_key == stores[b].dst_key {
                    return None;
                }
            }
        }
        // `before[a]` holds stores that must execute before `a`.
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); m];
        for k in 0..m {
            for j in 0..m {
                if j != k && stores[j].read_keys.contains(&stores[k].dst_key) {
                    // `j` must run before `k`.
                    deps[k].push(j);
                }
            }
        }
        let mut order: Vec<usize> = Vec::with_capacity(m);
        let mut placed = vec![false; m];
        for _ in 0..m {
            let next = (0..m).find(|&i| !placed[i] && deps[i].iter().all(|&d| placed[d]))?;
            placed[next] = true;
            order.push(next);
        }
        let mut old: Vec<Option<SimdStore>> = stores.into_iter().map(Some).collect();
        stores = order.into_iter().map(|i| old[i].take().unwrap()).collect();
    }

    Some(SimdLoopPlan {
        iv: loop_iv,
        walk_ptrs,
        trip_bound,
        needs_scalar_tail,
        step_elems,
        stores,
    })
}

/// Detects pure `if cmp(a, b) { a } else { b }` Phi diamonds inside `body_blocks`.
/// Maps `phi_dst -> (is_min, lhs, rhs, lane_kind)`.
fn collect_phi_minmax_diamonds(
    f: &IrFunction,
    bb_map: &HashMap<BlockId, usize>,
    body_blocks: &[BlockId],
    header: BlockId,
    def_inst: &HashMap<ValueId, &IrInst>,
) -> HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)> {
    let mut out = HashMap::new();
    for &bid in body_blocks {
        if bid == header {
            continue;
        }
        let Some(&bi) = bb_map.get(&bid) else {
            continue;
        };
        let bb = &f.blocks[bi];
        for inst in &bb.insts {
            let IrInst::Phi {
                dst, ty, incoming, ..
            } = inst
            else {
                continue;
            };
            let Some(kind) = LaneKind::from_ir(ty) else {
                continue;
            };
            if incoming.len() != 2 {
                continue;
            }
            let (p0, v0) = incoming[0];
            let (p1, v1) = incoming[1];
            // Find the common branching block `br_bb` that directly branches to `p0` and `p1`
            // (or one arm IS `br_bb` itself, as in `if c1 > 32767 { c1 = 32767 }`).
            let br_match = body_blocks.iter().find_map(|&cand| {
                let cbb = &f.blocks[*bb_map.get(&cand)?];
                let Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } = cbb.term
                else {
                    return None;
                };
                // Case 1: `cand` branches to `p0` (then) and `p1` (else) -> both goto `bid`.
                if then_bb == p0 && else_bb == p1 {
                    return Some((cond, v0, v1));
                }
                if then_bb == p1 && else_bb == p0 {
                    return Some((cond, v1, v0));
                }
                // Case 2: 1-sided diamond: `cand` branches to `p0` (then) and directly `bid` (else).
                if cand == p1 && then_bb == p0 && else_bb == bid {
                    return Some((cond, v0, v1));
                }
                if cand == p0 && then_bb == p1 && else_bb == bid {
                    return Some((cond, v1, v0));
                }
                if cand == p1 && else_bb == p0 && then_bb == bid {
                    return Some((cond, v1, v0));
                }
                if cand == p0 && else_bb == p1 && then_bb == bid {
                    return Some((cond, v0, v1));
                }
                None
            });
            let Some((cond, true_val, false_val)) = br_match else {
                continue;
            };
            let Some(IrInst::BinOp { op, lhs, rhs, .. }) = def_inst.get(&cond) else {
                continue;
            };
            let is_min = match op {
                IrBinOp::Lt | IrBinOp::Le if true_val == *lhs && false_val == *rhs => true,
                IrBinOp::Gt | IrBinOp::Ge if true_val == *rhs && false_val == *lhs => true,
                IrBinOp::Gt | IrBinOp::Ge if true_val == *lhs && false_val == *rhs => false,
                IrBinOp::Lt | IrBinOp::Le if true_val == *rhs && false_val == *lhs => false,
                _ => continue,
            };
            out.insert(*dst, (is_min, *lhs, *rhs, kind));
        }
    }
    out
}

/// Also detects `StoreLocal`-based min/max diamonds inside `body_blocks`
/// (e.g. `if x < -32768 { s = -32768 } else { s = x }; LoadLocal(s)` and
/// `if c1 > 32767 { s = 32767 }; LoadLocal(s)`).
#[allow(clippy::too_many_arguments)]
fn collect_slot_minmax_diamonds(
    f: &IrFunction,
    bb_map: &HashMap<BlockId, usize>,
    body_blocks: &[BlockId],
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
    out: &mut HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    diamond_slots: &mut HashSet<SlotId>,
    sat16_loads: &mut HashMap<ValueId, ValueId>,
) {
    // Track per-block single-slot store: `bb_id -> (slot, val)`.
    let mut bb_single_store: HashMap<BlockId, (SlotId, ValueId)> = HashMap::new();
    for &bid in body_blocks {
        let Some(&bi) = bb_map.get(&bid) else {
            continue;
        };
        let bb = &f.blocks[bi];
        let mut st = None;
        let mut ok = true;
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::Cast { .. } => {}
                IrInst::StoreLocal { slot, val, .. } if st.is_none() => {
                    st = Some((*slot, *val));
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && let Some(s) = st {
            bb_single_store.insert(bid, s);
        }
    }

    for &bid in body_blocks {
        let Some(&bi) = bb_map.get(&bid) else {
            continue;
        };
        let bb = &f.blocks[bi];
        let Some(IrInst::LoadLocal {
            dst: merge_ld,
            slot: merge_slot,
            ty,
        }) = bb.insts.first()
        else {
            continue;
        };
        let Some(kind) = LaneKind::from_ir(ty) else {
            continue;
        };
        let merge_slot = *merge_slot;
        let merge_ld = *merge_ld;

        // Check inlined 3-arm `sat16(x: i32) -> i16` clamp chain (#419):
        //   bb_a: if x > 32767 { slot = 32767i16; goto bid } else { goto bb_b }
        //   bb_b: if x < -32768 { slot = -32768i16; goto bid } else { slot = x as i16; goto bid }
        if matches!(ty, IrType::Int(IntType::I16)) {
            let gotos_bid = |b: BlockId| {
                bb_map
                    .get(&b)
                    .is_some_and(|&i| matches!(f.blocks[i].term, Terminator::Goto(t) if t == bid))
            };
            let sat_x = body_blocks.iter().find_map(|&ba| {
                let Terminator::Branch {
                    cond: c1,
                    then_bb: t1,
                    else_bb: e1,
                } = f.blocks[*bb_map.get(&ba)?].term
                else {
                    return None;
                };
                if !gotos_bid(t1) || bb_single_store.get(&t1).map(|s| s.0) != Some(merge_slot) {
                    return None;
                }
                let v_hi = bb_single_store[&t1].1;
                let Terminator::Branch {
                    cond: c2,
                    then_bb: t2,
                    else_bb: e2,
                } = f.blocks[*bb_map.get(&e1)?].term
                else {
                    return None;
                };
                if !gotos_bid(t2)
                    || !gotos_bid(e2)
                    || bb_single_store.get(&t2).map(|s| s.0) != Some(merge_slot)
                    || bb_single_store.get(&e2).map(|s| s.0) != Some(merge_slot)
                {
                    return None;
                }
                let v_lo = bb_single_store[&t2].1;
                let v_mid = bb_single_store[&e2].1;
                let IrInst::Cast {
                    val: mid_x,
                    from_ty: IrType::Int(IntType::I32),
                    to_ty: IrType::Int(IntType::I16),
                    ..
                } = def_inst.get(&v_mid)?
                else {
                    return None;
                };
                let IrInst::BinOp {
                    op: op1,
                    lhs: l1,
                    rhs: r1,
                    ..
                } = def_inst.get(&c1)?
                else {
                    return None;
                };
                let IrInst::BinOp {
                    op: op2,
                    lhs: l2,
                    rhs: r2,
                    ..
                } = def_inst.get(&c2)?
                else {
                    return None;
                };
                let hi_ok = *op1 == IrBinOp::Gt
                    && *l1 == *mid_x
                    && const_vals.get(r1) == Some(&32767)
                    && const_vals.get(&v_hi) == Some(&32767);
                let lo_ok = *op2 == IrBinOp::Lt
                    && *l2 == *mid_x
                    && const_vals.get(r2) == Some(&-32768)
                    && const_vals.get(&v_lo) == Some(&-32768);
                let rev_hi_ok = *op1 == IrBinOp::Lt
                    && *l1 == *mid_x
                    && const_vals.get(r1) == Some(&-32768)
                    && const_vals.get(&v_hi) == Some(&-32768);
                let rev_lo_ok = *op2 == IrBinOp::Gt
                    && *l2 == *mid_x
                    && const_vals.get(r2) == Some(&32767)
                    && const_vals.get(&v_lo) == Some(&32767);
                ((hi_ok && lo_ok) || (rev_hi_ok && rev_lo_ok)).then_some(*mid_x)
            });
            if let Some(x) = sat_x {
                sat16_loads.insert(merge_ld, x);
                diamond_slots.insert(merge_slot);
                continue;
            }
        }

        // Find branching block `cand` in `body_blocks` forming a 2-arm or 1-arm diamond into `bid`.
        let matched = body_blocks.iter().find_map(|&cand| {
            let cbb = &f.blocks[*bb_map.get(&cand)?];
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = cbb.term
            else {
                return None;
            };
            let then_gotos_bid = bb_map
                .get(&then_bb)
                .is_some_and(|&ti| matches!(f.blocks[ti].term, Terminator::Goto(t) if t == bid));
            let else_gotos_bid = bb_map
                .get(&else_bb)
                .is_some_and(|&ei| matches!(f.blocks[ei].term, Terminator::Goto(t) if t == bid));

            // 2-arm diamond: both arms store to `merge_slot` and goto `bid`.
            if then_gotos_bid
                && else_gotos_bid
                && let Some(&(ts, tv)) = bb_single_store.get(&then_bb)
                && let Some(&(es, ev)) = bb_single_store.get(&else_bb)
                && ts == merge_slot
                && es == merge_slot
            {
                return Some((cond, tv, ev));
            }
            // 1-arm diamond (then stores to `merge_slot`, else falls straight to `bid`,
            // so else-value is the value loaded from `merge_slot` in `cand`).
            let cand_ld = cbb.insts.iter().rev().find_map(|i| match i {
                IrInst::LoadLocal { dst, slot, .. } if *slot == merge_slot => Some(*dst),
                _ => None,
            });
            if then_gotos_bid
                && else_bb == bid
                && let Some(&(ts, tv)) = bb_single_store.get(&then_bb)
                && ts == merge_slot
                && let Some(prev_v) = cand_ld
            {
                return Some((cond, tv, prev_v));
            }
            if else_gotos_bid
                && then_bb == bid
                && let Some(&(es, ev)) = bb_single_store.get(&else_bb)
                && es == merge_slot
                && let Some(prev_v) = cand_ld
            {
                return Some((cond, prev_v, ev));
            }
            None
        });
        let Some((cond, true_val, false_val)) = matched else {
            continue;
        };
        let Some(IrInst::BinOp { op, lhs, rhs, .. }) = def_inst.get(&cond) else {
            continue;
        };
        let is_min = match op {
            IrBinOp::Lt | IrBinOp::Le if true_val == *lhs && false_val == *rhs => true,
            IrBinOp::Gt | IrBinOp::Ge if true_val == *rhs && false_val == *lhs => true,
            IrBinOp::Gt | IrBinOp::Ge if true_val == *lhs && false_val == *rhs => false,
            IrBinOp::Lt | IrBinOp::Le if true_val == *rhs && false_val == *lhs => false,
            _ => continue,
        };
        out.insert(merge_ld, (is_min, *lhs, *rhs, kind));
        diamond_slots.insert(merge_slot);
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_any_trip_bound<F: Fn(ValueId) -> bool>(
    cond_inst: &IrInst,
    iv_vals: &HashSet<ValueId>,
    iv_step_vals: &HashSet<ValueId>,
    walk_ptr_map: &HashMap<ValueId, (usize, ValueId, BaseKey, u32)>,
    walk_step_map: &HashMap<ValueId, (ValueId, u32)>,
    continue_on_true: bool,
    is_pretested: bool,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
    base_keys: &HashMap<ValueId, BaseKey>,
    slot_outside_stores: &HashMap<SlotId, Vec<ValueId>>,
    is_invariant: &F,
) -> Option<TripBound> {
    if !iv_vals.is_empty()
        && let Some(tb) = extract_trip_bound(
            cond_inst,
            iv_vals,
            iv_step_vals,
            continue_on_true,
            is_pretested,
            def_inst,
            const_vals,
            is_invariant,
        )
    {
        return Some(tb);
    }
    // Check OSR walking-pointer bound: `ptr < end_ptr` (or `ptr != end_ptr`) where
    // `end_ptr = base_with_same_key + (N * elem_bytes)`.
    let IrInst::BinOp { op, lhs, rhs, .. } = cond_inst else {
        return None;
    };
    let resolve_ptr = |v: ValueId| -> Option<(BaseKey, u32)> {
        if let Some(&(_, _, bk, esz)) = walk_ptr_map.get(&v) {
            return Some((bk, esz));
        }
        if let Some(&(phi, esz)) = walk_step_map.get(&v)
            && let Some(&(_, _, bk, _)) = walk_ptr_map.get(&phi)
        {
            return Some((bk, esz));
        }
        None
    };
    let (norm_op, init_bk, esz, bound_v) = if let Some((b, e)) = resolve_ptr(*lhs) {
        (*op, b, e, *rhs)
    } else if let Some((b, e)) = resolve_ptr(*rhs) {
        let flipped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            IrBinOp::Eq => IrBinOp::Eq,
            IrBinOp::Ne => IrBinOp::Ne,
            _ => return None,
        };
        (flipped, b, e, *lhs)
    } else {
        return None;
    };
    let eff_op = if continue_on_true {
        norm_op
    } else {
        match norm_op {
            IrBinOp::Lt => IrBinOp::Ge,
            IrBinOp::Le => IrBinOp::Gt,
            IrBinOp::Gt => IrBinOp::Le,
            IrBinOp::Ge => IrBinOp::Lt,
            IrBinOp::Eq => IrBinOp::Ne,
            IrBinOp::Ne => IrBinOp::Eq,
            _ => return None,
        }
    };
    if !matches!(eff_op, IrBinOp::Lt | IrBinOp::Ne) {
        return None;
    }
    // Unwrap `LoadLocal(end_slot)` if `end_ptr` was stored in a preheader local slot.
    let eff_bound_v = match def_inst.get(&bound_v) {
        Some(IrInst::LoadLocal { slot, .. }) => slot_outside_stores
            .get(slot)
            .and_then(|v| v.last().copied())
            .unwrap_or(bound_v),
        _ => bound_v,
    };
    match def_inst.get(&eff_bound_v)? {
        IrInst::FieldAddr {
            base, byte_offset, ..
        } if base_keys.get(base) == Some(&init_bk) => {
            let total_bytes = u32::from(*byte_offset);
            if total_bytes == 0 || !total_bytes.is_multiple_of(esz) {
                return None;
            }
            Some(TripBound::Const(total_bytes / esz))
        }
        IrInst::BinOp {
            op: IrBinOp::Add,
            lhs: al,
            rhs: ar,
            ..
        } => {
            let delta_v = if base_keys.get(al) == Some(&init_bk) {
                *ar
            } else if base_keys.get(ar) == Some(&init_bk) {
                *al
            } else {
                return None;
            };
            if let Some(total_bytes) = eval_const_u32(delta_v, def_inst, const_vals) {
                if total_bytes == 0 || !total_bytes.is_multiple_of(esz) {
                    return None;
                }
                return Some(TripBound::Const(total_bytes / esz));
            }
            // Runtime OSR bound: `base + len * esz` (or `base + len` when `esz == 1`, #419).
            if is_pretested {
                if esz == 1 && is_invariant(delta_v) {
                    return Some(TripBound::Runtime(delta_v));
                }
                if let Some(IrInst::BinOp {
                    op: IrBinOp::Mul,
                    lhs: ml,
                    rhs: mr,
                    ..
                }) = def_inst.get(&delta_v)
                {
                    let len_v = if const_vals.get(mr) == Some(&i64::from(esz)) {
                        Some(*ml)
                    } else if const_vals.get(ml) == Some(&i64::from(esz)) {
                        Some(*mr)
                    } else {
                        None
                    };
                    if let Some(lv) = len_v
                        && is_invariant(lv)
                    {
                        return Some(TripBound::Runtime(lv));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn eval_const_u32(
    v: ValueId,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<u32> {
    if let Some(&c) = const_vals.get(&v) {
        return u32::try_from(c).ok();
    }
    if let Some(IrInst::BinOp {
        op: IrBinOp::Mul,
        lhs,
        rhs,
        ..
    }) = def_inst.get(&v)
    {
        let a = eval_const_u32(*lhs, def_inst, const_vals)?;
        let b = eval_const_u32(*rhs, def_inst, const_vals)?;
        return a.checked_mul(b);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn extract_trip_bound<F: Fn(ValueId) -> bool>(
    cond_inst: &IrInst,
    iv_vals: &HashSet<ValueId>,
    iv_step_vals: &HashSet<ValueId>,
    continue_on_true: bool,
    is_pretested: bool,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
    is_invariant: &F,
) -> Option<TripBound> {
    let IrInst::BinOp { op, lhs, rhs, .. } = cond_inst else {
        return None;
    };
    let matches_iv = |v: ValueId| -> bool {
        let check =
            |x: ValueId| iv_vals.contains(&x) || (!is_pretested && iv_step_vals.contains(&x));
        check(v) || matches!(def_inst.get(&v), Some(IrInst::Cast { val, .. }) if check(*val))
    };
    let (norm_op, bound_v) = if matches_iv(*lhs) {
        (*op, *rhs)
    } else if matches_iv(*rhs) {
        let flipped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            IrBinOp::Eq => IrBinOp::Eq,
            IrBinOp::Ne => IrBinOp::Ne,
            _ => return None,
        };
        (flipped, *lhs)
    } else {
        return None;
    };
    let eff_op = if continue_on_true {
        norm_op
    } else {
        match norm_op {
            IrBinOp::Lt => IrBinOp::Ge,
            IrBinOp::Le => IrBinOp::Gt,
            IrBinOp::Gt => IrBinOp::Le,
            IrBinOp::Ge => IrBinOp::Lt,
            IrBinOp::Eq => IrBinOp::Ne,
            IrBinOp::Ne => IrBinOp::Eq,
            _ => return None,
        }
    };
    if let Some(&c) = const_vals.get(&bound_v) {
        return match eff_op {
            IrBinOp::Lt | IrBinOp::Ne if c > 0 => u32::try_from(c).ok().map(TripBound::Const),
            IrBinOp::Le if c >= 0 => u32::try_from(c + 1).ok().map(TripBound::Const),
            _ => None,
        };
    }
    if is_pretested && matches!(eff_op, IrBinOp::Lt) && is_invariant(bound_v) {
        return Some(TripBound::Runtime(bound_v));
    }
    None
}

fn match_indexed_addr<F: Fn(ValueId) -> bool>(
    addr: ValueId,
    iv_vals: &HashSet<ValueId>,
    elem_bytes: u32,
    def_inst: &HashMap<ValueId, &IrInst>,
    base_keys: &HashMap<ValueId, BaseKey>,
    is_invariant: &F,
) -> Option<(ValueId, BaseKey)> {
    let IrInst::IndexAddr {
        base,
        index,
        elem_size,
        ..
    } = def_inst.get(&addr)?
    else {
        return None;
    };
    if u32::from(*elem_size) != elem_bytes || !is_invariant(*base) {
        return None;
    }
    // Index must be in `iv_vals` directly (or widening cast of an IV value).
    let idx_ok = iv_vals.contains(index)
        || matches!(def_inst.get(index), Some(IrInst::Cast { val, .. }) if iv_vals.contains(val));
    if !idx_ok {
        return None;
    }
    let key = *base_keys.get(base)?;
    Some((*base, key))
}

#[allow(clippy::too_many_arguments)]
fn build_vec_expr<F: Fn(ValueId) -> bool>(
    val: ValueId,
    expected: LaneKind,
    iv_vals: &HashSet<ValueId>,
    walk_ptr_map: &HashMap<ValueId, (usize, ValueId, BaseKey, u32)>,
    phi_minmax: &HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    sat16_loads: &HashMap<ValueId, ValueId>,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
    base_keys: &HashMap<ValueId, BaseKey>,
    is_invariant: &F,
    load_keys: &mut Vec<BaseKey>,
) -> Option<VecExpr> {
    if is_invariant(val) {
        return Some(VecExpr::Splat {
            scalar_val: val,
            kind: expected,
        });
    }
    if let Some(&unclamped) = sat16_loads.get(&val)
        && matches!(expected, LaneKind::I16)
    {
        let src = build_vec_expr(
            unclamped,
            LaneKind::I32,
            iv_vals,
            walk_ptr_map,
            phi_minmax,
            sat16_loads,
            def_inst,
            const_vals,
            base_keys,
            is_invariant,
            load_keys,
        )?;
        return Some(VecExpr::NarrowI32ToI16 {
            signed: true,
            src: Box::new(src),
        });
    }
    if let Some(&(is_min, lhs, rhs, k)) = phi_minmax.get(&val) {
        if k.elem_bytes() != expected.elem_bytes() {
            return None;
        }
        let l = build_vec_expr(
            lhs,
            k,
            iv_vals,
            walk_ptr_map,
            phi_minmax,
            sat16_loads,
            def_inst,
            const_vals,
            base_keys,
            is_invariant,
            load_keys,
        )?;
        let r = build_vec_expr(
            rhs,
            k,
            iv_vals,
            walk_ptr_map,
            phi_minmax,
            sat16_loads,
            def_inst,
            const_vals,
            base_keys,
            is_invariant,
            load_keys,
        )?;
        return Some(VecExpr::MinMax {
            is_min,
            kind: k,
            lhs: Box::new(l),
            rhs: Box::new(r),
        });
    }
    let inst = *def_inst.get(&val)?;
    match inst {
        IrInst::LoadPtr {
            addr,
            ty,
            volatile: false,
            ..
        } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() {
                return None;
            }
            if let Some(&(wp_i, base_val, key, esz)) = walk_ptr_map.get(addr)
                && esz == k.elem_bytes()
            {
                load_keys.push(key);
                return Some(VecExpr::Load {
                    base_val,
                    walk_ptr_idx: Some(wp_i),
                    kind: expected,
                });
            }
            if iv_vals.is_empty() {
                return None;
            }
            let (base_val, key) = match_indexed_addr(
                *addr,
                iv_vals,
                k.elem_bytes(),
                def_inst,
                base_keys,
                is_invariant,
            )?;
            load_keys.push(key);
            Some(VecExpr::Load {
                base_val,
                walk_ptr_idx: None,
                kind: expected,
            })
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() {
                return None;
            }
            match op {
                IrBinOp::Shl | IrBinOp::Shr => {
                    if !is_invariant(*rhs) {
                        return None;
                    }
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::Shift {
                        op: *op,
                        kind: k,
                        lhs: Box::new(l),
                        shift_val: *rhs,
                    })
                }
                IrBinOp::Add | IrBinOp::Sub => {
                    if *mode == ArithMode::Saturating && matches!(k, LaneKind::I32 | LaneKind::U32)
                    {
                        return None;
                    }
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    let r = build_vec_expr(
                        *rhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::BinOp {
                        op: *op,
                        mode: *mode,
                        kind: k,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    })
                }
                IrBinOp::Mul => {
                    if *mode == ArithMode::Saturating || matches!(k, LaneKind::I8 | LaneKind::U8) {
                        return None;
                    }
                    if let IrType::Fixed {
                        base, frac_bits, ..
                    } = ty
                        && *frac_bits > 0
                    {
                        if *base == IntType::I32 && (1..=31).contains(frac_bits) {
                            let l = build_vec_expr(
                                *lhs,
                                LaneKind::I32,
                                iv_vals,
                                walk_ptr_map,
                                phi_minmax,
                                sat16_loads,
                                def_inst,
                                const_vals,
                                base_keys,
                                is_invariant,
                                load_keys,
                            )?;
                            let r = build_vec_expr(
                                *rhs,
                                LaneKind::I32,
                                iv_vals,
                                walk_ptr_map,
                                phi_minmax,
                                sat16_loads,
                                def_inst,
                                const_vals,
                                base_keys,
                                is_invariant,
                                load_keys,
                            )?;
                            return Some(VecExpr::MulShrI32 {
                                lhs: Box::new(l),
                                rhs: Box::new(r),
                                shift: u32::from(*frac_bits),
                            });
                        }
                        return None;
                    }
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    let r = build_vec_expr(
                        *rhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::BinOp {
                        op: *op,
                        mode: *mode,
                        kind: k,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    })
                }
                IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                    let l = build_vec_expr(
                        *lhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    let r = build_vec_expr(
                        *rhs,
                        k,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    Some(VecExpr::BinOp {
                        op: *op,
                        mode: *mode,
                        kind: k,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    })
                }
                _ => None,
            }
        }
        IrInst::UnOp { op, ty, val: v, .. } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() || !matches!(op, IrUnOp::Neg | IrUnOp::Not) {
                return None;
            }
            let inner = build_vec_expr(
                *v,
                k,
                iv_vals,
                walk_ptr_map,
                phi_minmax,
                sat16_loads,
                def_inst,
                const_vals,
                base_keys,
                is_invariant,
                load_keys,
            )?;
            Some(VecExpr::UnOp {
                op: *op,
                kind: k,
                val: Box::new(inner),
            })
        }
        IrInst::Select {
            ty,
            cond,
            true_val,
            false_val,
            ..
        } => {
            let k = LaneKind::from_ir(ty)?;
            if k.elem_bytes() != expected.elem_bytes() {
                return None;
            }
            let IrInst::BinOp { op, lhs, rhs, .. } = def_inst.get(cond)? else {
                return None;
            };
            let is_min = match op {
                IrBinOp::Lt | IrBinOp::Le if *true_val == *lhs && *false_val == *rhs => true,
                IrBinOp::Gt | IrBinOp::Ge if *true_val == *rhs && *false_val == *lhs => true,
                IrBinOp::Gt | IrBinOp::Ge if *true_val == *lhs && *false_val == *rhs => false,
                IrBinOp::Lt | IrBinOp::Le if *true_val == *rhs && *false_val == *lhs => false,
                _ => return None,
            };
            let l = build_vec_expr(
                *lhs,
                k,
                iv_vals,
                walk_ptr_map,
                phi_minmax,
                sat16_loads,
                def_inst,
                const_vals,
                base_keys,
                is_invariant,
                load_keys,
            )?;
            let r = build_vec_expr(
                *rhs,
                k,
                iv_vals,
                walk_ptr_map,
                phi_minmax,
                sat16_loads,
                def_inst,
                const_vals,
                base_keys,
                is_invariant,
                load_keys,
            )?;
            Some(VecExpr::MinMax {
                is_min,
                kind: k,
                lhs: Box::new(l),
                rhs: Box::new(r),
            })
        }
        IrInst::Cast {
            val: inner_v,
            from_ty,
            to_ty,
            ..
        } => {
            // 1. Saturating clamp of i32 -> i16 (`i16x8.narrow_i32x4_s`)!
            if matches!(from_ty, IrType::Int(IntType::I32))
                && matches!(to_ty, IrType::Int(IntType::I16))
                && matches!(expected, LaneKind::I16)
                && let Some(unclamped) =
                    match_i32_clamp_to_i16(*inner_v, phi_minmax, def_inst, const_vals)
            {
                let src = build_vec_expr(
                    unclamped,
                    LaneKind::I32,
                    iv_vals,
                    walk_ptr_map,
                    phi_minmax,
                    sat16_loads,
                    def_inst,
                    const_vals,
                    base_keys,
                    is_invariant,
                    load_keys,
                )?;
                return Some(VecExpr::NarrowI32ToI16 {
                    signed: true,
                    src: Box::new(src),
                });
            }
            // 2. Sign/zero-extending `i16`/`u16` load -> `i32`/`u32` (`v128.load16x4_s/u`, #419).
            if matches!(from_ty, IrType::Int(IntType::I16 | IntType::U16))
                && matches!(to_ty, IrType::Int(IntType::I32 | IntType::U32))
                && matches!(expected, LaneKind::I32 | LaneKind::U32)
            {
                let signed = matches!(from_ty, IrType::Int(IntType::I16));
                if let Some(IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                }) = def_inst.get(inner_v)
                    && matches!(ty, IrType::Int(IntType::I16 | IntType::U16))
                {
                    if let Some(&(wp_i, base_val, key, esz)) = walk_ptr_map.get(addr)
                        && esz == 2
                    {
                        load_keys.push(key);
                        return Some(VecExpr::ExtendLoadI16ToI32 {
                            signed,
                            base_val,
                            walk_ptr_idx: Some(wp_i),
                        });
                    }
                    if !iv_vals.is_empty()
                        && let Some((base_val, key)) =
                            match_indexed_addr(*addr, iv_vals, 2, def_inst, base_keys, is_invariant)
                    {
                        load_keys.push(key);
                        return Some(VecExpr::ExtendLoadI16ToI32 {
                            signed,
                            base_val,
                            walk_ptr_idx: None,
                        });
                    }
                }
                // `sat16(x) as i32`: inlined 3-arm `sat16` clamp or 2-diamond clamp in i32x4 (#419)!
                if signed && let Some(&unclamped) = sat16_loads.get(inner_v) {
                    let src = build_vec_expr(
                        unclamped,
                        LaneKind::I32,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    )?;
                    return Some(VecExpr::ClampI32Const {
                        src: Box::new(src),
                        lo: -32768,
                        hi: 32767,
                    });
                }
                if signed
                    && let Some(IrInst::Cast {
                        val: clamped_v,
                        from_ty: IrType::Int(IntType::I32),
                        to_ty: IrType::Int(IntType::I16),
                        ..
                    }) = def_inst.get(inner_v)
                    && match_i32_clamp_to_i16(*clamped_v, phi_minmax, def_inst, const_vals)
                        .is_some()
                {
                    return build_vec_expr(
                        *clamped_v,
                        LaneKind::I32,
                        iv_vals,
                        walk_ptr_map,
                        phi_minmax,
                        sat16_loads,
                        def_inst,
                        const_vals,
                        base_keys,
                        is_invariant,
                        load_keys,
                    );
                }
            }
            None
        }
        _ => None,
    }
}

/// Matches `clamp(x, -32768, 32767)` represented as nested `Select` or `Phi` min/max in either order.
fn match_i32_clamp_to_i16(
    v: ValueId,
    phi_minmax: &HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<ValueId> {
    // #511: an arithmetic right shift by at least 16 already fits i16.
    if let Some(IrInst::BinOp {
        op: IrBinOp::Shr,
        ty: IrType::Int(IntType::I32),
        rhs,
        ..
    }) = def_inst.get(&v)
        && matches!(const_vals.get(rhs), Some(16..=31))
    {
        return Some(v);
    }
    let (op1_is_min, a1, c1) = match_const_minmax(v, phi_minmax, def_inst, const_vals)?;
    let (op2_is_min, x, c2) = match_const_minmax(a1, phi_minmax, def_inst, const_vals)?;
    if (op1_is_min && c1 == 32767 && !op2_is_min && c2 == -32768)
        || (!op1_is_min && c1 == -32768 && op2_is_min && c2 == 32767)
    {
        Some(x)
    } else {
        None
    }
}

fn match_const_minmax(
    v: ValueId,
    phi_minmax: &HashMap<ValueId, (bool, ValueId, ValueId, LaneKind)>,
    def_inst: &HashMap<ValueId, &IrInst>,
    const_vals: &HashMap<ValueId, i64>,
) -> Option<(bool, ValueId, i64)> {
    if let Some(&(is_min, lhs, rhs, _)) = phi_minmax.get(&v) {
        if let Some(&c) = const_vals.get(&rhs) {
            return Some((is_min, lhs, c));
        } else if let Some(&c) = const_vals.get(&lhs) {
            return Some((is_min, rhs, c));
        }
    }
    let IrInst::Select {
        cond,
        true_val,
        false_val,
        ..
    } = def_inst.get(&v)?
    else {
        return None;
    };
    let IrInst::BinOp { op, lhs, rhs, .. } = def_inst.get(cond)? else {
        return None;
    };
    let is_min = match op {
        IrBinOp::Lt | IrBinOp::Le if *true_val == *lhs && *false_val == *rhs => true,
        IrBinOp::Gt | IrBinOp::Ge if *true_val == *rhs && *false_val == *lhs => true,
        IrBinOp::Gt | IrBinOp::Ge if *true_val == *lhs && *false_val == *rhs => false,
        IrBinOp::Lt | IrBinOp::Le if *true_val == *rhs && *false_val == *lhs => false,
        _ => return None,
    };
    if let Some(&c) = const_vals.get(rhs) {
        Some((is_min, *lhs, c))
    } else if let Some(&c) = const_vals.get(lhs) {
        Some((is_min, *rhs, c))
    } else {
        None
    }
}
