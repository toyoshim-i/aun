//! Z80-specific MIR loop and arithmetic pre-lowering passes (`aun-z80`).
//!
//! Runs after target-independent `aun-ir` optimization and before `ProgramAnalysis` /
//! Uchiguri static RAM allocation so transformations keep exact IR semantics and scratch liveness.

use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Reassociates `(root + const_k) + var_idx` into `FieldAddr(root + var_idx, const_k)` when
/// `root + const_k` has no other uses and multiple offsets share `(root, var_idx)`. This avoids
/// hoisting/spilling `N` separate `root + const_k` base pointers across a loop.
pub fn reassociate_base_disp(func: &mut IrFunction) -> bool {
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
                insert_before.entry(first_ii).or_default().push(IrInst::BinOp {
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

/// Entry point for all Z80-specific pre-codegen MIR optimizations.
pub fn optimize_z80_program(program: &mut IrProgram, is_release: bool) {
    specialize_smc_singleton_methods(program);
    let structs = &program.structs;
    let machines = &program.machines;
    let globals = &program.globals;
    let fn_ret_tys: Vec<IrType> = program.functions.iter().map(|f| f.ret_ty.clone()).collect();
    let ext_ret_tys: Vec<Option<IrType>> = program
        .externs
        .iter()
        .map(|e| e.ret.as_ref().map(|(ty, _)| ty.clone()))
        .collect();
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        access_ref_locals_directly(func);
        thread_short_circuit_joins(func);
        lower_memset_memcpy_loops_with_globals(func, globals, is_release);
        osr_byte_copy_loops(func, globals, is_release);
        reassociate_base_disp(func);
        hoist_invariant_static_index_addrs(func, is_release);
        reduce_loop_index_addrs_with_globals(func, globals, is_release);
        collapse_osr_ref_aliases(func);
        coalesce_sibling_static_index_addrs(func);
        reduce_loop_bitmask_shifts(func);
        coalesce_zero_field_stores(func);
        sink_cold_guard_spills_with_context(func, structs, machines, globals);
        sink_cold_loads_with_context(func, structs, machines, globals);
        rotate_counted_loops(func);
        convert_trip_counters_to_countdown(func);
        convert_u16_countup_to_countdown(func);
        narrow_constant_countdowns(func);
        narrow_live_u8_ranged_u16_ivs(func);
        colocate_div_rem(func);
        coalesce_phi_copies(func);
        schedule_loads_near_use_with_context(func, structs, machines, globals, &program.externs);
        promote_multi_use_ssa_to_slots(func, &fn_ret_tys, &ext_ret_tys);
        rematerialize_cross_block_local_loads(func);
        sink_join_copies_into_preds(func);
        // Loop rewrites above leave counters such as `n: u16 = len as u16` used only as bytes.
        if aun_ir::opt::narrow_zero_extended_locals(func) {
            aun_ir::opt::dce(func);
        }
        sink_branch_cmp_to_end(func);
    }
    drop_unused_smc_self(program);
}

/// Coalesces non-loop `IndexAddr`s over sibling array fields of the same static global
/// sharing an immutable index slot and element size (e.g. `SH.x[si]`, `SH.y[si]`,
/// `SH.vx[si]`, `SH.vy[si]`) whose field offsets fit in Z80 `(ix + d)` displacement range
/// into a single base pointer local promoted to `IX` (#196).
fn coalesce_sibling_static_index_addrs(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let escaped = func.escaped_locals();
    let mut store_counts = vec![0usize; func.locals.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, .. } = inst
                && (*slot as usize) < store_counts.len()
            {
                store_counts[*slot as usize] += 1;
            }
        }
    }

    let mut addr_global_of: HashMap<ValueId, u32> = HashMap::new();
    let mut field_addr_of: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut val_idx_slot: HashMap<ValueId, SlotId> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    addr_global_of.insert(*dst, *global);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    field_addr_of.insert(*dst, (*base, *byte_offset));
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if (*slot as usize) < store_counts.len()
                        && store_counts[*slot as usize] == 0
                        && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                        && matches!(ty, IrType::Int(IntType::U8 | IntType::U16)) =>
                {
                    val_idx_slot.insert(*dst, *slot);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    if let Some(&s) = val_idx_slot.get(val) {
                        val_idx_slot.insert(*dst, s);
                    }
                }
                _ => {}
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

    #[derive(Clone)]
    struct SibSite {
        bid: BlockId,
        bi: usize,
        ii: usize,
        dst: ValueId,
        off: u16,
        len: u16,
        site_id: u16,
    }
    let mut buckets: std::collections::BTreeMap<(u32, SlotId, u16), Vec<SibSite>> =
        std::collections::BTreeMap::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        if in_loop.contains(&bb.id) {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                site_id,
            } = inst
                && *elem_size >= 1
                && let Some((gid, off)) = global_offset_of(*base)
                && let Some(&idx_slot) = val_idx_slot.get(index)
            {
                buckets
                    .entry((gid, idx_slot, *elem_size))
                    .or_default()
                    .push(SibSite {
                        bid: bb.id,
                        bi,
                        ii,
                        dst: *dst,
                        off,
                        len: *len,
                        site_id: *site_id,
                    });
            }
        }
    }

    let u16t = IrType::Int(IntType::U16);
    let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    // Planned per-block rewrites: (bi, ii, replacement_insts) and insertions before an anchor.
    let mut rewrites: HashMap<usize, Vec<(usize, Vec<IrInst>)>> = HashMap::new();
    let mut any_changed = false;

    for ((gid, idx_slot, elem_size), sites) in buckets {
        // Distinct offsets in this bucket.
        let mut distinct_offs: Vec<u16> = sites.iter().map(|s| s.off).collect();
        distinct_offs.sort_unstable();
        distinct_offs.dedup();
        if distinct_offs.len() < 2 {
            continue;
        }
        let max_disp = 127u16.saturating_sub(elem_size.saturating_sub(1));
        let mut clusters: Vec<(u16, Vec<u16>)> = Vec::new();
        for off in distinct_offs {
            if let Some((anchor_off, offs)) = clusters.last_mut()
                && off - *anchor_off <= max_disp
            {
                offs.push(off);
            } else {
                clusters.push((off, vec![off]));
            }
        }
        for (anchor_off, offs) in clusters {
            if offs.len() < 2 {
                continue;
            }
            let csites: Vec<&SibSite> = sites.iter().filter(|s| offs.contains(&s.off)).collect();
            // Pick the earliest site in RPO whose block dominates all sites in the cluster.
            let Some(dom_site) = csites
                .iter()
                .find(|cand| csites.iter().all(|other| cfg.dominates(cand.bid, other.bid)))
                .copied()
            else {
                continue;
            };
            // Among sites in `dom_site.bid`, anchor at the earliest instruction index.
            let anchor_site = csites
                .iter()
                .filter(|s| s.bid == dom_site.bid)
                .min_by_key(|s| s.ii)
                .copied()
                .unwrap();

            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__sib_ptr_{ptr_slot}"),
                ty: u16t.clone(),
                mutable: true,
            });
            let idx_ty = func.locals[idx_slot as usize].ty.clone();

            for s in &csites {
                let mut repl = Vec::new();
                if s.bi == anchor_site.bi && s.ii == anchor_site.ii {
                    let ga = alloc_val();
                    repl.push(IrInst::AddrGlobal { dst: ga, global: gid });
                    let base_v = if anchor_off == 0 {
                        ga
                    } else {
                        let fa = alloc_val();
                        repl.push(IrInst::FieldAddr {
                            dst: fa,
                            base: ga,
                            byte_offset: anchor_off,
                        });
                        fa
                    };
                    let iv = alloc_val();
                    repl.push(IrInst::LoadLocal {
                        dst: iv,
                        slot: idx_slot,
                        ty: idx_ty.clone(),
                    });
                    let pv = alloc_val();
                    repl.push(IrInst::IndexAddr {
                        dst: pv,
                        base: base_v,
                        index: iv,
                        elem_size,
                        len: s.len,
                        site_id: s.site_id,
                    });
                    repl.push(IrInst::StoreLocal {
                        slot: ptr_slot,
                        val: pv,
                        ty: u16t.clone(),
                    });
                }
                let disp = s.off - anchor_off;
                if disp == 0 {
                    repl.push(IrInst::LoadLocal {
                        dst: s.dst,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    });
                } else {
                    let lv = alloc_val();
                    repl.push(IrInst::LoadLocal {
                        dst: lv,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    });
                    repl.push(IrInst::FieldAddr {
                        dst: s.dst,
                        base: lv,
                        byte_offset: disp,
                    });
                }
                rewrites.entry(s.bi).or_default().push((s.ii, repl));
            }
            any_changed = true;
        }
    }

    if !any_changed {
        return false;
    }
    for (bi, mut list) in rewrites {
        list.sort_by_key(|(ii, _)| std::cmp::Reverse(*ii));
        for (ii, repl) in list {
            func.blocks[bi].insts.splice(ii..=ii, repl);
        }
    }
    func.next_val = next_val;
    remove_dead_pure_insts(func);
    true
}

/// Moves a single-use comparison feeding `Terminator::Branch` to the end of its basic block
/// when only pure constants / non-conflicting `StoreLocal` copies (such as short-circuit `&&`/`||`
/// default-value stores) intervene, so `collect_fused_cmp_dsts` fuses the comparison directly
/// into the branch instead of materializing 0/1 and immediately re-testing (#197).
fn sink_branch_cmp_to_end(func: &mut IrFunction) -> bool {
    let mut changed = false;
    let escaped = func.escaped_locals();
    for bb_idx in 0..func.blocks.len() {
        let Terminator::Branch { cond, .. } = func.blocks[bb_idx].term else {
            continue;
        };
        let len = func.blocks[bb_idx].insts.len();
        if len < 2 {
            continue;
        }
        if func.blocks[bb_idx].insts[len - 1].dst() == Some(cond) {
            continue;
        }
        let Some(cmp_ii) = func.blocks[bb_idx].insts.iter().position(|inst| {
            matches!(
                inst,
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                } if *dst == cond
            )
        }) else {
            continue;
        };
        // `cond` must not be used anywhere except this block's terminator.
        let used_in_insts = func.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| inst.uses_val(cond))
        }) || func.blocks.iter().enumerate().any(|(bi, b)| {
            bi != bb_idx
                && matches!(
                    b.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == cond
                )
        });
        if used_in_insts {
            continue;
        }
        // Only move past call-free / side-effect-light tail instructions (typically `ConstBool`
        // + `StoreLocal` for `&&`/`||` short-circuit defaults) so live ranges do not cross calls.
        let tail_ok = func.blocks[bb_idx].insts[cmp_ii + 1..].iter().all(|inst| {
            matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::StoreLocal { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::AddrLocal { .. }
                    | IrInst::FieldAddr { .. }
            )
        });
        if !tail_ok {
            continue;
        }

        // If the tail consists solely of `Const*` + non-escaping `StoreLocal(s)` to slots never
        // read in `..=cmp_ii`, hoist those tail instructions BEFORE the comparison's immediate
        // operand loads so `Load + Cmp + Branch` stay adjacent without spilling `A`.
        let tail_slots: Vec<SlotId> = func.blocks[bb_idx].insts[cmp_ii + 1..]
            .iter()
            .filter_map(|inst| match inst {
                IrInst::StoreLocal { slot, .. } => Some(*slot),
                _ => None,
            })
            .collect();
        let can_hoist_tail = !tail_slots.is_empty()
            && func.blocks[bb_idx].insts[cmp_ii + 1..].iter().all(|inst| {
                matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::StoreLocal { .. }
                )
            })
            && tail_slots
                .iter()
                .all(|&s| (s as usize) >= escaped.len() || !escaped[s as usize])
            && !func.blocks[bb_idx].insts[..=cmp_ii].iter().any(|inst| {
                matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. }
                        | IrInst::StoreLocal { slot, .. }
                        | IrInst::AddrLocal { slot, .. }
                        if tail_slots.contains(slot)
                )
            });

        if can_hoist_tail {
            // Find the earliest operand-producing instruction in this block for `cmp_ii`
            // (walk back over pure Const/Addr/FieldAddr/LoadPtr/LoadLocal feeding `cmp_ii`).
            let mut needed: HashSet<ValueId> = HashSet::new();
            func.blocks[bb_idx].insts[cmp_ii].for_each_use(|v| {
                needed.insert(v);
            });
            let mut insert_pos = cmp_ii;
            for k in (0..cmp_ii).rev() {
                if let Some(d) = func.blocks[bb_idx].insts[k].dst()
                    && needed.contains(&d)
                {
                    if matches!(
                        func.blocks[bb_idx].insts[k],
                        IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::LoadLocal { .. }
                            | IrInst::LoadPtr { volatile: false, .. }
                    ) {
                        insert_pos = k;
                        func.blocks[bb_idx].insts[k].for_each_use(|v| {
                            needed.insert(v);
                        });
                    } else {
                        break;
                    }
                }
            }
            let tail: Vec<IrInst> = func.blocks[bb_idx].insts.drain(cmp_ii + 1..).collect();
            // Only hoist if every value used by `tail` is defined inside `tail` or before `insert_pos`.
            let tail_defs: HashSet<ValueId> = tail.iter().filter_map(|i| i.dst()).collect();
            let mid_defs: HashSet<ValueId> = func.blocks[bb_idx].insts[insert_pos..cmp_ii]
                .iter()
                .filter_map(|i| i.dst())
                .collect();
            let mut tail_uses_mid = false;
            for ti in &tail {
                ti.for_each_use(|v| {
                    if !tail_defs.contains(&v) && mid_defs.contains(&v) {
                        tail_uses_mid = true;
                    }
                });
            }
            if !tail_uses_mid {
                func.blocks[bb_idx]
                    .insts
                    .splice(insert_pos..insert_pos, tail);
                changed = true;
                continue;
            } else {
                func.blocks[bb_idx].insts.extend(tail);
            }
        }

        let cmp_inst = func.blocks[bb_idx].insts.remove(cmp_ii);
        func.blocks[bb_idx].insts.push(cmp_inst);
        changed = true;
    }
    changed
}

fn type_contains_machine_instance(
    ty: &IrType,
    mid: u32,
    structs: &[aun_ir::StructDef],
    machines: &[aun_ir::MachineDef],
) -> bool {
    match ty {
        IrType::Machine(m) => *m == mid,
        IrType::Array { elem, .. } | IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => {
            type_contains_machine_instance(elem, mid, structs, machines)
        }
        IrType::Struct(sid) => structs
            .get(*sid as usize)
            .is_some_and(|sd| {
                sd.fields
                    .iter()
                    .any(|(_, fty, _)| type_contains_machine_instance(fty, mid, structs, machines))
            }),
        IrType::Ref { .. } | IrType::Slice { .. } => false,
        _ => false,
    }
}

fn collect_direct_or_addr_taken_fns(program: &IrProgram) -> HashSet<u32> {
    let mut out = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        out.insert(*func);
                    }
                    IrInst::AddrFn {
                        target: aun_ir::IrFnTarget::Fn(func),
                        ..
                    } => {
                        out.insert(*func);
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// For `#[smc]` singleton machines backed by a single static global `G_M`, replace reads of
/// `self` (slot 0) inside state methods (`st.methods`) with `AddrGlobal(G_M)` so `self`
/// accesses become direct static addresses and slot 0 becomes dead (#183).
fn specialize_smc_singleton_methods(program: &mut IrProgram) {
    let direct_fns = collect_direct_or_addr_taken_fns(program);
    let mut hook_fns: HashSet<u32> = HashSet::new();
    for mdef in &program.machines {
        for st in &mdef.states {
            if let Some(fid) = st.on_enter {
                hook_fns.insert(fid);
            }
            if let Some(fid) = st.on_exit {
                hook_fns.insert(fid);
            }
        }
    }

    let mut work: Vec<(u32, u32)> = Vec::new(); // (fid, singleton_gid)
    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        let mid = mdef.id;
        let mut direct_globals: Vec<u32> = Vec::new();
        let mut extra_instance = false;
        for (gid, g) in program.globals.iter().enumerate() {
            if g.ty == IrType::Machine(mid) {
                direct_globals.push(gid as u32);
            } else if type_contains_machine_instance(&g.ty, mid, &program.structs, &program.machines)
            {
                extra_instance = true;
            }
        }
        if direct_globals.len() != 1 || extra_instance {
            continue;
        }
        let singleton_gid = direct_globals[0];
        let local_instance = program.functions.iter().any(|f| {
            f.locals.iter().any(|l| {
                type_contains_machine_instance(&l.ty, mid, &program.structs, &program.machines)
            })
        });
        if local_instance {
            continue;
        }
        let mut seen_fids: HashSet<u32> = HashSet::new();
        for st in &mdef.states {
            for &fid in st.methods.values() {
                if seen_fids.insert(fid)
                    && !direct_fns.contains(&fid)
                    && !hook_fns.contains(&fid)
                {
                    work.push((fid, singleton_gid));
                }
            }
        }
    }

    for (fid, singleton_gid) in work {
        let Some(func) = program.functions.get_mut(fid as usize) else {
            continue;
        };
        if func.blocks.is_empty()
            || func.is_pub
            || func.interrupt_source.is_some()
            || func.param_count == 0
            || func.locals.is_empty()
        {
            continue;
        }
        if !matches!(func.locals[0].ty, IrType::Ref { .. }) {
            continue;
        }
        // Check slot 0 is never stored and any AddrLocal(0) is only consumed by non-volatile LoadPtr.
        let mut addr0_vals: HashSet<ValueId> = HashSet::new();
        let mut unsafe_slot0 = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::StoreLocal { slot: 0, .. } => unsafe_slot0 = true,
                    IrInst::AddrLocal { dst, slot: 0 } => {
                        addr0_vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !unsafe_slot0 && !addr0_vals.is_empty() {
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::LoadPtr {
                            addr,
                            volatile: false,
                            ..
                        } if addr0_vals.contains(addr) => {}
                        _ => {
                            inst.for_each_use(|v| {
                                if addr0_vals.contains(&v) {
                                    unsafe_slot0 = true;
                                }
                            });
                        }
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if addr0_vals.contains(&v) =>
                    {
                        unsafe_slot0 = true;
                    }
                    _ => {}
                }
            }
        }
        if unsafe_slot0 {
            continue;
        }
        let mut changed = false;
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot: 0, .. } => {
                        let d = *dst;
                        *inst = IrInst::AddrGlobal {
                            dst: d,
                            global: singleton_gid,
                        };
                        changed = true;
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } if addr0_vals.contains(addr) => {
                        let d = *dst;
                        *inst = IrInst::AddrGlobal {
                            dst: d,
                            global: singleton_gid,
                        };
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
        if changed {
            aun_ir::opt::dce(func);
        }
    }
}

/// Drops unused `self` (slot 0) from `#[smc]` state methods whose implementations never
/// reference slot 0, shifting remaining parameters down by 1 so `StateDispatch` passes
/// them in Z80 registers (`A`/`HL`, `E`/`DE`) without loading `self` (#183).
fn drop_unused_smc_self(program: &mut IrProgram) {
    let direct_fns = collect_direct_or_addr_taken_fns(program);
    let mut hook_fns: HashSet<u32> = HashSet::new();
    let mut fid_machine_count: HashMap<u32, usize> = HashMap::new();
    for mdef in &program.machines {
        let mut seen_in_m: HashSet<u32> = HashSet::new();
        for st in &mdef.states {
            if let Some(fid) = st.on_enter {
                hook_fns.insert(fid);
            }
            if let Some(fid) = st.on_exit {
                hook_fns.insert(fid);
            }
            for &fid in st.methods.values() {
                if seen_in_m.insert(fid) {
                    *fid_machine_count.entry(fid).or_insert(0) += 1;
                }
            }
        }
    }

    let mut fids_to_drop: Vec<u32> = Vec::new();
    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        let mid = mdef.id;
        let mut by_method: std::collections::BTreeMap<String, Vec<u32>> =
            std::collections::BTreeMap::new();
        for st in &mdef.states {
            for (mname, &fid) in &st.methods {
                let list = by_method.entry(mname.clone()).or_default();
                if !list.contains(&fid) {
                    list.push(fid);
                }
            }
        }
        for fids in by_method.values() {
            if fids.is_empty() {
                continue;
            }
            let all_ok = fids.iter().all(|&fid| {
                if direct_fns.contains(&fid)
                    || hook_fns.contains(&fid)
                    || fid_machine_count.get(&fid).copied().unwrap_or(0) != 1
                {
                    return false;
                }
                let Some(f) = program.functions.get(fid as usize) else {
                    return false;
                };
                if f.blocks.is_empty()
                    || f.is_pub
                    || f.interrupt_source.is_some()
                    || f.param_count == 0
                    || f.locals.is_empty()
                {
                    return false;
                }
                if !matches!(
                    &f.locals[0].ty,
                    IrType::Ref { inner, .. } if **inner == IrType::Machine(mid)
                ) {
                    return false;
                }
                // Slot 0 must have zero references anywhere in the function.
                !f.blocks.iter().any(|bb| {
                    bb.insts.iter().any(|inst| {
                        matches!(
                            inst,
                            IrInst::LoadLocal { slot: 0, .. }
                                | IrInst::StoreLocal { slot: 0, .. }
                                | IrInst::AddrLocal { slot: 0, .. }
                        )
                    })
                })
            });
            if all_ok {
                fids_to_drop.extend(fids.iter().copied());
            }
        }
    }

    fids_to_drop.sort_unstable();
    fids_to_drop.dedup();
    for fid in fids_to_drop {
        let func = &mut program.functions[fid as usize];
        func.locals.remove(0);
        func.param_count -= 1;
        for l in &mut func.locals {
            l.id -= 1;
        }
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. }
                    | IrInst::StoreLocal { slot, .. }
                    | IrInst::AddrLocal { slot, .. } => {
                        *slot -= 1;
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Re-reads a local in each block that uses an earlier block's `LoadLocal` of it, or a field
/// address derived from one, when no path from that load to the use writes the local. A value
/// crossing blocks otherwise goes through a scratch slot (a store and a reload), and per-block
/// passes such as `IX` local promotion only follow loads made in the same block.
pub fn rematerialize_cross_block_local_loads(func: &mut IrFunction) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let escaped = func.escaped_locals();
    let cfg = Cfg::build(func);
    let idx_of: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let block_stores: Vec<HashSet<SlotId>> = func
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .filter_map(|i| match i {
                    IrInst::StoreLocal { slot, .. } => Some(*slot),
                    _ => None,
                })
                .collect()
        })
        .collect();
    // (value, slot, type, def block) for loads of non-escaped locals with no later store
    // to the same slot in their own block.
    let mut loads: HashMap<ValueId, (SlotId, IrType, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::LoadLocal { dst, slot, ty } = inst
                && !escaped.get(*slot as usize).copied().unwrap_or(true)
                && !bb.insts[ii + 1..]
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if s == slot))
            {
                loads.insert(*dst, (*slot, ty.clone(), bi));
            }
        }
    }
    // Field addresses off such a load: value -> (root load, summed offset, defining block).
    let mut fields: HashMap<ValueId, (ValueId, u16, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::FieldAddr { dst, base, byte_offset } = inst {
                let root = if loads.contains_key(base) {
                    Some((*base, 0u16))
                } else {
                    fields.get(base).map(|&(r, o, _)| (r, o))
                };
                if let Some((r, o)) = root
                    && let Some(off) = o.checked_add(*byte_offset)
                {
                    fields.insert(*dst, (r, off, bi));
                }
            }
        }
    }
    let def_block = |v: ValueId| {
        loads
            .get(&v)
            .map(|&(_, _, d)| d)
            .or_else(|| fields.get(&v).map(|&(_, _, d)| d))
    };
    // Uses in other blocks than the value's own: (use block, value).
    let mut cross: Vec<(usize, ValueId)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut seen: HashSet<ValueId> = HashSet::new();
        let mut note = |v: ValueId| {
            if def_block(v).is_some_and(|d| d != bi) && seen.insert(v) {
                cross.push((bi, v));
            }
        };
        for inst in &bb.insts {
            inst.for_each_use(&mut note);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            note(v);
        }
    }
    let mut next_val = func.next_val;
    let mut changed = false;
    for (ui, v) in cross {
        let (root, field_off) = match fields.get(&v) {
            Some(&(r, o, _)) => (r, Some(o)),
            None => (v, None),
        };
        let (slot, ty, di) = loads[&root].clone();
        let (def_id, use_id) = (func.blocks[di].id, func.blocks[ui].id);
        if di == ui || !cfg.dominates(def_id, use_id) {
            continue;
        }
        // The use block must not write the slot before its first use of `v`.
        let first_use = func.blocks[ui].insts.iter().position(|i| i.uses_val(v));
        let upto = first_use.unwrap_or(func.blocks[ui].insts.len());
        if func.blocks[ui].insts[..upto]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            continue;
        }
        // Every block on a path from the load to the use, not passing the load's block again,
        // must leave the slot alone.
        let mut stack: Vec<BlockId> = cfg.succs(def_id).to_vec();
        let mut visited: HashSet<BlockId> = HashSet::new();
        let mut ok = true;
        while let Some(b) = stack.pop() {
            if b == def_id || b == use_id || !visited.insert(b) {
                continue;
            }
            let Some(&bi) = idx_of.get(&b) else {
                continue;
            };
            // Only blocks that can still reach the use matter.
            if !cfg_reaches_avoiding(&cfg, b, use_id, def_id) {
                continue;
            }
            if block_stores[bi].contains(&slot) {
                ok = false;
                break;
            }
            stack.extend(cfg.succs(b).iter().copied());
        }
        if !ok {
            continue;
        }
        let nv = next_val;
        next_val += 1;
        let block = &mut func.blocks[ui];
        for inst in &mut block.insts {
            inst.for_each_use_mut(|u| {
                if *u == v {
                    *u = nv;
                }
            });
        }
        if let Terminator::Return(Some(t)) | Terminator::Branch { cond: t, .. } = &mut block.term
            && *t == v
        {
            *t = nv;
        }
        match field_off {
            None => block.insts.insert(upto, IrInst::LoadLocal { dst: nv, slot, ty }),
            Some(off) => {
                let base = next_val;
                next_val += 1;
                block.insts.insert(
                    upto,
                    IrInst::FieldAddr {
                        dst: nv,
                        base,
                        byte_offset: off,
                    },
                );
                block.insts.insert(upto, IrInst::LoadLocal { dst: base, slot, ty });
            }
        }
        changed = true;
    }
    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Whether `to` is reachable from `from` without passing through `avoid`.
fn cfg_reaches_avoiding(cfg: &Cfg, from: BlockId, to: BlockId, avoid: BlockId) -> bool {
    let mut stack = vec![from];
    let mut seen: HashSet<BlockId> = HashSet::new();
    while let Some(b) = stack.pop() {
        if b == to {
            return true;
        }
        if b == avoid || !seen.insert(b) {
            continue;
        }
        stack.extend(cfg.succs(b).iter().copied());
    }
    false
}

/// Sinks a join-block copy `h = p` into the predecessors that set `p`. Loop-carried values
/// leave this shape after SSA destruction: every edge into the latch writes a Phi slot `p`,
/// and the latch copies it back to the variable's slot `h`. An edge that only passed `h`
/// through (`p = h`, e.g. a `continue`) then does nothing, and the others store to `h`
/// directly.
pub fn sink_join_copies_into_preds(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    let escaped = func.escaped_locals();
    let cfg = Cfg::build(func);
    let idx_of: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let mut changed = false;
    for ji in 0..func.blocks.len() {
        let jid = func.blocks[ji].id;
        // `v = load p; store h, v` at the top of the join, before anything touching `p` or `h`.
        let insts = &func.blocks[ji].insts;
        let Some(li) = insts.iter().position(|i| matches!(i, IrInst::LoadLocal { .. })) else {
            continue;
        };
        let (IrInst::LoadLocal { dst: v, slot: p, ty }, Some(IrInst::StoreLocal { slot: h, val, .. })) =
            (&insts[li], insts.get(li + 1))
        else {
            continue;
        };
        let (v, p, h, ty) = (*v, *p, *h, ty.clone());
        let touches = |i: &IrInst, s: SlotId| {
            matches!(i, IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } if *slot == s)
        };
        if *val != v
            || p == h
            || (p as usize) < func.param_count
            || p as usize >= n_slots
            || h as usize >= n_slots
            || escaped[p as usize]
            || escaped[h as usize]
            || func.locals[p as usize].ty != func.locals[h as usize].ty
            || insts[..li].iter().any(|i| touches(i, p) || touches(i, h))
        {
            continue;
        }
        let v_uses = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| i.uses_val(v))
            .count();
        let v_in_term = func.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Return(Some(t)) | Terminator::Branch { cond: t, .. } if t == v)
        });
        // `p` is read only here and written only as the last write in a predecessor.
        let p_loads = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == p))
            .count();
        if v_uses != 1 || v_in_term || p_loads != 1 {
            continue;
        }
        let preds = cfg.preds(jid).to_vec();
        if preds.is_empty() {
            continue;
        }
        // Per predecessor: the index of its `p` store and whether it passes `h` through.
        let mut plan: Vec<(usize, usize, bool)> = Vec::new();
        let mut ok = true;
        for pid in &preds {
            let Some(&pi) = idx_of.get(pid) else {
                ok = false;
                break;
            };
            let pb = &func.blocks[pi];
            if pi == ji || !matches!(pb.term, Terminator::Goto(t) if t == jid) {
                ok = false;
                break;
            }
            let Some(si) = pb.insts.iter().rposition(|i| touches(i, p)) else {
                ok = false;
                break;
            };
            let IrInst::StoreLocal { val: x, .. } = &pb.insts[si] else {
                ok = false;
                break;
            };
            // Nothing after the `p` store may read or write `h`.
            if pb.insts[si + 1..].iter().any(|i| touches(i, h)) {
                ok = false;
                break;
            }
            // `p = h` with `h` unchanged since that load passes `h` through.
            let passes_h = pb.insts[..si].iter().rposition(|i| touches(i, h)).is_some_and(|k| {
                matches!(&pb.insts[k], IrInst::LoadLocal { dst, .. } if dst == x)
            });
            plan.push((pi, si, passes_h));
        }
        let p_stores = func
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == p))
            .count();
        // Pass-through edges are what this saves. The other edges only retarget their store,
        // but `p` may sit in a register `h` cannot, and a shared join store lets the tails of
        // those edges merge, so require pass-through edges to be at least half.
        let pass_count = plan.iter().filter(|&&(_, _, passes_h)| passes_h).count();
        if !ok || p_stores != plan.len() || pass_count == 0 || pass_count * 2 < plan.len() {
            continue;
        }
        for (pi, si, passes_h) in plan {
            if passes_h {
                func.blocks[pi].insts.remove(si);
            } else if let IrInst::StoreLocal { slot, ty: sty, .. } = &mut func.blocks[pi].insts[si] {
                *slot = h;
                *sty = ty.clone();
            }
        }
        func.blocks[ji].insts.drain(li..li + 2);
        changed = true;
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Rewrites loads and stores through the address of an inlined reference parameter into
/// direct slot accesses. Field access reads such a pointer back through `AddrLocal`, which
/// marks the slot as address-taken and keeps it out of `IX` promotion. Real parameters are
/// left alone (`IX` parameter promotion recognises their form), as are source-level
/// reference bindings: rewriting those too made bbb88 larger.
/// Collapses non-escaping `Ref` locals (`let b: &mut T = &mut ARR[i];`) whose sole store
/// copies an OSR pointer local (`__osr_ptr_*`), rewriting `LoadPtr(AddrLocal(b))` into
/// direct `LoadLocal(osr_slot)` so `detect_ix_local` promotes the loop pointer to `IX`
/// across calls and branches (#186).
fn collapse_osr_ref_aliases(func: &mut IrFunction) -> bool {
    let ref_locals: HashMap<SlotId, IrType> = func
        .locals
        .iter()
        .filter(|l| l.id as usize >= func.param_count && matches!(l.ty, IrType::Ref { .. }))
        .map(|l| (l.id, l.ty.clone()))
        .collect();
    if ref_locals.is_empty() {
        return false;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // Map `AddrLocal(slot) -> slot` for candidate Ref locals.
    let mut addr_of: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst
                && ref_locals.contains_key(slot)
            {
                addr_of.insert(*dst, *slot);
            }
        }
    }

    // Reject any Ref local whose address escapes (used by anything other than non-volatile LoadPtr).
    let mut escapes: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let direct_load = match inst {
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                } => addr_of
                    .get(addr)
                    .is_some_and(|s| ref_locals.get(s) == Some(ty))
                    .then_some(*addr),
                _ => None,
            };
            inst.for_each_use(|v| {
                if Some(v) != direct_load
                    && let Some(&slot) = addr_of.get(&v)
                {
                    escapes.insert(slot);
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&slot) = addr_of.get(&v)
        {
            escapes.insert(slot);
        }
    }

    // Collect single-store `StoreLocal(alias_slot, LoadLocal(osr_slot))` candidates.
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut single_store: HashMap<SlotId, (usize, usize, SlotId)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut last_load_local: HashMap<ValueId, (usize, SlotId)> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    last_load_local.insert(*dst, (ii, *slot));
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if ref_locals.contains_key(slot) && !escapes.contains(slot) {
                        let cnt = store_counts.entry(*slot).or_insert(0);
                        *cnt += 1;
                        if *cnt == 1
                            && let Some(&(load_ii, osr_slot)) = last_load_local.get(val)
                            && osr_slot != *slot
                            && func
                                .locals
                                .get(osr_slot as usize)
                                .is_some_and(|l| l.name.starts_with("__osr_ptr_"))
                            && !bb.insts[load_ii + 1..ii]
                                .iter()
                                .any(|m| matches!(m, IrInst::StoreLocal { slot: s, .. } if *s == osr_slot))
                        {
                            single_store.insert(*slot, (bi, ii, osr_slot));
                        } else {
                            single_store.remove(slot);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    single_store.retain(|s, _| store_counts.get(s) == Some(&1));
    if single_store.is_empty() {
        return false;
    }

    // Verify that `osr_slot` is not modified on any path from `StoreLocal(alias_slot)`
    // to any read of `alias_slot`.
    let mut valid_aliases: HashMap<SlotId, SlotId> = HashMap::new();
    for (&alias_slot, &(def_bi, def_ii, osr_slot)) in &single_store {
        let mut stores_osr = vec![false; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            stores_osr[bi] = bb
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == osr_slot));
        }
        let store_after_def_in_def_bb = func.blocks[def_bi].insts[def_ii + 1..]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == osr_slot));

        let mut ok = true;
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut osr_stored_before_ii = false;
            for (ii, inst) in bb.insts.iter().enumerate() {
                let reads_alias = match inst {
                    IrInst::LoadPtr {
                        addr,
                        volatile: false,
                        ..
                    } => addr_of.get(addr) == Some(&alias_slot),
                    IrInst::LoadLocal { slot, .. } => *slot == alias_slot,
                    _ => false,
                };
                if reads_alias {
                    if bi == def_bi {
                        if ii <= def_ii
                            || bb.insts[def_ii + 1..ii].iter().any(
                                |m| matches!(m, IrInst::StoreLocal { slot, .. } if *slot == osr_slot),
                            )
                        {
                            ok = false;
                            break;
                        }
                    } else {
                        let def_id = func.blocks[def_bi].id;
                        let use_id = bb.id;
                        if store_after_def_in_def_bb
                            || osr_stored_before_ii
                            || !cfg.dominates(def_id, use_id)
                        {
                            ok = false;
                            break;
                        }
                        let mut visited = vec![false; func.blocks.len()];
                        let mut work = std::collections::VecDeque::new();
                        for &pid in cfg.preds(use_id) {
                            if let Some(&p) = id_to_idx.get(&pid)
                                && p != def_bi
                                && !visited[p]
                            {
                                visited[p] = true;
                                work.push_back(p);
                            }
                        }
                        while let Some(cur) = work.pop_front() {
                            if stores_osr[cur] {
                                ok = false;
                                break;
                            }
                            for &pid in cfg.preds(func.blocks[cur].id) {
                                if let Some(&p) = id_to_idx.get(&pid)
                                    && p != def_bi
                                    && !visited[p]
                                {
                                    visited[p] = true;
                                    work.push_back(p);
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                }
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == osr_slot) {
                    osr_stored_before_ii = true;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            valid_aliases.insert(alias_slot, osr_slot);
        }
    }

    if valid_aliases.is_empty() {
        return false;
    }

    for bb in &mut func.blocks {
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for inst in bb.insts.drain(..) {
            match inst {
                IrInst::AddrLocal { slot, .. } if valid_aliases.contains_key(&slot) => {}
                IrInst::StoreLocal { slot, .. } if valid_aliases.contains_key(&slot) => {}
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } if addr_of
                    .get(&addr)
                    .is_some_and(|s| valid_aliases.contains_key(s)) =>
                {
                    let osr_slot = valid_aliases[&addr_of[&addr]];
                    let ty = func.locals[osr_slot as usize].ty.clone();
                    new_insts.push(IrInst::LoadLocal {
                        dst,
                        slot: osr_slot,
                        ty,
                    });
                }
                IrInst::LoadLocal { dst, slot, .. } if valid_aliases.contains_key(&slot) => {
                    let osr_slot = valid_aliases[&slot];
                    let ty = func.locals[osr_slot as usize].ty.clone();
                    new_insts.push(IrInst::LoadLocal {
                        dst,
                        slot: osr_slot,
                        ty,
                    });
                }
                other => new_insts.push(other),
            }
        }
        bb.insts = new_insts;
    }
    aun_ir::opt::dce(func);
    true
}

pub fn access_ref_locals_directly(func: &mut IrFunction) -> bool {
    let ref_locals: HashMap<SlotId, IrType> = func
        .locals
        .iter()
        .filter(|l| {
            l.id as usize >= func.param_count
                && l.name.starts_with("__inl_")
                && matches!(l.ty, IrType::Ref { .. })
        })
        .map(|l| (l.id, l.ty.clone()))
        .collect();
    if ref_locals.is_empty() {
        return false;
    }
    let mut addr_of: HashMap<ValueId, SlotId> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let IrInst::AddrLocal { dst, slot } = inst
            && ref_locals.contains_key(slot)
        {
            addr_of.insert(*dst, *slot);
        }
    }
    // A slot qualifies only if no address of it is used for anything but a whole access.
    let mut escapes: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            let direct = match inst {
                IrInst::LoadPtr { addr, ty, volatile: false, .. } => addr_of
                    .get(addr)
                    .is_some_and(|s| matches!(ty, IrType::Ref { .. }) && ref_locals.contains_key(s))
                    .then_some(*addr),
                IrInst::StorePtr { addr, val, ty, volatile: false } => addr_of
                    .get(addr)
                    .is_some_and(|_| matches!(ty, IrType::Ref { .. }) && val != addr)
                    .then_some(*addr),
                _ => None,
            };
            inst.for_each_use(|v| {
                if Some(v) != direct
                    && let Some(&slot) = addr_of.get(&v)
                {
                    escapes.insert(slot);
                }
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&slot) = addr_of.get(&v)
        {
            escapes.insert(slot);
        }
    }
    addr_of.retain(|_, slot| !escapes.contains(slot));
    if addr_of.is_empty() {
        return false;
    }
    for bb in &mut func.blocks {
        bb.insts.retain_mut(|inst| {
            match inst {
                IrInst::AddrLocal { dst, .. } => return !addr_of.contains_key(dst),
                IrInst::LoadPtr { dst, addr, ty, .. } => {
                    if let Some(&slot) = addr_of.get(addr) {
                        *inst = IrInst::LoadLocal { dst: *dst, slot, ty: ty.clone() };
                    }
                }
                IrInst::StorePtr { addr, val, ty, .. } => {
                    if let Some(&slot) = addr_of.get(addr) {
                        *inst = IrInst::StoreLocal { slot, val: *val, ty: ty.clone() };
                    }
                }
                _ => {}
            }
            true
        });
    }
    true
}

/// Merges non-interfering local slots linked by a `Phi` copy when either:
/// - they form a round-trip copy (`a -> b` and `b -> a`), or
/// - the copy lies inside a natural loop body (eliminating loop-carried `continue`-edge
///   and multi-hop `Phi` copy chains without extending cold non-loop live ranges).
pub fn coalesce_phi_copies(func: &mut IrFunction) -> bool {
    let mut rejected: HashSet<(SlotId, SlotId)> = HashSet::new();
    let mut changed = false;
    loop {
        let cfg = Cfg::build(func);
        let loop_bbs: HashSet<BlockId> = cfg
            .natural_loops()
            .into_iter()
            .flat_map(|lp| lp.body.iter().copied())
            .collect();
        let escaped = func.escaped_locals();
        let eligible = |slot: SlotId| {
            slot as usize >= func.param_count as usize
                && !escaped.get(slot as usize).copied().unwrap_or(false)
        };
        let local = |slot: SlotId| func.locals.iter().find(|l| l.id == slot);
        let mut copied: HashSet<(SlotId, SlotId)> = HashSet::new();
        let mut loop_candidate: Option<(SlotId, SlotId)> = None;
        let mut candidate = None;
        'search: for bb in &func.blocks {
            let in_loop = loop_bbs.contains(&bb.id);
            let mut loaded: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        loaded.insert(*dst, *slot);
                    }
                    IrInst::StoreLocal { slot: to, val, .. } => {
                        if let Some(&from) = loaded.get(val)
                            && from != *to
                            && !rejected.contains(&(from, *to))
                            && eligible(from)
                            && eligible(*to)
                            && let (Some(a), Some(b)) = (local(from), local(*to))
                            && a.ty == b.ty
                            && (a.name.starts_with("__phi_") || b.name.starts_with("__phi_"))
                        {
                            copied.insert((from, *to));
                            // Prefer direct round trips first; otherwise coalesce loop-body
                            // Phi copies so continue-edge and multi-hop loop Phis disappear.
                            if copied.contains(&(*to, from)) {
                                candidate = Some((from, *to));
                                break 'search;
                            }
                            if in_loop && loop_candidate.is_none() {
                                loop_candidate = Some((from, *to));
                            }
                        }
                        loaded.retain(|_, s| s != to);
                    }
                    _ => {}
                }
            }
        }
        let Some((from, to)) = candidate.or(loop_candidate) else {
            break;
        };
        if slots_interfere(func, from, to) {
            rejected.insert((from, to));
            rejected.insert((to, from));
            continue;
        }

        // Keep the source-level variable's slot when only one side is a `Phi` temporary.
        let from_is_phi = func
            .locals
            .iter()
            .any(|l| l.id == from && l.name.starts_with("__phi_"));
        let (keep, drop) = if from_is_phi { (to, from) } else { (from, to) };
        for bb in &mut func.blocks {
            let mut current: HashSet<ValueId> = HashSet::new();
            bb.insts.retain_mut(|inst| match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    if *slot == drop {
                        *slot = keep;
                    }
                    if *slot == keep {
                        current.insert(*dst);
                    }
                    true
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if *slot == drop {
                        *slot = keep;
                    }
                    if *slot != keep {
                        return true;
                    }
                    if current.contains(val) {
                        return false;
                    }
                    current.clear();
                    true
                }
                _ => true,
            });
        }
        changed = true;
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Whether slots `a` and `b` must stay apart: one is written with something other than the
/// other's current value while the other is still needed, or a value read from one is used
/// after a write to the other (the backend may read it from the slot lazily).
fn slots_interfere(func: &IrFunction, a: SlotId, b: SlotId) -> bool {
    let bit = |slot: SlotId| if slot == a { 1u8 } else if slot == b { 2 } else { 0 };
    let cfg = Cfg::build(func);
    let idx: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, bb)| (bb.id, i)).collect();

    // Per block: values loaded from either slot, and for each store whether it writes the
    // other slot's current value.
    let mut copies: HashSet<(usize, usize)> = HashSet::new();
    let mut loads: HashMap<ValueId, (usize, u8)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut current: HashMap<ValueId, u8> = HashMap::new();
        let mut stale: HashSet<ValueId> = HashSet::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            let mut used_stale = false;
            inst.for_each_use(|v| used_stale |= stale.contains(&v));
            if used_stale {
                return true;
            }
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if bit(*slot) != 0 => {
                    current.insert(*dst, bit(*slot));
                    loads.insert(*dst, (bi, bit(*slot)));
                }
                IrInst::StoreLocal { slot, val, .. } if bit(*slot) != 0 => {
                    let written = bit(*slot);
                    if current.get(val).is_some_and(|&m| m != written) {
                        copies.insert((bi, ii));
                    }
                    // Loads of either slot other than the stored value no longer match.
                    for (&v, _) in &current {
                        if v != *val {
                            stale.insert(v);
                        }
                    }
                    current.retain(|v, _| v == val);
                }
                _ => {}
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && stale.contains(&v)
        {
            return true;
        }
    }
    // A value read from a slot and used in another block cannot be tracked here.
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut escapes = false;
        let mut check = |v: ValueId| {
            escapes |= loads.get(&v).is_some_and(|&(def, _)| def != bi);
        };
        for inst in &bb.insts {
            inst.for_each_use(&mut check);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            check(v);
        }
        if escapes {
            return true;
        }
    }

    let transfer = |bi: usize, mut live: u8| {
        for inst in func.blocks[bi].insts.iter().rev() {
            match inst {
                IrInst::LoadLocal { slot, .. } => live |= bit(*slot),
                IrInst::StoreLocal { slot, .. } => live &= !bit(*slot),
                _ => {}
            }
        }
        live
    };
    let live_out = |live_in: &[u8], bi: usize| {
        cfg.succs(func.blocks[bi].id)
            .iter()
            .filter_map(|s| idx.get(s))
            .fold(0u8, |acc, &s| acc | live_in[s])
    };
    let mut live_in = vec![0u8; func.blocks.len()];
    loop {
        let mut grew = false;
        for bi in (0..func.blocks.len()).rev() {
            let next = transfer(bi, live_out(&live_in, bi));
            if next != live_in[bi] {
                live_in[bi] = next;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out(&live_in, bi);
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::LoadLocal { slot, .. } => live |= bit(*slot),
                IrInst::StoreLocal { slot, .. } if bit(*slot) != 0 => {
                    let other = 3 & !bit(*slot);
                    if live & other != 0 && !copies.contains(&(bi, ii)) {
                        return true;
                    }
                    live &= !bit(*slot);
                }
                _ => {}
            }
        }
    }
    false
}

/// Materializes multi-use cross-block or cross-call 1-2 byte SSA values into `LocalSlot`s
/// (and re-emits `LoadLocal` at each use for immutable single-load param slots) so `regalloc`
/// can allocate them to `B`/`C`/`BC`/`E`/`D` with full IPRA instead of spilling them to
/// Uchiguri scratch RAM.
fn promote_multi_use_ssa_to_slots(
    func: &mut IrFunction,
    fn_ret_tys: &[IrType],
    ext_ret_tys: &[Option<IrType>],
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let is_promotable_scalar = |ty: &IrType| -> bool {
        match ty {
            IrType::Bool => true,
            IrType::Int(it) | IrType::Fixed { base: it, .. } => it.byte_size() <= 2,
            _ => false,
        }
    };
    let n_slots = func.locals.len();
    let mut store_counts = vec![0usize; n_slots];
    let mut addr_taken = vec![false; n_slots];

    enum DefKind {
        ImmutableLoad(SlotId, IrType),
        Computed(IrType),
    }
    let mut defs: HashMap<ValueId, (usize, usize, DefKind)> = HashMap::new();
    let mut uses: HashMap<ValueId, Vec<(usize, Option<usize>)>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(c) = store_counts.get_mut(*slot as usize) {
                        *c += 1;
                    }
                }
                IrInst::AddrLocal { slot, .. } => {
                    if let Some(f) = addr_taken.get_mut(*slot as usize) {
                        *f = true;
                    }
                }
                _ => {}
            }
            let mut seen_in_inst: Vec<ValueId> = Vec::new();
            inst.for_each_use(|v| {
                if !seen_in_inst.contains(&v) {
                    seen_in_inst.push(v);
                    uses.entry(v).or_default().push((bi, Some(ii)));
                }
            });
            match inst {
                IrInst::LoadLocal { dst, slot, ty } if is_promotable_scalar(ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::ImmutableLoad(*slot, ty.clone())));
                }
                IrInst::BinOp { dst, ty, op, .. } => {
                    let res_ty = if matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    ) {
                        IrType::Bool
                    } else {
                        ty.clone()
                    };
                    if is_promotable_scalar(&res_ty) {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(res_ty)));
                    }
                }
                IrInst::UnOp { dst, ty, .. } if is_promotable_scalar(ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                }
                IrInst::Cast { dst, to_ty, .. } if is_promotable_scalar(to_ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::Computed(to_ty.clone())));
                }
                IrInst::LoadPtr {
                    dst,
                    ty,
                    volatile: false,
                    ..
                } if is_promotable_scalar(ty) => {
                    // Do not materialize 1-byte `LoadPtr` values that feed a `StorePtr` (preserves
                    // `ByteCopyLoop` pattern recognition in `analysis::detect_byte_copy_loops`).
                    let feeds_store_ptr = func.blocks.iter().any(|b| {
                        b.insts.iter().any(|u| {
                            matches!(u, IrInst::StorePtr { val, .. } if *val == *dst)
                        })
                    });
                    if !feeds_store_ptr {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                IrInst::Call {
                    dst: Some(dst),
                    func: cid,
                    ..
                } => {
                    if let Some(ty) = fn_ret_tys.get(*cid as usize)
                        && is_promotable_scalar(ty)
                    {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                IrInst::ExternCall {
                    dst: Some(dst),
                    extern_fn,
                    ..
                } => {
                    if let Some(Some(ty)) = ext_ret_tys.get(*extern_fn as usize)
                        && is_promotable_scalar(ty)
                    {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                _ => {}
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                uses.entry(v).or_default().push((bi, None));
            }
            _ => {}
        }
    }

    // Decide which SSA values to promote.
    let mut to_promote: HashMap<ValueId, (SlotId, IrType, bool)> = HashMap::new(); // (slot, ty, drop_def)
    let mut def_order: Vec<ValueId> = defs.keys().copied().collect();
    def_order.sort_unstable();

    for v in def_order {
        let Some(u_list) = uses.get(&v) else {
            continue;
        };
        if u_list.len() < 2 {
            continue;
        }
        let (def_bi, def_ii, ref kind) = defs[&v];
        let cross_bb = u_list.iter().any(|&(ubi, _)| ubi != def_bi);
        let same_bb_across_call = !cross_bb && {
            let last_ii = u_list
                .iter()
                .map(|&(_, oii)| oii.unwrap_or(func.blocks[def_bi].insts.len()))
                .max()
                .unwrap_or(def_ii);
            func.blocks[def_bi].insts[def_ii + 1..last_ii].iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                )
            })
        };
        if !cross_bb && !same_bb_across_call {
            continue;
        }
        match kind {
            DefKind::ImmutableLoad(slot, ty) => {
                let s = *slot as usize;
                if s < n_slots && store_counts[s] == 0 && !addr_taken[s] {
                    to_promote.insert(v, (*slot, ty.clone(), true));
                }
            }
            DefKind::Computed(ty) => {
                // Leave single-block 16-bit pointer bases (`v + const` -> `LoadPtr`/`StorePtr`)
                // intact so `analysis::detect_iy_bb_ptrs` can promote them to `IY` displacement addressing.
                let is_u16 = matches!(ty, IrType::Int(it) if it.byte_size() == 2);
                if !cross_bb && is_u16 {
                    let ptr_like_uses = u_list
                        .iter()
                        .filter(|&&(ubi, oii)| {
                            oii.is_some_and(|uii| {
                                matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::LoadPtr { addr, .. }
                                        | IrInst::StorePtr { addr, .. }
                                        if addr == v
                                ) || matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::FieldAddr { base, .. } if base == v
                                ) || matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::BinOp {
                                        op: IrBinOp::Add,
                                        lhs,
                                        rhs,
                                        ..
                                    } if lhs == v || rhs == v
                                )
                            })
                        })
                        .count();
                    if ptr_like_uses >= 3 {
                        continue;
                    }
                }
                let new_slot = func.locals.len() as SlotId;
                func.locals.push(LocalSlot {
                    id: new_slot,
                    name: format!("__ssa_r{v}"),
                    ty: ty.clone(),
                    mutable: false,
                });
                to_promote.insert(v, (new_slot, ty.clone(), false));
            }
        }
    }

    if to_promote.is_empty() {
        return false;
    }

    // Rewrite blocks: insert StoreLocal after promoted computed defs, drop promoted ImmutableLoads,
    // and insert fresh LoadLocal before every use of a promoted ValueId.
    for bi in 0..func.blocks.len() {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);
        for (ii, mut inst) in old_insts.into_iter().enumerate() {
            // Check if this instruction itself is a dropped ImmutableLoad.
            if let IrInst::LoadLocal { dst, .. } = &inst
                && let Some(&(_, _, true)) = to_promote.get(dst)
            {
                continue;
            }
            // Collect promoted operands used by this instruction.
            let mut remap: Vec<(ValueId, ValueId)> = Vec::new();
            inst.for_each_use(|v| {
                if to_promote.contains_key(&v) && !remap.iter().any(|&(old, _)| old == v) {
                    let fresh = func.next_val;
                    func.next_val += 1;
                    remap.push((v, fresh));
                }
            });
            for &(old_v, fresh_v) in &remap {
                let (slot, ref ty, _) = to_promote[&old_v];
                new_insts.push(IrInst::LoadLocal {
                    dst: fresh_v,
                    slot,
                    ty: ty.clone(),
                });
            }
            if !remap.is_empty() {
                inst.for_each_use_mut(|v| {
                    if let Some(&(_, fresh_v)) = remap.iter().find(|&&(old_v, _)| old_v == *v) {
                        *v = fresh_v;
                    }
                });
            }
            let computed_store = inst.dst().and_then(|d| {
                to_promote
                    .get(&d)
                    .filter(|&&(_, _, drop_def)| !drop_def)
                    .map(|&(slot, ref ty, _)| (d, slot, ty.clone()))
            });
            let _ = ii;
            new_insts.push(inst);
            if let Some((d, slot, ty)) = computed_store {
                new_insts.push(IrInst::StoreLocal { slot, val: d, ty });
            }
        }
        // Rewrite terminator if it uses a promoted ValueId.
        match &mut func.blocks[bi].term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if let Some(&(slot, ref ty, _)) = to_promote.get(v) {
                    let fresh = func.next_val;
                    func.next_val += 1;
                    new_insts.push(IrInst::LoadLocal {
                        dst: fresh,
                        slot,
                        ty: ty.clone(),
                    });
                    *v = fresh;
                }
            }
            _ => {}
        }
        func.blocks[bi].insts = new_insts;
    }
    true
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
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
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

/// Coalesces contiguous runs of non-volatile zero stores (`0u8`, `0i8`, `false`, `0u16`, `0i16`)
/// into adjacent struct fields on the same base pointer into a single `IrInst::MemSet` (>= 6 bytes).
pub fn coalesce_zero_field_stores(func: &mut IrFunction) -> bool {
    let mut changed = false;
    let mut next_val = func.next_val;
    let param_count = func.param_count;
    let mut ref_param_loads: HashSet<ValueId> = HashSet::new();
    let mut ref_param_addrs: HashSet<ValueId> = HashSet::new();
    for _ in 0..3 {
        let prev = ref_param_loads.len() + ref_param_addrs.len();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. }
                        if (*slot as usize) < param_count
                            && matches!(func.locals[*slot as usize].ty, IrType::Ref { .. }) =>
                    {
                        ref_param_loads.insert(*dst);
                    }
                    IrInst::AddrLocal { dst, slot }
                        if (*slot as usize) < param_count
                            && matches!(func.locals[*slot as usize].ty, IrType::Ref { .. }) =>
                    {
                        ref_param_addrs.insert(*dst);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if ref_param_addrs.contains(addr) => {
                        ref_param_loads.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if ref_param_loads.contains(base) => {
                        ref_param_loads.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if ref_param_loads.len() + ref_param_addrs.len() == prev {
            break;
        }
    }

    for bb in &mut func.blocks {
        let mut field_base_off: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        let mut zero_consts: HashSet<ValueId> = HashSet::new();

        #[derive(Clone, Copy)]
        struct ZeroStoreRec {
            inst_idx: usize,
            root_base: ValueId,
            off: u16,
            size: u16,
        }

        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val: 0, .. } | IrInst::ConstBool { dst, val: false } => {
                    zero_consts.insert(*dst);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(root, base_off)) = field_base_off.get(base) {
                        if let Some(tot) = base_off.checked_add(*byte_offset) {
                            field_base_off.insert(*dst, (root, tot));
                        }
                    } else {
                        field_base_off.insert(*dst, (*base, *byte_offset));
                    }
                }
                _ => {}
            }
        }

        let mut runs: Vec<Vec<ZeroStoreRec>> = Vec::new();
        let mut cur_run: Vec<ZeroStoreRec> = Vec::new();

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::FieldAddr { .. } => {}
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } if zero_consts.contains(val) => {
                    let w: u16 = match ty {
                        IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => 1,
                        IrType::Int(IntType::U16 | IntType::I16) => 2,
                        _ => 0,
                    };
                    if w > 0 {
                        let (root_base, off) =
                            field_base_off.get(addr).copied().unwrap_or((*addr, 0));
                        if cur_run
                            .last()
                            .is_some_and(|prev| prev.root_base != root_base)
                        {
                            runs.push(std::mem::take(&mut cur_run));
                        }
                        cur_run.push(ZeroStoreRec {
                            inst_idx: ii,
                            root_base,
                            off,
                            size: w,
                        });
                    } else if !cur_run.is_empty() {
                        runs.push(std::mem::take(&mut cur_run));
                    }
                }
                _ => {
                    if !cur_run.is_empty() {
                        runs.push(std::mem::take(&mut cur_run));
                    }
                }
            }
        }
        if !cur_run.is_empty() {
            runs.push(cur_run);
        }

        // Split any run that isn't strictly contiguous or has duplicates, and apply valid >= 6B runs
        // from right to left so instruction indices remain stable while splicing.
        let mut splices: Vec<(Vec<usize>, usize, ValueId, u16, u16)> = Vec::new();
        for run in runs {
            if run.len() < 3 {
                continue;
            }
            let root = run[0].root_base;
            let mut sorted = run;
            sorted.sort_by_key(|r| r.off);
            let mut valid = true;
            let mut cursor = sorted[0].off;
            for r in &sorted {
                if r.off != cursor {
                    valid = false;
                    break;
                }
                let Some(next) = cursor.checked_add(r.size) else {
                    valid = false;
                    break;
                };
                cursor = next;
            }
            let start_off = sorted[0].off;
            let total_bytes = cursor.saturating_sub(start_off);
            let min_bytes = if ref_param_loads.contains(&root) { 12 } else { 6 };
            if !valid || total_bytes < min_bytes {
                continue;
            }
            let mut idxs: Vec<usize> = sorted.iter().map(|r| r.inst_idx).collect();
            idxs.sort_unstable();
            let emit_after = *idxs.last().unwrap();
            splices.push((idxs, emit_after, root, start_off, total_bytes));
        }

        if splices.is_empty() {
            continue;
        }
        let drop_set: HashSet<usize> = splices.iter().flat_map(|s| s.0.iter().copied()).collect();
        let mut insert_at: HashMap<usize, Vec<IrInst>> = HashMap::new();
        let u8t = IrType::Int(IntType::U8);
        for (_, anchor, root, start_off, total_bytes) in splices {
            let mut seq = Vec::new();
            let dst_addr = if start_off == 0 {
                root
            } else {
                let fa_v = next_val;
                next_val += 1;
                seq.push(IrInst::FieldAddr {
                    dst: fa_v,
                    base: root,
                    byte_offset: start_off,
                });
                fa_v
            };
            let zero_v = next_val;
            next_val += 1;
            seq.push(IrInst::ConstInt {
                dst: zero_v,
                ty: u8t.clone(),
                val: 0,
            });
            seq.push(IrInst::MemSet {
                dst_addr,
                val: zero_v,
                len: total_bytes,
            });
            insert_at.entry(anchor).or_default().extend(seq);
        }

        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            if !drop_set.contains(&ii) {
                new_insts.push(inst.clone());
            }
            if let Some(seq) = insert_at.remove(&ii) {
                new_insts.extend(seq);
            }
        }
        bb.insts = new_insts;
        changed = true;
    }

    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
    }
    if coalesce_struct_init_spans(func) {
        changed = true;
    }
    changed
}

/// Lowers contiguous struct-initialization spans containing interleaved zero and non-zero
/// `StorePtr`s into a leading `IrInst::MemSet(..., 0, span_len)` followed by only the non-zero
/// stores. Soundness requires every byte in the span to be written before any read/alias, and
/// no non-zero write to be later overwritten by a zero write within the same window.
fn coalesce_struct_init_spans(func: &mut IrFunction) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ByteState {
        Uncovered,
        Zero,
        NonZero,
        Conflict,
    }

    #[derive(Clone, Copy)]
    struct SpanStore {
        inst_idx: usize,
        off: u16,
        size: u16,
        is_zero: bool,
    }

    let mut changed = false;
    let mut next_val = func.next_val;
    let escaped = collect_escaped_slots(func);
    let is_escaped = |s: SlotId| (s as usize) < escaped.len() && escaped[s as usize];
    let u8t = IrType::Int(IntType::U8);

    let mut zero_consts: HashSet<ValueId> = HashSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::ConstInt { dst, val: 0, .. }
            | IrInst::ConstBool { dst, val: false } = inst
            {
                zero_consts.insert(*dst);
            }
        }
    }

    let mut ref_param_slots: HashSet<SlotId> = HashSet::new();
    let mut addr_local_map: HashMap<ValueId, SlotId> = HashMap::new();
    for (si, loc) in func.locals.iter().enumerate() {
        if si < func.param_count && matches!(loc.ty, IrType::Ref { .. }) {
            ref_param_slots.insert(si as SlotId);
        }
    }
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::AddrLocal { dst, slot } = inst {
                addr_local_map.insert(*dst, *slot);
            }
        }
    }
    for b in &func.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    ref_param_slots.remove(slot);
                }
                IrInst::StorePtr { addr, .. } => {
                    if let Some(&slot) = addr_local_map.get(addr) {
                        ref_param_slots.remove(&slot);
                    }
                }
                _ => {}
            }
        }
    }
    let mut ref_param_loads: HashMap<ValueId, (SlotId, ValueId)> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::LoadPtr {
                dst,
                addr,
                ty: IrType::Ref { .. },
                volatile: false,
            } = inst
                && let Some(&slot) = addr_local_map.get(addr)
                && ref_param_slots.contains(&slot)
            {
                ref_param_loads.insert(*dst, (slot, *addr));
            }
        }
    }

    for bb in &mut func.blocks {
        let mut field_base_off: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        for inst in &bb.insts {
            if let IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } = inst
            {
                if let Some(&(root, base_off)) = field_base_off.get(base) {
                    if let Some(tot) = base_off.checked_add(*byte_offset) {
                        field_base_off.insert(*dst, (root, tot));
                    }
                } else {
                    field_base_off.insert(*dst, (*base, *byte_offset));
                }
            }
        }

        // Partition into alias-free windows of stores sharing one `root_base`.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum RootKey {
            Val(ValueId),
            RefSlot(SlotId, ValueId),
        }
        let mut windows: Vec<(RootKey, ValueId, Vec<SpanStore>)> = Vec::new();
        let mut cur_key: Option<RootKey> = None;
        let mut cur_root_val: ValueId = 0;
        let mut cur_stores: Vec<SpanStore> = Vec::new();

        for (ii, inst) in bb.insts.iter().enumerate() {
            let allowed_non_store = match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::FixedInt { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrFn { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::Cast { .. } => true,
                IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } => {
                    !is_escaped(*slot)
                }
                IrInst::LoadPtr { dst, .. } => ref_param_loads.contains_key(dst),
                IrInst::UnOp { mode, .. } => *mode != ArithMode::Checked,
                IrInst::BinOp { op, mode, .. } => {
                    *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
                }
                _ => false,
            };
            if allowed_non_store {
                continue;
            }
            if let IrInst::MemSet { dst_addr, val, len } = inst
                && *len > 0
                && zero_consts.contains(val)
            {
                let (root_base, off) = field_base_off
                    .get(dst_addr)
                    .copied()
                    .unwrap_or((*dst_addr, 0));
                let rkey = match ref_param_loads.get(&root_base) {
                    Some(&(slot, al)) => RootKey::RefSlot(slot, al),
                    None => RootKey::Val(root_base),
                };
                if cur_key.is_some_and(|k| k != rkey) && !cur_stores.is_empty() {
                    windows.push((
                        cur_key.unwrap(),
                        cur_root_val,
                        std::mem::take(&mut cur_stores),
                    ));
                }
                if cur_key != Some(rkey) {
                    cur_key = Some(rkey);
                    cur_root_val = root_base;
                }
                cur_stores.push(SpanStore {
                    inst_idx: ii,
                    off,
                    size: *len,
                    is_zero: true,
                });
                continue;
            }
            if let IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: false,
            } = inst
            {
                let w: u16 = match ty {
                    IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => 1,
                    IrType::Int(IntType::U16 | IntType::I16) => 2,
                    IrType::Int(IntType::U32 | IntType::I32) => 4,
                    _ => 0,
                };
                if w > 0 {
                    let (root_base, off) =
                        field_base_off.get(addr).copied().unwrap_or((*addr, 0));
                    let rkey = match ref_param_loads.get(&root_base) {
                        Some(&(slot, al)) => RootKey::RefSlot(slot, al),
                        None => RootKey::Val(root_base),
                    };
                    if cur_key.is_some_and(|k| k != rkey) && !cur_stores.is_empty() {
                        windows.push((
                            cur_key.unwrap(),
                            cur_root_val,
                            std::mem::take(&mut cur_stores),
                        ));
                    }
                    if cur_key != Some(rkey) {
                        cur_key = Some(rkey);
                        cur_root_val = root_base;
                    }
                    cur_stores.push(SpanStore {
                        inst_idx: ii,
                        off,
                        size: w,
                        is_zero: zero_consts.contains(val),
                    });
                    continue;
                }
            }
            if !cur_stores.is_empty() {
                windows.push((
                    cur_key.unwrap(),
                    cur_root_val,
                    std::mem::take(&mut cur_stores),
                ));
            }
            cur_key = None;
        }
        if !cur_stores.is_empty() {
            windows.push((cur_key.unwrap(), cur_root_val, cur_stores));
        }

        let mut drop_set: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<IrInst>> = HashMap::new();

        for (rkey, _root, stores) in windows {
            if stores.iter().filter(|s| s.is_zero).count() < 4 {
                continue;
            }
            let Some(max_end) = stores
                .iter()
                .filter_map(|s| s.off.checked_add(s.size))
                .max()
            else {
                continue;
            };
            if max_end == 0 || max_end > 256 {
                continue;
            }
            let mut bytes = vec![ByteState::Uncovered; max_end as usize];
            for s in &stores {
                let end = (s.off + s.size) as usize;
                if end > bytes.len() {
                    continue;
                }
                for b in &mut bytes[s.off as usize..end] {
                    if s.is_zero {
                        *b = match *b {
                            ByteState::NonZero | ByteState::Conflict => ByteState::Conflict,
                            ByteState::Uncovered | ByteState::Zero => ByteState::Zero,
                        };
                    } else if *b != ByteState::Conflict {
                        *b = ByteState::NonZero;
                    }
                }
            }

            let mut pos = 0usize;
            while pos < bytes.len() {
                if !matches!(bytes[pos], ByteState::Zero | ByteState::NonZero) {
                    pos += 1;
                    continue;
                }
                let start = pos;
                while pos < bytes.len() && matches!(bytes[pos], ByteState::Zero | ByteState::NonZero)
                {
                    pos += 1;
                }
                let end = pos;
                let zero_bytes = bytes[start..end]
                    .iter()
                    .filter(|&&b| b == ByteState::Zero)
                    .count();
                let in_span: Vec<&SpanStore> = stores
                    .iter()
                    .filter(|s| (s.off as usize) >= start && ((s.off + s.size) as usize) <= end)
                    .collect();
                let zero_stores: Vec<&SpanStore> =
                    in_span.iter().copied().filter(|s| s.is_zero).collect();
                let est_saved: usize = zero_stores
                    .iter()
                    .map(|s| match s.size {
                        1 => 3,
                        2 => 5,
                        _ => 9,
                    })
                    .sum();
                if zero_stores.len() < 4 || zero_bytes < 8 || est_saved < 18 {
                    continue;
                }
                let Some(first_idx) = in_span.iter().map(|s| s.inst_idx).min() else {
                    continue;
                };
                for s in zero_stores {
                    drop_set.insert(s.inst_idx);
                }
                let start_u16 = start as u16;
                let len_u16 = (end - start) as u16;
                let mut seq = Vec::new();
                let base_val = match rkey {
                    RootKey::Val(v) => v,
                    RootKey::RefSlot(slot, al) => {
                        let lv = next_val;
                        next_val += 1;
                        seq.push(IrInst::LoadPtr {
                            dst: lv,
                            addr: al,
                            ty: func.locals[slot as usize].ty.clone(),
                            volatile: false,
                        });
                        lv
                    }
                };
                let dst_addr = if start_u16 == 0 {
                    base_val
                } else {
                    let fa_v = next_val;
                    next_val += 1;
                    seq.push(IrInst::FieldAddr {
                        dst: fa_v,
                        base: base_val,
                        byte_offset: start_u16,
                    });
                    fa_v
                };
                let zero_v = next_val;
                next_val += 1;
                seq.push(IrInst::ConstInt {
                    dst: zero_v,
                    ty: u8t.clone(),
                    val: 0,
                });
                seq.push(IrInst::MemSet {
                    dst_addr,
                    val: zero_v,
                    len: len_u16,
                });
                insert_before.entry(first_idx).or_default().extend(seq);
            }
        }

        if drop_set.is_empty() {
            continue;
        }
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(seq) = insert_before.remove(&ii) {
                new_insts.extend(seq);
            }
            if !drop_set.contains(&ii) {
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaseRoot {
    Global(u32, u32),
    RomGlobal(u32, u32),
    Fixed(u32),
    Local(SlotId, u32),
    Slot(SlotId, u32),
    Val(ValueId, u32),
    Unknown,
}

fn resolve_base_root(
    defs: &HashMap<ValueId, IrInst>,
    globals: &[IrGlobal],
    consts: &HashMap<ValueId, i64>,
    mut v: ValueId,
) -> BaseRoot {
    let mut off = 0u32;
    for _ in 0..8 {
        match defs.get(&v) {
            Some(IrInst::AddrGlobal { global, .. }) => {
                if globals.get(*global as usize).is_some_and(|g| g.in_rom) {
                    return BaseRoot::RomGlobal(*global, off);
                }
                if let Some(fa) = globals.get(*global as usize).and_then(|g| g.fixed_addr) {
                    return BaseRoot::Fixed((fa as u32).saturating_add(off));
                }
                return BaseRoot::Global(*global, off);
            }
            Some(IrInst::AddrLocal { slot, .. }) => return BaseRoot::Local(*slot, off),
            Some(IrInst::ConstInt { val, .. }) => {
                return BaseRoot::Fixed(((*val as u16) as u32).saturating_add(off));
            }
            Some(IrInst::FieldAddr {
                base, byte_offset, ..
            }) => {
                off = off.saturating_add(*byte_offset as u32);
                v = *base;
            }
            Some(IrInst::Cast {
                val,
                from_ty,
                to_ty,
                ..
            }) if matches!(
                from_ty,
                IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
            ) && matches!(
                to_ty,
                IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
            ) =>
            {
                v = *val;
            }
            Some(IrInst::BinOp {
                op: IrBinOp::Add,
                lhs,
                rhs,
                ..
            }) => {
                if let Some(&c) = consts.get(rhs) {
                    off = off.saturating_add((c as u16) as u32);
                    v = *lhs;
                } else if let Some(&c) = consts.get(lhs) {
                    off = off.saturating_add((c as u16) as u32);
                    v = *rhs;
                } else {
                    return BaseRoot::Val(v, off);
                }
            }
            Some(IrInst::LoadLocal { slot, .. }) => return BaseRoot::Slot(*slot, off),
            _ => return BaseRoot::Val(v, off),
        }
    }
    BaseRoot::Unknown
}

fn non_overlapping_bases(
    defs: &HashMap<ValueId, IrInst>,
    globals: &[IrGlobal],
    consts: &HashMap<ValueId, i64>,
    src_base: ValueId,
    dst_base: ValueId,
    len: u16,
) -> bool {
    let n = len as u32;
    let r_src = resolve_base_root(defs, globals, consts, src_base);
    let r_dst = resolve_base_root(defs, globals, consts, dst_base);
    match (r_src, r_dst) {
        (BaseRoot::RomGlobal(..), _) => true,
        (BaseRoot::Global(g1, o1), BaseRoot::Global(g2, o2)) if g1 == g2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Local(s1, o1), BaseRoot::Local(s2, o2)) if s1 == s2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Fixed(a1), BaseRoot::Fixed(a2)) => a1 + n <= a2 || a2 + n <= a1,
        (BaseRoot::Slot(s1, o1), BaseRoot::Slot(s2, o2)) if s1 == s2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Val(v1, o1), BaseRoot::Val(v2, o2)) if v1 == v2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Unknown, _) | (_, BaseRoot::Unknown) => false,
        _ => true,
    }
}

/// Lowers simple constant-trip counted byte fill/copy loops (`for i in 0..N`) directly into
/// `IrInst::MemSet` / `IrInst::MemCopy` (`LDIR`) before loop strength reduction/rotation.
pub fn lower_memset_memcpy_loops(func: &mut IrFunction, is_release: bool) -> bool {
    lower_memset_memcpy_loops_with_globals(func, &[], is_release)
}

/// Same as `lower_memset_memcpy_loops`, using `globals` metadata (`in_rom`, `fixed_addr`)
/// to validate aliasing for `mem_write_u8` / `mem_read_u8` copy loops.
pub fn lower_memset_memcpy_loops_with_globals(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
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
                (h != entry_id
                    && latches.len() == 1
                    && body.len() == 2
                    && latches[0] != h
                    && !processed_headers.contains(&h))
                .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, _)| *h);
        let Some((header, body_id, body)) = loops.into_iter().next() else {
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
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let (Some(&pre_idx), Some(&hdr_idx), Some(&body_idx)) = (
            bb_idx_map.get(&preheader_id),
            bb_idx_map.get(&header),
            bb_idx_map.get(&body_id),
        ) else {
            continue;
        };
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
        if then_bb != body_id || body.contains(&else_bb) {
            continue;
        }
        if !matches!(func.blocks[body_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }
        let exit_bb = else_bb;

        let hdr_pure = func.blocks[hdr_idx].insts.iter().all(|inst| {
            matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::Cast { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Lt | IrBinOp::Le,
                        ..
                    }
            )
        });
        if !hdr_pure {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut all_defs: HashMap<ValueId, IrInst> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    all_defs.insert(d, inst.clone());
                    def_bb.insert(d, bb.id);
                }
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
            }
        }

        // Verify no value defined inside `header` or `body_id` is used outside the loop.
        let mut loop_defs: HashSet<ValueId> = HashSet::new();
        for &bid in &[header, body_id] {
            for inst in &func.blocks[bb_idx_map[&bid]].insts {
                if let Some(d) = inst.dst() {
                    loop_defs.insert(d);
                }
            }
        }
        let mut used_outside = false;
        for bb in &func.blocks {
            if body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if loop_defs.contains(&v) {
                        used_outside = true;
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && loop_defs.contains(&v)
            {
                used_outside = true;
            }
        }
        if used_outside {
            continue;
        }

        // Extract counted header: `iv < N` / `iv <= N - 1` starting at `0`.
        let mut hdr_loads: HashMap<ValueId, SlotId> = HashMap::new();
        let mut hdr_defs: HashSet<ValueId> = HashSet::new();
        for inst in &func.blocks[hdr_idx].insts {
            if let Some(d) = inst.dst() {
                hdr_defs.insert(d);
            }
            if let IrInst::LoadLocal { dst, slot, .. } = inst {
                hdr_loads.insert(*dst, *slot);
            }
        }
        let Some(IrInst::BinOp {
            dst: cmp_dst,
            op: cmp_op @ (IrBinOp::Lt | IrBinOp::Le),
            ty: IrType::Int(iv_it @ (IntType::U8 | IntType::U16)),
            lhs,
            rhs,
            ..
        }) = func.blocks[hdr_idx].insts.last()
        else {
            continue;
        };
        if *cmp_dst != cond {
            continue;
        }
        let Some(&iv_slot) = hdr_loads.get(lhs) else {
            continue;
        };
        if (iv_slot as usize) >= escaped.len() || escaped[iv_slot as usize] {
            continue;
        }
        let Some(bound) = consts.get(rhs).copied() else {
            continue;
        };
        let Some(trip_count) = (if *cmp_op == IrBinOp::Lt {
            Some(bound)
        } else {
            bound.checked_add(1)
        }) else {
            continue;
        };
        let max_n = if *iv_it == IntType::U8 { 255 } else { 0xFFFF };
        if !(2..=max_n).contains(&trip_count) {
            continue;
        }
        if find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts) != Some(0) {
            continue;
        }

        // Validate `body_bb` instructions: pure address arithmetic, optional single non-volatile
        // LoadPtr(u8), one StorePtr(u8, non-volatile), and one `iv = iv + 1` update.
        let body_bb = &func.blocks[body_idx];
        let mut has_disallowed = false;
        let mut store_locals: Vec<(usize, SlotId, ValueId)> = Vec::new();
        let mut store_ptrs: Vec<(usize, ValueId, ValueId)> = Vec::new();
        let mut load_ptrs: Vec<usize> = Vec::new();
        let mut body_inst_by_dst: HashMap<ValueId, (usize, IrInst)> = HashMap::new();

        for (ii, inst) in body_bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                body_inst_by_dst.insert(d, (ii, inst.clone()));
            }
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::LoadLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::SlicePtr { .. }
                | IrInst::SliceLen { .. }
                | IrInst::Cast { .. }
                | IrInst::UnOp { .. }
                | IrInst::BinOp { .. } => {}
                IrInst::IndexAddr { elem_size, len, .. } => {
                    if *elem_size != 1 || (!is_release && *len > 0 && trip_count > *len as i64) {
                        has_disallowed = true;
                        break;
                    }
                }
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile,
                    ..
                } => {
                    let is_ref_param_reload = !*volatile
                        && matches!(ty, IrType::Ref { .. })
                        && matches!(
                            all_defs.get(addr),
                            Some(IrInst::AddrLocal { slot, .. }) if (*slot as usize) < func.param_count
                        );
                    if is_ref_param_reload {
                        // Pure reload of an immutable Ref parameter slot (not an array element read).
                    } else if *volatile
                        || !matches!(
                            ty,
                            IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                        )
                    {
                        has_disallowed = true;
                        break;
                    } else {
                        load_ptrs.push(ii);
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    store_locals.push((ii, *slot, *val));
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } => {
                    if *volatile
                        || !matches!(
                            ty,
                            IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                        )
                    {
                        has_disallowed = true;
                        break;
                    }
                    store_ptrs.push((ii, *addr, *val));
                }
                _ => {
                    has_disallowed = true;
                    break;
                }
            }
        }
        if has_disallowed
            || store_locals.len() != 1
            || store_ptrs.is_empty()
            || load_ptrs.len() > 1
            || (!load_ptrs.is_empty() && store_ptrs.len() != 1)
            || store_ptrs.len() > 4
        {
            continue;
        }
        let (_, sl_slot, sl_val) = store_locals[0];
        if sl_slot != iv_slot {
            continue;
        }
        let iv_step_ok = matches!(
            body_inst_by_dst.get(&sl_val),
            Some((_, IrInst::BinOp { op: IrBinOp::Add, lhs, rhs, .. }))
                if (matches!(body_inst_by_dst.get(lhs), Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot)
                    && consts.get(rhs) == Some(&1))
                || (matches!(body_inst_by_dst.get(rhs), Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot)
                    && consts.get(lhs) == Some(&1))
        );
        if !iv_step_ok {
            continue;
        }

        let is_iv_index = |idx_v: ValueId| -> bool {
            let mut cur = idx_v;
            if let Some((_, IrInst::Cast {
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
                ..
            })) = body_inst_by_dst.get(&cur)
            {
                cur = *val;
            }
            matches!(
                body_inst_by_dst.get(&cur),
                Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot
            )
        };

        let extract_byte_indexed_base = |addr_v: ValueId| -> Option<(ValueId, Option<ValueId>)> {
            match body_inst_by_dst.get(&addr_v) {
                Some((
                    _,
                    IrInst::IndexAddr {
                        base,
                        index,
                        elem_size: 1,
                        ..
                    },
                )) if is_iv_index(*index) => Some((*base, None)),
                Some((
                    _,
                    IrInst::BinOp {
                        op: IrBinOp::Add,
                        mode,
                        ty: IrType::Int(IntType::U16),
                        lhs,
                        rhs,
                        ..
                    },
                )) if *mode != ArithMode::Saturating => {
                    if is_iv_index(*rhs) {
                        Some((*lhs, None))
                    } else if is_iv_index(*lhs) {
                        Some((*rhs, None))
                    } else {
                        let match_inner = |cand: ValueId| -> Option<ValueId> {
                            if let Some((
                                _,
                                IrInst::BinOp {
                                    op: IrBinOp::Add,
                                    mode: m2,
                                    ty: IrType::Int(IntType::U16),
                                    lhs: l2,
                                    rhs: r2,
                                    ..
                                },
                            )) = body_inst_by_dst.get(&cand)
                                && *m2 != ArithMode::Saturating
                            {
                                if is_iv_index(*r2) {
                                    return Some(*l2);
                                }
                                if is_iv_index(*l2) {
                                    return Some(*r2);
                                }
                            }
                            None
                        };
                        if let Some(k) = match_inner(*rhs) {
                            Some((*lhs, Some(k)))
                        } else {
                            match_inner(*lhs).map(|k| (*rhs, Some(k)))
                        }
                    }
                }
                _ => None,
            }
        };

        // Check whether `v` is loop-invariant and gather any `body_bb` helper instructions needed
        // to rematerialize `v` in `header`.
        fn can_materialize_in_header(
            v: ValueId,
            body_id: BlockId,
            iv_slot: SlotId,
            escaped: &[bool],
            hdr_defs: &HashSet<ValueId>,
            def_bb: &HashMap<ValueId, BlockId>,
            body_inst_by_dst: &HashMap<ValueId, (usize, IrInst)>,
            needed: &mut BTreeSet<usize>,
        ) -> bool {
            if hdr_defs.contains(&v) {
                return false;
            }
            if def_bb.get(&v).copied() != Some(body_id) {
                return true;
            }
            let Some((ii, inst)) = body_inst_by_dst.get(&v) else {
                return false;
            };
            let ok = match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. } => true,
                IrInst::AddrLocal { slot, .. } => *slot != iv_slot,
                IrInst::LoadLocal { slot, .. } => {
                    *slot != iv_slot && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                }
                IrInst::LoadPtr {
                    addr,
                    ty: IrType::Ref { .. },
                    volatile: false,
                    ..
                } => can_materialize_in_header(
                    *addr,
                    body_id,
                    iv_slot,
                    escaped,
                    hdr_defs,
                    def_bb,
                    body_inst_by_dst,
                    needed,
                ),
                IrInst::FieldAddr { base, .. } => can_materialize_in_header(
                    *base,
                    body_id,
                    iv_slot,
                    escaped,
                    hdr_defs,
                    def_bb,
                    body_inst_by_dst,
                    needed,
                ),
                IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => {
                    can_materialize_in_header(
                        *slice,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    )
                }
                IrInst::Cast { val, .. } => can_materialize_in_header(
                    *val,
                    body_id,
                    iv_slot,
                    escaped,
                    hdr_defs,
                    def_bb,
                    body_inst_by_dst,
                    needed,
                ),
                IrInst::UnOp { mode, val, .. } if *mode != ArithMode::Saturating => {
                    can_materialize_in_header(
                        *val,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    )
                }
                IrInst::BinOp {
                    op,
                    mode,
                    lhs,
                    rhs,
                    ..
                } if !matches!(op, IrBinOp::Div | IrBinOp::Rem)
                    && *mode != ArithMode::Saturating =>
                {
                    can_materialize_in_header(
                        *lhs,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    ) && can_materialize_in_header(
                        *rhs,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    )
                }
                _ => false,
            };
            if ok {
                needed.insert(*ii);
            }
            ok
        }

        let mut needed_body_insts: BTreeSet<usize> = BTreeSet::new();
        enum BulkKind {
            Copy {
                dst_base: ValueId,
                dst_extra_off: Option<ValueId>,
                src_base: ValueId,
                src_extra_off: Option<ValueId>,
            },
            Set {
                dst_base: ValueId,
                dst_extra_off: Option<ValueId>,
                val: ValueId,
            },
        }
        let mut bulk_items: Vec<BulkKind> = Vec::new();
        let mut all_ok = true;
        if store_ptrs.len() == 1 && !load_ptrs.is_empty() {
            let (_, dst_elem, store_val) = store_ptrs[0];
            if let Some((dst_base, dst_extra_off)) = extract_byte_indexed_base(dst_elem)
                && can_materialize_in_header(
                    dst_base,
                    body_id,
                    iv_slot,
                    &escaped,
                    &hdr_defs,
                    &def_bb,
                    &body_inst_by_dst,
                    &mut needed_body_insts,
                )
                && dst_extra_off.is_none_or(|k| {
                    can_materialize_in_header(
                        k,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                })
                && let Some((_, IrInst::LoadPtr { addr: src_elem, .. })) =
                    body_inst_by_dst.get(&store_val)
                && let Some((src_base, src_extra_off)) = extract_byte_indexed_base(*src_elem)
                && src_extra_off.is_none_or(|k| {
                    can_materialize_in_header(
                        k,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                })
                && can_materialize_in_header(
                    src_base,
                    body_id,
                    iv_slot,
                    &escaped,
                    &hdr_defs,
                    &def_bb,
                    &body_inst_by_dst,
                    &mut needed_body_insts,
                )
                && non_overlapping_bases(
                    &all_defs,
                    globals,
                    &consts,
                    src_base,
                    dst_base,
                    trip_count as u16,
                )
            {
                bulk_items.push(BulkKind::Copy {
                    dst_base,
                    dst_extra_off,
                    src_base,
                    src_extra_off,
                });
            } else {
                all_ok = false;
            }
        } else if load_ptrs.is_empty() {
            for &(_, dst_elem, store_val) in &store_ptrs {
                if let Some((dst_base, dst_extra_off)) = extract_byte_indexed_base(dst_elem)
                    && can_materialize_in_header(
                        dst_base,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                    && dst_extra_off.is_none_or(|k| {
                        can_materialize_in_header(
                            k,
                            body_id,
                            iv_slot,
                            &escaped,
                            &hdr_defs,
                            &def_bb,
                            &body_inst_by_dst,
                            &mut needed_body_insts,
                        )
                    })
                    && can_materialize_in_header(
                        store_val,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                {
                    bulk_items.push(BulkKind::Set {
                        dst_base,
                        dst_extra_off,
                        val: store_val,
                    });
                } else {
                    all_ok = false;
                    break;
                }
            }
        } else {
            all_ok = false;
        }
        if !all_ok || bulk_items.is_empty() {
            continue;
        }

        let iv_read_after = func.blocks.iter().any(|b| {
            !body.contains(&b.id)
                && b.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
        });

        let mut new_hdr_insts: Vec<IrInst> = needed_body_insts
            .into_iter()
            .map(|ii| body_bb.insts[ii].clone())
            .collect();
        let u16t = IrType::Int(IntType::U16);
        for bulk_kind in bulk_items {
            let (dst_base, dst_extra_off) = match &bulk_kind {
                BulkKind::Copy {
                    dst_base,
                    dst_extra_off,
                    ..
                }
                | BulkKind::Set {
                    dst_base,
                    dst_extra_off,
                    ..
                } => (*dst_base, *dst_extra_off),
            };
            let eff_dst_base = if let Some(k) = dst_extra_off {
                let d_v = func.next_val;
                func.next_val += 1;
                new_hdr_insts.push(IrInst::BinOp {
                    dst: d_v,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: dst_base,
                    rhs: k,
                    site_id: 0,
                });
                d_v
            } else {
                dst_base
            };
            let bulk_inst = match bulk_kind {
                BulkKind::Copy {
                    src_base,
                    src_extra_off,
                    ..
                } => {
                    let eff_src_base = if let Some(k) = src_extra_off {
                        let s_v = func.next_val;
                        func.next_val += 1;
                        new_hdr_insts.push(IrInst::BinOp {
                            dst: s_v,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: src_base,
                            rhs: k,
                            site_id: 0,
                        });
                        s_v
                    } else {
                        src_base
                    };
                    IrInst::MemCopy {
                        dst_addr: eff_dst_base,
                        src_addr: eff_src_base,
                        len: trip_count as u16,
                    }
                }
                BulkKind::Set { val, .. } => IrInst::MemSet {
                    dst_addr: eff_dst_base,
                    val,
                    len: trip_count as u16,
                },
            };
            new_hdr_insts.push(bulk_inst);
        }
        if iv_read_after {
            let n_v = func.next_val;
            func.next_val += 1;
            let iv_ty = IrType::Int(*iv_it);
            new_hdr_insts.push(IrInst::ConstInt {
                dst: n_v,
                ty: iv_ty.clone(),
                val: trip_count,
            });
            new_hdr_insts.push(IrInst::StoreLocal {
                slot: iv_slot,
                val: n_v,
                ty: iv_ty,
            });
        }
        func.blocks[hdr_idx].insts = new_hdr_insts;
        func.blocks[hdr_idx].term = Terminator::Goto(exit_bb);
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        merge_single_pred_gotos(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}

fn merge_single_pred_gotos(func: &mut IrFunction) {
    loop {
        let mut in_deg: HashMap<BlockId, usize> = HashMap::new();
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => *in_deg.entry(t).or_default() += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *in_deg.entry(then_bb).or_default() += 1;
                    *in_deg.entry(else_bb).or_default() += 1;
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }
        let entry_id = func.blocks.first().map(|b| b.id);
        let mut merged = false;
        for i in 0..func.blocks.len() {
            if let Terminator::Goto(target) = func.blocks[i].term
                && Some(target) != entry_id
                && target != func.blocks[i].id
                && in_deg.get(&target).copied() == Some(1)
                && let Some(ti) = func.blocks.iter().position(|b| b.id == target)
                && !func.blocks[ti]
                    .insts
                    .iter()
                    .any(|inst| matches!(inst, IrInst::Phi { .. }))
            {
                let target_insts = std::mem::take(&mut func.blocks[ti].insts);
                let target_term = func.blocks[ti].term.clone();
                func.blocks[i].insts.extend(target_insts);
                func.blocks[i].term = target_term;
                func.blocks.remove(ti);
                merged = true;
                break;
            }
        }
        if !merged {
            break;
        }
    }
}

/// Threads short-circuit boolean join blocks (`tmp = false/cond2; goto join; join: v = LoadLocal(tmp); Branch(v, T, F)`)
/// directly into branches/gotos so `while a && b` exposes clean loop guard blocks to OSR and countdown passes.
pub fn thread_short_circuit_joins(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty()
        || func
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, IrInst::Phi { .. })))
    {
        return false;
    }
    let mut any_changed = false;
    for _ in 0..16 {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
        let mut load_counts: HashMap<SlotId, usize> = HashMap::new();
        let mut addr_taken: HashSet<SlotId> = HashSet::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstBool { dst, val } = inst {
                    const_bools.insert(*dst, *val);
                }
                if let IrInst::LoadLocal { slot, .. } = inst {
                    *load_counts.entry(*slot).or_insert(0) += 1;
                }
                if let IrInst::AddrLocal { slot, .. } = inst {
                    addr_taken.insert(*slot);
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_insert(0) += 1;
            }
        }
        let bb_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();

        let mut target_join: Option<(BlockId, SlotId, BlockId, BlockId, Vec<usize>)> = None;
        for bb in &func.blocks {
            if bb.id == entry_id || bb.insts.len() != 1 {
                continue;
            }
            let IrInst::LoadLocal {
                dst: v,
                slot: tmp,
                ty: IrType::Bool,
            } = bb.insts[0]
            else {
                continue;
            };
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                continue;
            };
            if cond != v
                || then_bb == bb.id
                || else_bb == bb.id
                || addr_taken.contains(&tmp)
                || load_counts.get(&tmp).copied() != Some(1)
                || val_uses.get(&v).copied() != Some(1)
            {
                continue;
            }
            let preds = cfg.reachable_preds(bb.id);
            if preds.is_empty() {
                continue;
            }
            let mut pred_idxs = Vec::with_capacity(preds.len());
            let mut ok = true;
            for p in preds {
                if p == bb.id {
                    ok = false;
                    break;
                }
                let Some(&pi) = bb_map.get(&p) else {
                    ok = false;
                    break;
                };
                if !matches!(func.blocks[pi].term, Terminator::Goto(t) if t == bb.id) {
                    ok = false;
                    break;
                }
                if !matches!(
                    func.blocks[pi].insts.last(),
                    Some(IrInst::StoreLocal { slot, .. }) if *slot == tmp
                ) {
                    ok = false;
                    break;
                }
                pred_idxs.push(pi);
            }
            if ok {
                target_join = Some((bb.id, tmp, then_bb, else_bb, pred_idxs));
                break;
            }
        }
        let Some((_join_id, _tmp, then_bb, else_bb, pred_idxs)) = target_join else {
            break;
        };
        for pi in pred_idxs {
            let Some(IrInst::StoreLocal { val, .. }) = func.blocks[pi].insts.pop() else {
                unreachable!();
            };
            func.blocks[pi].term = if let Some(&b) = const_bools.get(&val) {
                Terminator::Goto(if b { then_bb } else { else_bb })
            } else {
                Terminator::Branch {
                    cond: val,
                    then_bb,
                    else_bb,
                }
            };
        }
        // Thread empty Goto trampolines created by folding constant StoreLocal branches.
        let mut empty_goto: HashMap<BlockId, BlockId> = HashMap::new();
        for bb in &func.blocks {
            if bb.id != entry_id
                && bb.insts.is_empty()
                && let Terminator::Goto(t) = bb.term
                && t != bb.id
            {
                empty_goto.insert(bb.id, t);
            }
        }
        if !empty_goto.is_empty() {
            let resolve = |mut b: BlockId| -> BlockId {
                let mut seen = HashSet::new();
                while let Some(&next) = empty_goto.get(&b) {
                    if !seen.insert(b) {
                        break;
                    }
                    b = next;
                }
                b
            };
            for bb in &mut func.blocks {
                match &mut bb.term {
                    Terminator::Goto(t) => *t = resolve(*t),
                    Terminator::Branch {
                        then_bb: tb,
                        else_bb: eb,
                        ..
                    } => {
                        *tb = resolve(*tb);
                        *eb = resolve(*eb);
                    }
                    _ => {}
                }
            }
        }
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
        any_changed = true;
    }
    any_changed
}

/// Lowers call-free byte-slice / byte-array copy loops with a `u8` column cap (`col < limit`,
/// `limit <= 255`) or an early byte-sentinel exit (e.g. NUL-terminated `if ch == 0 { break/return; }`)
/// into a canonical walking-pointer countdown loop (`src_ptr`, `dst_ptr`, `cnt`) so Z80 codegen
/// keeps `HL = src`, `DE = dst`, `B/BC = cnt`, and `A = ch` without per-character RAM spills.
pub fn osr_byte_copy_loops(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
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
        let mut loops: Vec<(BlockId, Vec<BlockId>, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id
                    && (1..=2).contains(&latches.len())
                    && !processed_headers.contains(&h))
                .then_some((h, latches, body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));
        let Some((header, latches, body)) = loops.into_iter().next() else {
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
        let Some(&pg_idx) = bb_idx_map.get(&pre_or_guard_id) else {
            continue;
        };
        let pg_edge_ok = match func.blocks[pg_idx].term {
            Terminator::Goto(t) => t == header,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => (then_bb == header) ^ (else_bb == header),
            _ => false,
        };
        if !pg_edge_ok {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut all_defs: HashMap<ValueId, IrInst> = HashMap::new();
        let mut addr_local_of: HashMap<ValueId, SlotId> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                    all_defs.insert(d, inst.clone());
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        addr_local_of.insert(*dst, *slot);
                    }
                    _ => {}
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *val_uses.entry(v).or_insert(0) += 1;
            }
        }

        // Verify no value defined inside `body` is used outside `body`.
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        let mut body_inst_by_dst: HashMap<ValueId, (BlockId, usize, IrInst)> = HashMap::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    if let Some(d) = inst.dst() {
                        body_defs.insert(d);
                        body_inst_by_dst.insert(d, (bid, ii, inst.clone()));
                    }
                }
            }
        }
        let used_outside = func.blocks.iter().any(|bb| {
            !body.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    let mut hit = false;
                    inst.for_each_use(|v| {
                        if body_defs.contains(&v) {
                            hit = true;
                        }
                    });
                    hit
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                    if body_defs.contains(&v)
                ))
        });
        if used_outside {
            continue;
        }

        // Validate allowed instructions inside `body` and locate the single 1B LoadPtr and StorePtr.
        let mut bad_inst = false;
        let mut elem_load: Option<(BlockId, usize, ValueId, ValueId, IrType)> = None;
        let mut elem_store: Option<(BlockId, usize, ValueId, ValueId, IrType)> = None;
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut slot_loads: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut local_ptr_stored_in_body: HashSet<SlotId> = HashSet::new();

        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                bad_inst = true;
                break;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrLocal { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::SlicePtr { .. }
                    | IrInst::SliceLen { .. }
                    | IrInst::Cast { .. }
                    | IrInst::UnOp { .. }
                    | IrInst::BinOp { .. } => {}
                    IrInst::IndexAddr { elem_size, .. } => {
                        if *elem_size != 1 {
                            bad_inst = true;
                            break;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        slot_loads.entry(*slot).or_default().push((bid, ii, *dst));
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        if (*slot as usize) < escaped.len() && escaped[*slot as usize] {
                            bad_inst = true;
                            break;
                        }
                        slot_stores.entry(*slot).or_default().push((bid, ii, *val));
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } => {
                        if matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
                            && addr_local_of.contains_key(addr)
                        {
                            // Invariant slice parameter/local load
                        } else if matches!(ty, IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool)
                        {
                            if elem_load.is_some() {
                                bad_inst = true;
                                break;
                            }
                            elem_load = Some((bid, ii, *dst, *addr, ty.clone()));
                        } else {
                            bad_inst = true;
                            break;
                        }
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if matches!(ty, IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool) => {
                        if let Some(&slot) = addr_local_of.get(addr) {
                            local_ptr_stored_in_body.insert(slot);
                        }
                        if elem_store.is_some() {
                            bad_inst = true;
                            break;
                        }
                        elem_store = Some((bid, ii, *addr, *val, ty.clone()));
                    }
                    _ => {
                        bad_inst = true;
                        break;
                    }
                }
            }
            if bad_inst {
                break;
            }
        }
        if bad_inst {
            continue;
        }
        let (Some((load_bid, load_ii, load_dst, src_addr, load_ty)), Some((store_bid, _store_ii, dst_addr, store_val, store_ty))) =
            (elem_load, elem_store)
        else {
            continue;
        };

        // Identify +1 induction variable(s) updated once in a loop latch (or pre-join step block),
        // optionally with a second early-exit assignment (`iv = bound`) in another block of `body`.
        let latch_set: HashSet<BlockId> = latches.iter().copied().collect();
        let peel_empty_to_header = |mut cur: BlockId| -> Option<Vec<BlockId>> {
            let mut trail = Vec::new();
            let mut seen = HashSet::new();
            while cur != header {
                if !body.contains(&cur) || !seen.insert(cur) {
                    return None;
                }
                let &bi = bb_idx_map.get(&cur)?;
                let bb = &func.blocks[bi];
                if !bb.insts.is_empty() {
                    return None;
                }
                let Terminator::Goto(next) = bb.term else {
                    return None;
                };
                trail.push(cur);
                cur = next;
            }
            Some(trail)
        };
        let reaches_latch_via_empty = |bid: BlockId| -> bool {
            if latch_set.contains(&bid) {
                return true;
            }
            let Some(&bi) = bb_idx_map.get(&bid) else {
                return false;
            };
            let Terminator::Goto(next) = func.blocks[bi].term else {
                return false;
            };
            peel_empty_to_header(next).is_some()
        };

        type IvCandInfo = (BlockId, Option<(BlockId, usize, ValueId)>);
        let mut iv_cands_info: HashMap<SlotId, IvCandInfo> = HashMap::new();
        for (&slot, stores) in &slot_stores {
            if !(1..=2).contains(&stores.len())
                || (slot as usize) >= escaped.len()
                || escaped[slot as usize]
            {
                continue;
            }
            if !matches!(
                func.locals.get(slot as usize).map(|l| &l.ty),
                Some(IrType::Int(IntType::U8 | IntType::U16))
            ) {
                continue;
            }
            let is_step_one = |sbid: BlockId, sval: ValueId| -> bool {
                if !reaches_latch_via_empty(sbid) {
                    return false;
                }
                let Some((_, _, IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                })) = body_inst_by_dst.get(&sval)
                else {
                    return false;
                };
                if *mode == ArithMode::Saturating
                    || !matches!(ty, IrType::Int(IntType::U8 | IntType::U16))
                {
                    return false;
                }
                let is_slot_load = |v: ValueId| {
                    matches!(
                        body_inst_by_dst.get(&v),
                        Some((lb, _, IrInst::LoadLocal { slot: ls, .. }))
                            if *lb == sbid && *ls == slot
                    )
                };
                (is_slot_load(*lhs) && consts.get(rhs) == Some(&1))
                    || (is_slot_load(*rhs) && consts.get(lhs) == Some(&1))
            };
            if stores.len() == 1 {
                let (sbid, _, sval) = stores[0];
                if is_step_one(sbid, sval) {
                    iv_cands_info.insert(slot, (sbid, None));
                }
            } else {
                let (s0, s1) = (stores[0], stores[1]);
                if is_step_one(s0.0, s0.2) && s1.0 != s0.0 && reaches_latch_via_empty(s1.0) {
                    iv_cands_info.insert(slot, (s0.0, Some(s1)));
                } else if is_step_one(s1.0, s1.2)
                    && s0.0 != s1.0
                    && reaches_latch_via_empty(s0.0)
                {
                    iv_cands_info.insert(slot, (s1.0, Some(s0)));
                }
            }
        }
        let iv_cands: HashSet<SlotId> = iv_cands_info.keys().copied().collect();
        if iv_cands.is_empty() {
            continue;
        }

        // Helper: extract `(base, extra_off, addr_len, idx_slot)` from an `IndexAddr` or `base + (idx as u16)` address.
        let extract_indexed = |addr_v: ValueId| -> Option<(ValueId, Option<ValueId>, u16, SlotId)> {
            let unwrap_idx_slot = |iv: ValueId| -> Option<SlotId> {
                let mut cur = iv;
                if let Some((_, _, IrInst::Cast {
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                    ..
                })) = body_inst_by_dst.get(&cur)
                {
                    cur = *val;
                }
                match body_inst_by_dst.get(&cur) {
                    Some((_, _, IrInst::LoadLocal { slot, .. })) if iv_cands.contains(slot) => {
                        Some(*slot)
                    }
                    _ => None,
                }
            };
            match body_inst_by_dst.get(&addr_v) {
                Some((_, _, IrInst::IndexAddr {
                    base,
                    index,
                    elem_size: 1,
                    len,
                    ..
                })) => unwrap_idx_slot(*index).map(|s| (*base, None, *len, s)),
                Some((_, _, IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode,
                    ty: IrType::Int(IntType::U16),
                    lhs,
                    rhs,
                    ..
                })) if *mode != ArithMode::Saturating => {
                    if let Some(s) = unwrap_idx_slot(*rhs) {
                        Some((*lhs, None, 0, s))
                    } else if let Some(s) = unwrap_idx_slot(*lhs) {
                        Some((*rhs, None, 0, s))
                    } else {
                        let match_inner = |cand: ValueId| -> Option<(ValueId, SlotId)> {
                            if let Some((_, _, IrInst::BinOp {
                                op: IrBinOp::Add,
                                mode: m2,
                                ty: IrType::Int(IntType::U16),
                                lhs: l2,
                                rhs: r2,
                                ..
                            })) = body_inst_by_dst.get(&cand)
                                && *m2 != ArithMode::Saturating
                            {
                                if let Some(s) = unwrap_idx_slot(*r2) {
                                    return Some((*l2, s));
                                }
                                if let Some(s) = unwrap_idx_slot(*l2) {
                                    return Some((*r2, s));
                                }
                            }
                            None
                        };
                        if let Some((k, s)) = match_inner(*rhs) {
                            Some((*lhs, Some(k), 0, s))
                        } else if let Some((k, s)) = match_inner(*lhs) {
                            Some((*rhs, Some(k), 0, s))
                        } else {
                            None
                        }
                    }
                }
                _ => None,
            }
        };

        let Some((src_base, src_extra_off, src_addr_len, iv_slot)) = extract_indexed(src_addr)
        else {
            continue;
        };
        if !is_release && src_addr_len > 0 {
            continue;
        }
        if find_loop_iv_init(func, &cfg, pre_or_guard_id, iv_slot, &consts) != Some(0) {
            continue;
        }
        let Some((dst_base, dst_extra_off, dst_addr_len, dst_idx_slot)) = extract_indexed(dst_addr)
        else {
            continue;
        };
        let col_slot = if dst_idx_slot == iv_slot {
            None
        } else {
            Some(dst_idx_slot)
        };
        let (step_store_bid, iv_early_assign) = iv_cands_info[&iv_slot];
        if let Some(cs) = col_slot {
            let (col_step_bid, col_early) = iv_cands_info[&cs];
            if col_early.is_some() || col_step_bid != step_store_bid {
                continue;
            }
        }

        // Any other `StoreLocal` in `body` may only be a single-iteration temporary holding `load_dst`.
        let mut ch_slot_opt: Option<SlotId> = None;
        let mut bad_stores = false;
        for (&slot, stores) in &slot_stores {
            if slot == iv_slot || Some(slot) == col_slot {
                continue;
            }
            if stores.len() != 1 || ch_slot_opt.is_some() {
                bad_stores = true;
                break;
            }
            let (sbid, sii, sval) = stores[0];
            if sbid != load_bid || sii <= load_ii || sval != load_dst {
                bad_stores = true;
                break;
            }
            let all_loads_after = slot_loads.get(&slot).is_some_and(|ls| {
                ls.iter().all(|&(lbid, lii, _)| {
                    (lbid == load_bid && lii > sii) || (lbid == store_bid && lbid != load_bid)
                })
            });
            if !all_loads_after {
                bad_stores = true;
                break;
            }
            ch_slot_opt = Some(slot);
        }
        if bad_stores {
            continue;
        }

        // Verify `store_val` is `load_dst` (or `LoadLocal(ch_slot)`).
        let is_ch_val = |v: ValueId| -> bool {
            let mut cur = v;
            if let Some((_, _, IrInst::Cast {
                val,
                from_ty,
                to_ty,
                ..
            })) = body_inst_by_dst.get(&cur)
                && matches!(
                    from_ty,
                    IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                )
                && matches!(
                    to_ty,
                    IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                )
            {
                cur = *val;
            }
            cur == load_dst
                || ch_slot_opt.is_some_and(|cs| {
                    matches!(
                        body_inst_by_dst.get(&cur),
                        Some((_, _, IrInst::LoadLocal { slot, .. })) if *slot == cs
                    )
                })
        };
        if !is_ch_val(store_val) {
            continue;
        }

        // Walk CFG inside `body`: guard_blocks* -> load_bid [-> store_bid] -> header.
        struct GuardInfo {
            slot: SlotId,
            limit_val: ValueId,
            inclusive: bool,
            exit_bb: BlockId,
        }
        let mut visited_body: HashSet<BlockId> = HashSet::new();
        let mut guards: Vec<GuardInfo> = Vec::new();
        let mut cur_bid = header;
        let mut cfg_ok = true;

        while cur_bid != load_bid {
            if !visited_body.insert(cur_bid) {
                cfg_ok = false;
                break;
            }
            let bb = &func.blocks[bb_idx_map[&cur_bid]];
            let pure_guard = bb.insts.iter().all(|inst| {
                matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::LoadLocal { .. }
                        | IrInst::LoadPtr { volatile: false, .. }
                        | IrInst::SliceLen { .. }
                        | IrInst::Cast { .. }
                        | IrInst::BinOp {
                            op: IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
                            ..
                        }
                )
            });
            if !pure_guard {
                cfg_ok = false;
                break;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                cfg_ok = false;
                break;
            };
            let (next_bb, exit_bb, cont_on_true) =
                if body.contains(&then_bb) && !body.contains(&else_bb) {
                    (then_bb, else_bb, true)
                } else if body.contains(&else_bb) && !body.contains(&then_bb) {
                    (else_bb, then_bb, false)
                } else {
                    cfg_ok = false;
                    break;
                };
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op,
                ty: IrType::Int(IntType::U8 | IntType::U16),
                lhs,
                rhs,
                ..
            }) = bb.insts.last()
            else {
                cfg_ok = false;
                break;
            };
            if *cmp_dst != cond {
                cfg_ok = false;
                break;
            }
            // Normalize condition when continuing into loop (`cont_on_true == true` vs `false`):
            let eff_op = if cont_on_true {
                *op
            } else {
                match *op {
                    IrBinOp::Lt => IrBinOp::Ge,
                    IrBinOp::Le => IrBinOp::Gt,
                    IrBinOp::Gt => IrBinOp::Le,
                    IrBinOp::Ge => IrBinOp::Lt,
                    _ => unreachable!(),
                }
            };
            let slot_of_load = |v: ValueId| -> Option<SlotId> {
                match body_inst_by_dst.get(&v) {
                    Some((_, _, IrInst::LoadLocal { slot, .. })) => Some(*slot),
                    _ => None,
                }
            };
            let matched_guard = match eff_op {
                IrBinOp::Lt | IrBinOp::Le => slot_of_load(*lhs)
                    .filter(|&s| s == iv_slot || Some(s) == col_slot)
                    .map(|s| (s, *rhs, eff_op == IrBinOp::Le)),
                IrBinOp::Gt | IrBinOp::Ge => slot_of_load(*rhs)
                    .filter(|&s| s == iv_slot || Some(s) == col_slot)
                    .map(|s| (s, *lhs, eff_op == IrBinOp::Ge)),
                _ => None,
            };
            let Some((g_slot, g_limit, inclusive)) = matched_guard else {
                cfg_ok = false;
                break;
            };
            guards.push(GuardInfo {
                slot: g_slot,
                limit_val: g_limit,
                inclusive,
                exit_bb,
            });
            cur_bid = next_bb;
        }
        if !cfg_ok || !visited_body.insert(load_bid) {
            continue;
        }

        // Check `load_bid` -> optional sentinel exit (`break`/`return` or `iv = bound` idiom)
        // -> `store_bid` -> (optional empty join) -> `header`.
        // When `sentinel_exit_bb` is `None`, the sentinel exit uses `iv = bound` and exits to `iv_g.exit_bb`.
        let mut sentinel_info: Option<(u8, bool, Option<BlockId>)> = None;
        let mut sentinel_early_assign_val: Option<ValueId> = None;
        let load_bb = &func.blocks[bb_idx_map[&load_bid]];
        if load_bid == store_bid {
            if iv_early_assign.is_some()
                || latches.len() != 1
                || load_bid != latches[0]
                || step_store_bid != load_bid
                || !matches!(load_bb.term, Terminator::Goto(t) if t == header)
            {
                continue;
            }
        } else {
            if step_store_bid != store_bid || !visited_body.insert(store_bid) {
                continue;
            }
            let store_bb = &func.blocks[bb_idx_map[&store_bid]];
            let Terminator::Goto(store_next) = store_bb.term else {
                continue;
            };
            let Some(store_trail) = peel_empty_to_header(store_next) else {
                continue;
            };
            if store_trail.iter().any(|b| visited_body.contains(b)) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = load_bb.term
            else {
                continue;
            };
            let (cont_bb, other_bb, cont_on_true) = if then_bb == store_bid {
                (then_bb, else_bb, true)
            } else if else_bb == store_bid {
                (else_bb, then_bb, false)
            } else {
                continue;
            };
            if cont_bb != store_bid {
                continue;
            }
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs,
                rhs,
                ..
            }) = load_bb.insts.last()
            else {
                continue;
            };
            if *cmp_dst != cond
                || !matches!(cmp_ty, IrType::Int(IntType::U8 | IntType::I8))
            {
                continue;
            }
            let sval = if is_ch_val(*lhs) {
                consts.get(rhs).copied()
            } else if is_ch_val(*rhs) {
                consts.get(lhs).copied()
            } else {
                None
            };
            let Some(sval) = sval.filter(|&v| (0..=255).contains(&v)) else {
                continue;
            };
            let exit_on_eq = if cont_on_true {
                *cmp_op == IrBinOp::Ne
            } else {
                *cmp_op == IrBinOp::Eq
            };
            if !body.contains(&other_bb) {
                if iv_early_assign.is_some()
                    || latches.len() != 1
                    || (!store_trail.is_empty() && store_trail.last() != Some(&latches[0]))
                    || (store_trail.is_empty() && store_bid != latches[0])
                {
                    continue;
                }
                visited_body.extend(store_trail);
                sentinel_info = Some((sval as u8, exit_on_eq, Some(other_bb)));
            } else {
                let early_bb = other_bb;
                if early_bb == store_bid || !visited_body.insert(early_bb) {
                    continue;
                }
                let Some((e_bid, e_ii, assigned_val)) = iv_early_assign else {
                    continue;
                };
                if e_bid != early_bb {
                    continue;
                }
                let early_block = &func.blocks[bb_idx_map[&early_bb]];
                let early_insts_ok = early_block.insts.iter().enumerate().all(|(ii, inst)| {
                    if ii == e_ii {
                        matches!(
                            inst,
                            IrInst::StoreLocal { slot, val, .. }
                                if *slot == iv_slot && *val == assigned_val
                        )
                    } else {
                        match inst {
                            IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrLocal { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::SlicePtr { .. }
                            | IrInst::SliceLen { .. }
                            | IrInst::Cast { .. }
                            | IrInst::UnOp { .. } => true,
                            IrInst::BinOp { mode, .. } => *mode != ArithMode::Saturating,
                            IrInst::LoadLocal { slot, .. } => {
                                *slot != iv_slot && Some(*slot) != col_slot
                            }
                            IrInst::LoadPtr {
                                addr,
                                volatile: false,
                                ..
                            } => addr_local_of.contains_key(addr),
                            _ => false,
                        }
                    }
                });
                if !early_insts_ok {
                    continue;
                }
                let Terminator::Goto(early_next) = early_block.term else {
                    continue;
                };
                let Some(early_trail) = peel_empty_to_header(early_next) else {
                    continue;
                };
                if early_trail.iter().any(|b| visited_body.contains(b)) {
                    continue;
                }
                visited_body.extend(store_trail);
                visited_body.extend(early_trail);
                sentinel_early_assign_val = Some(assigned_val);
                sentinel_info = Some((sval as u8, exit_on_eq, None));
            }
        }

        if visited_body.len() != body.len() {
            continue;
        }

        // Extract `iv_guard` (`i < len`) and optional `col_guard` (`col < limit`).
        let mut iv_guard: Option<&GuardInfo> = None;
        let mut col_guard: Option<&GuardInfo> = None;
        let mut dup_guard = false;
        for g in &guards {
            if g.slot == iv_slot {
                if iv_guard.is_some() {
                    dup_guard = true;
                    break;
                }
                iv_guard = Some(g);
            } else if Some(g.slot) == col_slot {
                if col_guard.is_some() {
                    dup_guard = true;
                    break;
                }
                col_guard = Some(g);
            }
        }
        let Some(iv_g) = iv_guard else {
            continue;
        };
        if dup_guard {
            continue;
        }
        if iv_g.inclusive {
            // Only handle strict `<` for runtime `len` unless constant `<= k`!
            if !consts.contains_key(&iv_g.limit_val) {
                continue;
            }
        }
        let is_bare_ret_none = |bid: BlockId| -> bool {
            bb_idx_map.get(&bid).is_some_and(|&bi| {
                func.blocks[bi].insts.is_empty()
                    && matches!(func.blocks[bi].term, Terminator::Return(None))
            })
        };
        if let Some(cg) = col_guard
            && cg.exit_bb != iv_g.exit_bb
            && !(is_bare_ret_none(cg.exit_bb) && is_bare_ret_none(iv_g.exit_bb))
        {
            continue;
        }
        let exit_bound_bb = iv_g.exit_bb;
        let sentinel_info: Option<(u8, bool, BlockId)> =
            sentinel_info.map(|(sval, exit_on_eq, es_opt)| {
                (sval, exit_on_eq, es_opt.unwrap_or(exit_bound_bb))
            });

        // Determine if `col_guard` provides a `u8` limit in `1..=255`.
        let col_u8_limit: Option<u8> = if let Some(cg) = col_guard {
            let is_u8_col = func.locals[cg.slot as usize].ty == IrType::Int(IntType::U8);
            if !is_u8_col {
                continue;
            }
            let Some(raw_lim) = consts.get(&cg.limit_val).copied() else {
                continue;
            };
            let excl = if cg.inclusive { raw_lim + 1 } else { raw_lim };
            if !(1..=255).contains(&excl) {
                continue;
            }
            Some(excl as u8)
        } else {
            None
        };

        // Check debug-mode fixed array bounds safety for `dst_addr_len > 0`.
        if !is_release
            && dst_addr_len > 0
            && col_u8_limit.is_none_or(|lim| (lim as u16) > dst_addr_len)
        {
            continue;
        }

        // Determine if `len` is a `u8` constant `<= 255` or `u8` type.
        let iv_ty = func.locals[iv_slot as usize].ty.clone();
        let iv_excl_const: Option<i64> = consts
            .get(&iv_g.limit_val)
            .copied()
            .map(|v| if iv_g.inclusive { v + 1 } else { v });
        if let Some(c) = iv_excl_const
            && c <= 0
        {
            continue;
        }

        // Preserve `z80_e2e_256b_aligned_hud_and_vram_copy_loops` (`G_HUD.line[c] = s[i]`,
        // no sentinel check, no `col_guard`, `u16` runtime length) for `inc ix` + `dec bc` + `ld h, 0xC1`.
        if col_u8_limit.is_none()
            && sentinel_info.is_none()
            && iv_excl_const.is_none_or(|c| c > 255)
        {
            continue;
        }

        // Check live-out constraints on all exits.
        let mut all_exits = vec![exit_bound_bb];
        if let Some((_, _, es)) = sentinel_info {
            if !all_exits.contains(&es) {
                all_exits.push(es);
            }
        }
        if all_exits
            .iter()
            .any(|&eb| slot_live_out_at_exit(func, &cfg, eb, iv_slot))
        {
            continue;
        }
        if let Some(cs) = ch_slot_opt
            && all_exits
                .iter()
                .any(|&eb| slot_live_out_at_exit(func, &cfg, eb, cs))
        {
            continue;
        }
        let col_live_out = col_slot.is_some_and(|cs| {
            all_exits
                .iter()
                .any(|&eb| slot_live_out_at_exit(func, &cfg, eb, cs))
        });

        // Verify all base/limit expressions can be materialized in `pre_or_guard_id`.
        fn can_mat_pre(
            v: ValueId,
            body: &BTreeSet<BlockId>,
            pre_id: BlockId,
            iv_slot: SlotId,
            col_slot: Option<SlotId>,
            cfg: &Cfg,
            def_bb: &HashMap<ValueId, BlockId>,
            body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
            escaped: &[bool],
            slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
            addr_local_of: &HashMap<ValueId, SlotId>,
            local_ptr_stored_in_body: &HashSet<SlotId>,
        ) -> bool {
            if let Some(db) = def_bb.get(&v)
                && !body.contains(db)
            {
                return cfg.dominates(*db, pre_id);
            }
            let Some((_, _, inst)) = body_inst_by_dst.get(&v) else {
                return false;
            };
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. } => true,
                IrInst::LoadLocal { slot, .. } => {
                    *slot != iv_slot
                        && Some(*slot) != col_slot
                        && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                        && !slot_stores.contains_key(slot)
                }
                IrInst::LoadPtr {
                    addr,
                    volatile: false,
                    ..
                } => addr_local_of.get(addr).is_some_and(|&slot| {
                    slot != iv_slot
                        && Some(slot) != col_slot
                        && ((slot as usize) >= escaped.len() || !escaped[slot as usize])
                        && !slot_stores.contains_key(&slot)
                        && !local_ptr_stored_in_body.contains(&slot)
                        && can_mat_pre(
                            *addr,
                            body,
                            pre_id,
                            iv_slot,
                            col_slot,
                            cfg,
                            def_bb,
                            body_inst_by_dst,
                            escaped,
                            slot_stores,
                            addr_local_of,
                            local_ptr_stored_in_body,
                        )
                }),
                IrInst::FieldAddr { base, .. }
                | IrInst::SlicePtr { slice: base, .. }
                | IrInst::SliceLen { slice: base, .. } => can_mat_pre(
                    *base,
                    body,
                    pre_id,
                    iv_slot,
                    col_slot,
                    cfg,
                    def_bb,
                    body_inst_by_dst,
                    escaped,
                    slot_stores,
                    addr_local_of,
                    local_ptr_stored_in_body,
                ),
                IrInst::Cast { val, .. } | IrInst::UnOp { val, .. } => can_mat_pre(
                    *val,
                    body,
                    pre_id,
                    iv_slot,
                    col_slot,
                    cfg,
                    def_bb,
                    body_inst_by_dst,
                    escaped,
                    slot_stores,
                    addr_local_of,
                    local_ptr_stored_in_body,
                ),
                IrInst::BinOp {
                    mode, lhs, rhs, ..
                } if *mode != ArithMode::Saturating => {
                    can_mat_pre(
                        *lhs,
                        body,
                        pre_id,
                        iv_slot,
                        col_slot,
                        cfg,
                        def_bb,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    ) && can_mat_pre(
                        *rhs,
                        body,
                        pre_id,
                        iv_slot,
                        col_slot,
                        cfg,
                        def_bb,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    )
                }
                _ => false,
            }
        }

        let check_mat = |v: ValueId| {
            can_mat_pre(
                v,
                &body,
                pre_or_guard_id,
                iv_slot,
                col_slot,
                &cfg,
                &def_bb,
                &body_inst_by_dst,
                &escaped,
                &slot_stores,
                &addr_local_of,
                &local_ptr_stored_in_body,
            )
        };
        if !check_mat(src_base)
            || !src_extra_off.is_none_or(check_mat)
            || !check_mat(dst_base)
            || !dst_extra_off.is_none_or(check_mat)
            || !check_mat(iv_g.limit_val)
            || !sentinel_early_assign_val.is_none_or(check_mat)
        {
            continue;
        }

        // Verify `iv = assigned_val` provably fails `iv_g` immediately at the loop header.
        if let Some(assigned_val) = sentinel_early_assign_val {
            #[allow(clippy::too_many_arguments)]
            fn equiv_invariant_val(
                v1: ValueId,
                v2: ValueId,
                iv_slot: SlotId,
                col_slot: Option<SlotId>,
                all_defs: &HashMap<ValueId, IrInst>,
                consts: &HashMap<ValueId, i64>,
                escaped: &[bool],
                slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
                addr_local_of: &HashMap<ValueId, SlotId>,
                local_ptr_stored_in_body: &HashSet<SlotId>,
                depth: u8,
            ) -> bool {
                if depth > 8 {
                    return false;
                }
                if v1 == v2 {
                    return true;
                }
                if let (Some(c1), Some(c2)) = (consts.get(&v1), consts.get(&v2)) {
                    return c1 == c2;
                }
                match (all_defs.get(&v1), all_defs.get(&v2)) {
                    (
                        Some(IrInst::LoadLocal { slot: s1, .. }),
                        Some(IrInst::LoadLocal { slot: s2, .. }),
                    ) => {
                        *s1 == *s2
                            && *s1 != iv_slot
                            && Some(*s1) != col_slot
                            && ((*s1 as usize) >= escaped.len() || !escaped[*s1 as usize])
                            && !slot_stores.contains_key(s1)
                    }
                    (
                        Some(IrInst::LoadPtr {
                            addr: a1,
                            volatile: false,
                            ..
                        }),
                        Some(IrInst::LoadPtr {
                            addr: a2,
                            volatile: false,
                            ..
                        }),
                    ) => {
                        if let (Some(&s1), Some(&s2)) =
                            (addr_local_of.get(a1), addr_local_of.get(a2))
                        {
                            s1 == s2
                                && s1 != iv_slot
                                && Some(s1) != col_slot
                                && ((s1 as usize) >= escaped.len() || !escaped[s1 as usize])
                                && !slot_stores.contains_key(&s1)
                                && !local_ptr_stored_in_body.contains(&s1)
                        } else {
                            false
                        }
                    }
                    (
                        Some(IrInst::SliceLen { slice: sl1, .. }),
                        Some(IrInst::SliceLen { slice: sl2, .. }),
                    )
                    | (
                        Some(IrInst::SlicePtr { slice: sl1, .. }),
                        Some(IrInst::SlicePtr { slice: sl2, .. }),
                    ) => equiv_invariant_val(
                        *sl1,
                        *sl2,
                        iv_slot,
                        col_slot,
                        all_defs,
                        consts,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                        depth + 1,
                    ),
                    (
                        Some(IrInst::FieldAddr {
                            base: b1,
                            byte_offset: o1,
                            ..
                        }),
                        Some(IrInst::FieldAddr {
                            base: b2,
                            byte_offset: o2,
                            ..
                        }),
                    ) => {
                        o1 == o2
                            && equiv_invariant_val(
                                *b1,
                                *b2,
                                iv_slot,
                                col_slot,
                                all_defs,
                                consts,
                                escaped,
                                slot_stores,
                                addr_local_of,
                                local_ptr_stored_in_body,
                                depth + 1,
                            )
                    }
                    (
                        Some(IrInst::Cast {
                            val: a1,
                            from_ty: f1,
                            to_ty: t1,
                            ..
                        }),
                        Some(IrInst::Cast {
                            val: a2,
                            from_ty: f2,
                            to_ty: t2,
                            ..
                        }),
                    ) => {
                        f1 == f2
                            && t1 == t2
                            && equiv_invariant_val(
                                *a1,
                                *a2,
                                iv_slot,
                                col_slot,
                                all_defs,
                                consts,
                                escaped,
                                slot_stores,
                                addr_local_of,
                                local_ptr_stored_in_body,
                                depth + 1,
                            )
                    }
                    _ => false,
                }
            }

            let exits_immediately = if iv_g.inclusive {
                matches!(
                    (consts.get(&assigned_val), consts.get(&iv_g.limit_val)),
                    (Some(&c1), Some(&c2)) if c1 > c2
                )
            } else if let (Some(&c1), Some(&c2)) =
                (consts.get(&assigned_val), consts.get(&iv_g.limit_val))
            {
                c1 >= c2 && c2 >= 0
            } else {
                equiv_invariant_val(
                    assigned_val,
                    iv_g.limit_val,
                    iv_slot,
                    col_slot,
                    &all_defs,
                    &consts,
                    &escaped,
                    &slot_stores,
                    &addr_local_of,
                    &local_ptr_stored_in_body,
                    0,
                )
            };
            if !exits_immediately {
                continue;
            }
        }

        // Check `dst_base` alignment when `col_u8_limit` is active (`col_0 < limit <= 255`)
        // or when indexing by `iv` directly with a proven constant bound `<= 255`.
        let dst_page_bounded = col_u8_limit.is_some()
            || (col_slot.is_none() && iv_excl_const.is_some_and(|c| (1..=255).contains(&c)));
        let dst_aligned_kind = if dst_page_bounded && dst_extra_off.is_none() {
            fn resolve_aligned256_dst(
                defs: &HashMap<ValueId, IrInst>,
                globals: &[IrGlobal],
                consts: &HashMap<ValueId, i64>,
                mut v: ValueId,
            ) -> Option<&'static str> {
                let mut off = 0u32;
                for _ in 0..8 {
                    match defs.get(&v) {
                        Some(IrInst::ConstInt { val, .. }) => {
                            let addr = ((*val as u16) as u32).checked_add(off)?;
                            return (addr <= 0xFFFF && (addr & 0xFF) == 0).then_some("fixed");
                        }
                        Some(IrInst::AddrGlobal { global, .. }) => {
                            let g = globals.get(*global as usize)?;
                            if let Some(fa) = g.fixed_addr {
                                let addr = (fa as u32).checked_add(off)?;
                                return (addr <= 0xFFFF && (addr & 0xFF) == 0).then_some("fixed");
                            }
                            if !g.in_rom
                                && !g.is_extern
                                && g.fixed_addr.is_none()
                                && g.align >= 256
                                && (off & 0xFF) == 0
                            {
                                return Some("global");
                            }
                            return None;
                        }
                        Some(IrInst::FieldAddr {
                            base, byte_offset, ..
                        }) => {
                            off = off.checked_add(*byte_offset as u32)?;
                            v = *base;
                        }
                        Some(IrInst::Cast {
                            val,
                            from_ty,
                            to_ty,
                            ..
                        }) if matches!(
                            from_ty,
                            IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                        ) && matches!(
                            to_ty,
                            IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                        ) =>
                        {
                            v = *val;
                        }
                        Some(IrInst::BinOp {
                            op: IrBinOp::Add,
                            mode,
                            lhs,
                            rhs,
                            ..
                        }) if *mode != ArithMode::Saturating => {
                            if let Some(&c) = consts.get(rhs) {
                                off = off.checked_add((c as u16) as u32)?;
                                v = *lhs;
                            } else if let Some(&c) = consts.get(lhs) {
                                off = off.checked_add((c as u16) as u32)?;
                                v = *rhs;
                            } else {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                }
                None
            }
            resolve_aligned256_dst(&all_defs, globals, &consts, dst_base)
        } else {
            None
        };

        // --- All checks passed! Perform the MIR transformation. ---
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let is_u8_cnt = col_u8_limit.is_some()
            || iv_ty == u8t
            || iv_excl_const.is_some_and(|c| (1..=255).contains(&c));
        let cnt_ty = if is_u8_cnt { u8t.clone() } else { u16t.clone() };

        let mut next_block_id: BlockId = func.blocks.iter().map(|b| b.id + 1).max().unwrap_or(1);
        let mut alloc_block = || {
            let id = next_block_id;
            next_block_id += 1;
            id
        };
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };
        let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
        let mut alloc_slot = |prefix: &str, ty: IrType| -> SlotId {
            let id = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id,
                name: format!("{prefix}_{id}"),
                ty,
                mutable: true,
            });
            id
        };

        let src_slot = alloc_slot("__bcl_src", u16t.clone());
        let dst_slot_prefix = match dst_aligned_kind {
            Some("fixed") => "__bcl_dst256_fixed",
            Some("global") => "__bcl_dst256_global",
            _ => "__bcl_dst",
        };
        let dst_slot = alloc_slot(dst_slot_prefix, u16t.clone());
        let cnt_slot = alloc_slot("__bcl_cnt", cnt_ty.clone());

        // Split preheader edge if `pre_or_guard_id` ends in a Branch.
        let pre_id = match &mut func.blocks[pg_idx].term {
            Terminator::Goto(t) if *t == header => pre_or_guard_id,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                let pid = alloc_block();
                if *then_bb == header {
                    *then_bb = pid;
                } else {
                    *else_bb = pid;
                }
                func.blocks.push(BasicBlock {
                    id: pid,
                    insts: Vec::new(),
                    term: Terminator::Goto(header),
                });
                pid
            }
            _ => unreachable!(),
        };

        let mut new_blocks: Vec<BasicBlock> = Vec::new();
        let mut pre_val_map: HashMap<ValueId, ValueId> = HashMap::new();
        fn mat_in_pre(
            v: ValueId,
            body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
            val_map: &mut HashMap<ValueId, ValueId>,
            out: &mut Vec<IrInst>,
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
                let mu = mat_in_pre(u, body_inst_by_dst, val_map, out, alloc_val);
                val_map.insert(u, mu);
            }
            let out_inst = clone_pure_inst_remapped(&cloned, val_map, alloc_val);
            let nd = out_inst.dst().unwrap();
            out.push(out_inst);
            nd
        }

        let mut pre_insts: Vec<IrInst> = Vec::new();
        let m_src_base = mat_in_pre(
            src_base,
            &body_inst_by_dst,
            &mut pre_val_map,
            &mut pre_insts,
            &mut alloc_val,
        );
        let src_init_v = if let Some(extra) = src_extra_off {
            let m_ex = mat_in_pre(
                extra,
                &body_inst_by_dst,
                &mut pre_val_map,
                &mut pre_insts,
                &mut alloc_val,
            );
            let sum = alloc_val();
            pre_insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: m_src_base,
                rhs: m_ex,
                site_id: 0,
            });
            sum
        } else {
            m_src_base
        };

        let m_dst_base = mat_in_pre(
            dst_base,
            &body_inst_by_dst,
            &mut pre_val_map,
            &mut pre_insts,
            &mut alloc_val,
        );
        let dst_base_full = if let Some(extra) = dst_extra_off {
            let m_ex = mat_in_pre(
                extra,
                &body_inst_by_dst,
                &mut pre_val_map,
                &mut pre_insts,
                &mut alloc_val,
            );
            let sum = alloc_val();
            pre_insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: m_dst_base,
                rhs: m_ex,
                site_id: 0,
            });
            sum
        } else {
            m_dst_base
        };

        let col0_u8_opt: Option<ValueId> = if let Some(cs) = col_slot {
            let c0 = alloc_val();
            let cty = func.locals[cs as usize].ty.clone();
            pre_insts.push(IrInst::LoadLocal {
                dst: c0,
                slot: cs,
                ty: cty.clone(),
            });
            Some(c0)
        } else {
            None
        };
        let dst_init_v = if let Some(c0) = col0_u8_opt {
            let cty = func.locals[col_slot.unwrap() as usize].ty.clone();
            let c0_u16 = if cty == u16t {
                c0
            } else {
                let w = alloc_val();
                pre_insts.push(IrInst::Cast {
                    dst: w,
                    val: c0,
                    from_ty: cty,
                    to_ty: u16t.clone(),
                });
                w
            };
            let sum = alloc_val();
            pre_insts.push(IrInst::BinOp {
                dst: sum,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: dst_base_full,
                rhs: c0_u16,
                site_id: 0,
            });
            sum
        } else {
            dst_base_full
        };

        let m_len_raw = mat_in_pre(
            iv_g.limit_val,
            &body_inst_by_dst,
            &mut pre_val_map,
            &mut pre_insts,
            &mut alloc_val,
        );
        let len_v = if iv_g.inclusive {
            let c = iv_excl_const.unwrap();
            let cv = alloc_val();
            pre_insts.push(IrInst::ConstInt {
                dst: cv,
                ty: iv_ty.clone(),
                val: c,
            });
            cv
        } else {
            m_len_raw
        };

        let hdr_id = alloc_block();
        let step_id = if sentinel_info.is_some() {
            alloc_block()
        } else {
            hdr_id
        };
        let enter_id = alloc_block();

        // Optional exit trampolines if `col_slot` is live-out after the loop.
        let mut mk_col_tramp = |real_exit: BlockId| -> BlockId {
            if !col_live_out {
                return real_exit;
            }
            let cs = col_slot.unwrap();
            let cty = func.locals[cs as usize].ty.clone();
            let tid = alloc_block();
            let p_end = alloc_val();
            let diff = alloc_val();
            let col_res = if cty == u16t {
                diff
            } else {
                alloc_val()
            };
            let mut t_insts = vec![
                IrInst::LoadLocal {
                    dst: p_end,
                    slot: dst_slot,
                    ty: u16t.clone(),
                },
                IrInst::BinOp {
                    dst: diff,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: p_end,
                    rhs: dst_base_full,
                    site_id: 0,
                },
            ];
            if cty != u16t {
                t_insts.push(IrInst::Cast {
                    dst: col_res,
                    val: diff,
                    from_ty: u16t.clone(),
                    to_ty: cty.clone(),
                });
            }
            t_insts.push(IrInst::StoreLocal {
                slot: cs,
                val: col_res,
                ty: cty,
            });
            new_blocks.push(BasicBlock {
                id: tid,
                insts: t_insts,
                term: Terminator::Goto(real_exit),
            });
            tid
        };

        let exit_bound_tgt = mk_col_tramp(exit_bound_bb);
        let sentinel_tgt = sentinel_info.map(|(sval, exit_on_eq, es)| {
            let etgt = if es == exit_bound_bb {
                exit_bound_tgt
            } else {
                mk_col_tramp(es)
            };
            (sval, exit_on_eq, etgt)
        });

        // Build preheader entry guard + count calculation.
        let pre_idx = func.blocks.iter().position(|b| b.id == pre_id).unwrap();
        func.blocks[pre_idx].insts.extend(pre_insts);

        if let Some(lim) = col_u8_limit {
            let c0 = col0_u8_opt.unwrap();
            let lim_c = alloc_val();
            let col_ok = alloc_val();
            let len_chk_id = alloc_block();
            func.blocks[pre_idx].insts.extend([
                IrInst::ConstInt {
                    dst: lim_c,
                    ty: u8t.clone(),
                    val: lim as i64,
                },
                IrInst::BinOp {
                    dst: col_ok,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8t.clone(),
                    lhs: c0,
                    rhs: lim_c,
                    site_id: 0,
                },
            ]);
            func.blocks[pre_idx].term = Terminator::Branch {
                cond: col_ok,
                then_bb: len_chk_id,
                else_bb: exit_bound_bb,
            };

            let rem_col = alloc_val();
            let mut lc_insts = vec![IrInst::BinOp {
                dst: rem_col,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u8t.clone(),
                lhs: lim_c,
                rhs: c0,
                site_id: 0,
            }];

            let min_id = if iv_excl_const.is_some_and(|c| c > 0) {
                len_chk_id
            } else {
                let mid = alloc_block();
                let z_len = alloc_val();
                let len_nz = alloc_val();
                lc_insts.extend([
                    IrInst::ConstInt {
                        dst: z_len,
                        ty: iv_ty.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: len_nz,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: iv_ty.clone(),
                        lhs: len_v,
                        rhs: z_len,
                        site_id: 0,
                    },
                ]);
                new_blocks.push(BasicBlock {
                    id: len_chk_id,
                    insts: std::mem::take(&mut lc_insts),
                    term: Terminator::Branch {
                        cond: len_nz,
                        then_bb: mid,
                        else_bb: exit_bound_bb,
                    },
                });
                mid
            };

            let rem_w = if iv_ty == u8t {
                rem_col
            } else {
                let w = alloc_val();
                lc_insts.push(IrInst::Cast {
                    dst: w,
                    val: rem_col,
                    from_ty: u8t.clone(),
                    to_ty: iv_ty.clone(),
                });
                w
            };
            let use_len = alloc_val();
            lc_insts.push(IrInst::BinOp {
                dst: use_len,
                op: IrBinOp::Lt,
                mode: ArithMode::Wrapping,
                ty: iv_ty.clone(),
                lhs: len_v,
                rhs: rem_w,
                site_id: 0,
            });
            let arm_len_id = alloc_block();
            let arm_rem_id = alloc_block();
            new_blocks.push(BasicBlock {
                id: min_id,
                insts: lc_insts,
                term: Terminator::Branch {
                    cond: use_len,
                    then_bb: arm_len_id,
                    else_bb: arm_rem_id,
                },
            });
            let len_u8 = if iv_ty == u8t {
                len_v
            } else {
                let trunc_v = alloc_val();
                new_blocks.push(BasicBlock {
                    id: arm_len_id,
                    insts: vec![
                        IrInst::Cast {
                            dst: trunc_v,
                            val: len_v,
                            from_ty: iv_ty.clone(),
                            to_ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: cnt_slot,
                            val: trunc_v,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(enter_id),
                });
                trunc_v
            };
            if iv_ty == u8t {
                new_blocks.push(BasicBlock {
                    id: arm_len_id,
                    insts: vec![IrInst::StoreLocal {
                        slot: cnt_slot,
                        val: len_u8,
                        ty: u8t.clone(),
                    }],
                    term: Terminator::Goto(enter_id),
                });
            }
            new_blocks.push(BasicBlock {
                id: arm_rem_id,
                insts: vec![IrInst::StoreLocal {
                    slot: cnt_slot,
                    val: rem_col,
                    ty: u8t.clone(),
                }],
                term: Terminator::Goto(enter_id),
            });
            new_blocks.push(BasicBlock {
                id: enter_id,
                insts: vec![
                    IrInst::StoreLocal {
                        slot: src_slot,
                        val: src_init_v,
                        ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: dst_slot,
                        val: dst_init_v,
                        ty: u16t.clone(),
                    },
                ],
                term: Terminator::Goto(hdr_id),
            });
        } else {
            let cnt_init_v = if is_u8_cnt && iv_ty != u8t {
                let c_u8 = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::Cast {
                    dst: c_u8,
                    val: len_v,
                    from_ty: iv_ty.clone(),
                    to_ty: u8t.clone(),
                });
                c_u8
            } else {
                len_v
            };
            if iv_excl_const.is_some_and(|c| c > 0) {
                func.blocks[pre_idx].insts.extend([
                    IrInst::StoreLocal {
                        slot: src_slot,
                        val: src_init_v,
                        ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: dst_slot,
                        val: dst_init_v,
                        ty: u16t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: cnt_slot,
                        val: cnt_init_v,
                        ty: cnt_ty.clone(),
                    },
                ]);
                func.blocks[pre_idx].term = Terminator::Goto(hdr_id);
            } else {
                let z_len = alloc_val();
                let len_nz = alloc_val();
                func.blocks[pre_idx].insts.extend([
                    IrInst::ConstInt {
                        dst: z_len,
                        ty: iv_ty.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: len_nz,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: iv_ty.clone(),
                        lhs: len_v,
                        rhs: z_len,
                        site_id: 0,
                    },
                ]);
                func.blocks[pre_idx].term = Terminator::Branch {
                    cond: len_nz,
                    then_bb: enter_id,
                    else_bb: exit_bound_bb,
                };
                new_blocks.push(BasicBlock {
                    id: enter_id,
                    insts: vec![
                        IrInst::StoreLocal {
                            slot: src_slot,
                            val: src_init_v,
                            ty: u16t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: dst_slot,
                            val: dst_init_v,
                            ty: u16t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: cnt_slot,
                            val: cnt_init_v,
                            ty: cnt_ty.clone(),
                        },
                    ],
                    term: Terminator::Goto(hdr_id),
                });
            }
        }

        // Build canonical `hdr_id` and `step_id` loop blocks.
        let p_src = alloc_val();
        let ch = alloc_val();
        let p_dst = alloc_val();
        let s1 = alloc_val();
        let o1 = alloc_val();
        let sn = alloc_val();
        let d1 = alloc_val();
        let o2 = alloc_val();
        let dn = alloc_val();
        let c1 = alloc_val();
        let o3 = alloc_val();
        let cn = alloc_val();
        let z0 = alloc_val();
        let cnz = alloc_val();

        let step_insts = vec![
            IrInst::LoadLocal {
                dst: p_dst,
                slot: dst_slot,
                ty: u16t.clone(),
            },
            IrInst::StorePtr {
                addr: p_dst,
                val: ch,
                ty: store_ty,
                volatile: false,
            },
            IrInst::LoadLocal {
                dst: s1,
                slot: src_slot,
                ty: u16t.clone(),
            },
            IrInst::ConstInt {
                dst: o1,
                ty: u16t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: sn,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: s1,
                rhs: o1,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: src_slot,
                val: sn,
                ty: u16t.clone(),
            },
            IrInst::LoadLocal {
                dst: d1,
                slot: dst_slot,
                ty: u16t.clone(),
            },
            IrInst::ConstInt {
                dst: o2,
                ty: u16t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: dn,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: d1,
                rhs: o2,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: dst_slot,
                val: dn,
                ty: u16t.clone(),
            },
            IrInst::LoadLocal {
                dst: c1,
                slot: cnt_slot,
                ty: cnt_ty.clone(),
            },
            IrInst::ConstInt {
                dst: o3,
                ty: cnt_ty.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: cn,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: cnt_ty.clone(),
                lhs: c1,
                rhs: o3,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: cnt_slot,
                val: cn,
                ty: cnt_ty.clone(),
            },
            IrInst::ConstInt {
                dst: z0,
                ty: cnt_ty.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: cnz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: cnt_ty,
                lhs: cn,
                rhs: z0,
                site_id: 0,
            },
        ];

        let mut hdr_insts = vec![
            IrInst::LoadLocal {
                dst: p_src,
                slot: src_slot,
                ty: u16t.clone(),
            },
            IrInst::LoadPtr {
                dst: ch,
                addr: p_src,
                ty: load_ty.clone(),
                volatile: false,
            },
        ];
        if let Some((sval, exit_on_eq, etgt)) = sentinel_tgt {
            let cs = alloc_val();
            let cmp = alloc_val();
            let cmp_ty = if load_ty == IrType::Bool {
                u8t.clone()
            } else {
                load_ty
            };
            hdr_insts.extend([
                IrInst::ConstInt {
                    dst: cs,
                    ty: cmp_ty.clone(),
                    val: sval as i64,
                },
                IrInst::BinOp {
                    dst: cmp,
                    op: if exit_on_eq { IrBinOp::Eq } else { IrBinOp::Ne },
                    mode: ArithMode::Wrapping,
                    ty: cmp_ty,
                    lhs: ch,
                    rhs: cs,
                    site_id: 0,
                },
            ]);
            new_blocks.push(BasicBlock {
                id: hdr_id,
                insts: hdr_insts,
                term: Terminator::Branch {
                    cond: cmp,
                    then_bb: etgt,
                    else_bb: step_id,
                },
            });
            new_blocks.push(BasicBlock {
                id: step_id,
                insts: step_insts,
                term: Terminator::Branch {
                    cond: cnz,
                    then_bb: hdr_id,
                    else_bb: exit_bound_tgt,
                },
            });
        } else {
            hdr_insts.extend(step_insts);
            new_blocks.push(BasicBlock {
                id: hdr_id,
                insts: hdr_insts,
                term: Terminator::Branch {
                    cond: cnz,
                    then_bb: hdr_id,
                    else_bb: exit_bound_tgt,
                },
            });
        }

        func.blocks.retain(|b| !body.contains(&b.id));
        func.blocks.extend(new_blocks);
        if let Some(bound) = func.loop_bounds.remove(&header) {
            func.loop_bounds.insert(hdr_id, bound);
        }
        func.next_val = next_val;
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}

fn find_loop_iv_init(
    func: &IrFunction,
    cfg: &Cfg,
    preheader_id: BlockId,
    iv_slot: SlotId,
    consts: &HashMap<ValueId, i64>,
) -> Option<i64> {
    let bb_idx_map: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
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
fn loop_header_guards_iv_below(
    func: &IrFunction,
    header_id: BlockId,
    loop_body: &BTreeSet<BlockId>,
    iv_slot: SlotId,
) -> bool {
    let Some(hdr) = func.blocks.iter().find(|b| b.id == header_id) else {
        return false;
    };
    let Terminator::Branch { cond, then_bb, else_bb } = hdr.term else {
        return false;
    };
    if !(loop_body.contains(&then_bb) && !loop_body.contains(&else_bb)) {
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
            ty: IrType::Int(IntType::U8 | IntType::U16),
            lhs,
            ..
        } => *dst == cond && iv_values.contains(lhs),
        _ => false,
    })
}

fn find_loop_iv_upper_bound(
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
    if !(loop_body.contains(&then_bb) && !loop_body.contains(&else_bb)) {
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

fn remove_dead_pure_insts(func: &mut IrFunction) {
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
                        | IrInst::LoadPtr { volatile: false, .. }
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

pub fn reduce_loop_index_addrs_with_globals(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();
    const MAX_OSR_PTRS_PER_LOOP: usize = 3;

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
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let Some(&pre_idx) = bb_idx_map.get(&preheader_id) else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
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

        let mut iv_candidates: HashMap<SlotId, (usize, i64)> = HashMap::new(); // iv_slot -> (latch_store_idx, step)
        if let Some(&latch_idx) = bb_idx_map.get(&latch) {
            let latch_bb = &func.blocks[latch_idx];
            let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
            let mut add_defs: HashMap<ValueId, (IrType, ValueId, ValueId)> = HashMap::new();
            for inst in &latch_bb.insts {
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
                    } if matches!(ty, IrType::Int(IntType::U8 | IntType::U16)) => {
                        add_defs.insert(*dst, (ty.clone(), *lhs, *rhs));
                    }
                    _ => {}
                }
            }
            for (&slot, stores) in &slot_stores {
                if stores.len() != 1 || (slot as usize) < escaped.len() && escaped[slot as usize] {
                    continue;
                }
                let (s_bid, s_ii, next_val) = stores[0];
                if s_bid != latch {
                    continue;
                }
                let Some((_, lhs, rhs)) = add_defs.get(&next_val) else {
                    continue;
                };
                let step = if local_loads.get(lhs) == Some(&slot) {
                    consts.get(rhs).copied()
                } else if local_loads.get(rhs) == Some(&slot) {
                    consts.get(lhs).copied()
                } else {
                    None
                };
                if let Some(step) = step
                    && step > 0
                {
                    iv_candidates.insert(slot, (s_ii, step));
                }
            }
        }
        if iv_candidates.is_empty() {
            continue;
        }

        // Collect all IndexAddr inside `body` matching `(base_key, iv_slot, elem_size)`
        // strictly before any `latch` IV store.
        let mut init_cache: HashMap<SlotId, Option<i64>> = HashMap::new();
        let mut bound_cache: HashMap<SlotId, Option<i64>> = HashMap::new();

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
            /// `(block, inst_idx, dst, field_disp)` where `field_disp <= 127` is a constant
            /// byte offset peeled from `FieldAddr` so sibling array fields share one pointer.
            sites: Vec<(BlockId, usize, ValueId, u16)>,
        }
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
            fn check_inv(
                v: ValueId,
                body: &BTreeSet<BlockId>,
                preheader_id: BlockId,
                cfg: &Cfg,
                def_block: &HashMap<ValueId, BlockId>,
                body_inst_by_dst: &HashMap<ValueId, (BlockId, usize, IrInst)>,
                escaped: &[bool],
                slot_stores: &HashMap<SlotId, Vec<(BlockId, usize, ValueId)>>,
                addr_local_of: &HashMap<ValueId, SlotId>,
                local_ptr_stored_in_body: &HashSet<SlotId>,
            ) -> bool {
                if def_block
                    .get(&v)
                    .is_some_and(|db| !body.contains(db) && cfg.dominates(*db, preheader_id))
                {
                    return true;
                }
                let Some((_, _, inst)) = body_inst_by_dst.get(&v) else {
                    return false;
                };
                match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrGlobal { .. } => true,
                    IrInst::AddrLocal { .. } => true,
                    IrInst::LoadLocal { slot, .. } => {
                        ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                            && !slot_stores.contains_key(slot)
                    }
                    IrInst::LoadPtr {
                        addr,
                        volatile: false,
                        ..
                    } => {
                        if let Some(&slot) = addr_local_of.get(addr) {
                            ((slot as usize) >= escaped.len() || !escaped[slot as usize])
                                && !slot_stores.contains_key(&slot)
                                && !local_ptr_stored_in_body.contains(&slot)
                                && check_inv(
                                    *addr,
                                    body,
                                    preheader_id,
                                    cfg,
                                    def_block,
                                    body_inst_by_dst,
                                    escaped,
                                    slot_stores,
                                    addr_local_of,
                                    local_ptr_stored_in_body,
                                )
                        } else {
                            false
                        }
                    }
                    IrInst::FieldAddr { base, .. } => check_inv(
                        *base,
                        body,
                        preheader_id,
                        cfg,
                        def_block,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    ),
                    IrInst::SlicePtr { slice, .. } => check_inv(
                        *slice,
                        body,
                        preheader_id,
                        cfg,
                        def_block,
                        body_inst_by_dst,
                        escaped,
                        slot_stores,
                        addr_local_of,
                        local_ptr_stored_in_body,
                    ),
                    IrInst::Cast {
                        val,
                        from_ty,
                        to_ty,
                        ..
                    } if matches!(
                        from_ty,
                        IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                    ) && matches!(
                        to_ty,
                        IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
                    ) =>
                    {
                        check_inv(
                            *val,
                            body,
                            preheader_id,
                            cfg,
                            def_block,
                            body_inst_by_dst,
                            escaped,
                            slot_stores,
                            addr_local_of,
                            local_ptr_stored_in_body,
                        )
                    }
                    _ => false,
                }
            }

            if !check_inv(
                root_v,
                &body,
                preheader_id,
                &cfg,
                &def_block,
                &body_inst_by_dst,
                &escaped,
                &slot_stores,
                &addr_local_of,
                &local_ptr_stored_in_body,
            ) {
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
                Some(IrInst::LoadLocal { slot, .. }) => {
                    Some((OsrBaseKey::LocalPtr(*slot), true))
                }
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

        let mut val_iv: HashMap<ValueId, SlotId> = HashMap::new();
        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if iv_candidates.contains_key(slot) => {
                        let (latch_store_ii, _) = iv_candidates[slot];
                        if bid != latch || ii < latch_store_ii {
                            val_iv.insert(*dst, *slot);
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Int(IntType::U8),
                        to_ty: IrType::Int(IntType::U16),
                    } => {
                        if let Some(&slot) = val_iv.get(val) {
                            val_iv.insert(*dst, slot);
                        }
                    }
                    _ => {}
                }
            }
        }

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
                    let Some(&iv_slot) = val_iv.get(index) else {
                        continue;
                    };
                    let (latch_store_ii, step) = iv_candidates[&iv_slot];
                    if bid == latch && ii >= latch_store_ii {
                        continue;
                    }
                    // Peel constant `FieldAddr` offsets (`<= 127` bytes so they fit Z80 `(ix+d)`)
                    // off a runtime/hoisted base pointer so sibling array fields like
                    // `T[p].pal_rb[i]` and `T[p].pal_g[i]` share a single stepped pointer (#116).
                    // Do not peel off `AddrGlobal`: `Global + off` is already a free constant
                    // symbol address (`GlobalField`) and peeling would break `ptr_in_ix` ABI.
                    let mut root_base = *base;
                    let mut field_disp = 0u16;
                    while let Some(&(inner, off)) = field_addr_of.get(&root_base) {
                        if !addr_global_of.contains_key(&inner)
                            && let Some(sum) = field_disp.checked_add(off)
                            && sum <= 127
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
                    let init_opt = *init_cache
                        .entry(iv_slot)
                        .or_insert_with(|| find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts));
                    match init_opt {
                        Some(init) if init < 0 => continue,
                        Some(_) => {}
                        None => {
                            let unsigned_iv = func.locals.iter().any(|l| {
                                l.id == iv_slot
                                    && matches!(l.ty, IrType::Int(IntType::U8 | IntType::U16))
                            });
                            let bounded_fixed_arr = is_release && *len > 0 && *len <= 255;
                            if step != 1
                                || !unsigned_iv
                                || (!loop_header_guards_iv_below(func, header, &body, iv_slot)
                                    && !bounded_fixed_arr)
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
                        groups[gi].sites.push((bid, ii, *dst, field_disp));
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
                            sites: vec![(bid, ii, *dst, field_disp)],
                        });
                    }
                }
            }
        }

        // Coalesce sibling fixed-offset array fields of the same static global (e.g.
        // `P.kind[pi]`, `P.sx[pi]`, `P.vy[pi]`) sharing `(gid, iv_slot, elem_size, init, step)`
        // into one stepped base pointer with constant `(ix + d)` displacements (#185).
        {
            type GlobalClusterKey = (u32, SlotId, u16, Option<i64>, i64);
            let mut global_buckets: HashMap<GlobalClusterKey, Vec<(u16, usize, OsrGroup)>> =
                HashMap::new();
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
                        g.sites.iter().all(|&(_, _, _, fd)| {
                            fd.checked_add(delta).is_some_and(|sum| sum <= max_disp)
                        })
                    });
                    if can_merge {
                        let (anchor_off, cur_idx, cur_g) = cur_cluster.as_mut().unwrap();
                        let delta = off - *anchor_off;
                        *cur_idx = (*cur_idx).min(orig_idx);
                        for (bid, ii, dst, fd) in g.sites {
                            cur_g.sites.push((bid, ii, dst, fd + delta));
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
            if merged.len() > MAX_OSR_PTRS_PER_LOOP {
                merged.sort_by_key(|(orig_idx, g)| {
                    (
                        std::cmp::Reverse(g.sites.len()),
                        std::cmp::Reverse(g.elem_size),
                        *orig_idx,
                    )
                });
                merged.truncate(MAX_OSR_PTRS_PER_LOOP);
                merged.sort_by_key(|(orig_idx, _)| *orig_idx);
            }
            groups = merged.into_iter().map(|(_, g)| g).collect();
        }

        let group_site_set: HashSet<(BlockId, usize)> = groups
            .iter()
            .flat_map(|g| g.sites.iter().map(|&(bid, ii, _, _)| (bid, ii)))
            .collect();
        let has_inner_loop = cfg
            .natural_loops()
            .iter()
            .any(|nl| nl.header != header && body.contains(&nl.header));
        let has_call = body.iter().filter_map(|bid| bb_idx_map.get(bid)).any(|&bi| {
            func.blocks[bi]
                .insts
                .iter()
                .any(|inst| matches!(inst, IrInst::Call { .. } | IrInst::ExternCall { .. }))
        });
        let iv_dead_after_osr = |iv_slot: SlotId| -> bool {
            if has_inner_loop || has_call {
                return false;
            }
            let iv_ty = func
                .locals
                .iter()
                .find(|l| l.id == iv_slot)
                .map(|l| &l.ty);
            let is_u8_iv = matches!(iv_ty, Some(IrType::Int(IntType::U8)));
            let is_u16_iv = matches!(iv_ty, Some(IrType::Int(IntType::U16)));
            if !is_u16_iv && !is_u8_iv {
                return false;
            }
            if is_u8_iv {
                // Secondary `u8` cursor (e.g. `LINE[p] = ...; p = p +% 1u8;`): only dead after
                // OSR if not read in the loop header or after the loop.
                if let Some(&hdr_bi) = bb_idx_map.get(&header)
                    && func.blocks[hdr_bi]
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                {
                    return false;
                }
                for bb in &func.blocks {
                    if !body.contains(&bb.id)
                        && bb.id != preheader_id
                        && !cfg.dominates(bb.id, preheader_id)
                        && bb
                            .insts
                            .iter()
                            .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                    {
                        return false;
                    }
                }
            }
            let (latch_store_ii, _) = iv_candidates[&iv_slot];
            let latch_add_val = match &func.blocks[bb_idx_map[&latch]].insts[latch_store_ii] {
                IrInst::StoreLocal { val, .. } => *val,
                _ => return false,
            };
            let mut iv_loads_in_body: Vec<(BlockId, ValueId)> = Vec::new();
            for &bid in &body {
                if bid == header {
                    continue;
                }
                let Some(&bi) = bb_idx_map.get(&bid) else {
                    continue;
                };
                for inst in &func.blocks[bi].insts {
                    if let IrInst::LoadLocal { dst, slot, .. } = inst
                        && *slot == iv_slot
                    {
                        iv_loads_in_body.push((bid, *dst));
                    }
                }
            }
            for (lbid, lval) in iv_loads_in_body {
                for &bid in &body {
                    let Some(&bi) = bb_idx_map.get(&bid) else {
                        continue;
                    };
                    let bb = &func.blocks[bi];
                    if matches!(
                        bb.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == lval
                    ) {
                        return false;
                    }
                    for (ii, inst) in bb.insts.iter().enumerate() {
                        if !inst.uses_val(lval) {
                            continue;
                        }
                        if bid == latch && inst.dst() == Some(latch_add_val) && lbid == latch {
                            continue;
                        }
                        if group_site_set.contains(&(bid, ii)) {
                            continue;
                        }
                        return false;
                    }
                }
            }
            true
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
            if init_cache.get(&iv_slot).copied().flatten() != Some(0)
                || iv_candidates.get(&iv_slot).map(|&(_, s)| s) != Some(1)
            {
                return false;
            }
            let Some(ub) = find_loop_iv_upper_bound(func, header, &body, iv_slot, &consts) else {
                return false;
            };
            if !(2..=255).contains(&ub) {
                return false;
            }
            // Must not be read after the loop.
            for bb in &func.blocks {
                if !body.contains(&bb.id)
                    && bb.id != preheader_id
                    && !cfg.dominates(bb.id, preheader_id)
                    && bb
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
                {
                    return false;
                }
            }
            let (latch_store_ii, _) = iv_candidates[&iv_slot];
            let latch_add_val = match &func.blocks[bb_idx_map[&latch]].insts[latch_store_ii] {
                IrInst::StoreLocal { val, .. } => *val,
                _ => return false,
            };
            let mut iv_loads_in_body: Vec<(BlockId, ValueId)> = Vec::new();
            for &bid in &body {
                if bid == header {
                    continue;
                }
                let Some(&bi) = bb_idx_map.get(&bid) else {
                    continue;
                };
                for inst in &func.blocks[bi].insts {
                    if let IrInst::LoadLocal { dst, slot, .. } = inst
                        && *slot == iv_slot
                    {
                        iv_loads_in_body.push((bid, *dst));
                    }
                }
            }
            for (lbid, lval) in iv_loads_in_body {
                for &bid in &body {
                    let Some(&bi) = bb_idx_map.get(&bid) else {
                        continue;
                    };
                    let bb = &func.blocks[bi];
                    if matches!(
                        bb.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == lval
                    ) {
                        return false;
                    }
                    for (ii, inst) in bb.insts.iter().enumerate() {
                        if !inst.uses_val(lval) {
                            continue;
                        }
                        if bid == latch && inst.dst() == Some(latch_add_val) && lbid == latch {
                            continue;
                        }
                        if group_site_set.contains(&(bid, ii)) {
                            continue;
                        }
                        return false;
                    }
                }
            }
            true
        };
        let has_ref_param = func
            .locals
            .iter()
            .take(func.param_count)
            .any(|l| matches!(l.ty, IrType::Ref { .. }));
        let multi_osr_groups = groups.len() >= 2;
        let mut dead_u8_ivs: HashSet<SlotId> = HashSet::new();
        groups.retain(|g| {
            if is_aligned256_u8_global(g) {
                return false;
            }
            let dead = iv_dead_after_osr(g.iv_slot);
            if dead
                && func
                    .locals
                    .iter()
                    .any(|l| l.id == g.iv_slot && l.ty == IrType::Int(IntType::U8))
            {
                dead_u8_ivs.insert(g.iv_slot);
            }
            // A single-site 2-byte static/ROM table lookup when the IV stays live and IX is
            // contested would spill its pointer IV to RAM (`ld hl,(slot); inc hl; inc hl;
            // ld (slot),hl`: 17 B / 60 T vs `add hl,hl; ld de,#T; add hl,de`: 6 B / 36 T) (#194).
            if g.elem_size == 2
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

        let u16t = IrType::Int(IntType::U16);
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
                let mu = materialize_in_preheader(u, body_inst_by_dst, val_map, pre_insts, alloc_val);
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

        for g in &groups {
            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__osr_ptr_{ptr_slot}"),
                ty: u16t.clone(),
                mutable: true,
            });

            let base_val = match &g.base_key {
                OsrBaseKey::Global(gid) => {
                    let bv = alloc_val();
                    func.blocks[pre_idx]
                        .insts
                        .push(IrInst::AddrGlobal { dst: bv, global: *gid });
                    bv
                }
                OsrBaseKey::GlobalField(gid, off) => {
                    let ga = alloc_val();
                    func.blocks[pre_idx]
                        .insts
                        .push(IrInst::AddrGlobal { dst: ga, global: *gid });
                    let bv = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::FieldAddr {
                        dst: bv,
                        base: ga,
                        byte_offset: *off,
                    });
                    bv
                }
                OsrBaseKey::Val(v) => *v,
                OsrBaseKey::Slice(..)
                | OsrBaseKey::LocalPtr(..)
                | OsrBaseKey::BodyExpr(..) => {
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

            let init_ptr_val = if g.init == Some(0) {
                base_val
            } else {
                let off_v = if let Some(init) = g.init {
                    let off_v = alloc_val();
                    func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                        dst: off_v,
                        ty: u16t.clone(),
                        val: init.wrapping_mul(g.elem_size as i64),
                    });
                    off_v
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
                    if g.elem_size == 1 {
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
                    }
                };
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

            for &(bid, ii, dst, field_disp) in &g.sites {
                site_rewrites
                    .entry(bid)
                    .or_default()
                    .push((ii, ptr_slot, dst, field_disp));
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
            inc_insts.push(IrInst::ConstInt {
                dst: step_c,
                ty: u16t.clone(),
                val: g.step.wrapping_mul(g.elem_size as i64),
            });
            inc_insts.push(IrInst::BinOp {
                dst: next_p,
                op: IrBinOp::Add,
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
        }

        if let Some(&latch_idx) = bb_idx_map.get(&latch) {
            let mut insertions: Vec<(usize, SlotId, Vec<IrInst>)> = latch_appends
                .into_iter()
                .map(|(iv_s, insts)| (iv_candidates[&iv_s].0, iv_s, insts))
                .collect();
            insertions.sort_by_key(|(idx, _, _)| std::cmp::Reverse(*idx));
            for (store_idx, iv_s, insts) in insertions {
                if dead_u8_ivs.contains(&iv_s) {
                    // `iv_s` is completely dead after OSR: replace its latch update instead of keeping it.
                    func.blocks[latch_idx]
                        .insts
                        .splice(store_idx..store_idx + 1, insts);
                } else {
                    let pos = store_idx + 1;
                    func.blocks[latch_idx].insts.splice(pos..pos, insts);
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
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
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
            len: u16,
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
                            || store_blocks_outside
                                .get(slot)
                                .is_some_and(|bs| bs.iter().any(|&b| cfg.dominates(b, preheader_id))))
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
            func.blocks[pre_idx]
                .insts
                .push(IrInst::AddrGlobal { dst: gv, global: g.gid });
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

fn clone_pure_inst_remapped(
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

fn remove_dead_unreachable_blocks(func: &mut IrFunction) {
    if func.blocks.is_empty() {
        return;
    }
    let cfg = Cfg::build(func);
    func.blocks.retain(|bb| cfg.is_reachable(bb.id));
}

fn slot_live_out_at_exit(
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

fn collect_loop_exit_blocks(cfg: &Cfg, body: &BTreeSet<BlockId>) -> Vec<BlockId> {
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

fn slot_live_out_at_any_exit(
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

/// Computes `(live_in, live_out)` slot sets per basic block for all non-escaped locals.
fn compute_non_escaped_slot_liveness(
    func: &IrFunction,
    cfg: &Cfg,
    escaped: &[bool],
) -> (Vec<HashSet<SlotId>>, Vec<HashSet<SlotId>>) {
    let n = func.blocks.len();
    let mut bb_use: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    let mut bb_def: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if (s >= escaped.len() || !escaped[s]) && !bb_def[bi].contains(slot) {
                        bb_use[bi].insert(*slot);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s >= escaped.len() || !escaped[s] {
                        bb_def[bi].insert(*slot);
                    }
                }
                _ => {}
            }
        }
    }
    let id_to_idx: HashMap<BlockId, usize> =
        func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
    let mut live_in: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<SlotId>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for bi in (0..n).rev() {
            let bid = func.blocks[bi].id;
            if !cfg.is_reachable(bid) {
                continue;
            }
            let mut new_out: HashSet<SlotId> = HashSet::new();
            for &succ in cfg.succs(bid) {
                if let Some(&si) = id_to_idx.get(&succ) {
                    new_out.extend(live_in[si].iter().copied());
                }
            }
            let mut new_in = bb_use[bi].clone();
            for &s in &new_out {
                if !bb_def[bi].contains(&s) {
                    new_in.insert(s);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (live_in, live_out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PtrValRoot {
    UnmodSlot(SlotId),
    BlockSlotEpoch(SlotId, u32),
    Ssa(ValueId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PtrOrigin {
    Global(u32, Option<u16>),
    Local(SlotId, Option<u16>),
    Val(PtrValRoot, Option<u16>),
    Unknown,
}

fn type_size_opt(ty: &IrType, structs: &[StructDef], machines: &[MachineDef]) -> Option<u16> {
    match ty {
        IrType::Struct(id) if (*id as usize) >= structs.len() => None,
        IrType::Machine(id) if (*id as usize) >= machines.len() => None,
        IrType::Array { elem, .. } | IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => {
            type_size_opt(elem, structs, machines)?;
            Some(ty.byte_size_with_machines(structs, machines))
        }
        _ => Some(ty.byte_size_with_machines(structs, machines)),
    }
}

fn collect_escaped_slots(func: &IrFunction) -> Vec<bool> {
    let mut escaped = func.escaped_locals();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                let s = *slot as usize;
                if s < escaped.len() {
                    escaped[s] = true;
                }
            }
        }
    }
    escaped
}

fn compute_ptr_origins(
    func: &IrFunction,
    escaped: &[bool],
    intra_block_idx: Option<usize>,
) -> HashMap<ValueId, PtrOrigin> {
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut written_slots: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                _ => {}
            }
        }
    }
    let mut origins: HashMap<ValueId, PtrOrigin> = HashMap::new();
    let cfg = Cfg::build(func);
    let blocks_to_scan: Vec<usize> = if let Some(bi) = intra_block_idx {
        vec![bi]
    } else {
        cfg.rpo_indices().to_vec()
    };

    for bi in blocks_to_scan {
        let mut slot_epochs: HashMap<SlotId, u32> = HashMap::new();
        let mut slot_origins: HashMap<SlotId, PtrOrigin> = HashMap::new();
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    origins.insert(*dst, PtrOrigin::Global(*global, Some(0)));
                }
                IrInst::AddrLocal { dst, slot } => {
                    origins.insert(*dst, PtrOrigin::Local(*slot, Some(0)));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    let s = *slot as usize;
                    let is_esc = s < escaped.len() && escaped[s];
                    if intra_block_idx.is_some()
                        && !is_esc
                        && let Some(&orig) = slot_origins.get(slot)
                    {
                        origins.insert(*dst, orig);
                    } else {
                        let root = if intra_block_idx.is_some() && !is_esc {
                            let ep = slot_epochs.get(slot).copied().unwrap_or(0);
                            PtrValRoot::BlockSlotEpoch(*slot, ep)
                        } else if !is_esc && !written_slots.contains(slot) {
                            PtrValRoot::UnmodSlot(*slot)
                        } else {
                            PtrValRoot::Ssa(*dst)
                        };
                        origins.insert(*dst, PtrOrigin::Val(root, Some(0)));
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if intra_block_idx.is_some() {
                        let ep = slot_epochs.entry(*slot).or_insert(0);
                        *ep += 1;
                        let s = *slot as usize;
                        let is_esc = s < escaped.len() && escaped[s];
                        if !is_esc && let Some(&orig) = origins.get(val) {
                            slot_origins.insert(*slot, orig);
                        } else {
                            slot_origins.remove(slot);
                        }
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => {
                            PtrOrigin::Global(g, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Local(s, o) => {
                            PtrOrigin::Local(s, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Val(r, o) => {
                            PtrOrigin::Val(r, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Unknown => PtrOrigin::Unknown,
                    };
                    origins.insert(*dst, next);
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    let const_off = const_vals
                        .get(index)
                        .copied()
                        .filter(|&c| *len == 0 || (c >= 0 && (c as u16) < *len))
                        .and_then(|c| u16::try_from(c).ok())
                        .and_then(|i| i.checked_mul(*elem_size));
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => {
                            PtrOrigin::Global(g, o.and_then(|v| const_off.and_then(|k| v.checked_add(k))))
                        }
                        PtrOrigin::Local(s, o) => {
                            PtrOrigin::Local(s, o.and_then(|v| const_off.and_then(|k| v.checked_add(k))))
                        }
                        PtrOrigin::Val(r, o) => {
                            PtrOrigin::Val(r, o.and_then(|v| const_off.and_then(|k| v.checked_add(k))))
                        }
                        PtrOrigin::Unknown => PtrOrigin::Unknown,
                    };
                    origins.insert(*dst, next);
                }
                IrInst::Cast { dst, val, .. } => {
                    if let Some(&o) = origins.get(val) {
                        origins.insert(*dst, o);
                    }
                }
                _ => {}
            }
        }
    }
    origins
}

fn ranges_overlap_opt(o1: Option<u16>, s1: Option<u16>, o2: Option<u16>, s2: Option<u16>) -> bool {
    let (Some(a), Some(sa), Some(b), Some(sb)) = (o1, s1, o2, s2) else {
        return true;
    };
    let a_end = (a as u32) + (sa.max(1) as u32);
    let b_end = (b as u32) + (sb.max(1) as u32);
    (a as u32) < b_end && (b as u32) < a_end
}

fn ptr_may_alias(
    origins: &HashMap<ValueId, PtrOrigin>,
    a1: ValueId,
    s1: Option<u16>,
    a2: ValueId,
    s2: Option<u16>,
    globals: &[IrGlobal],
) -> bool {
    let o1 = origins.get(&a1).copied().unwrap_or(PtrOrigin::Unknown);
    let o2 = origins.get(&a2).copied().unwrap_or(PtrOrigin::Unknown);
    match (o1, o2) {
        (PtrOrigin::Global(g1, off1), PtrOrigin::Global(g2, off2)) => {
            if g1 == g2 {
                ranges_overlap_opt(off1, s1, off2, s2)
            } else {
                let disjoint = globals.get(g1 as usize).is_some_and(|ga| {
                    ga.fixed_addr.is_none() && !ga.is_extern && ga.owner_state.is_none()
                }) && globals.get(g2 as usize).is_some_and(|gb| {
                    gb.fixed_addr.is_none() && !gb.is_extern && gb.owner_state.is_none()
                });
                !disjoint
            }
        }
        (PtrOrigin::Local(l1, off1), PtrOrigin::Local(l2, off2)) => {
            l1 == l2 && ranges_overlap_opt(off1, s1, off2, s2)
        }
        (PtrOrigin::Global(..), PtrOrigin::Local(..))
        | (PtrOrigin::Local(..), PtrOrigin::Global(..)) => false,
        (PtrOrigin::Val(r1, off1), PtrOrigin::Val(r2, off2)) if r1 == r2 => {
            ranges_overlap_opt(off1, s1, off2, s2)
        }
        _ => true,
    }
}

fn escaped_slot_may_alias(origins: &HashMap<ValueId, PtrOrigin>, addr: ValueId, slot: SlotId) -> bool {
    match origins.get(&addr).copied().unwrap_or(PtrOrigin::Unknown) {
        PtrOrigin::Global(..) => false,
        PtrOrigin::Local(s, _) => s == slot,
        _ => true,
    }
}

fn is_hard_mem_barrier_for_load_sink(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::LoadPtr { volatile: true, .. }
            | IrInst::StorePtr { volatile: true, .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::InlineAsm { .. }
            | IrInst::PortIn { .. }
            | IrInst::PortOut { .. }
            | IrInst::Assert { .. }
            | IrInst::Panic { .. }
    )
}

fn is_sinkable_pure_inst(inst: &IrInst, escaped: &[bool], kept_slots_written: &HashSet<SlotId>) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::UnOp { mode, .. } => *mode != ArithMode::Checked,
        IrInst::BinOp { op, mode, .. } => {
            *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
        }
        IrInst::LoadLocal { slot, .. } => {
            let s = *slot as usize;
            (s >= escaped.len() || !escaped[s]) && !kept_slots_written.contains(slot)
        }
        _ => false,
    }
}

/// Sinks cold-only local stores, non-volatile `LoadPtr`s, and pure computations executed before
/// a conditional branch down into single-predecessor cold targets, then runs intra-block
/// store-to-load forwarding and dead local-store elimination.
pub fn sink_cold_guard_spills(func: &mut IrFunction) -> bool {
    sink_cold_guard_spills_with_context(func, &[], &[], &[])
}

pub fn sink_cold_guard_spills_with_context(
    func: &mut IrFunction,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let mut any_changed = false;

    for _round in 0..16 {
        let cfg = Cfg::build(func);
        // Treat ANY slot referenced by `AddrLocal` (not only `escaped_locals()`, since inlined
        // `LoadPtr`/`StorePtr` on `AddrLocal` also accesses the slot indirectly) as opaque.
        let escaped = collect_escaped_slots(func);
        let is_escaped = |slot: SlotId| -> bool {
            let s = slot as usize;
            s < escaped.len() && escaped[s]
        };
        let (live_in, _live_out) = compute_non_escaped_slot_liveness(func, &cfg, &escaped);
        let id_to_idx: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();

        // Collect all ValueId uses across the function: (use_block_for_dom_check, is_inside_bb).
        // For Phi incoming `(pred_bb, val)`, dominance must cover `pred_bb`.
        let mut ext_uses: HashMap<ValueId, Vec<BlockId>> = HashMap::new();
        let mut fn_consts: HashMap<ValueId, IrInst> = HashMap::new();
        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, .. }
                    | IrInst::ConstBool { dst, .. }
                    | IrInst::AddrLocal { dst, .. }
                    | IrInst::AddrGlobal { dst, .. } => {
                        fn_consts.insert(*dst, inst.clone());
                    }
                    _ => {}
                }
                if let IrInst::Phi { incoming, .. } = inst {
                    for &(pred_bb, v) in incoming {
                        ext_uses.entry(v).or_default().push(pred_bb);
                    }
                } else {
                    inst.for_each_use(|v| {
                        ext_uses.entry(v).or_default().push(bb.id);
                    });
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    ext_uses.entry(v).or_default().push(bb.id);
                }
                _ => {}
            }
        }

        let mut modified_targets: Vec<usize> = Vec::new();
        let mut round_changed = false;

        for b_idx in 0..func.blocks.len() {
            let b_id = func.blocks[b_idx].id;
            if !cfg.is_reachable(b_id) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = func.blocks[b_idx].term
            else {
                continue;
            };
            if then_bb == else_bb {
                continue;
            }
            let b_origins = compute_ptr_origins(func, &escaped, Some(b_idx));

            let candidates = [(then_bb, else_bb), (else_bb, then_bb)];
            for &(target_id, other_id) in &candidates {
                if target_id == b_id || cfg.preds(target_id) != [b_id] {
                    continue;
                }
                let Some(&target_idx) = id_to_idx.get(&target_id) else {
                    continue;
                };
                let Some(&other_idx) = id_to_idx.get(&other_id) else {
                    continue;
                };

                // Record last store position and local LoadLocal info in `b_idx` so operand
                // cloning checks whether a local read is unmodified up to `b_idx` exit.
                let mut last_store_in_b: HashMap<SlotId, usize> = HashMap::new();
                let mut b_loads: HashMap<ValueId, (usize, SlotId, IrType)> = HashMap::new();
                for (ii, inst) in func.blocks[b_idx].insts.iter().enumerate() {
                    match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            last_store_in_b.insert(*slot, ii);
                        }
                        IrInst::LoadLocal { dst, slot, ty } => {
                            b_loads.insert(*dst, (ii, *slot, ty.clone()));
                        }
                        _ => {}
                    }
                }

                // Values whose non-B uses are NOT all dominated by `target_id` (plus `Phi` in `b_id`).
                let only_used_in_target_dom = |v: ValueId, kept_uses: &HashSet<ValueId>| -> bool {
                    if kept_uses.contains(&v) {
                        return false;
                    }
                    let Some(uses) = ext_uses.get(&v) else {
                        return true;
                    };
                    uses.iter().all(|&u_bb| {
                        // Normal uses inside `b_id` were either checked via `kept_uses` or
                        // belonged to later insts in `b_id` that already moved to `target_id`.
                        // Self-loop `other_id == b_id` is handled conservatively via `!cfg.preds(b_id).contains(&b_id)`.
                        if u_bb == b_id {
                            !cfg.preds(b_id).contains(&b_id)
                        } else {
                            cfg.dominates(target_id, u_bb)
                        }
                    })
                };

                let mut kept_uses: HashSet<ValueId> = HashSet::new();
                kept_uses.insert(cond);
                // Never sink a definition past a Phi in `target_id` that reads it.
                for inst in &func.blocks[target_idx].insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for &(_, v) in incoming {
                            kept_uses.insert(v);
                        }
                    } else {
                        break;
                    }
                }
                let mut kept_slots_rw: HashSet<SlotId> = HashSet::new();
                let mut kept_slots_written: HashSet<SlotId> = HashSet::new();
                let mut has_hard_barrier_after = false;
                let mut kept_stores_after: Vec<(ValueId, Option<u16>)> = Vec::new();
                let mut kept_escaped_slot_stores: HashSet<SlotId> = HashSet::new();
                let mut sink_mask = vec![false; func.blocks[b_idx].insts.len()];
                let mut sunk_rev: Vec<IrInst> = Vec::new();
                let mut next_val = func.next_val;
                let mut cloned_val_map: HashMap<ValueId, ValueId> = HashMap::new();

                // Iterate backwards so sinking later stores/loads frees their dependencies before we inspect them.
                for (ii, inst) in func.blocks[b_idx].insts.iter().enumerate().rev() {
                    if matches!(inst, IrInst::Phi { .. }) {
                        continue;
                    }

                    let can_sink = match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            !is_escaped(*slot)
                                && !kept_slots_rw.contains(slot)
                                && !live_in[other_idx].contains(slot)
                        }
                        IrInst::LoadPtr {
                            dst,
                            addr,
                            ty,
                            volatile: false,
                        } => {
                            let load_sz = type_size_opt(ty, structs, machines);
                            only_used_in_target_dom(*dst, &kept_uses)
                                && !has_hard_barrier_after
                                && kept_stores_after.iter().all(|&(sa, s_sz)| {
                                    !ptr_may_alias(&b_origins, *addr, load_sz, sa, s_sz, globals)
                                })
                                && kept_escaped_slot_stores.iter().all(|&es| {
                                    !escaped_slot_may_alias(&b_origins, *addr, es)
                                })
                        }
                        _ if is_sinkable_pure_inst(inst, &escaped, &kept_slots_written) => inst
                            .dst()
                            .is_some_and(|d| only_used_in_target_dom(d, &kept_uses)),
                        _ => false,
                    };

                    if can_sink {
                        sink_mask[ii] = true;
                        let mut moved = inst.clone();
                        // Localize cheap cross-block operands (`ConstInt`/`ConstBool` or unmodified
                        // non-escaped `LoadLocal`) when those operands stay live outside `target_id`.
                        let mut op_clones: Vec<IrInst> = Vec::new();
                        moved.for_each_use_mut(|v| {
                            if let Some(&c_v) = cloned_val_map.get(v) {
                                *v = c_v;
                                return;
                            }
                            if let Some(c_inst) = fn_consts.get(v) {
                                let stays_outside = ext_uses.get(v).is_some_and(|us| {
                                    us.iter().any(|&ub| ub != b_id && !cfg.dominates(target_id, ub))
                                }) || kept_uses.contains(v);
                                if stays_outside {
                                    let nv = next_val;
                                    next_val += 1;
                                    let mut cloned = c_inst.clone();
                                    if let Some(d) = cloned.dst_mut() {
                                        *d = nv;
                                    }
                                    op_clones.push(cloned);
                                    cloned_val_map.insert(*v, nv);
                                    *v = nv;
                                }
                            } else if let Some((def_pos, src_slot, src_ty)) = b_loads.get(v)
                                && !is_escaped(*src_slot)
                                && !kept_slots_written.contains(src_slot)
                                && last_store_in_b
                                    .get(src_slot)
                                    .is_none_or(|&sp| sp < *def_pos)
                            {
                                // Only clone `LoadLocal` if `v` will remain used outside `target_id`
                                // (either already known in `kept_uses`/external, or conservatively when
                                // `b_loads` is live out). Notice `v` might still be sunk later in this
                                // scan if used ONLY in `target_id`; avoid cloning if all external uses
                                // are already inside `target_id` and not in `kept_uses`!
                                let stays_outside = kept_uses.contains(v)
                                    || ext_uses.get(v).is_some_and(|us| {
                                        us.iter().any(|&ub| {
                                            ub != b_id && !cfg.dominates(target_id, ub)
                                        })
                                    });
                                if stays_outside {
                                    let nv = next_val;
                                    next_val += 1;
                                    op_clones.push(IrInst::LoadLocal {
                                        dst: nv,
                                        slot: *src_slot,
                                        ty: src_ty.clone(),
                                    });
                                    cloned_val_map.insert(*v, nv);
                                    *v = nv;
                                }
                            }
                        });
                        // Push `moved` first, then `op_clones` so reversing `sunk_rev` places clones BEFORE `moved`.
                        sunk_rev.push(moved);
                        for cl in op_clones.into_iter().rev() {
                            sunk_rev.push(cl);
                        }
                    } else {
                        inst.for_each_use(|v| {
                            kept_uses.insert(v);
                        });
                        if is_hard_mem_barrier_for_load_sink(inst) {
                            has_hard_barrier_after = true;
                        }
                        match inst {
                            IrInst::LoadLocal { slot, .. } => {
                                kept_slots_rw.insert(*slot);
                            }
                            IrInst::StoreLocal { slot, .. } => {
                                kept_slots_rw.insert(*slot);
                                kept_slots_written.insert(*slot);
                                if is_escaped(*slot) {
                                    kept_escaped_slot_stores.insert(*slot);
                                }
                            }
                            IrInst::StorePtr {
                                addr,
                                ty,
                                volatile: false,
                                ..
                            } => {
                                kept_stores_after
                                    .push((*addr, type_size_opt(ty, structs, machines)));
                            }
                            _ => {}
                        }
                    }
                }

                // Localize any `LoadLocal` in `b_idx` (e.g. from GVN) that stays used in `b_idx`
                // (or `other_id`) AND is also reused inside `target_id`'s dominated region.
                // Re-materializing `LoadLocal` at `phi_end` in `target_id` frees `b_idx`'s SSA
                // value from crossing into `target_id`.
                let mut gvn_loc_clones: Vec<IrInst> = Vec::new();
                let mut gvn_remap: HashMap<ValueId, ValueId> = HashMap::new();
                let mut ordered_loads: Vec<(ValueId, usize, SlotId, IrType)> = b_loads
                    .iter()
                    .map(|(&v, &(pos, sl, ref ty))| (v, pos, sl, ty.clone()))
                    .collect();
                ordered_loads.sort_by_key(|t| t.1);
                for (old_v, def_pos, src_slot, src_ty) in ordered_loads {
                    if sink_mask[def_pos]
                        || is_escaped(src_slot)
                        || last_store_in_b
                            .get(&src_slot)
                            .is_some_and(|&sp| sp >= def_pos)
                    {
                        continue;
                    }
                    let used_in_target = ext_uses.get(&old_v).is_some_and(|us| {
                        us.iter()
                            .any(|&ub| ub != b_id && cfg.dominates(target_id, ub))
                    });
                    if used_in_target {
                        let nv = next_val;
                        next_val += 1;
                        gvn_loc_clones.push(IrInst::LoadLocal {
                            dst: nv,
                            slot: src_slot,
                            ty: src_ty,
                        });
                        gvn_remap.insert(old_v, nv);
                    }
                }

                if !sunk_rev.is_empty() || !gvn_remap.is_empty() {
                    func.next_val = next_val;
                    // Remove sunk instructions from `b_idx`
                    if !sunk_rev.is_empty() {
                        let mut idx = 0;
                        func.blocks[b_idx].insts.retain(|_| {
                            let keep = !sink_mask[idx];
                            idx += 1;
                            keep
                        });
                    }
                    if !gvn_remap.is_empty() {
                        for inst in &mut sunk_rev {
                            inst.for_each_use_mut(|v| {
                                if let Some(&nv) = gvn_remap.get(v) {
                                    *v = nv;
                                }
                            });
                        }
                        for bb in &mut func.blocks {
                            let bid = bb.id;
                            let dom_all = bid != b_id && cfg.dominates(target_id, bid);
                            for inst in &mut bb.insts {
                                if let IrInst::Phi { incoming, .. } = inst {
                                    for (pred_bb, v) in incoming {
                                        if *pred_bb != b_id && cfg.dominates(target_id, *pred_bb)
                                            && let Some(&nv) = gvn_remap.get(v)
                                        {
                                            *v = nv;
                                        }
                                    }
                                } else if dom_all {
                                    inst.for_each_use_mut(|v| {
                                        if let Some(&nv) = gvn_remap.get(v) {
                                            *v = nv;
                                        }
                                    });
                                }
                            }
                            if dom_all {
                                match &mut bb.term {
                                    Terminator::Return(Some(v))
                                    | Terminator::Branch { cond: v, .. } => {
                                        if let Some(&nv) = gvn_remap.get(v) {
                                            *v = nv;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    // Insert cloned loads + sunk instructions (in original order) after any Phi at start of `target_idx`.
                    let phi_end = func.blocks[target_idx]
                        .insts
                        .iter()
                        .position(|i| !matches!(i, IrInst::Phi { .. }))
                        .unwrap_or(func.blocks[target_idx].insts.len());
                    sunk_rev.reverse();
                    let mut to_insert = gvn_loc_clones;
                    to_insert.extend(sunk_rev);
                    func.blocks[target_idx].insts.splice(phi_end..phi_end, to_insert);

                    modified_targets.push(target_idx);
                    round_changed = true;
                    any_changed = true;
                    break; // Recompute uses/liveness cleanly on next pass or outer round
                }
            }
            if round_changed {
                break;
            }
        }

        // Clean up newly exposed redundant StoreLocal -> LoadLocal pairs inside modified targets.
        for target_idx in modified_targets {
            let fresh_cfg = Cfg::build(func);
            let (_in_l, out_l) = compute_non_escaped_slot_liveness(func, &fresh_cfg, &escaped);
            let target_live_out = out_l[target_idx].clone();

            let mut used_outside_target: HashSet<ValueId> = HashSet::new();
            for (bi, bb) in func.blocks.iter().enumerate() {
                if bi == target_idx {
                    for inst in &bb.insts {
                        if matches!(inst, IrInst::Phi { .. }) {
                            inst.for_each_use(|v| {
                                used_outside_target.insert(v);
                            });
                        }
                    }
                    continue;
                }
                for inst in &bb.insts {
                    inst.for_each_use(|v| {
                        used_outside_target.insert(v);
                    });
                }
                if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                    used_outside_target.insert(v);
                }
            }

            // 1. Forward StoreLocal(s, val) -> LoadLocal(s) inside `target_idx` for non-escaped slots
            //    when `dst` is strictly local to `target_idx` (so cross-block `AddrLocal`/`ConstInt`
            //    values are never exposed to `ctx.reset_bb()` invalidation across blocks).
            let mut cur_val: HashMap<SlotId, ValueId> = HashMap::new();
            let mut val_subst: HashMap<ValueId, ValueId> = HashMap::new();
            let mut drop_inst = vec![false; func.blocks[target_idx].insts.len()];
            for (ii, inst) in func.blocks[target_idx].insts.iter_mut().enumerate() {
                if !matches!(inst, IrInst::Phi { .. }) {
                    inst.for_each_use_mut(|v| {
                        while let Some(&repl) = val_subst.get(v) {
                            *v = repl;
                        }
                    });
                }
                match inst {
                    IrInst::StoreLocal { slot, val, .. } if !is_escaped(*slot) => {
                        cur_val.insert(*slot, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if !is_escaped(*slot) => {
                        if let Some(&sv) = cur_val.get(slot)
                            && !used_outside_target.contains(dst)
                        {
                            val_subst.insert(*dst, sv);
                            drop_inst[ii] = true;
                        } else {
                            cur_val.insert(*slot, *dst);
                        }
                    }
                    _ => {}
                }
            }
            if !drop_inst.iter().all(|&d| !d) {
                let mut ii = 0;
                func.blocks[target_idx].insts.retain(|_| {
                    let keep = !drop_inst[ii];
                    ii += 1;
                    keep
                });
            }
            if !val_subst.is_empty() {
                for bb in &mut func.blocks {
                    for inst in &mut bb.insts {
                        inst.for_each_use_mut(|v| {
                            while let Some(&repl) = val_subst.get(v) {
                                *v = repl;
                            }
                        });
                    }
                    match &mut bb.term {
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                            while let Some(&repl) = val_subst.get(v) {
                                *v = repl;
                            }
                        }
                        _ => {}
                    }
                }
            }

            // 2. Eliminate dead non-escaped StoreLocals inside `target_idx`.
            let mut live_after = target_live_out;
            let mut dead_stores = vec![false; func.blocks[target_idx].insts.len()];
            for (ii, inst) in func.blocks[target_idx].insts.iter().enumerate().rev() {
                match inst {
                    IrInst::LoadLocal { slot, .. } if !is_escaped(*slot) => {
                        live_after.insert(*slot);
                    }
                    IrInst::StoreLocal { slot, .. } if !is_escaped(*slot) => {
                        if !live_after.contains(slot) {
                            dead_stores[ii] = true;
                        } else {
                            live_after.remove(slot);
                        }
                    }
                    _ => {}
                }
            }
            if dead_stores.iter().any(|&d| d) {
                let mut ii = 0;
                func.blocks[target_idx].insts.retain(|_| {
                    let keep = !dead_stores[ii];
                    ii += 1;
                    keep
                });
            }
        }

        if !round_changed {
            break;
        }
    }

    if any_changed {
        remove_dead_pure_insts(func);
    }
    any_changed
}

/// Computes the nearest common dominator of a slice of reachable blocks.
fn dom_lca(cfg: &Cfg, blocks: &[BlockId]) -> Option<BlockId> {
    let mut cur = *blocks.first()?;
    if !cfg.is_reachable(cur) {
        return None;
    }
    for &b in blocks.iter().skip(1) {
        if !cfg.is_reachable(b) {
            return None;
        }
        let mut a = cur;
        let mut c = b;
        while a != c {
            let ra = cfg.rpo_pos(a)?;
            let rc = cfg.rpo_pos(c)?;
            if ra > rc {
                a = cfg.idom(a)?;
            } else {
                c = cfg.idom(c)?;
            }
        }
        cur = a;
    }
    Some(cur)
}

/// Verifies that no instruction in `insts` conflicts with sinking a non-volatile `LoadPtr(addr, load_sz)`.
fn insts_invariant_for_load(
    insts: &[IrInst],
    origins: &HashMap<ValueId, PtrOrigin>,
    escaped: &[bool],
    addr: ValueId,
    load_sz: Option<u16>,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    for inst in insts {
        if is_hard_mem_barrier_for_load_sink(inst) {
            return false;
        }
        match inst {
            IrInst::StorePtr {
                addr: sa,
                ty: sty,
                volatile: false,
                ..
            } => {
                let store_sz = type_size_opt(sty, structs, machines);
                if ptr_may_alias(origins, addr, load_sz, *sa, store_sz, globals) {
                    return false;
                }
            }
            IrInst::StoreLocal { slot, .. } => {
                let s = *slot as usize;
                if s < escaped.len() && escaped[s] && escaped_slot_may_alias(origins, addr, *slot) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// Sinks non-volatile `LoadPtr`s (and pure address computations feeding them) across blocks
/// down to the nearest dominating block of their cold-branch uses, provided every CFG path from
/// the original load position to the target block is provably memory-invariant and at no deeper
/// loop nesting depth.
pub fn sink_cold_loads(func: &mut IrFunction) -> bool {
    sink_cold_loads_with_context(func, &[], &[], &[])
}

pub fn sink_cold_loads_with_context(
    func: &mut IrFunction,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let mut any_changed = false;

    for _round in 0..8 {
        let cfg = Cfg::build(func);
        let escaped = collect_escaped_slots(func);
        let origins = compute_ptr_origins(func, &escaped, None);
        let id_to_idx: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();

        let mut use_blocks: HashMap<ValueId, Vec<BlockId>> = HashMap::new();
        let mut phi_blocks: HashMap<ValueId, HashSet<BlockId>> = HashMap::new();
        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for inst in &bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for &(pred_bb, v) in incoming {
                        use_blocks.entry(v).or_default().push(pred_bb);
                        phi_blocks.entry(v).or_default().insert(bb.id);
                    }
                } else {
                    inst.for_each_use(|v| {
                        use_blocks.entry(v).or_default().push(bb.id);
                    });
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                use_blocks.entry(v).or_default().push(bb.id);
            }
        }

        let mut round_changed = false;
        let rpo = cfg.rpo().to_vec();
        for &def_bb_id in rpo.iter().rev() {
            let Some(&def_bi) = id_to_idx.get(&def_bb_id) else {
                continue;
            };
            let len = func.blocks[def_bi].insts.len();
            for ii in (0..len).rev() {
                let inst = &func.blocks[def_bi].insts[ii];
                let (dst, load_info) = match inst {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        ty,
                        volatile: false,
                    } => (*dst, Some((*addr, type_size_opt(ty, structs, machines)))),
                    IrInst::FieldAddr { dst, .. }
                    | IrInst::AddrGlobal { dst, .. }
                    | IrInst::AddrLocal { dst, .. } => (*dst, None),
                    _ => continue,
                };
                let Some(uses) = use_blocks.get(&dst) else {
                    continue;
                };
                if uses.is_empty() || uses.iter().any(|&ub| ub == def_bb_id) {
                    continue;
                }
                let Some(lca) = dom_lca(&cfg, uses) else {
                    continue;
                };
                if lca == def_bb_id || !cfg.strictly_dominates(def_bb_id, lca) {
                    continue;
                }

                let mut chosen_target: Option<BlockId> = None;
                let mut cand = lca;
                while cand != def_bb_id {
                    let phi_conflict = phi_blocks.get(&dst).is_some_and(|s| s.contains(&cand));
                    let loop_ok = cfg
                        .natural_loops()
                        .iter()
                        .all(|lp| !lp.body.contains(&cand) || lp.body.contains(&def_bb_id));
                    if !phi_conflict && loop_ok {
                        let mem_ok = if let Some((addr, load_sz)) = load_info {
                            let tail_ok = insts_invariant_for_load(
                                &func.blocks[def_bi].insts[ii + 1..],
                                &origins,
                                &escaped,
                                addr,
                                load_sz,
                                structs,
                                machines,
                                globals,
                            );
                            if !tail_ok {
                                false
                            } else {
                                let mut worklist: Vec<BlockId> = cfg.reachable_preds(cand);
                                let mut visited: HashSet<BlockId> = HashSet::new();
                                let mut all_paths_ok = !worklist.is_empty();
                                while let Some(u) = worklist.pop() {
                                    if u == def_bb_id {
                                        continue;
                                    }
                                    if !visited.insert(u) {
                                        continue;
                                    }
                                    if !cfg.strictly_dominates(def_bb_id, u) {
                                        all_paths_ok = false;
                                        break;
                                    }
                                    let Some(&ui) = id_to_idx.get(&u) else {
                                        all_paths_ok = false;
                                        break;
                                    };
                                    if !insts_invariant_for_load(
                                        &func.blocks[ui].insts,
                                        &origins,
                                        &escaped,
                                        addr,
                                        load_sz,
                                        structs,
                                        machines,
                                        globals,
                                    ) {
                                        all_paths_ok = false;
                                        break;
                                    }
                                    worklist.extend(cfg.reachable_preds(u));
                                }
                                all_paths_ok
                            }
                        } else {
                            true
                        };
                        if mem_ok {
                            chosen_target = Some(cand);
                            break;
                        }
                    }
                    let Some(parent) = cfg.idom(cand) else {
                        break;
                    };
                    cand = parent;
                }

                let Some(target_id) = chosen_target else {
                    continue;
                };
                let Some(&target_bi) = id_to_idx.get(&target_id) else {
                    continue;
                };
                let moved = func.blocks[def_bi].insts.remove(ii);
                let phi_end = func.blocks[target_bi]
                    .insts
                    .iter()
                    .position(|i| !matches!(i, IrInst::Phi { .. }))
                    .unwrap_or(func.blocks[target_bi].insts.len());
                moved.for_each_use(|op_v| {
                    if let Some(vec_u) = use_blocks.get_mut(&op_v) {
                        let mut replaced = false;
                        for ub in vec_u.iter_mut() {
                            if *ub == def_bb_id && !replaced {
                                *ub = target_id;
                                replaced = true;
                            }
                        }
                    }
                });
                func.blocks[target_bi].insts.insert(phi_end, moved);
                round_changed = true;
                any_changed = true;
            }
        }

        if !round_changed {
            break;
        }
    }
    any_changed
}

/// Schedules independent non-volatile `LoadPtr`s and pure computations closer to their first
/// use within each basic block, avoiding simultaneous live ranges and immediate `__aun_ram`
/// spill-then-reload pairs when loading multiple struct fields back-to-back.
pub fn schedule_loads_near_use(func: &mut IrFunction) -> bool {
    schedule_loads_near_use_with_context(func, &[], &[], &[], &[])
}

fn is_movable_pure_for_schedule(inst: &IrInst) -> bool {
    match inst {
        IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::UnOp { mode, .. } => *mode != ArithMode::Checked,
        IrInst::BinOp { op, mode, .. } => {
            *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
        }
        _ => false,
    }
}

pub fn schedule_loads_near_use_with_context(
    func: &mut IrFunction,
    structs: &[StructDef],
    machines: &[MachineDef],
    globals: &[IrGlobal],
    externs: &[IrExternFn],
) -> bool {
    let escaped = collect_escaped_slots(func);
    let is_escaped = |slot: SlotId| -> bool {
        let s = slot as usize;
        s < escaped.len() && escaped[s]
    };
    let mut any_changed = false;

    for bi in 0..func.blocks.len() {
        let len = func.blocks[bi].insts.len();
        if len < 2 {
            continue;
        }
        enum MoveKind {
            Pure,
            Local(SlotId),
            LoadPtr(ValueId, Option<u16>),
        }
        let origins = compute_ptr_origins(func, &escaped, Some(bi));

        for ii in (0..len).rev() {
            let (dst, kind) = {
                let inst = &func.blocks[bi].insts[ii];
                let mk = if is_movable_pure_for_schedule(inst) {
                    Some(MoveKind::Pure)
                } else {
                    match inst {
                        IrInst::LoadLocal { slot, .. } if !is_escaped(*slot) => {
                            Some(MoveKind::Local(*slot))
                        }
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } => {
                            let load_sz = type_size_opt(ty, structs, machines);
                            // Do not sink a scalar LoadPtr away from a same-BB IndexAddr that
                            // produces its address: IndexAddr is not sunk alongside it, so
                            // separating them keeps a 2-byte pointer live across sibling
                            // address calculations and forces address/index spills (#187).
                            let fed_by_same_bb_index = load_sz.is_some_and(|s| s <= 2)
                                && func.blocks[bi].insts[..ii].iter().any(|prev| {
                                    matches!(prev, IrInst::IndexAddr { dst: a, .. } if a == addr)
                                })
                                && !func.blocks[bi].insts[ii + 1..]
                                    .iter()
                                    .any(|later| later.uses_val(*addr));
                            if fed_by_same_bb_index {
                                None
                            } else {
                                Some(MoveKind::LoadPtr(*addr, load_sz))
                            }
                        }
                        _ => None,
                    }
                };
                let (Some(d), Some(k)) = (inst.dst(), mk) else {
                    continue;
                };
                (d, k)
            };

            let insts = &func.blocks[bi].insts;
            let first_use_inst = (ii + 1..insts.len()).find(|&j| insts[j].uses_val(dst));
            let limit = if let Some(fu) = first_use_inst {
                fu
            } else if matches!(
                func.blocks[bi].term,
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == dst
            ) {
                insts.len()
            } else {
                continue;
            };

            let mut target_pos = limit;
            match kind {
                MoveKind::Pure => {}
                MoveKind::Local(slot) => {
                    for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                        if matches!(mid, IrInst::StoreLocal { slot: s, .. } if *s == slot) {
                            target_pos = j;
                            break;
                        }
                    }
                }
                MoveKind::LoadPtr(addr, load_sz) => {
                    for (j, mid) in insts.iter().enumerate().take(limit).skip(ii + 1) {
                        let blocked = if is_hard_mem_barrier_for_load_sink(mid) {
                            true
                        } else {
                            match mid {
                                IrInst::StorePtr {
                                    addr: sa,
                                    ty: sty,
                                    volatile: false,
                                    ..
                                } => {
                                    let store_sz = type_size_opt(sty, structs, machines);
                                    ptr_may_alias(&origins, addr, load_sz, *sa, store_sz, globals)
                                }
                                IrInst::StoreLocal { slot: s, .. } => {
                                    is_escaped(*s) && escaped_slot_may_alias(&origins, addr, *s)
                                }
                                _ => false,
                            }
                        };
                        if blocked {
                            target_pos = j;
                            break;
                        }
                    }
                }
            }

            let only_consts_between = target_pos > ii + 1
                && func.blocks[bi].insts[ii + 1..target_pos]
                    .iter()
                    .all(|m| matches!(m, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }));
            // For ExternCall, sinking the `in A` arg past sibling operand chains avoids spilling A
            // across the evaluation of other arguments.
            let is_call_acc_arg = match func.blocks[bi].insts.get(limit) {
                Some(IrInst::ExternCall {
                    extern_fn, args, ..
                }) => externs.get(*extern_fn as usize).is_some_and(|ef| {
                    let mut acc_idx = None;
                    for (i, (_, _, reg)) in ef.params.iter().enumerate() {
                        if reg.eq_ignore_ascii_case("a") && args.get(i) == Some(&dst) {
                            acc_idx = Some(i);
                            break;
                        }
                    }
                    acc_idx.is_some_and(|ai| {
                        args.iter()
                            .enumerate()
                            .all(|(i, &v)| i == ai || v != dst)
                    })
                }),
                _ => false,
            };
            // Also avoid swapping an instruction past a sibling operand chain that solely builds
            // another operand of the same `limit` instruction (e.g., `w1 = *p11; w2 = *p13; w1 + w2`):
            // reversing `(w1, w2)` -> `(w2, w1)` saves no spills and breaks sequential HL walking.
            let only_sibling_operands_for_limit = !is_call_acc_arg
                && target_pos == limit
                && target_pos > ii + 1
                && {
                    let mid = &func.blocks[bi].insts[ii + 1..target_pos];
                    let side_effect_free = mid.iter().all(|m| {
                        matches!(
                            m,
                            IrInst::ConstInt { .. }
                                | IrInst::ConstBool { .. }
                                | IrInst::LoadPtr {
                                    volatile: false,
                                    ..
                                }
                                | IrInst::LoadLocal { .. }
                        ) || is_movable_pure_for_schedule(m)
                    });
                    if !side_effect_free {
                        false
                    } else {
                        let tail_start = (limit + 1).min(func.blocks[bi].insts.len());
                        let tail = &func.blocks[bi].insts[tail_start..];
                        // Walk backwards from `limit`: every instruction in `mid` must feed
                        // `limit` (either directly or through later instructions in `mid`) and
                        // must not merely compute an unrelated value consumed strictly after `limit`.
                        let mut feeds_limit: Vec<ValueId> = Vec::new();
                        if let Some(lim) = func.blocks[bi].insts.get(limit) {
                            lim.for_each_use(|u| feeds_limit.push(u));
                        } else if let Terminator::Return(Some(v))
                        | Terminator::Branch { cond: v, .. } = &func.blocks[bi].term
                        {
                            feeds_limit.push(*v);
                        }
                        let mut ok = true;
                        for m in mid.iter().rev() {
                            let Some(md) = m.dst() else {
                                ok = false;
                                break;
                            };
                            if !feeds_limit.contains(&md) {
                                let term_uses = matches!(
                                    &func.blocks[bi].term,
                                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if *v == md
                                );
                                let used_later =
                                    term_uses || tail.iter().any(|t| t.uses_val(md));
                                if used_later {
                                    ok = false;
                                    break;
                                }
                            }
                            m.for_each_use(|u| {
                                if !feeds_limit.contains(&u) {
                                    feeds_limit.push(u);
                                }
                            });
                        }
                        ok
                    }
                };
            if target_pos > ii + 1 && !only_consts_between && !only_sibling_operands_for_limit {
                let moved = func.blocks[bi].insts.remove(ii);
                func.blocks[bi].insts.insert(target_pos - 1, moved);
                any_changed = true;
            }
        }
    }
    any_changed
}

/// Computes a conservative unsigned `[lo, hi]` range for a `u16` SSA value using local
/// definitions (constants, `u8 -> u16` casts, masks, remainders, right shifts, and
/// `end - start` differences).
fn prove_u16_val_range(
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

/// Moves matching 16-bit or 32-bit unsigned `(Div, Rem)` / `(Rem, Div)` instructions in the same
/// basic block adjacent to each other so codegen can fuse both into a single `__aun_udivmod16` /
/// `__aun_udivrem32` call.
pub fn colocate_div_rem(func: &mut IrFunction) {
    let escaped = func.escaped_locals();
    // Collect function-wide constants first so LICM-hoisted constants remain visible across blocks.
    let mut fn_consts: HashMap<ValueId, (IrType, i64)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, ty, val } = inst {
                fn_consts.insert(*dst, (ty.clone(), *val));
            }
        }
    }
    for bb in &mut func.blocks {
        let mut i = 0;
        while i < bb.insts.len() {
            let Some((op1, mode1, ty1, lhs1, rhs1)) = (match &bb.insts[i] {
                IrInst::BinOp {
                    op: op @ (IrBinOp::Div | IrBinOp::Rem),
                    mode,
                    ty: ty @ (IrType::Int(IntType::U32) | IrType::Int(IntType::U16)),
                    lhs,
                    rhs,
                    ..
                } => Some((*op, *mode, ty.clone(), *lhs, *rhs)),
                _ => None,
            }) else {
                i += 1;
                continue;
            };

            // Track unmodified non-escaped local loads up to `i`,
            // then scan forward for a matching partner op whose operands are equivalent.
            let mut slot_rep: HashMap<SlotId, ValueId> = HashMap::new();
            let mut val_from_slot: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in &bb.insts[..i] {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            slot_rep.entry(*slot).or_insert(*dst);
                            val_from_slot.insert(*dst, *slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        slot_rep.remove(slot);
                    }
                    _ => {}
                }
            }

            let mut partner_idx: Option<usize> = None;
            let mut cur_slot_rep = slot_rep;
            let mut cur_val_slot = val_from_slot;
            let lhs1_const = fn_consts.get(&lhs1).cloned();
            let rhs1_const = fn_consts.get(&rhs1).cloned();
            let lhs1_slot = cur_val_slot.get(&lhs1).copied();
            let rhs1_slot = cur_val_slot.get(&rhs1).copied();
            let mut lhs1_slot_clobbered = false;
            let mut rhs1_slot_clobbered = false;

            for (j, inst) in bb.insts.iter().enumerate().skip(i + 1) {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            cur_slot_rep.entry(*slot).or_insert(*dst);
                            cur_val_slot.insert(*dst, *slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        if lhs1_slot == Some(*slot) {
                            lhs1_slot_clobbered = true;
                        }
                        if rhs1_slot == Some(*slot) {
                            rhs1_slot_clobbered = true;
                        }
                        cur_slot_rep.remove(slot);
                    }
                    IrInst::BinOp {
                        op: op2 @ (IrBinOp::Div | IrBinOp::Rem),
                        mode: mode2,
                        ty: ty2,
                        lhs: lhs2,
                        rhs: rhs2,
                        ..
                    } if *op2 != op1 && *mode2 == mode1 && *ty2 == ty1 => {
                        let lhs_eq = *lhs2 == lhs1
                            || (lhs1_const.is_some() && fn_consts.get(lhs2).cloned() == lhs1_const)
                            || (!lhs1_slot_clobbered
                                && lhs1_slot.is_some()
                                && cur_val_slot.get(lhs2).copied() == lhs1_slot);
                        let rhs_eq = *rhs2 == rhs1
                            || (rhs1_const.is_some() && fn_consts.get(rhs2).cloned() == rhs1_const)
                            || (!rhs1_slot_clobbered
                                && rhs1_slot.is_some()
                                && cur_val_slot.get(rhs2).copied() == rhs1_slot);
                        if lhs_eq && rhs_eq {
                            partner_idx = Some(j);
                            break;
                        }
                    }
                    _ => {}
                }
            }

            if let Some(j) = partner_idx {
                if j > i + 1 {
                    let mut moved = bb.insts.remove(j);
                    if let IrInst::BinOp { lhs, rhs, .. } = &mut moved {
                        *lhs = lhs1;
                        *rhs = rhs1;
                    }
                    bb.insts.insert(i + 1, moved);
                } else if let IrInst::BinOp { lhs, rhs, .. } = &mut bb.insts[j] {
                    *lhs = lhs1;
                    *rhs = rhs1;
                }
                i += 2;
                continue;
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colocates_u32_rem_and_div_across_intervening_store_ptr() {
        let u32t = IrType::Int(IntType::U32);
        let u16t = IrType::Int(IntType::U16);
        let mut f = IrFunction {
            id: 0,
            name: "draw".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "s".into(),
                    ty: u32t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 1,
                    name: "p".into(),
                    ty: u16t.clone(),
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
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u32t.clone(),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Rem,
                        mode: ArithMode::Checked,
                        ty: u32t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 1,
                        ty: u16t,
                    },
                    IrInst::StorePtr {
                        addr: 3,
                        val: 2,
                        ty: u32t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 4,
                        slot: 0,
                        ty: u32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u32t.clone(),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Div,
                        mode: ArithMode::Checked,
                        ty: u32t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 1,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 6,
                        ty: u32t,
                    },
                ],
                term: Terminator::Return(None),
            }],
            next_val: 7,
        };

        colocate_div_rem(&mut f);
        assert!(matches!(
            f.blocks[0].insts[2],
            IrInst::BinOp {
                dst: 2,
                op: IrBinOp::Rem,
                ..
            }
        ));
        assert!(matches!(
            f.blocks[0].insts[3],
            IrInst::BinOp {
                dst: 6,
                op: IrBinOp::Div,
                lhs: 0,
                rhs: 1,
                ..
            }
        ));
    }

    #[test]
    fn osr_replaces_grouped_loop_index_addr_with_strided_ptr() {
        let mut prog = IrProgram::default();
        prog.globals.push(IrGlobal {
            name: "ARR".into(),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len: 8,
            },
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![],
        });
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        prog.functions.push(IrFunction {
            id: 0,
            name: "clear_structs".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![LocalSlot {
                id: 0,
                name: "i".into(),
                ty: u8t.clone(),
                mutable: true,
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
            blocks: vec![
                // bb0: i = 0; goto bb1
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 0,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                // bb1 (header): if i < 8 goto bb2 else goto bb3
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 8,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                // bb2 (body/latch): ARR[i as u16] twice (elem_size 6), i += 1
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 4, global: 0 },
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::Cast {
                            dst: 6,
                            val: 5,
                            from_ty: u8t.clone(),
                            to_ty: u16t.clone(),
                        },
                        IrInst::IndexAddr {
                            dst: 7,
                            base: 4,
                            index: 6,
                            elem_size: 6,
                            len: 8,
                            site_id: 0,
                        },
                        IrInst::ConstInt {
                            dst: 8,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::StorePtr {
                            addr: 7,
                            val: 8,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::IndexAddr {
                            dst: 9,
                            base: 4,
                            index: 6,
                            elem_size: 6,
                            len: 8,
                            site_id: 1,
                        },
                        IrInst::StorePtr {
                            addr: 9,
                            val: 8,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::LoadLocal {
                            dst: 10,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 11,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 12,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 10,
                            rhs: 11,
                            site_id: 2,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 12,
                            ty: u8t,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 13,
        });

        let changed = reduce_loop_index_addrs(&mut prog.functions[0], false);
        assert!(changed);
        assert!(
            !prog.functions[0].blocks[2]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::IndexAddr { .. })),
            "both grouped IndexAddrs must be replaced by pointer OSR"
        );
        // Only ONE __osr_ptr local should have been created for both sites.
        assert_eq!(prog.functions[0].locals.len(), 2);
        assert!(
            prog.functions[0].blocks[2].insts.iter().any(|i| matches!(
                i,
                IrInst::ConstInt { val: 6, .. }
            )),
            "pointer increment must use stride step*elem_size = 6"
        );
        aun_ir::verify::verify_program(&prog).expect("OSR output must pass MIR verifier");
    }

    #[test]
    fn rotate_and_convert_counted_loop_to_countdown() {
        let mut prog = IrProgram::default();
        prog.globals.push(IrGlobal {
            name: "BUF".into(),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U16)),
                len: 8,
            },
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![],
        });
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        prog.functions.push(IrFunction {
            id: 0,
            name: "zero_buf".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![LocalSlot {
                id: 0,
                name: "i".into(),
                ty: u8t.clone(),
                mutable: true,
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
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 0,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 8,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 4, global: 0 },
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::Cast {
                            dst: 6,
                            val: 5,
                            from_ty: u8t.clone(),
                            to_ty: u16t.clone(),
                        },
                        IrInst::IndexAddr {
                            dst: 7,
                            base: 4,
                            index: 6,
                            elem_size: 2,
                            len: 8,
                            site_id: 0,
                        },
                        IrInst::ConstInt {
                            dst: 8,
                            ty: u16t.clone(),
                            val: 0,
                        },
                        IrInst::StorePtr {
                            addr: 7,
                            val: 8,
                            ty: u16t,
                            volatile: false,
                        },
                        IrInst::LoadLocal {
                            dst: 9,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 10,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 11,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 9,
                            rhs: 10,
                            site_id: 1,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 11,
                            ty: u8t,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 12,
        });

        optimize_z80_program(&mut prog, true);
        let f = &prog.functions[0];
        // Preheader sets countdown = 8, latch subtracts 1 and branches `!= 0` directly to bb2.
        assert!(
            f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 8, .. })),
            "preheader must initialize trip counter to 8"
        );
        let latch = f.blocks.iter().find(|b| b.id == 2).expect("bb2 retained");
        assert!(matches!(
            latch.term,
            Terminator::Branch {
                then_bb: 2,
                else_bb: 3,
                ..
            }
        ));
        assert!(latch.insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Sub,
                ..
            }
        )));
        aun_ir::verify::verify_program(&prog).expect("rotated countdown loop must pass MIR verifier");
    }

    #[test]
    fn lowers_constant_fill_and_copy_loops_to_memset_and_memcpy_and_skips_volatile_or_overlap() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let mk_arr = |name: &str, len: u16| IrGlobal {
            name: name.into(),
            ty: IrType::Array {
                elem: Box::new(u8t.clone()),
                len,
            },
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![],
        };

        // 1. Byte fill loop -> MemSet
        let mut fill_prog = IrProgram::default();
        fill_prog.globals.push(mk_arr("DST", 64));
        fill_prog.functions.push(IrFunction {
            id: 0,
            name: "fill64".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![LocalSlot {
                id: 0,
                name: "i".into(),
                ty: u8t.clone(),
                mutable: true,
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
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt { dst: 0, ty: u8t.clone(), val: 0 },
                        IrInst::StoreLocal { slot: 0, val: 0, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal { dst: 1, slot: 0, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 2, ty: u8t.clone(), val: 64 },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch { cond: 3, then_bb: 2, else_bb: 3 },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 4, global: 0 },
                        IrInst::LoadLocal { dst: 5, slot: 0, ty: u8t.clone() },
                        IrInst::Cast { dst: 6, val: 5, from_ty: u8t.clone(), to_ty: u16t.clone() },
                        IrInst::IndexAddr { dst: 7, base: 4, index: 6, elem_size: 1, len: 64, site_id: 0 },
                        IrInst::ConstInt { dst: 8, ty: u8t.clone(), val: 0xAA },
                        IrInst::StorePtr { addr: 7, val: 8, ty: u8t.clone(), volatile: false },
                        IrInst::LoadLocal { dst: 9, slot: 0, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 10, ty: u8t.clone(), val: 1 },
                        IrInst::BinOp {
                            dst: 11,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 9,
                            rhs: 10,
                            site_id: 1,
                        },
                        IrInst::StoreLocal { slot: 0, val: 11, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock { id: 3, insts: vec![], term: Terminator::Return(None) },
            ],
            next_val: 12,
        });
        assert!(lower_memset_memcpy_loops(&mut fill_prog.functions[0], false));
        assert!(fill_prog.functions[0].blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, IrInst::MemSet { len: 64, .. }))));
        aun_ir::verify::verify_program(&fill_prog).expect("MemSet lowered prog verifies");

        // 2. Disjoint copy loop -> MemCopy; same-global overlapping copy -> NOT lowered.
        let mut copy_prog = IrProgram::default();
        copy_prog.globals.push(mk_arr("SRC", 32));
        copy_prog.globals.push(mk_arr("DST", 32));
        copy_prog.functions.push(IrFunction {
            id: 0,
            name: "copy32".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![LocalSlot { id: 0, name: "i".into(), ty: u8t.clone(), mutable: true }],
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
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt { dst: 0, ty: u8t.clone(), val: 0 },
                        IrInst::StoreLocal { slot: 0, val: 0, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal { dst: 1, slot: 0, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 2, ty: u8t.clone(), val: 32 },
                        IrInst::BinOp { dst: 3, op: IrBinOp::Lt, mode: ArithMode::Wrapping, ty: u8t.clone(), lhs: 1, rhs: 2, site_id: 0 },
                    ],
                    term: Terminator::Branch { cond: 3, then_bb: 2, else_bb: 3 },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 4, global: 0 },
                        IrInst::AddrGlobal { dst: 5, global: 1 },
                        IrInst::LoadLocal { dst: 6, slot: 0, ty: u8t.clone() },
                        IrInst::IndexAddr { dst: 7, base: 4, index: 6, elem_size: 1, len: 32, site_id: 0 },
                        IrInst::LoadPtr { dst: 8, addr: 7, ty: u8t.clone(), volatile: false },
                        IrInst::IndexAddr { dst: 9, base: 5, index: 6, elem_size: 1, len: 32, site_id: 1 },
                        IrInst::StorePtr { addr: 9, val: 8, ty: u8t.clone(), volatile: false },
                        IrInst::ConstInt { dst: 10, ty: u8t.clone(), val: 1 },
                        IrInst::BinOp { dst: 11, op: IrBinOp::Add, mode: ArithMode::Wrapping, ty: u8t.clone(), lhs: 6, rhs: 10, site_id: 2 },
                        IrInst::StoreLocal { slot: 0, val: 11, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock { id: 3, insts: vec![], term: Terminator::Return(None) },
            ],
            next_val: 12,
        });
        assert!(lower_memset_memcpy_loops(&mut copy_prog.functions[0], false));
        assert!(copy_prog.functions[0].blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, IrInst::MemCopy { len: 32, .. }))));
        aun_ir::verify::verify_program(&copy_prog).expect("MemCopy lowered prog verifies");

        // Same global copy (could overlap) and volatile fill must NOT lower.
        let mut alias_copy = copy_prog.clone();
        // Rebuild original function targeting global 0 -> global 0 before lowering
        alias_copy.functions[0] = IrFunction {
            id: 0,
            name: "overlap".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![LocalSlot { id: 0, name: "i".into(), ty: u8t.clone(), mutable: true }],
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
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt { dst: 0, ty: u8t.clone(), val: 0 },
                        IrInst::StoreLocal { slot: 0, val: 0, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal { dst: 1, slot: 0, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 2, ty: u8t.clone(), val: 32 },
                        IrInst::BinOp { dst: 3, op: IrBinOp::Lt, mode: ArithMode::Wrapping, ty: u8t.clone(), lhs: 1, rhs: 2, site_id: 0 },
                    ],
                    term: Terminator::Branch { cond: 3, then_bb: 2, else_bb: 3 },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 4, global: 0 },
                        IrInst::FieldAddr { dst: 5, base: 4, byte_offset: 1 },
                        IrInst::LoadLocal { dst: 6, slot: 0, ty: u8t.clone() },
                        IrInst::IndexAddr { dst: 7, base: 4, index: 6, elem_size: 1, len: 32, site_id: 0 },
                        IrInst::LoadPtr { dst: 8, addr: 7, ty: u8t.clone(), volatile: false },
                        IrInst::IndexAddr { dst: 9, base: 5, index: 6, elem_size: 1, len: 32, site_id: 1 },
                        IrInst::StorePtr { addr: 9, val: 8, ty: u8t.clone(), volatile: false },
                        IrInst::ConstInt { dst: 10, ty: u8t.clone(), val: 1 },
                        IrInst::BinOp { dst: 11, op: IrBinOp::Add, mode: ArithMode::Wrapping, ty: u8t.clone(), lhs: 6, rhs: 10, site_id: 2 },
                        IrInst::StoreLocal { slot: 0, val: 11, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock { id: 3, insts: vec![], term: Terminator::Return(None) },
            ],
            next_val: 12,
        };
        assert!(!lower_memset_memcpy_loops(&mut alias_copy.functions[0], false));
    }

    #[test]
    fn reduces_loop_bitmask_shifts_and_coalesces_zero_field_stores() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let mut mask_prog = IrProgram::default();
        mask_prog.functions.push(IrFunction {
            id: 0,
            name: "mask_loop".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot { id: 0, name: "acc".into(), ty: u8t.clone(), mutable: true },
                LocalSlot { id: 1, name: "op".into(), ty: u8t.clone(), mutable: true },
            ],
            ret_ty: u8t.clone(),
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
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt { dst: 0, ty: u8t.clone(), val: 0 },
                        IrInst::StoreLocal { slot: 1, val: 0, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal { dst: 1, slot: 1, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 2, ty: u8t.clone(), val: 4 },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch { cond: 3, then_bb: 2, else_bb: 3 },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstInt { dst: 4, ty: u8t.clone(), val: 1 },
                        IrInst::LoadLocal { dst: 5, slot: 1, ty: u8t.clone() },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Shl,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 5,
                            site_id: 0,
                        },
                        IrInst::LoadLocal { dst: 7, slot: 0, ty: u8t.clone() },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::BitOr,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 7,
                            rhs: 6,
                            site_id: 1,
                        },
                        IrInst::StoreLocal { slot: 0, val: 8, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 9, ty: u8t.clone(), val: 1 },
                        IrInst::BinOp {
                            dst: 10,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 5,
                            rhs: 9,
                            site_id: 2,
                        },
                        IrInst::StoreLocal { slot: 1, val: 10, ty: u8t.clone() },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal { dst: 11, slot: 0, ty: u8t.clone() }],
                    term: Terminator::Return(Some(11)),
                },
            ],
            next_val: 12,
        });
        assert!(reduce_loop_bitmask_shifts(&mut mask_prog.functions[0]));
        assert!(
            !mask_prog.functions[0].blocks[2]
                .insts
                .iter()
                .take(3)
                .any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Shl, .. })),
            "body Shl by iv should be replaced with LoadLocal(_osr_mask)"
        );
        aun_ir::verify::verify_program(&mask_prog).expect("bitmask OSR prog verifies");

        // Zero-field StorePtr coalescing -> MemSet(len = 8) on global struct pointer
        let mut zf_prog = IrProgram::default();
        zf_prog.globals.push(IrGlobal {
            name: "STRUCT".into(),
            ty: IrType::Array {
                elem: Box::new(u8t.clone()),
                len: 32,
            },
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: vec![],
        });
        zf_prog.functions.push(IrFunction {
            id: 0,
            name: "zero_fields".into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count: 0,
            locals: vec![],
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
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::ConstInt { dst: 1, ty: u8t.clone(), val: 0 },
                    IrInst::ConstInt { dst: 2, ty: u16t.clone(), val: 0 },
                    IrInst::FieldAddr { dst: 3, base: 0, byte_offset: 13 },
                    IrInst::StorePtr { addr: 3, val: 1, ty: u8t.clone(), volatile: false },
                    IrInst::FieldAddr { dst: 4, base: 0, byte_offset: 14 },
                    IrInst::StorePtr { addr: 4, val: 1, ty: u8t.clone(), volatile: false },
                    IrInst::FieldAddr { dst: 5, base: 0, byte_offset: 15 },
                    IrInst::StorePtr { addr: 5, val: 2, ty: u16t.clone(), volatile: false },
                    IrInst::FieldAddr { dst: 6, base: 0, byte_offset: 17 },
                    IrInst::StorePtr { addr: 6, val: 2, ty: u16t, volatile: false },
                    IrInst::FieldAddr { dst: 7, base: 0, byte_offset: 19 },
                    IrInst::StorePtr { addr: 7, val: 1, ty: u8t.clone(), volatile: false },
                    IrInst::FieldAddr { dst: 8, base: 0, byte_offset: 20 },
                    IrInst::StorePtr { addr: 8, val: 1, ty: u8t, volatile: false },
                ],
                term: Terminator::Return(None),
            }],
            next_val: 9,
        });
        assert!(coalesce_zero_field_stores(&mut zf_prog.functions[0]));
        assert!(zf_prog.functions[0].blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::MemSet { len: 8, .. })));
        aun_ir::verify::verify_program(&zf_prog).expect("coalesced zero-field prog verifies");
    }

    #[test]
    fn lower_mem_write_u8_and_mem_read_u8_copy_loops() {
        let src = r#"
struct Hud {
    line: [u8; 44],
}

#[align(256)]
static mut G_HUD: Hud = Hud { line: [0u8; 44] };

pub fn tvram_flush(dst: u16) {
    let col0: u16 = 2u16;
    for i in 0u8..44u8 {
        unsafe { mem_write_u8(dst +% col0 +% (i as u16), G_HUD.line[i as u16]) };
    }
}

pub fn read_vram_loop(src: u16) {
    for i in 0u8..44u8 {
        G_HUD.line[i as u16] = unsafe { mem_read_u8(src +% (i as u16)) };
    }
}

pub fn fill_vram_loop(dst: u16) {
    for i in 0u8..32u8 {
        unsafe { mem_write_u8(dst +% (i as u16), 0x20u8) };
    }
}

pub fn fixed_overlap_copy() {
    for i in 0u8..16u8 {
        unsafe { mem_write_u8(0xD001u16 +% (i as u16), mem_read_u8(0xD000u16 +% (i as u16))) };
    }
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        let globals = prog.globals.clone();

        // 1. tvram_flush: mem_write_u8(dst + col0 + i, G_HUD.line[i]) -> MemCopy(len = 44)
        let f_flush = prog
            .functions
            .iter_mut()
            .find(|f| f.name == "tvram_flush")
            .unwrap();
        assert!(lower_memset_memcpy_loops_with_globals(f_flush, &globals, true));
        assert!(
            f_flush
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, IrInst::MemCopy { len: 44, .. })),
            "tvram_flush should lower to MemCopy(len=44)"
        );

        // 2. read_vram_loop: G_HUD.line[i] = mem_read_u8(src + i) -> MemCopy(len = 44)
        let f_read = prog
            .functions
            .iter_mut()
            .find(|f| f.name == "read_vram_loop")
            .unwrap();
        assert!(lower_memset_memcpy_loops_with_globals(f_read, &globals, true));
        assert!(
            f_read
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, IrInst::MemCopy { len: 44, .. })),
            "read_vram_loop should lower to MemCopy(len=44)"
        );

        // 3. fill_vram_loop: mem_write_u8(dst + i, 0x20) -> MemSet(len = 32)
        let f_fill = prog
            .functions
            .iter_mut()
            .find(|f| f.name == "fill_vram_loop")
            .unwrap();
        assert!(lower_memset_memcpy_loops_with_globals(f_fill, &globals, true));
        assert!(
            f_fill
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, IrInst::MemSet { len: 32, .. })),
            "fill_vram_loop should lower to MemSet(len=32)"
        );

        // 4. fixed_overlap_copy: overlapping fixed addresses must NOT lower to MemCopy
        let f_alias = prog
            .functions
            .iter_mut()
            .find(|f| f.name == "fixed_overlap_copy")
            .unwrap();
        assert!(!lower_memset_memcpy_loops_with_globals(f_alias, &globals, true));
        assert!(
            !f_alias
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i, IrInst::MemCopy { .. })),
            "fixed_overlap_copy must not lower overlapping fixed addresses to MemCopy"
        );

        aun_ir::verify::verify_program(&prog).expect("lowered MIR must pass verifier");
    }

    #[test]
    fn osr_slice_loadptr_and_u16_countdown() {
        let src = r#"
struct Hud {
    line: [u8; 44],
}

#[align(256)]
static mut G_HUD: Hud = Hud { line: [0u8; 44] };

pub fn put_str(col: u8, s: &const [u8]) {
    let mut c: u8 = col;
    let mut i: u16 = 0u16;
    while i < s.len() {
        G_HUD.line[c as u16] = s[i];
        c = c +% 1u8;
        i = i +% 1u16;
    }
}

pub fn put_str_for(col: u8, s: &const [u8]) {
    let mut c: u8 = col;
    for i in 0u16..s.len() {
        G_HUD.line[c as u16] = s[i];
        c = c +% 1u8;
    }
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, true);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        for fname in ["put_str", "put_str_for"] {
            let f = prog.functions.iter().find(|f| f.name == fname).unwrap();
            assert!(
                f.locals.iter().any(|l| l.name.starts_with("__osr_ptr_")),
                "{fname} should promote slice iteration to __osr_ptr_*"
            );
            assert!(
                !f.blocks
                    .iter()
                    .flat_map(|b| b.insts.iter())
                    .any(|i| matches!(i, IrInst::IndexAddr { len: 0, .. })),
                "{fname} should eliminate slice IndexAddr via OSR"
            );
            assert!(
                f.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
                    matches!(i, IrInst::BinOp { op: IrBinOp::Sub, .. })
                }) && f.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
                    matches!(i, IrInst::BinOp { op: IrBinOp::Ne, .. })
                }),
                "{fname} should convert u16 countup loop to countdown"
            );
        }
    }

    #[test]
    fn osr_byte_copy_loop_put_str_nul_and_col_cap() {
        let src = r#"
pub fn put_str(col: u8, s: &const [u8]) -> u8 {
    let mut c: u8 = col;
    let mut i: u16 = 0u16;
    while i < s.len() && c < 44u8 {
        let ch: u8 = s[i];
        if ch == 0u8 {
            return c;
        }
        unsafe { mem_write_u8(0xF100u16 +% (c as u16), ch) };
        c = c +% 1u8;
        i = i +% 1u16;
    }
    c
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, true);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
        let fa = &analysis.fns[0];
        assert_eq!(
            fa.byte_copy_loops.len(),
            1,
            "put_str should be recognized as a ByteCopyLoop:\n{:?}",
            prog.functions[0].blocks
        );
        let bcl = &fa.byte_copy_loops[0];
        assert!(bcl.is_u8_cnt, "col < 44 cap guarantees u8 djnz trip count");
        assert!(
            matches!(bcl.sentinel, Some((0, _))),
            "ch == 0 early exit must be preserved, got {:?}",
            bcl.sentinel
        );
        assert!(bcl.inc_e_fixed, "0xF100 + c stays within a 256-byte page");
    }

    #[test]
    fn osr_byte_copy_loop_iv_bound_exit_and_256b_static_struct_field() {
        let src = r#"
const HUD_WIDTH: u8 = 44u8;

pub struct HudWork {
    line: [u8; 44],
    dirty: u8,
}

static mut G_HUD: HudWork @ 0xF100;

pub struct HudOffset {
    pad: [u8; 256],
    line: [u8; 44],
}

static mut G_HUD_OFF: HudOffset @ 0xF000;

#[align(256)]
static mut G_HUD_RAM: HudWork = HudWork { line: [0u8; 44], dirty: 0u8 };

static mut G_PLAIN_ARR: [u8; 44] @ 0xF300;

pub struct UnalignedHud {
    pad: [u8; 4],
    line: [u8; 44],
}

static mut G_HUD_UNALIGNED: UnalignedHud @ 0xF100;

pub fn put_str_hud(pos_in: u8, s: &const [u8]) {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = n;
        } else {
            G_HUD.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

pub fn put_str_offset256(pos_in: u8, s: &const [u8]) {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = n;
        } else {
            G_HUD_OFF.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

pub fn put_str_ram256(pos_in: u8, s: &const [u8]) {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = n;
        } else {
            G_HUD_RAM.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

pub fn put_str_plain_arr(pos_in: u8, s: &const [u8]) {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = n;
        } else {
            G_PLAIN_ARR[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

pub fn put_str_unaligned(pos_in: u8, s: &const [u8]) {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = n;
        } else {
            G_HUD_UNALIGNED.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

// Negative soundness tests: MUST NOT become ByteCopyLoop!
pub fn bad_wrong_bound_assign(pos_in: u8, s: &const [u8], m: u16) {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = m;
        } else {
            G_HUD.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

pub fn bad_iv_live_out(pos_in: u8, s: &const [u8]) -> u16 {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = n;
        } else {
            G_HUD.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
    i
}

pub fn bad_inclusive_equal_exit(pos_in: u8, s: &const [u8]) {
    let mut pos: u8 = pos_in;
    let mut i: u16 = 0u16;
    while i <= 10u16 && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            i = 10u16;
        } else {
            G_HUD.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
}

pub fn bad_side_effect_in_early_arm(pos_in: u8, s: &const [u8]) -> u8 {
    let mut pos: u8 = pos_in;
    let n: u16 = s.len();
    let mut i: u16 = 0u16;
    while i < n && pos < HUD_WIDTH {
        let ch: u8 = s[i];
        if ch == 0u8 {
            pos = pos +% 1u8;
            i = n;
        } else {
            G_HUD.line[pos as u16] = ch;
            pos = pos +% 1u8;
            i = i +% 1u16;
        }
    }
    pos
}
"#;
        for is_release in [false, true] {
            let mut prog = aun_front::compile_str(0, src).expect("front compile");
            aun_ir::opt::optimize_program(&mut prog);
            optimize_z80_program(&mut prog, is_release);
            aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

            let analysis = crate::analysis::ProgramAnalysis::analyze(&prog);
            let get_fa = |name: &str| {
                let idx = prog.functions.iter().position(|f| f.name == name).unwrap();
                (&prog.functions[idx], &analysis.fns[idx])
            };

            let (f_hud, fa_hud) = get_fa("put_str_hud");
            assert_eq!(
                fa_hud.byte_copy_loops.len(),
                1,
                "put_str_hud (release={is_release}) should trigger ByteCopyLoop:\n{:?}",
                f_hud.blocks
            );
            let bcl_hud = &fa_hud.byte_copy_loops[0];
            assert!(bcl_hud.is_u8_cnt);
            assert!(matches!(bcl_hud.sentinel, Some((0, true))));
            assert!(bcl_hud.inc_e_fixed, "0xF100 + 0 is 256B-aligned fixed");
            assert!(!bcl_hud.dst_live_out);

            let (_, fa_off) = get_fa("put_str_offset256");
            assert_eq!(fa_off.byte_copy_loops.len(), 1);
            assert!(
                fa_off.byte_copy_loops[0].inc_e_fixed,
                "0xF000 + 256 is 256B-aligned fixed"
            );

            let (_, fa_ram) = get_fa("put_str_ram256");
            assert_eq!(fa_ram.byte_copy_loops.len(), 1);
            assert!(
                fa_ram.byte_copy_loops[0].inc_e_ram_global,
                "#[align(256)] G_HUD_RAM.line at offset 0 should set inc_e_ram_global"
            );

            let (_, fa_arr) = get_fa("put_str_plain_arr");
            assert_eq!(fa_arr.byte_copy_loops.len(), 1);
            assert!(
                fa_arr.byte_copy_loops[0].inc_e_fixed,
                "0xF300 plain static array should set inc_e_fixed"
            );

            let (_, fa_unaligned) = get_fa("put_str_unaligned");
            assert_eq!(fa_unaligned.byte_copy_loops.len(), 1);
            assert!(
                !fa_unaligned.byte_copy_loops[0].inc_e_fixed,
                "0xF100 + 4 is NOT 256B-aligned, must use inc de"
            );

            for bad in [
                "bad_wrong_bound_assign",
                "bad_iv_live_out",
                "bad_inclusive_equal_exit",
                "bad_side_effect_in_early_arm",
            ] {
                let (_, fa_bad) = get_fa(bad);
                assert!(
                    fa_bad.byte_copy_loops.is_empty(),
                    "{bad} (release={is_release}) must NOT trigger ByteCopyLoop"
                );
            }
        }
    }

    #[test]
    fn sinks_cold_guard_spills_and_allows_guarded_iv_in_djnz_loop() {
        let src = r#"
pub struct Slot {
    active: u8,
    timer: u8,
    tag: u8,
    pad: u8,
}

static mut SLOTS: [Slot; 6] = [
    Slot { active: 0u8, timer: 0u8, tag: 0u8, pad: 0u8 }; 6
];
static mut OUT: [u8; 6] = [0u8; 6];

pub fn step_slots() {
    for k in 0u8..6u8 {
        let ki: u16 = k as u16;
        if SLOTS[ki].active != 0u8 {
            SLOTS[ki].timer = SLOTS[ki].timer +% 1u8;
            OUT[k as u16] = k +% SLOTS[ki].timer;
        }
    }
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, true);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        let f = prog.functions.iter().find(|f| f.name == "step_slots").unwrap();
        // Loop header (branch testing `active != 0`) should NOT contain Cast(u8 -> u16) for cold indexing.
        let header_bb = f
            .blocks
            .iter()
            .find(|b| matches!(b.term, Terminator::Branch { .. })
                && b.insts.iter().any(|i| matches!(i, IrInst::LoadPtr { .. })))
            .expect("expected guard header block");
        assert!(
            !header_bb.insts.iter().any(|i| matches!(i, IrInst::Cast { .. })),
            "cold cast `k as u16` should be sunk out of hot guard header:\n{header_bb:?}"
        );
        // Loop latch should be converted to countdown (`Sub 1`, `Ne 0`) despite cold block using `k`.
        assert!(
            f.blocks.iter().any(|b| {
                matches!(b.term, Terminator::Branch { .. })
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Sub, .. }))
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Ne, .. }))
            }),
            "guarded use of `k` should still convert loop to countdown:\n{f:?}"
        );
    }

    #[test]
    fn rewrites_or_aborts_countdown_on_early_exit_iv_uses() {
        let src = r#"
struct Slot { active: u8, val: u8 }
static mut SLOTS: [Slot; 3] = [Slot { active: 0u8, val: 0u8 }; 3];
static mut FOUND: u8 = 0xFFu8;

pub fn find_return(v: u8) {
    for i in 0u8..3u8 {
        let ii: u16 = i as u16;
        if SLOTS[ii].active == 0u8 {
            SLOTS[ii].active = 1u8;
            SLOTS[ii].val = v;
            FOUND = i;
            return;
        }
    }
}

pub fn reuse_after_break(stop: u8) -> u8 {
    let mut i: u8 = 0u8;
    while i < 4u8 {
        if i == stop {
            break;
        }
        i = i +% 1u8;
    }
    while i < 6u8 {
        i = i +% 1u8;
    }
    i
}

pub fn find_u16_return(n: u16, want: u16) -> u16 {
    for i in 0u16..n {
        if i == want {
            return i;
        }
    }
    0xFFFFu16
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front compile");
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, true);
        aun_ir::verify::verify_program(&prog).expect("optimized MIR must pass verifier");

        // 1. `find_return` converts to countdown AND rewrites early-exit LoadLocal(iv) to `3 - rem` (never raw `rem`).
        let f_ret = prog.functions.iter().find(|f| f.name == "find_return").unwrap();
        assert!(
            f_ret.blocks.iter().any(|b| {
                matches!(b.term, Terminator::Branch { .. })
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Sub, .. }))
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Ne, .. }))
            }),
            "find_return should still convert to countdown:\n{f_ret:?}"
        );
        let has_3_sub = f_ret.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Return(_))
                && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Sub, .. }))
        });
        assert!(
            has_3_sub,
            "find_return early-exit block must compute `3 - rem`:\n{f_ret:?}"
        );

        // 2. `reuse_after_break` must NOT convert loop 1 (first `i < 4u8` loop) to countdown
        // because `i` is later read & mutated by the second loop!
        let f_reuse = prog.functions.iter().find(|f| f.name == "reuse_after_break").unwrap();
        assert!(
            !f_reuse.blocks.iter().any(|b| {
                matches!(b.term, Terminator::Branch { .. })
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Sub, .. }))
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Ne, .. }))
            }),
            "reuse_after_break must abort countdown conversion when `i` is live & mutated after break:\n{f_reuse:?}"
        );

        // 3. `find_u16_return` must NOT convert `u16` loop to countdown because early-return reads `i`.
        let f_u16 = prog.functions.iter().find(|f| f.name == "find_u16_return").unwrap();
        assert!(
            !f_u16.blocks.iter().any(|b| {
                matches!(b.term, Terminator::Branch { .. })
                    && b.insts.iter().any(|i| matches!(i, IrInst::BinOp { op: IrBinOp::Ne, ty: IrType::Int(IntType::U16), .. }))
            }),
            "find_u16_return must abort u16 countdown conversion when early return reads `i`:\n{f_u16:?}"
        );
    }

    fn make_ball_struct() -> StructDef {
        StructDef {
            name: "Ball".into(),
            fields: vec![
                ("active".into(), IrType::Int(IntType::U8), 0),
                ("x".into(), IrType::Fixed { base: IntType::I16, frac_bits: 6 }, 1),
                ("y".into(), IrType::Fixed { base: IntType::I16, frac_bits: 6 }, 3),
                ("x_px".into(), IrType::Int(IntType::U8), 9),
                ("y_px".into(), IrType::Int(IntType::U8), 10),
                ("flag".into(), IrType::Int(IntType::U8), 12),
            ],
            size: 13,
            export_asm_layout: None,
        }
    }

    fn make_test_fn(
        name: &str,
        param_count: usize,
        locals: Vec<LocalSlot>,
        ret_ty: IrType,
        blocks: Vec<BasicBlock>,
        next_val: ValueId,
    ) -> IrFunction {
        IrFunction {
            id: 0,
            name: name.into(),
            is_pub: true,
            inline_hint: Default::default(),
            param_count,
            locals,
            ret_ty,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
        }
    }

    #[test]
    fn issue51_sink_cold_loads_and_guard_spills_respects_soundness_barriers() {
        let u8t = IrType::Int(IntType::U8);
        let q10_6 = IrType::Fixed {
            base: IntType::I16,
            frac_bits: 6,
        };
        let ref_ball = IrType::Ref {
            mutable: true,
            inner: Box::new(IrType::Struct(0)),
        };
        let structs = vec![make_ball_struct()];

        // 1. Positive: cold-only LoadPtrs (`orig_x`, `orig_y`) before `if b.flag == 0 { return 0; }`
        //    must sink out of bb0 into bb2 (the cold target).
        let mut f_pos = make_test_fn(
            "step_cold",
            1,
            vec![
                LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false },
                LocalSlot { id: 1, name: "orig_x".into(), ty: q10_6.clone(), mutable: false },
            ],
            IrType::Int(IntType::I16),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                        IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 1 },
                        IrInst::LoadPtr { dst: 2, addr: 1, ty: q10_6.clone(), volatile: false },
                        IrInst::StoreLocal { slot: 1, val: 2, ty: q10_6.clone() },
                        IrInst::FieldAddr { dst: 3, base: 0, byte_offset: 3 },
                        IrInst::LoadPtr { dst: 4, addr: 3, ty: q10_6.clone(), volatile: false },
                        IrInst::FieldAddr { dst: 5, base: 0, byte_offset: 12 },
                        IrInst::LoadPtr { dst: 6, addr: 5, ty: u8t.clone(), volatile: false },
                        IrInst::ConstInt { dst: 7, ty: u8t.clone(), val: 0 },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 6,
                            rhs: 7,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 8,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 9,
                        ty: IrType::Int(IntType::I16),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(9)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal { dst: 10, slot: 1, ty: q10_6.clone() },
                        IrInst::BinOp {
                            dst: 11,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: q10_6.clone(),
                            lhs: 10,
                            rhs: 4,
                            site_id: 0,
                        },
                        IrInst::Cast {
                            dst: 12,
                            val: 11,
                            from_ty: q10_6.clone(),
                            to_ty: IrType::Int(IntType::I16),
                        },
                    ],
                    term: Terminator::Return(Some(12)),
                },
            ],
            13,
        );
        assert!(sink_cold_guard_spills_with_context(&mut f_pos, &structs, &[], &[]));
        assert_eq!(
            f_pos.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
                .count(),
            1,
            "bb0 should only keep the guard LoadPtr (`flag`), sinking `orig_x` and `orig_y`:\n{:?}",
            f_pos.blocks[0]
        );
        assert_eq!(
            f_pos.blocks[2]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::LoadPtr { .. }))
                .count(),
            2,
            "bb2 should receive both sunk LoadPtrs:\n{:?}",
            f_pos.blocks[2]
        );

        // 2. Positive multi-hop LCA: diamond bb0 -> (bb1 | bb2) -> bb3 (cold merge) -> LoadPtr in bb0
        //    only used in bb3 sinks to bb3 when paths are memory-invariant.
        let mut f_lca = make_test_fn(
            "lca_sink",
            2,
            vec![
                LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false },
                LocalSlot { id: 1, name: "c".into(), ty: u8t.clone(), mutable: false },
            ],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                        IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 9 },
                        IrInst::LoadPtr { dst: 2, addr: 1, ty: u8t.clone(), volatile: false },
                        IrInst::LoadLocal { dst: 3, slot: 1, ty: u8t.clone() },
                        IrInst::ConstInt { dst: 4, ty: u8t.clone(), val: 0 },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 3,
                            rhs: 4,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch { cond: 5, then_bb: 1, else_bb: 2 },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(2)),
                },
            ],
            6,
        );
        assert!(sink_cold_loads_with_context(&mut f_lca, &structs, &[], &[]));
        assert!(
            !f_lca.blocks[0].insts.iter().any(|i| matches!(i, IrInst::LoadPtr { .. })),
            "bb0 should sink LoadPtr across diamond to bb3:\n{:?}",
            f_lca.blocks[0]
        );
        assert!(
            f_lca.blocks[3].insts.iter().any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
            "bb3 should contain sunk LoadPtr:\n{:?}",
            f_lca.blocks[3]
        );

        // 3. Negative soundness tests: aliasing StorePtr, Call, MemSet, PoolAlloc, QueuePush,
        //    StateTransition, InlineAsm, volatile LoadPtr.
        let ptr_u8 = IrType::Ref {
            mutable: true,
            inner: Box::new(u8t.clone()),
        };
        for (label, barrier) in [
            (
                "unknown_store_ptr",
                IrInst::StorePtr {
                    addr: 20,
                    val: 21,
                    ty: u8t.clone(),
                    volatile: false,
                },
            ),
            (
                "memset",
                IrInst::MemSet {
                    dst_addr: 20,
                    val: 21,
                    len: 4,
                },
            ),
            (
                "call",
                IrInst::Call {
                    dst: None,
                    func: 1,
                    args: vec![],
                },
            ),
            (
                "pool_alloc",
                IrInst::PoolAlloc {
                    dst: 22,
                    pool_addr: 20,
                    init_addr: 20,
                    elem_size: 4,
                    capacity: 2,
                },
            ),
            (
                "queue_push",
                IrInst::QueuePush {
                    dst: 22,
                    queue_addr: 20,
                    val: 21,
                    elem_ty: u8t.clone(),
                    capacity: 2,
                },
            ),
            (
                "state_transition",
                IrInst::StateTransition {
                    machine_addr: 20,
                    machine_id: 0,
                    from_state: Some(0),
                    to_state: 1,
                    field_vals: Vec::new(),
                    site_id: 0,
                },
            ),
            (
                "inline_asm",
                IrInst::InlineAsm {
                    template: "nop".into(),
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    clobbers: Vec::new(),
                },
            ),
            (
                "volatile_load",
                IrInst::LoadPtr {
                    dst: 22,
                    addr: 20,
                    ty: u8t.clone(),
                    volatile: true,
                },
            ),
        ] {
            let mut f_neg = make_test_fn(
                &format!("neg_{label}"),
                2,
                vec![
                    LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false },
                    LocalSlot { id: 1, name: "unk".into(), ty: ptr_u8.clone(), mutable: false },
                ],
                u8t.clone(),
                vec![
                    BasicBlock {
                        id: 0,
                        insts: vec![
                            IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                            IrInst::LoadLocal { dst: 20, slot: 1, ty: ptr_u8.clone() },
                            IrInst::ConstInt { dst: 21, ty: u8t.clone(), val: 7 },
                            IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 9 },
                            IrInst::LoadPtr { dst: 2, addr: 1, ty: u8t.clone(), volatile: false },
                            barrier,
                            IrInst::FieldAddr { dst: 3, base: 0, byte_offset: 12 },
                            IrInst::LoadPtr { dst: 4, addr: 3, ty: u8t.clone(), volatile: false },
                            IrInst::ConstInt { dst: 5, ty: u8t.clone(), val: 0 },
                            IrInst::BinOp {
                                dst: 6,
                                op: IrBinOp::Eq,
                                mode: ArithMode::Wrapping,
                                ty: u8t.clone(),
                                lhs: 4,
                                rhs: 5,
                                site_id: 0,
                            },
                        ],
                        term: Terminator::Branch { cond: 6, then_bb: 1, else_bb: 2 },
                    },
                    BasicBlock {
                        id: 1,
                        insts: vec![IrInst::ConstInt { dst: 7, ty: u8t.clone(), val: 0 }],
                        term: Terminator::Return(Some(7)),
                    },
                    BasicBlock {
                        id: 2,
                        insts: vec![],
                        term: Terminator::Return(Some(2)),
                    },
                ],
                25,
            );
            sink_cold_guard_spills_with_context(&mut f_neg, &structs, &[], &[]);
            sink_cold_loads_with_context(&mut f_neg, &structs, &[], &[]);
            assert!(
                f_neg.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
                "{label}: LoadPtr dst=2 MUST NOT sink past barrier:\n{:?}",
                f_neg.blocks[0]
            );
        }

        // 4. Negative: volatile LoadPtr itself must NEVER sink even with no barriers.
        let mut f_vol = make_test_fn(
            "neg_vol_self",
            1,
            vec![LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false }],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                        IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 9 },
                        IrInst::LoadPtr { dst: 2, addr: 1, ty: u8t.clone(), volatile: true },
                        IrInst::FieldAddr { dst: 3, base: 0, byte_offset: 12 },
                        IrInst::LoadPtr { dst: 4, addr: 3, ty: u8t.clone(), volatile: false },
                        IrInst::ConstInt { dst: 5, ty: u8t.clone(), val: 0 },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch { cond: 6, then_bb: 1, else_bb: 2 },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt { dst: 7, ty: u8t.clone(), val: 0 }],
                    term: Terminator::Return(Some(7)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(2)),
                },
            ],
            8,
        );
        sink_cold_guard_spills_with_context(&mut f_vol, &structs, &[], &[]);
        sink_cold_loads_with_context(&mut f_vol, &structs, &[], &[]);
        assert!(
            f_vol.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, volatile: true, .. })),
            "volatile LoadPtr must never sink"
        );

        // 5. Negative: LoadPtr outside a loop must NOT sink into the loop header/body.
        let mut f_loop = make_test_fn(
            "neg_into_loop",
            1,
            vec![LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false }],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                        IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 9 },
                        IrInst::LoadPtr { dst: 2, addr: 1, ty: u8t.clone(), volatile: false },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstInt { dst: 3, ty: u8t.clone(), val: 0 },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 2,
                            rhs: 3,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch { cond: 4, then_bb: 1, else_bb: 2 },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(2)),
                },
            ],
            5,
        );
        assert!(!sink_cold_loads_with_context(&mut f_loop, &structs, &[], &[]));
        assert!(
            f_loop.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. })),
            "loop-invariant LoadPtr in preheader must NOT sink into loop header"
        );
    }

    #[test]
    fn issue51_schedule_loads_near_use_reorders_independent_and_respects_aliasing() {
        let u8t = IrType::Int(IntType::U8);
        let q10_6 = IrType::Fixed {
            base: IntType::I16,
            frac_bits: 6,
        };
        let ref_ball = IrType::Ref {
            mutable: true,
            inner: Box::new(IrType::Struct(0)),
        };
        let ptr_u8 = IrType::Ref {
            mutable: true,
            inner: Box::new(u8t.clone()),
        };
        let structs = vec![make_ball_struct()];

        // 1. Positive: `b.x` (+1, 2B) and `b.y` (+3, 2B) loaded back-to-back, then `b.x` is
        //    converted & written to `b.x_px` (+9, 1B) before `b.y` is converted & written to `+10`.
        //    `LoadPtr(b.y)` must move after `StorePtr(b.x_px)`.
        let mut f_pos = make_test_fn(
            "sync_px",
            1,
            vec![LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false }],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                    IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 1 },
                    IrInst::LoadPtr { dst: 2, addr: 1, ty: q10_6.clone(), volatile: false },
                    IrInst::FieldAddr { dst: 3, base: 0, byte_offset: 3 },
                    IrInst::LoadPtr { dst: 4, addr: 3, ty: q10_6.clone(), volatile: false },
                    IrInst::FixedInt {
                        dst: 5,
                        val: 2,
                        base: IntType::I16,
                        frac_bits: 6,
                    },
                    IrInst::Cast {
                        dst: 6,
                        val: 5,
                        from_ty: IrType::Int(IntType::I16),
                        to_ty: u8t.clone(),
                    },
                    IrInst::FieldAddr { dst: 7, base: 0, byte_offset: 9 },
                    IrInst::StorePtr { addr: 7, val: 6, ty: u8t.clone(), volatile: false },
                    IrInst::FixedInt {
                        dst: 8,
                        val: 4,
                        base: IntType::I16,
                        frac_bits: 6,
                    },
                    IrInst::Cast {
                        dst: 9,
                        val: 8,
                        from_ty: IrType::Int(IntType::I16),
                        to_ty: u8t.clone(),
                    },
                    IrInst::FieldAddr { dst: 10, base: 0, byte_offset: 10 },
                    IrInst::StorePtr { addr: 10, val: 9, ty: u8t.clone(), volatile: false },
                ],
                term: Terminator::Return(None),
            }],
            11,
        );
        assert!(schedule_loads_near_use_with_context(&mut f_pos, &structs, &[], &[], &[]));
        let pos_store_xpx = f_pos.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::StorePtr { addr: 7, .. }))
            .unwrap();
        let pos_load_y = f_pos.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::LoadPtr { dst: 4, .. }))
            .unwrap();
        assert!(
            pos_load_y > pos_store_xpx,
            "independent LoadPtr(b.y) must be scheduled after disjoint StorePtr(b.x_px):\n{:?}",
            f_pos.blocks[0].insts
        );

        // 2. Negative: StorePtr to an unknown pointer blocks LoadPtr(b.y) from moving past it.
        let mut f_neg = make_test_fn(
            "neg_alias_sched",
            2,
            vec![
                LocalSlot { id: 0, name: "b".into(), ty: ref_ball.clone(), mutable: false },
                LocalSlot { id: 1, name: "unk".into(), ty: ptr_u8.clone(), mutable: false },
            ],
            u8t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal { dst: 0, slot: 0, ty: ref_ball.clone() },
                    IrInst::FieldAddr { dst: 1, base: 0, byte_offset: 9 },
                    IrInst::LoadPtr { dst: 2, addr: 1, ty: u8t.clone(), volatile: false },
                    IrInst::LoadLocal { dst: 3, slot: 1, ty: ptr_u8.clone() },
                    IrInst::ConstInt { dst: 4, ty: u8t.clone(), val: 99 },
                    IrInst::StorePtr { addr: 3, val: 4, ty: u8t.clone(), volatile: false },
                ],
                term: Terminator::Return(Some(2)),
            }],
            5,
        );
        schedule_loads_near_use_with_context(&mut f_neg, &structs, &[], &[], &[]);
        let pos_load = f_neg.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::LoadPtr { dst: 2, .. }))
            .unwrap();
        let pos_store = f_neg.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::StorePtr { addr: 3, .. }))
            .unwrap();
        assert!(
            pos_load < pos_store,
            "LoadPtr MUST NOT move past potentially aliasing StorePtr:\n{:?}",
            f_neg.blocks[0].insts
        );
    }

    #[test]
    fn schedule_loads_sinks_extern_in_a_arg_past_sibling_load() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let externs = vec![IrExternFn {
            name: "opn_write".into(),
            params: vec![
                ("reg".into(), u8t.clone(), "A".into()),
                ("val".into(), u8t.clone(), "L".into()),
            ],
            ret: None,
            clobbers: Some(vec!["A".into(), "F".into()]),
            requires_di: false,
            requires_banks: Vec::new(),
            fixed_addr: None,
            no_callback: true,
            owner_state: None,
            wcet_tstates: None,
            stack_bytes: None,
            max_iters: None,
            loop_bounds: HashMap::new(),
        }];
        let mut f = make_test_fn(
            "ext_sink",
            2,
            vec![
                LocalSlot { id: 0, name: "off".into(), ty: u8t.clone(), mutable: false },
                LocalSlot { id: 1, name: "vp".into(), ty: u16t.clone(), mutable: false },
            ],
            IrType::Unit,
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal { dst: 0, slot: 0, ty: u8t.clone() },
                    IrInst::ConstInt { dst: 1, ty: u8t.clone(), val: 0x50 },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::LoadLocal { dst: 3, slot: 1, ty: u16t.clone() },
                    IrInst::LoadPtr { dst: 4, addr: 3, ty: u8t.clone(), volatile: false },
                    IrInst::ExternCall { dst: None, extern_fn: 0, args: vec![2, 4] },
                ],
                term: Terminator::Return(None),
            }],
            5,
        );
        assert!(schedule_loads_near_use_with_context(&mut f, &[], &[], &[], &externs));
        let pos_add = f.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::BinOp { dst: 2, .. }))
            .unwrap();
        let pos_load = f.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, IrInst::LoadPtr { dst: 4, .. }))
            .unwrap();
        assert!(
            pos_load < pos_add,
            "in-A arg computation must sink past sibling LoadPtr:\n{:?}",
            f.blocks[0].insts
        );
    }

    #[test]
    fn ch_reset_multi_memset_and_span_coalesces() {
        let src = r#"
struct Ch {
    active: u8,
    ptr: u16,
    base: u16,
    voice_tbl: u16,
    wait: u16,
    gate: u16,
    q: u8,
    vol: u8,
    f1: u8,
    f2: u8,
    f3: u8,
    f4: u8,
    f5: u8,
    f6: u8,
    f7: u8,
    f8: u8,
    ssg_nfreq: u8,
    detune: i16,
    sweep: i16,
    cur_freq: u16,
    cur_blk: u8,
    fm_con: u8,
    fm_tl: [u8; 4],
    rep_sp: u8,
    rep_cnt: [u8; 4],
    lfo: [u8; 12],
}
pub fn ch_reset_test(c: &mut Ch, base: u16, vtbl: u16, off: u16) {
    c.active = if off != 0u16 { 1u8 } else { 0u8 };
    c.base = base;
    c.ptr = base +% off;
    c.voice_tbl = vtbl;
    c.wait = 1u16;
    c.gate = 0u16;
    c.q = 7u8;
    c.vol = 12u8;
    c.f1 = 0u8;
    c.f2 = 0u8;
    c.f3 = 0u8;
    c.f4 = 0u8;
    c.f5 = 0u8;
    c.f6 = 0u8;
    c.f7 = 0u8;
    c.f8 = 0u8;
    c.ssg_nfreq = 12u8;
    c.detune = 0i16;
    c.sweep = 0i16;
    c.cur_freq = 256u16;
    c.cur_blk = 4u8;
    c.fm_con = 4u8;
    let mut i: u8 = 0u8;
    while i < 4u8 {
        c.fm_tl[i] = 0u8;
        c.rep_cnt[i] = 0u8;
        i = i +% 1u8;
    }
    c.rep_sp = 0u8;
}
"#;
        let mut prog = aun_front::compile_str(0, src).unwrap();
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, true);
        aun_ir::verify::verify_program(&prog).expect("ch_reset_test IR verifies");
        let f = &prog.functions[0];
        let memsets: Vec<_> = f.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, IrInst::MemSet { .. })).collect();
        assert!(memsets.iter().any(|i| matches!(i, IrInst::MemSet { len, .. } if *len >= 30)), "blocks={:#?}", f.blocks);
    }

    #[test]
    fn reassociate_base_disp_folds_hoisted_offsets() {
        let src = r#"
pub fn sum_cols(base: u16) -> u8 {
    let p4: u16 = base +% 4u16;
    let p8: u16 = base +% 8u16;
    let mut acc: u8 = 0u8;
    let mut i: u8 = 0u8;
    while i < 4u8 {
        let i16: u16 = i as u16;
        acc = acc +% unsafe { mem_read_u8(base +% i16) };
        acc = acc +% unsafe { mem_read_u8(p4 +% i16) };
        acc = acc +% unsafe { mem_read_u8(p8 +% i16) };
        i = i +% 1u8;
    }
    acc
}
"#;
        let mut prog = aun_front::compile_str(0, src).unwrap();
        aun_ir::opt::optimize_program(&mut prog);
        optimize_z80_program(&mut prog, true);
        aun_ir::verify::verify_program(&prog).expect("reassociated IR verifies");
        let f = &prog.functions[0];
        let fa_offs: Vec<u16> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i {
                IrInst::FieldAddr { byte_offset, .. } if *byte_offset > 0 => Some(*byte_offset),
                _ => None,
            })
            .collect();
        assert!(
            fa_offs.contains(&4) && fa_offs.contains(&8),
            "expected FieldAddr(+4, +8), got {fa_offs:?} in {:?}",
            f.blocks
        );
    }

    #[test]
    fn issue72_phi_copy_coalescing_respects_interference() {
        let u8t = IrType::Int(IntType::U8);
        let slot = |id: u32, name: &str| LocalSlot {
            id,
            name: name.into(),
            ty: u8t.clone(),
            mutable: true,
        };
        let konst = |dst, val| IrInst::ConstInt { dst, ty: u8t.clone(), val };
        let load = |dst, slot| IrInst::LoadLocal { dst, slot, ty: u8t.clone() };
        let store = |slot, val| IrInst::StoreLocal { slot, val, ty: u8t.clone() };
        // bb0 initialises the header slot 0; bb1 copies it to the join slot 1, which bb2
        // copies back, as destructed SSA does around a `continue`. `extra` runs in bb1
        // after the first copy.
        let build = |extra: Vec<IrInst>| {
            let mut body = vec![load(1, 0), store(1, 1)];
            body.extend(extra);
            make_test_fn(
                "f",
                0,
                vec![slot(0, "x"), slot(1, "__phi_9"), slot(2, "out")],
                IrType::Unit,
                vec![
                    BasicBlock { id: 0, insts: vec![konst(0, 1), store(0, 0)], term: Terminator::Goto(1) },
                    BasicBlock { id: 1, insts: body, term: Terminator::Goto(2) },
                    BasicBlock { id: 2, insts: vec![load(2, 1), store(0, 2)], term: Terminator::Goto(3) },
                    BasicBlock { id: 3, insts: vec![load(3, 0), store(2, 3)], term: Terminator::Return(None) },
                ],
                16,
            )
        };

        let mut plain = build(vec![]);
        assert!(coalesce_phi_copies(&mut plain));
        assert!(
            !plain.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
                i,
                IrInst::LoadLocal { slot: 1, .. } | IrInst::StoreLocal { slot: 1, .. }
            )),
            "join slot merged into the header slot: {:?}",
            plain.blocks
        );
        assert!(plain.blocks[1].insts.is_empty() && plain.blocks[2].insts.is_empty());

        // The header slot is overwritten while the join slot still holds the old value.
        let mut written = build(vec![konst(4, 7), store(0, 4)]);
        assert!(!coalesce_phi_copies(&mut written), "{:?}", written.blocks);

        // A value read from the header slot is used after the join slot is overwritten.
        let mut lazy = build(vec![load(5, 0), konst(6, 7), store(1, 6), store(2, 5)]);
        assert!(!coalesce_phi_copies(&mut lazy), "{:?}", lazy.blocks);
    }
}
