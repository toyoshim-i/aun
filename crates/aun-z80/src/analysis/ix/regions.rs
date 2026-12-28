use super::*;

/// Promotes a fixed non-ROM, non-volatile static RAM global base `(global_id, base_offset)`
/// into `IX` (`ld ix, STATIC + base_offset`) when 1-byte accesses within
/// `[base_offset, base_offset + 127]` yield enough ROM-byte savings (from `ld (ix+d), imm`,
/// `ld (ix+d), r`, `ld r, (ix+d)`, `inc/dec (ix+d)`, `set/res/bit k, (ix+d)`, and `(ix+d)`
/// ALU operands) to strictly beat the `push ix; ld ix, nn; pop ix` and `ix_in_reg` callee
/// save/restore overhead (#960, #976, #987).
///
/// Returns `Some((global_id, base_offset, est_byte_savings))`.
/// 2-byte and 4-byte accesses remain on direct 3 B / 16 T `ld hl, (abs)` addressing.
pub(in crate::analysis) fn detect_ix_static_base(
    program: &IrProgram,
    func: &IrFunction,
    ix_in_reg_fns: &[bool],
) -> Option<(u32, u16, usize)> {
    if !can_use_ix_in_fn(program, func)
        || func.blocks.is_empty()
        || !func.fixed_abi_stack_params.is_empty()
    {
        return None;
    }
    let is_size_goal = program.fn_opt_goal(func.id) == OptGoal::Size;

    // Count SSA uses and call sites that pass/clobber `IX` via `ix_in_reg` (each forces
    // `push ix; ...; pop ix` = +4 B when this function holds a static base in `IX`, #987).
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut ix_in_reg_call_sites: usize = 0;
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *use_counts.entry(v).or_default() += 1);
            match inst {
                IrInst::Call { func: cid, .. }
                    if ix_in_reg_fns.get(*cid as usize).copied().unwrap_or(false) =>
                {
                    ix_in_reg_call_sites += 1;
                }
                IrInst::StateDispatch {
                    machine_id, method, ..
                } => {
                    if let Some(mdef) = program.machines.get(*machine_id as usize)
                        && mdef.states.iter().any(|st| {
                            st.methods.get(method).is_some_and(|&mid| {
                                ix_in_reg_fns.get(mid as usize).copied().unwrap_or(false)
                            })
                        })
                    {
                        ix_in_reg_call_sites += 1;
                    }
                }
                _ => {}
            }
        }
        bb.term
            .for_each_use(|v| *use_counts.entry(v).or_default() += 1);
    }

    // Resolve constant `(global_id, byte_offset)` addresses, constants, and 1-byte load origins.
    let mut addr_map: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut load_origin: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut load_non_a_param: HashSet<ValueId> = HashSet::new();
    let mut rmw_origin: HashMap<ValueId, ((u32, u16), ValueId, i32)> = HashMap::new();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::ConstBool { dst, val } => {
                    const_vals.insert(*dst, i64::from(*val));
                }
                // Register-passed 1-byte parameters save 1 B via `ld (ix+d), r` vs
                // `ld a, r; ld (abs), a`; param 0 arrives in `A` in `bb0`, and moves to a GPR
                // in subsequent blocks. RAM-spilled non-param locals still load via `A` (#987).
                IrInst::LoadLocal { dst, slot, ty }
                    if program.type_size(ty) == 1
                        && (*slot as usize) < func.param_count
                        && (*slot != 0 || bb.id != 0) =>
                {
                    load_non_a_param.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global } => {
                    if let Some(g) = program.globals.get(*global as usize)
                        && !g.in_rom
                        && !g.volatile
                        && !g.is_extern
                    {
                        addr_map.insert(*dst, (*global, 0));
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = addr_map.get(base)
                        && let Some(new_off) = off.checked_add(*byte_offset)
                    {
                        addr_map.insert(*dst, (gid, new_off));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(gid, off)) = addr_map.get(base)
                        && let Some(&c) = const_vals.get(index)
                        && c >= 0
                        && let Some(delta) = (c as u16).checked_mul(*elem_size)
                        && let Some(new_off) = off.checked_add(delta)
                    {
                        addr_map.insert(*dst, (gid, new_off));
                    }
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } if program.type_size(ty) == 1 => {
                    if let Some(&loc) = addr_map.get(addr) {
                        load_origin.insert(*dst, loc);
                    }
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if program.type_size(ty) == 1 => {
                    if let Some(&loc) = load_origin.get(lhs)
                        && let Some(&c) = const_vals.get(rhs)
                    {
                        let cv = (c & 0xFF) as u8;
                        let dst_single_use = use_counts.get(dst).copied().unwrap_or(0) == 1;
                        let save: i32 = match (op, mode) {
                            // `inc/dec (ix+d)` (3B) vs `ld hl, abs; inc/dec (hl)` (4B) = +1 B.
                            (IrBinOp::Add | IrBinOp::Sub, ArithMode::Wrapping)
                                if cv == 1 && dst_single_use =>
                            {
                                1
                            }
                            // Under `goal = "size"`, direct-addressed `x -| 1` / `x +| 1`
                            // outlines to `ld hl, abs; call __aun_out_*` (6B), whereas `(ix+d)`
                            // bakes `d` into the opcode (`ld a,(ix+d); sub 1; adc a,0; ld (ix+d),a`
                            // = 10B, un-outlineable): -4 B net penalty (#987).
                            (IrBinOp::Add | IrBinOp::Sub, ArithMode::Saturating)
                                if cv == 1 && is_size_goal =>
                            {
                                -4
                            }
                            // `set/res k, (ix+d)` (4B) vs `ld hl, abs; set/res k, (hl)` (5B).
                            (IrBinOp::BitOr, _) if cv.is_power_of_two() && dst_single_use => 1,
                            (IrBinOp::BitAnd, _) if (!cv).is_power_of_two() && dst_single_use => 1,
                            _ => 0,
                        };
                        if save != 0 {
                            rmw_origin.insert(*dst, (loc, *lhs, save));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Track 1-byte loads already accounted for via a direct RMW store so they are not double-counted.
    let mut rmw_loads: HashSet<ValueId> = HashSet::new();
    let mut credited_loads: HashSet<ValueId> = HashSet::new();

    // Estimate per-(global_id, offset) signed byte delta from `(ix + d)` over direct `(abs)` / `HL`.
    let mut by_global: HashMap<u32, Vec<(u16, i32)>> = HashMap::new();
    for bb in &func.blocks {
        // O(N) intra-block liveness sweep to detect zero-const stores where `A` is under pressure.
        let n_insts = bb.insts.len();
        let mut last_use: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                last_use.insert(v, ii);
            });
        }
        bb.term.for_each_use(|v| {
            last_use.insert(v, n_insts);
        });
        let mut max_live_end: usize = 0;
        // Track contiguous constant stores to adjacent offsets of the same global within a block:
        // `ld hl, abs; ld (hl), c0; inc hl; ld (hl), c1` (8B) ties `ld (ix+d), c0; ld (ix+d+1), c1`
        // (8B), and each additional adjacent store is 3B via HL vs 4B via IX (-1 B, #987).
        let mut last_const_store: Option<(u32, u16, bool)> = None;

        for (ii, inst) in bb.insts.iter().enumerate() {
            let a_live_across = max_live_end > ii;
            match inst {
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } if program.type_size(ty) == 1 => {
                    if let Some(&(gid, off)) = addr_map.get(addr) {
                        let save: i32 = if let Some(&(orig_loc, orig_load, rmw_save)) =
                            rmw_origin.get(val)
                            && orig_loc == (gid, off)
                        {
                            last_const_store = None;
                            if use_counts.get(&orig_load).copied().unwrap_or(0) <= 1 {
                                rmw_loads.insert(orig_load);
                            }
                            rmw_save
                        } else if let Some(&c) = const_vals.get(val) {
                            let adjacent = last_const_store
                                .filter(|&(pg, poff, _)| pg == gid && off.abs_diff(poff) == 1);
                            let s = if let Some((_, _, run_credited)) = adjacent {
                                if run_credited { -1 } else { 0 }
                            } else if (c & 0xFF) != 0 || a_live_across {
                                // Standalone `ld (ix+d), imm` (4B) vs `ld a, imm; ld (abs), a` (5B).
                                1
                            } else {
                                0
                            };
                            let next_run_credited = adjacent.is_some() || s > 0;
                            last_const_store = Some((gid, off, next_run_credited));
                            s
                        } else if load_non_a_param.contains(val) {
                            last_const_store = None;
                            // `ld (ix+d), r` (3B) vs `ld a, r; ld (abs), a` (4B).
                            1
                        } else {
                            last_const_store = None;
                            0
                        };
                        if save != 0 {
                            by_global.entry(gid).or_default().push((off, save));
                        }
                    } else {
                        last_const_store = None;
                    }
                }
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. } => {}
                _ => {
                    last_const_store = None;
                }
            }
            if let Some(d) = inst.dst()
                && !const_vals.contains_key(&d)
                && !addr_map.contains_key(&d)
                && let Some(&end_ii) = last_use.get(&d)
            {
                max_live_end = max_live_end.max(end_ii);
            }
        }
    }

    // Credit non-RMW 1-byte loads used in `(ix+d)`-advantaged positions (at most +1B per load):
    // `bit k, (ix+d)`, 2-operand 8-bit ALU/compare `op (ix+d)`, unsigned `u8 -> u16` cast
    // (`ld l, (ix+d); ld h, 0`), and non-`A` call arguments (`ld e/c/b/d, (ix+d)`).
    let mut credit_load = |v: ValueId, by_global: &mut HashMap<u32, Vec<(u16, i32)>>| -> bool {
        if !rmw_loads.contains(&v)
            && let Some(&(gid, off)) = load_origin.get(&v)
        {
            if credited_loads.insert(v) {
                by_global.entry(gid).or_default().push((off, 1));
            }
            return true;
        }
        false
    };
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::BinOp {
                    op, ty, lhs, rhs, ..
                } if program.type_size(ty) == 1 => {
                    // `bit k, (ix+d)` (4B, preserves A) vs `ld a, (abs); and mask` (5B).
                    if *op == IrBinOp::BitAnd {
                        if let Some(&c) = const_vals.get(rhs)
                            && ((c & 0xFF) as u8).is_power_of_two()
                        {
                            credit_load(*lhs, &mut by_global);
                        } else if let Some(&c) = const_vals.get(lhs)
                            && ((c & 0xFF) as u8).is_power_of_two()
                        {
                            credit_load(*rhs, &mut by_global);
                        }
                    }
                    // 2-operand 1-byte ALU/compare `op (ix+d)` (3B vs 4-5B via `ld hl` / `ld d, a`).
                    // For commutative ops either operand can be `(ix+d)`; for non-commutative
                    // `Sub`/ordered compares the LHS must still load into `A` (`ld a, (ix+d)` 3B
                    // vs `ld a, (abs)` 3B = 0 B saved), so only RHS is credited (#987).
                    if !const_vals.contains_key(lhs) && !const_vals.contains_key(rhs) {
                        if matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                                | IrBinOp::Eq
                                | IrBinOp::Ne
                        ) {
                            if !credit_load(*rhs, &mut by_global) {
                                credit_load(*lhs, &mut by_global);
                            }
                        } else if matches!(
                            op,
                            IrBinOp::Sub | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
                        ) {
                            credit_load(*rhs, &mut by_global);
                        }
                    }
                }
                IrInst::Cast {
                    val,
                    from_ty,
                    to_ty,
                    ..
                } if program.type_size(from_ty) == 1
                    && program.type_size(to_ty) == 2
                    && !is_signed_ty(from_ty)
                    && !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. }) =>
                {
                    // `ld l, (ix+d); ld h, 0` (5B) vs `ld a, (abs); ld l, a; ld h, 0` (6B).
                    credit_load(*val, &mut by_global);
                }
                IrInst::Call { args, .. } => {
                    // Arguments 1+ arrive in E/C/B/D: `ld r, (ix+d)` (3B) vs `ld a, (abs); ld r, a` (4B).
                    for &a in args.iter().skip(1) {
                        credit_load(a, &mut by_global);
                    }
                }
                _ => {}
            }
        }
    }

    // Pick the (global_id, base_offset) window [base, base + 127] with highest net savings.
    // Overhead is 4 B (`ld ix, nn`) + 2 B (`push ix`) + 2 B per return (`pop ix`, capped
    // because the outliner can share epilogues) + 4 B per `ix_in_reg` callee call site.
    let ret_count = func
        .blocks
        .iter()
        .filter(|bb| matches!(bb.term, Terminator::Return(_)))
        .count()
        .clamp(1, 4);
    let min_savings: i32 = (6 + 2 * ret_count + 4 * ix_in_reg_call_sites + 1) as i32;
    let mut best: Option<(u32, u16, usize)> = None;
    let mut gids: Vec<u32> = by_global.keys().copied().collect();
    gids.sort_unstable();
    for gid in gids {
        let entries = &by_global[&gid];
        let mut unique_offs: Vec<u16> = entries.iter().map(|&(o, _)| o).collect();
        unique_offs.sort_unstable();
        unique_offs.dedup();
        for &base in &unique_offs {
            let hi = base.saturating_add(127);
            let total: i32 = entries
                .iter()
                .filter(|&&(o, _)| o >= base && o <= hi)
                .map(|&(_, s)| s)
                .sum();
            if total >= min_savings {
                let total_u = total as usize;
                if best.is_none_or(|(_, _, bs)| total_u > bs) {
                    best = Some((gid, base, total_u));
                }
            }
        }
    }
    best
}

/// Estimates the ROM-byte savings provided by promoting `lslot` to `ix_local_slot`, returning
/// `(est_byte_savings, has_nonzero_field_disp)` so function-wide `ix_static_base` can compete
/// against tiny zero-displacement inner-loop pointers (#976).
pub(in crate::analysis) fn ix_local_slot_byte_savings(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
) -> (usize, bool) {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let speed_goal = program.fn_opt_goal(func.id) == OptGoal::Speed;
    let mut ix_vals: HashMap<ValueId, i32> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if *slot == lslot => {
                    ix_vals.insert(*dst, 0);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } if ix_vals.contains_key(base) => {
                    let disp = ix_vals[base] + *byte_offset as i32;
                    ix_vals.insert(*dst, disp);
                }
                _ => {}
            }
        }
    }
    let mut nonzero_score = 0usize;
    let mut zero_score = 0usize;
    let mut has_nonzero = false;
    for bb in &func.blocks {
        let lp_mult = if speed_goal && in_loop.contains(&bb.id) {
            2
        } else {
            1
        };
        for inst in &bb.insts {
            let addr_opt = match inst {
                IrInst::LoadPtr { addr, .. } | IrInst::StorePtr { addr, .. } => Some(*addr),
                IrInst::MemSet { dst_addr, .. } => Some(*dst_addr),
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } => {
                    if ix_vals.contains_key(dst_addr) {
                        Some(*dst_addr)
                    } else {
                        Some(*src_addr)
                    }
                }
                _ => None,
            };
            if let Some(addr) = addr_opt
                && let Some(&disp) = ix_vals.get(&addr)
            {
                if disp != 0 {
                    has_nonzero = true;
                    nonzero_score += 3 * lp_mult;
                } else {
                    zero_score += lp_mult;
                }
            }
        }
    }
    (nonzero_score + zero_score, has_nonzero)
}

/// Promotes a hot invariant `&STATIC_GLOBAL[.field*][idx]` element pointer to `IX` when `IX`
/// is otherwise unused and all derived field accesses fit `-128..=124`.
/// Returns `(strict_elem, hoist_param_cands)` where `strict_elem` requires `>= 3` accesses
/// (or `>= 2` in loop) and `hoist_param_cands` contains the best relaxed (`>= 1` access)
/// candidate for each distinct `(global, base_offset, elem_size, hoist_param)` key.
pub(in crate::analysis) fn detect_ix_static_elem(
    program: &IrProgram,
    func: &IrFunction,
) -> (Option<IxStaticElem>, Vec<IxStaticElem>) {
    if !can_use_ix_in_fn(program, func) || func.blocks.is_empty() {
        return (None, Vec::new());
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut single_store: Vec<Option<(BlockId, usize, ValueId)>> = vec![None; func.locals.len()];
    let mut load_locs: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); func.locals.len()];
    let mut slot_store_vals: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let mut slot_addr_vals: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                    slot_addr_vals.entry(*slot).or_default().push(*dst);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < store_counts.len() {
                        store_counts[s] += 1;
                        if store_counts[s] == 1 {
                            single_store[s] = Some((bb.id, ii, *val));
                        } else {
                            single_store[s] = None;
                        }
                    }
                    if s >= func.param_count {
                        slot_store_vals.entry(*slot).or_default().push(*val);
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < load_locs.len() {
                        load_locs[s].push((bb.id, ii));
                    }
                }
                _ => {}
            }
        }
    }

    let mut param_alias_slots: HashMap<SlotId, (SlotId, bool)> = HashMap::new();
    for (s, local) in func.locals.iter().enumerate().take(func.param_count) {
        if !addr_escaped[s]
            && store_counts[s] == 0
            && matches!(program.type_size(&local.ty), 1 | 2)
            && !is_signed_ty(&local.ty)
        {
            param_alias_slots.insert(s as SlotId, (s as SlotId, false));
        }
    }

    let mut static_bases: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut static_base_slots: HashMap<SlotId, (u32, u16)> = HashMap::new();
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    let mut param_idx_vals: HashMap<ValueId, (SlotId, bool)> = HashMap::new();

    loop {
        let mut added_slot = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, .. } => {
                        const_ints.insert(*dst);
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
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        if is_plain_2b_cast(program, from_ty, to_ty)
                            && let Some(&b) = static_bases.get(val)
                        {
                            static_bases.insert(*dst, b);
                        }
                        if let Some(&(slot, narrowed)) = param_idx_vals.get(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                        {
                            let from_sz = program.type_size(from_ty);
                            let to_sz = program.type_size(to_ty);
                            if matches!(from_sz, 1 | 2) && to_sz == 2 {
                                param_idx_vals.insert(*dst, (slot, narrowed));
                            } else if from_sz == 2 && to_sz == 1 {
                                param_idx_vals.insert(*dst, (slot, true));
                            }
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&sb) = static_base_slots.get(slot) {
                            static_bases.insert(*dst, sb);
                        }
                        if let Some(&(pslot, narrowed)) = param_alias_slots.get(slot) {
                            param_idx_vals.insert(*dst, (pslot, narrowed));
                        }
                    }
                    _ => {}
                }
            }
        }
        for s in func.param_count..func.locals.len() {
            let slot = s as SlotId;
            if addr_escaped[s]
                || store_counts[s] != 1
                || !matches!(program.type_size(&func.locals[s].ty), 1 | 2)
            {
                continue;
            }
            let Some((s_bb, s_ii, sval)) = single_store[s] else {
                continue;
            };
            let dom_ok = cfg.is_reachable(s_bb)
                && load_locs[s].iter().all(|&(l_bb, l_ii)| {
                    !cfg.is_reachable(l_bb)
                        || (if l_bb == s_bb {
                            s_ii < l_ii
                        } else {
                            cfg.dominates(s_bb, l_bb)
                        })
                });
            if !dom_ok {
                continue;
            }
            if !static_base_slots.contains_key(&slot)
                && program.type_size(&func.locals[s].ty) == 2
                && let Some(&sb) = static_bases.get(&sval)
            {
                static_base_slots.insert(slot, sb);
                added_slot = true;
            }
            if !param_alias_slots.contains_key(&slot)
                && !is_signed_ty(&func.locals[s].ty)
                && let Some(&(pslot, narrowed)) = param_idx_vals.get(&sval)
            {
                param_alias_slots.insert(slot, (pslot, narrowed));
                added_slot = true;
            }
        }
        if !added_slot {
            break;
        }
    }

    #[derive(Clone, Copy)]
    struct SiteInfo {
        dst: ValueId,
        global: u32,
        base_offset: u16,
        elem_size: u16,
        len: u16,
        param_slot: Option<SlotId>,
    }
    let mut sites: Vec<SiteInfo> = Vec::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        for inst in &bb.insts {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } = inst
                && *elem_size >= 1
                && !const_ints.contains(index)
                && static_bases.contains_key(base)
            {
                let (gid, base_off) = static_bases[base];
                let param_slot = param_idx_vals.get(index).and_then(|&(pslot, narrowed)| {
                    let allow = !narrowed
                        || (*len > 0 && *len <= 256)
                        || program.type_size(&func.locals[pslot as usize].ty) == 1;
                    allow.then_some(pslot)
                });
                sites.push(SiteInfo {
                    dst: *dst,
                    global: gid,
                    base_offset: base_off,
                    elem_size: *elem_size,
                    len: *len as u16,
                    param_slot,
                });
            }
        }
    }

    if sites.is_empty() {
        return (None, Vec::new());
    }

    type StaticElemRank = (usize, bool, usize);
    type StaticElemKey = (u32, u16, u16, SlotId);
    let eval_ctx = IxStaticEvalCtx {
        program,
        func,
        cfg: &cfg,
        in_loop: &in_loop,
        slot_store_vals: &slot_store_vals,
        slot_addr_vals: &slot_addr_vals,
    };
    let mut best: Option<(StaticElemRank, IxStaticElem)> = None;
    let mut relaxed_by_key: HashMap<StaticElemKey, (StaticElemRank, IxStaticElem)> = HashMap::new();
    let mut record_relaxed = |rank: (usize, bool, usize), elem: IxStaticElem| {
        if let Some(hp) = elem.hoist_param {
            let key = (elem.global, elem.base_offset, elem.elem_size, hp);
            if relaxed_by_key.get(&key).is_none_or(|(br, _)| rank > *br) {
                relaxed_by_key.insert(key, (rank, elem));
            }
        }
    };
    let mut valid_single_sites: HashSet<ValueId> = HashSet::new();
    let mut by_param_key: HashMap<(u32, u16, SlotId, u16), Vec<SiteInfo>> = HashMap::new();
    for &s in &sites {
        if let Some(pslot) = s.param_slot {
            by_param_key
                .entry((s.global, s.base_offset, pslot, s.elem_size))
                .or_default()
                .push(s);
        }
        let cand = IxStaticCand {
            global: s.global,
            base_offset: s.base_offset,
            elem_size: s.elem_size,
            len: s.len,
            hoist_param: s.param_slot,
            roots: BTreeSet::from([s.dst]),
        };
        if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &cand, true) {
            valid_single_sites.insert(s.dst);
            if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                best = Some((rank, elem.clone()));
            }
            record_relaxed(rank, elem);
        } else if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &cand, false) {
            valid_single_sites.insert(s.dst);
            record_relaxed(rank, elem);
        }
    }

    let make_group_cand = |gid: u32, base_off: u16, pslot: SlotId, esz: u16, group: &[SiteInfo]| {
        let group_len = if group.iter().all(|s| s.len == 0) {
            0
        } else if group.iter().all(|s| s.len > 0) {
            group.iter().map(|s| s.len).max().unwrap_or(1)
        } else {
            u16::MAX
        };
        IxStaticCand {
            global: gid,
            base_offset: base_off,
            elem_size: esz,
            len: group_len,
            hoist_param: Some(pslot),
            roots: group.iter().map(|s| s.dst).collect(),
        }
    };

    for ((gid, base_off, pslot, esz), group) in by_param_key {
        if group.len() < 2 {
            continue;
        }
        let full_cand = make_group_cand(gid, base_off, pslot, esz, &group);
        if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &full_cand, true) {
            if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                best = Some((rank, elem.clone()));
            }
            record_relaxed(rank, elem);
            continue;
        } else if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &full_cand, false) {
            record_relaxed(rank, elem);
            continue;
        }
        let filtered: Vec<SiteInfo> = group
            .into_iter()
            .filter(|s| valid_single_sites.contains(&s.dst))
            .collect();
        if filtered.len() >= 2 {
            let sub_cand = make_group_cand(gid, base_off, pslot, esz, &filtered);
            if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &sub_cand, true) {
                if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                    best = Some((rank, elem.clone()));
                }
                record_relaxed(rank, elem);
            } else if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &sub_cand, false) {
                record_relaxed(rank, elem);
            }
        }
    }

    let finalize = |mut elem: IxStaticElem, allow_hoist_local: bool| -> IxStaticElem {
        if let Some(hp) = elem.hoist_param {
            let allow_narrow = (elem.len > 0 && elem.len <= 256)
                || program.type_size(&func.locals[hp as usize].ty) == 1;
            elem.hoist_param_vals = param_idx_vals
                .iter()
                .filter_map(|(&vid, &(slot, narrowed))| {
                    (slot == hp && (!narrowed || allow_narrow)).then_some(vid)
                })
                .collect();
            elem.hoist_param_dead_in_body = is_hoist_param_dead_in_body(func, hp, &elem.index_vals);
        } else if allow_hoist_local && elem.index_vals.len() == 1 {
            populate_hoist_local(program, func, &addr_escaped, &mut elem);
        }
        elem
    };

    let mut hoist_cands: Vec<((usize, bool, usize), IxStaticElem)> = relaxed_by_key
        .into_values()
        .map(|(rank, elem)| (rank, finalize(elem, false)))
        .collect();
    hoist_cands.sort_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| {
            (a.1.global, a.1.base_offset, a.1.elem_size, a.1.hoist_param).cmp(&(
                b.1.global,
                b.1.base_offset,
                b.1.elem_size,
                b.1.hoist_param,
            ))
        })
    });
    (
        best.map(|(_, elem)| finalize(elem, true)),
        hoist_cands.into_iter().map(|(_, e)| e).collect(),
    )
}

pub(in crate::analysis) fn populate_hoist_local(
    program: &IrProgram,
    func: &IrFunction,
    addr_escaped: &[bool],
    elem: &mut IxStaticElem,
) {
    let Some(&root_dst) = elem.index_vals.iter().next() else {
        return;
    };
    let mut def_loc: Option<(usize, usize, ValueId)> = None;
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr { dst, index, .. } = inst
                && *dst == root_dst
            {
                def_loc = Some((bi, ii, *index));
                break;
            }
        }
        if def_loc.is_some() {
            break;
        }
    }
    let Some((def_bi, def_ii, mut cur_v)) = def_loc else {
        return;
    };
    let def_bb = &func.blocks[def_bi];
    // Walk backward within `def_bb` through unsigned/plain casts to a `LoadLocal(iv_slot)`.
    let mut cast_end_ii = def_ii;
    let iv_slot = loop {
        let mut next: Option<(usize, ValueId)> = None;
        let mut found_slot: Option<(usize, SlotId)> = None;
        for (ii, inst) in def_bb.insts[..cast_end_ii].iter().enumerate().rev() {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if *dst == cur_v
                    && !is_signed_ty(from_ty)
                    && matches!(program.type_size(from_ty), 1 | 2)
                    && program.type_size(to_ty) == 2
                    && !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. }) =>
                {
                    next = Some((ii, *val));
                    break;
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if *dst == cur_v
                        && !addr_escaped.get(*slot as usize).copied().unwrap_or(true)
                        && !is_signed_ty(ty)
                        && matches!(program.type_size(ty), 1 | 2) =>
                {
                    found_slot = Some((ii, *slot));
                    break;
                }
                _ => {}
            }
        }
        if let Some((load_ii, slot)) = found_slot {
            if def_bb.insts[(load_ii + 1)..def_ii]
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            {
                return;
            }
            break slot;
        } else if let Some((cii, prev_v)) = next {
            cast_end_ii = cii;
            cur_v = prev_v;
        } else {
            return;
        }
    };

    let mut vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && *slot == iv_slot
            {
                vals.insert(*dst);
            } else if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && vals.contains(val)
                && !is_signed_ty(from_ty)
                && matches!(program.type_size(from_ty), 1 | 2)
                && program.type_size(to_ty) == 2
                && !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
            {
                vals.insert(*dst);
            }
        }
    }
    elem.hoist_local = Some((iv_slot, def_bb.id));
    elem.hoist_local_inst_idx = Some(def_ii);
    elem.hoist_local_vals = vals;
}

pub(in crate::analysis) fn collect_ise_derived_vals(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    ise: &IxStaticElem,
) -> HashSet<ValueId> {
    let mut vals: HashSet<ValueId> = ise.index_vals.iter().copied().collect();
    for _ in 0..4 {
        let mut added = false;
        for &bi in cfg.rpo_indices() {
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if ise.alias_slots.contains_key(slot) => {
                        added |= vals.insert(*dst);
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if vals.contains(val) && is_plain_2b_cast(program, from_ty, to_ty) => {
                        added |= vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if vals.contains(base) => {
                        added |= vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }
    vals
}

pub(in crate::analysis) fn find_inner_loop_entry(
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    hdr: BlockId,
    inner_bbs: &HashSet<BlockId>,
) -> Option<(usize, Option<BlockId>)> {
    let mut outside_hdr_preds = cfg
        .reachable_preds(hdr)
        .into_iter()
        .filter(|p| !inner_bbs.contains(p));
    let pre_bb_id = outside_hdr_preds.next()?;
    if outside_hdr_preds.next().is_some() {
        return None;
    }
    let non_hdr_outside_pred = inner_bbs.iter().any(|&b| {
        b != hdr
            && cfg
                .reachable_preds(b)
                .into_iter()
                .any(|p| !inner_bbs.contains(&p))
    });
    if non_hdr_outside_pred {
        return None;
    }
    let pre_bb_idx = func.blocks.iter().position(|b| b.id == pre_bb_id)?;
    let skip_bb = match func.blocks[pre_bb_idx].term {
        Terminator::Goto(t) if t == hdr => None,
        Terminator::Branch {
            then_bb, else_bb, ..
        } if then_bb == hdr && !inner_bbs.contains(&else_bb) => Some(else_bb),
        Terminator::Branch {
            then_bb, else_bb, ..
        } if else_bb == hdr && !inner_bbs.contains(&then_bb) => Some(then_bb),
        _ => return None,
    };
    Some((pre_bb_idx, skip_bb))
}

pub(in crate::analysis) fn partition_inner_exits(
    cfg: &aun_ir::cfg::Cfg,
    inner_bbs: &HashSet<BlockId>,
    pre_branch_skip_bb: Option<BlockId>,
) -> (HashSet<BlockId>, HashSet<BlockId>) {
    let mut pure_exit_bbs = HashSet::new();
    let mut mixed_exit_bbs = HashSet::new();
    for &b in inner_bbs {
        for &succ in cfg.succs(b) {
            if !inner_bbs.contains(&succ) {
                let is_pure = pre_branch_skip_bb != Some(succ)
                    && cfg
                        .reachable_preds(succ)
                        .into_iter()
                        .all(|p| inner_bbs.contains(&p));
                if is_pure {
                    pure_exit_bbs.insert(succ);
                } else {
                    mixed_exit_bbs.insert(succ);
                }
            }
        }
    }
    (pure_exit_bbs, mixed_exit_bbs)
}

/// Checks if an inner loop using `lslot` (`ix_local_slot`) can coexist with outer `outer_ise`
/// by bracketing with `push ix`/`pop ix` (and spilling outer IX to scratch when interleaved).
pub(in crate::analysis) fn detect_ix_inner_region_local(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
    outer_ise: &IxStaticElem,
) -> Option<IxInnerRegion> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        if !cfg.is_reachable(func.blocks[bi].id) {
            continue;
        }
        if bb
            .insts
            .iter()
            .any(|inst| matches!(inst, IrInst::AddrLocal { slot, .. } if *slot == lslot))
        {
            return None;
        }
    }

    let ise_vals = collect_ise_derived_vals(program, func, &cfg, outer_ise);

    let mut by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for lp in loops {
        by_header
            .entry(lp.header)
            .or_default()
            .extend(lp.body.iter().copied());
    }

    let mut lslot_vals: HashSet<ValueId> = HashSet::new();
    for _ in 0..4 {
        let mut added = false;
        for &bi in cfg.rpo_indices() {
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == lslot => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if lslot_vals.contains(base) => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if lslot_vals.contains(val) && is_plain_2b_cast(program, from_ty, to_ty) => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::BinOp { dst, lhs, rhs, .. }
                        if lslot_vals.contains(lhs) || lslot_vals.contains(rhs) =>
                    {
                        added |= lslot_vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }

    for (hdr, inner_bbs) in by_header {
        let Some((pre_bb_idx, pre_branch_skip_bb)) =
            find_inner_loop_entry(func, &cfg, hdr, &inner_bbs)
        else {
            continue;
        };

        let mut init_inst_idx = None;
        let mut valid_lslot_scope = true;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) || inner_bbs.contains(&bb.id) {
                continue;
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, .. } if *slot == lslot => {
                        if bi == pre_bb_idx && init_inst_idx.is_none() {
                            init_inst_idx = Some(ii);
                        } else {
                            valid_lslot_scope = false;
                            break;
                        }
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == lslot => {
                        valid_lslot_scope = false;
                        break;
                    }
                    _ if lslot_vals.iter().any(|&v| inst.uses_val(v)) => {
                        valid_lslot_scope = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !valid_lslot_scope {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && lslot_vals.contains(&v)
            {
                valid_lslot_scope = false;
                break;
            }
        }
        let Some(init_ii) = init_inst_idx else {
            continue;
        };
        if !valid_lslot_scope {
            continue;
        }

        // Check whether outer `ise` is accessed inside `pre_bb[init_ii..]` (not supported for
        // non-spilled path; if inside `inner_bbs`, mark `spill_outer_ix = true`).
        let pre_after_touches_outer = func.blocks[pre_bb_idx].insts[init_ii..].iter().any(|inst| {
            inst.dst().is_some_and(|d| ise_vals.contains(&d))
                || ise_vals.iter().any(|&v| inst.uses_val(v))
                || matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                        if outer_ise.alias_slots.contains_key(slot)
                )
        });
        if pre_after_touches_outer {
            continue;
        }

        let spill_outer_ix = func.blocks.iter().any(|bb| {
            inner_bbs.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    inst.dst().is_some_and(|d| ise_vals.contains(&d))
                        || ise_vals.iter().any(|&v| inst.uses_val(v))
                        || matches!(
                            inst,
                            IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                                if outer_ise.alias_slots.contains_key(slot)
                        )
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if ise_vals.contains(&v)
                ))
        });

        let (pure_exit_bbs, mixed_exit_bbs) =
            partition_inner_exits(&cfg, &inner_bbs, pre_branch_skip_bb);
        return Some(IxInnerRegion {
            pre_bb_idx,
            header_id: hdr,
            kind: IxInnerKind::LocalSlot {
                init_inst_idx: init_ii,
            },
            inner_bbs,
            pure_exit_bbs,
            mixed_exit_bbs,
            pre_branch_skip_bb,
            spill_outer_ix,
            use_iy: false,
        });
    }
    None
}

/// Checks if an inner loop using a non-hoisted inner `IxStaticElem` (`inner_ise`) can coexist
/// with an outer param-hoisted `outer_ise` via `push ix` on entry and `pop ix` on exit (spilling
/// outer `IX` to cross-block scratch whenever `outer_ise` pointers/calls are interleaved).
pub(in crate::analysis) fn detect_ix_inner_region_static(
    program: &IrProgram,
    func: &IrFunction,
    inner_ise: &IxStaticElem,
    outer_ise: &IxStaticElem,
) -> Option<IxInnerRegion> {
    if func.blocks.is_empty() || inner_ise.hoist_param.is_some() || outer_ise.hoist_param.is_none()
    {
        return None;
    }
    if inner_ise
        .index_vals
        .iter()
        .any(|v| outer_ise.index_vals.contains(v))
        || inner_ise
            .alias_slots
            .keys()
            .any(|s| outer_ise.alias_slots.contains_key(s))
    {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    let inner_vals = collect_ise_derived_vals(program, func, &cfg, inner_ise);
    let outer_vals = collect_ise_derived_vals(program, func, &cfg, outer_ise);
    if inner_vals.iter().any(|v| outer_vals.contains(v)) {
        return None;
    }

    // Every block defining/using `inner_vals` or accessing `inner_ise.alias_slots` must lie
    // inside the chosen inner loop's blocks.
    let mut required_bbs: HashSet<BlockId> = HashSet::new();
    for bb in &func.blocks {
        if !cfg.is_reachable(bb.id) {
            continue;
        }
        let touches_inner = bb.insts.iter().any(|inst| {
            inst.dst().is_some_and(|d| inner_vals.contains(&d))
                || inner_vals.iter().any(|&v| inst.uses_val(v))
                || matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. }
                        | IrInst::StoreLocal { slot, .. }
                        | IrInst::AddrLocal { slot, .. }
                        if inner_ise.alias_slots.contains_key(slot)
                )
        }) || matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                if inner_vals.contains(&v)
        );
        if touches_inner {
            required_bbs.insert(bb.id);
        }
    }
    if required_bbs.is_empty() {
        return None;
    }

    let mut by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for lp in loops {
        by_header
            .entry(lp.header)
            .or_default()
            .extend(lp.body.iter().copied());
    }

    // Prefer the smallest enclosing loop whose body contains all `required_bbs`.
    let mut cands: Vec<(usize, BlockId, HashSet<BlockId>)> = by_header
        .into_iter()
        .filter(|(_, body)| required_bbs.is_subset(body))
        .map(|(h, body)| (body.len(), h, body))
        .collect();
    cands.sort_by_key(|&(len, h, _)| (len, h));

    for (_, hdr, inner_bbs) in cands {
        let Some((pre_bb_idx, pre_branch_skip_bb)) =
            find_inner_loop_entry(func, &cfg, hdr, &inner_bbs)
        else {
            continue;
        };
        let spill_outer_ix = func.blocks.iter().any(|bb| {
            inner_bbs.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    inst.dst().is_some_and(|d| outer_vals.contains(&d))
                        || outer_vals.iter().any(|&v| inst.uses_val(v))
                        || matches!(
                            inst,
                            IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                                if outer_ise.alias_slots.contains_key(slot)
                        )
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if outer_vals.contains(&v)
                ))
        });
        let (pure_exit_bbs, mixed_exit_bbs) =
            partition_inner_exits(&cfg, &inner_bbs, pre_branch_skip_bb);
        return Some(IxInnerRegion {
            pre_bb_idx,
            header_id: hdr,
            kind: IxInnerKind::StaticElem(inner_ise.clone()),
            inner_bbs,
            pure_exit_bbs,
            mixed_exit_bbs,
            pre_branch_skip_bb,
            spill_outer_ix,
            use_iy: false,
        });
    }
    None
}

/// Detects an outer loop where `lslot` (`ix_local_slot`) steps through `&G[0] + base_offset` by
/// `elem_size` in lockstep with a scalar induction variable `iv_slot` (`0, 1, ...`).
pub(in crate::analysis) fn detect_ix_loop_lockstep(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
) -> Option<IxLoopLockstep> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    let mut addr_escaped = vec![false; func.locals.len()];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut static_addrs: HashMap<ValueId, (u32, u16)> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    static_addrs.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = static_addrs.get(base)
                        && let Some(no) = off.checked_add(*byte_offset)
                    {
                        static_addrs.insert(*dst, (gid, no));
                    }
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if is_plain_2b_cast(program, from_ty, to_ty) => {
                    if let Some(&sa) = static_addrs.get(val) {
                        static_addrs.insert(*dst, sa);
                    }
                }
                _ => {}
            }
        }
    }

    // Helper: trace a stepped `val` in `bb` back to `LoadLocal(slot) + k` before `store_ii`.
    let match_slot_step =
        |bb: &BasicBlock, target_slot: SlotId, store_ii: usize, val: ValueId| -> Option<i64> {
            let mut slot_loads: HashSet<ValueId> = HashSet::new();
            let mut step_vals: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts[..store_ii] {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == target_slot => {
                        slot_loads.insert(*dst);
                    }
                    IrInst::StoreLocal { slot, .. } if *slot == target_slot => {
                        slot_loads.clear();
                        step_vals.clear();
                    }
                    IrInst::Cast {
                        dst,
                        val: cv,
                        from_ty,
                        to_ty,
                    } if !is_signed_ty(from_ty)
                        && matches!(program.type_size(from_ty), 1 | 2)
                        && matches!(program.type_size(to_ty), 1 | 2) =>
                    {
                        if slot_loads.contains(cv) {
                            slot_loads.insert(*dst);
                        }
                        if let Some(&k) = step_vals.get(cv) {
                            step_vals.insert(*dst, k);
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if slot_loads.contains(lhs)
                            && let Some(&k) = const_ints.get(rhs)
                        {
                            step_vals.insert(*dst, k);
                        } else if slot_loads.contains(rhs)
                            && let Some(&k) = const_ints.get(lhs)
                        {
                            step_vals.insert(*dst, k);
                        }
                    }
                    _ => {}
                }
            }
            step_vals.get(&val).copied()
        };

    let mut by_header: HashMap<BlockId, Vec<&aun_ir::cfg::NaturalLoop>> = HashMap::new();
    for lp in loops {
        by_header.entry(lp.header).or_default().push(lp);
    }

    let mut best: Option<(usize, IxLoopLockstep)> = None;
    for (hdr, grp) in by_header {
        if grp.len() != 1 {
            continue;
        }
        let lp = grp[0];
        let mut outside_hdr_preds = cfg
            .reachable_preds(hdr)
            .into_iter()
            .filter(|p| !lp.body.contains(p));
        let Some(pre_id) = outside_hdr_preds.next() else {
            continue;
        };
        if outside_hdr_preds.next().is_some() {
            continue;
        }
        if lp.body.iter().any(|&b| {
            b != hdr
                && cfg
                    .reachable_preds(b)
                    .into_iter()
                    .any(|p| !lp.body.contains(&p))
        }) {
            continue;
        }
        let Some(pre_bi) = func.blocks.iter().position(|b| b.id == pre_id) else {
            continue;
        };
        let pre_entry_ok = match func.blocks[pre_bi].term {
            Terminator::Goto(t) => t == hdr,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                (then_bb == hdr && !lp.body.contains(&else_bb))
                    || (else_bb == hdr && !lp.body.contains(&then_bb))
            }
            _ => false,
        };
        if !pre_entry_ok {
            continue;
        }
        let Some(latch_bi) = func.blocks.iter().position(|b| b.id == lp.latch) else {
            continue;
        };

        // Preheader must initialize `lslot` to `&STATIC_GLOBAL + base_offset`.
        let pre_ptr_val = func.blocks[pre_bi].insts.iter().rev().find_map(|inst| {
            matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == lslot).then(|| match inst {
                IrInst::StoreLocal { val, .. } => *val,
                _ => unreachable!(),
            })
        });
        let Some((global, base_offset)) = pre_ptr_val.and_then(|v| static_addrs.get(&v).copied())
        else {
            continue;
        };

        // Check `lslot` stores across `lp.body`: only in `latch_bi`, exactly once, stepping by `elem_size >= 1`.
        let lslot_clean = lp.body.iter().all(|&bid| {
            bid == lp.latch
                || func.blocks.iter().find(|b| b.id == bid).is_some_and(|b| {
                    !b.insts
                        .iter()
                        .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == lslot))
                })
        });
        if !lslot_clean {
            continue;
        }
        let latch_bb = &func.blocks[latch_bi];
        let lslot_stores: Vec<(usize, ValueId)> = latch_bb
            .insts
            .iter()
            .enumerate()
            .filter_map(|(ii, inst)| match inst {
                IrInst::StoreLocal { slot, val, .. } if *slot == lslot => Some((ii, *val)),
                _ => None,
            })
            .collect();
        if lslot_stores.len() != 1 {
            continue;
        }
        let (lslot_store_ii, lslot_step_v) = lslot_stores[0];
        let Some(step_k) = match_slot_step(latch_bb, lslot, lslot_store_ii, lslot_step_v) else {
            continue;
        };
        let Ok(elem_size) = u16::try_from(step_k) else {
            continue;
        };
        if elem_size == 0 {
            continue;
        }

        // Find a matching `iv_slot` initialized to `0` along `pre_id`'s single-pred chain and
        // stepped by `+1` in `latch_bi`.
        for (s_idx, local) in func.locals.iter().enumerate() {
            let iv_slot = s_idx as SlotId;
            if iv_slot == lslot
                || addr_escaped[s_idx]
                || is_signed_ty(&local.ty)
                || !matches!(program.type_size(&local.ty), 1 | 2)
            {
                continue;
            }
            let pre_iv_zero = {
                let mut found = None;
                let mut cur = pre_id;
                for _ in 0..3 {
                    if let Some(bb) = func.blocks.iter().find(|b| b.id == cur)
                        && let Some(is_zero) = bb.insts.iter().rev().find_map(|inst| {
                            matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                                .then(|| match inst {
                                    IrInst::StoreLocal { val, .. } => {
                                        const_ints.get(val) == Some(&0)
                                    }
                                    _ => unreachable!(),
                                })
                        })
                    {
                        found = Some(is_zero);
                        break;
                    }
                    let preds = cfg.reachable_preds(cur);
                    if preds.len() == 1 {
                        cur = preds[0];
                    } else {
                        break;
                    }
                }
                found
            };
            if pre_iv_zero != Some(true) {
                continue;
            }
            let iv_clean = lp.body.iter().all(|&bid| {
                bid == lp.latch
                    || func.blocks.iter().find(|b| b.id == bid).is_some_and(|b| {
                        !b.insts.iter().any(
                            |i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot),
                        )
                    })
            });
            if !iv_clean {
                continue;
            }
            let iv_stores: Vec<(usize, ValueId)> = latch_bb
                .insts
                .iter()
                .enumerate()
                .filter_map(|(ii, inst)| match inst {
                    IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => Some((ii, *val)),
                    _ => None,
                })
                .collect();
            if iv_stores.len() != 1 {
                continue;
            }
            let (iv_store_ii, iv_step_v) = iv_stores[0];
            if match_slot_step(latch_bb, iv_slot, iv_store_ii, iv_step_v) != Some(1) {
                continue;
            }
            let latch_call_limit_ii = lslot_store_ii.min(iv_store_ii);
            if latch_bb.insts[latch_call_limit_ii..].iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { .. } | IrInst::ExternCall { .. } | IrInst::CallIndirect { .. }
                )
            }) {
                continue;
            }

            let mut iv_vals: HashSet<ValueId> = HashSet::new();
            let mut call_cnt = 0usize;
            for &bi in cfg.rpo_indices() {
                let b = &func.blocks[bi];
                if !lp.body.contains(&b.id) {
                    continue;
                }
                let limit = if b.id == lp.latch {
                    latch_call_limit_ii
                } else {
                    b.insts.len()
                };
                for inst in &b.insts[..limit] {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                            iv_vals.insert(*dst);
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } if iv_vals.contains(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                            && matches!(program.type_size(from_ty), 1 | 2)
                            && matches!(program.type_size(to_ty), 1 | 2) =>
                        {
                            iv_vals.insert(*dst);
                        }
                        IrInst::Call { .. } => call_cnt += 1,
                        _ => {}
                    }
                }
            }
            let loop_bbs: HashSet<BlockId> = lp.body.iter().copied().collect();
            if best.as_ref().is_none_or(|(bc, _)| call_cnt > *bc) {
                best = Some((
                    call_cnt,
                    IxLoopLockstep {
                        global,
                        base_offset,
                        elem_size,
                        iv_slot,
                        iv_vals,
                        loop_bbs,
                        latch_bb: lp.latch,
                        latch_call_limit_ii,
                    },
                ));
            }
        }
    }
    best.map(|(_, ls)| ls)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::analysis) fn call_site_matches_callee_ix(
    caller: &IrFunction,
    caller_fa: &FnAnalysis,
    caller_cfg: Option<&aun_ir::cfg::Cfg>,
    bb_idx: usize,
    bb_id: BlockId,
    inst_idx: usize,
    args: &[ValueId],
    callee_ise: &IxStaticElem,
    callee_hp: SlotId,
) -> bool {
    let Some(&arg_v) = args.get(callee_hp as usize) else {
        return false;
    };
    if let Some(ref reg) = caller_fa.ix_inner_region
        && !reg.use_iy
        && let IxInnerKind::LocalSlot { init_inst_idx } = reg.kind
        && reg.pre_bb_idx == bb_idx
        && inst_idx >= init_inst_idx
    {
        return false;
    }
    // Inside `inner_bbs`, allow fast calls only when outer IX is spilled to scratch
    // (and note `Analyze` sets `spill_outer_ix = true` whenever any call inside `inner_bbs` matches!).
    if let Some(c_ise) = caller_fa.ix_static_elem.as_ref()
        && c_ise.global == callee_ise.global
        && c_ise.base_offset == callee_ise.base_offset
        && c_ise.elem_size == callee_ise.elem_size
    {
        if c_ise.hoist_param.is_some() && c_ise.hoist_param_vals.contains(&arg_v) {
            return true;
        }
        if let (Some((iv_slot, def_bb)), Some(def_ii), Some(cfg)) =
            (c_ise.hoist_local, c_ise.hoist_local_inst_idx, caller_cfg)
            && c_ise.hoist_local_vals.contains(&arg_v)
            && cfg.dominates(def_bb, bb_id)
            && (bb_id != def_bb || inst_idx > def_ii)
        {
            let clobbers = |i: &IrInst| {
                matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot || caller_fa.is_ix_local_slot(*slot))
                    || matches!(i, IrInst::IndexAddr { dst, .. } if c_ise.index_vals.contains(dst))
            };
            if bb_id == def_bb {
                if !caller.blocks[bb_idx].insts[(def_ii + 1)..inst_idx]
                    .iter()
                    .any(clobbers)
                {
                    return true;
                }
            } else if let Some(def_bi) = caller.blocks.iter().position(|b| b.id == def_bb)
                && !caller.blocks[def_bi].insts[(def_ii + 1)..]
                    .iter()
                    .any(clobbers)
                && !caller.blocks[bb_idx].insts[..inst_idx].iter().any(clobbers)
            {
                let mut visited: HashSet<BlockId> = HashSet::new();
                let mut stack: Vec<BlockId> = Vec::new();
                for p in cfg.reachable_preds(bb_id) {
                    if p != def_bb && visited.insert(p) {
                        stack.push(p);
                    }
                }
                let mut ok = true;
                while let Some(cur) = stack.pop() {
                    if let Some(c_bb) = caller.blocks.iter().find(|b| b.id == cur)
                        && c_bb.insts.iter().any(clobbers)
                    {
                        ok = false;
                        break;
                    }
                    for p in cfg.reachable_preds(cur) {
                        if p != def_bb && visited.insert(p) {
                            stack.push(p);
                        }
                    }
                }
                if ok {
                    return true;
                }
            }
        }
    }
    if let Some(ref ls) = caller_fa.ix_loop_lockstep
        && ls.global == callee_ise.global
        && ls.base_offset == callee_ise.base_offset
        && ls.elem_size == callee_ise.elem_size
        && ls.loop_bbs.contains(&bb_id)
        && (bb_id != ls.latch_bb || inst_idx < ls.latch_call_limit_ii)
        && ls.iv_vals.contains(&arg_v)
    {
        return true;
    }
    false
}

pub(in crate::analysis) fn is_hoist_param_dead_in_body(
    func: &IrFunction,
    hp: SlotId,
    index_vals: &BTreeSet<ValueId>,
) -> bool {
    static EMPTY_FAST: std::sync::LazyLock<HashSet<(usize, usize)>> =
        std::sync::LazyLock::new(HashSet::new);
    is_hoist_param_dead_in_body_with_calls(func, hp, index_vals, 0, &EMPTY_FAST, &[])
}

pub(in crate::analysis) fn is_hoist_param_dead_in_body_with_calls(
    func: &IrFunction,
    hp: SlotId,
    index_vals: &BTreeSet<ValueId>,
    caller_len: u16,
    fast_calls: &HashSet<(usize, usize)>,
    fns: &[FnAnalysis],
) -> bool {
    let mut load_vals: Vec<ValueId> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } if *slot == hp => return false,
                IrInst::LoadLocal { dst, slot, .. } if *slot == hp => {
                    load_vals.push(*dst);
                }
                _ => {}
            }
        }
    }
    if load_vals.is_empty() {
        return true;
    }
    let is_dead_call = |bi: usize, ii: usize, cid: u32, args: &[ValueId], v: ValueId| -> bool {
        if !fast_calls.contains(&(bi, ii)) {
            return false;
        }
        let Some(c_fa) = fns.get(cid as usize) else {
            return false;
        };
        let Some(c_ise) = c_fa.ix_static_elem.as_ref() else {
            return false;
        };
        if !c_fa.has_ix_static_fast_entry
            || !c_ise.hoist_param_dead_in_body
            || !(c_ise.len == 0 || caller_len > 0)
        {
            return false;
        }
        let Some(k_hp) = c_ise.hoist_param else {
            return false;
        };
        args.get(k_hp as usize) == Some(&v)
            && args
                .iter()
                .enumerate()
                .all(|(j, &av)| j == k_hp as usize || av != v)
    };
    let is_dead_direct_use = |bi: usize, ii: usize, inst: &IrInst, v: ValueId| -> bool {
        match inst {
            IrInst::IndexAddr { dst, index, .. } if index_vals.contains(dst) && *index == v => true,
            IrInst::Call {
                func: cid, args, ..
            } => is_dead_call(bi, ii, *cid, args, v),
            _ => false,
        }
    };
    let only_used_by_promoted_or_dead_call = |v: ValueId| -> bool {
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if !inst.uses_val(v) {
                    continue;
                }
                match inst {
                    IrInst::Cast { dst, val, .. } if *val == v => {
                        for (bi2, bb2) in func.blocks.iter().enumerate() {
                            for (ii2, inst2) in bb2.insts.iter().enumerate() {
                                if inst2.uses_val(*dst)
                                    && !is_dead_direct_use(bi2, ii2, inst2, *dst)
                                {
                                    return false;
                                }
                            }
                            if matches!(
                                bb2.term,
                                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. }
                                    if tv == *dst
                            ) {
                                return false;
                            }
                        }
                    }
                    _ if is_dead_direct_use(bi, ii, inst, v) => {}
                    _ => return false,
                }
            }
            if matches!(
                bb.term,
                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == v
            ) {
                return false;
            }
        }
        true
    };
    load_vals
        .into_iter()
        .all(only_used_by_promoted_or_dead_call)
}
