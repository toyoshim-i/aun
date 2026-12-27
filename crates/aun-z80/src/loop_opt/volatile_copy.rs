//! Recognize a rotated, guarded byte-copy loop. Keep volatile semantics
//! separate from MemCopy, which can reorder or elide accesses.
use aun_ir::*;
use std::collections::HashSet;

pub struct VolatileCopy {
    pub body: BlockId,
    pub guard: BlockId,
    pub exit: BlockId,
    pub src: SlotId,
    pub dst: SlotId,
    pub count: SlotId,
    /// Present when the loop has a compile-time constant trip count (`1..=65535`, #743).
    pub const_count: Option<u16>,
    /// True when either the load or store in the loop is `volatile` (#743/#422).
    pub is_volatile: bool,
    /// Present when the loop uses an ascending `0..count` counter slot that
    /// becomes dead once lowered to `ldir` (#678).
    pub ascending_counter: Option<SlotId>,
}

/// Match only a single read/write pair and unit-stride pointer updates.
/// The entry test remains in place, so a selected transfer is nonempty.
pub fn volatile_copies(f: &IrFunction) -> Vec<VolatileCopy> {
    let cfg = cfg::Cfg::build(f);
    let escaped = f.escaped_locals();
    f.blocks
        .iter()
        .filter_map(|bb| recognize(f, bb, &cfg, &escaped))
        .collect()
}

fn recognize(
    f: &IrFunction,
    bb: &BasicBlock,
    cfg: &cfg::Cfg,
    escaped: &[bool],
) -> Option<VolatileCopy> {
    if cfg.entry_block() == Some(bb.id) {
        return None;
    }
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb: exit,
    } = bb.term
    else {
        return None;
    };
    if then_bb != bb.id || exit == bb.id {
        return None;
    }
    let mut preds = cfg.preds(bb.id).iter().filter(|&&id| id != bb.id);
    let guard_id = *preds.next()?;
    let guard = f.blocks.iter().find(|b| b.id == guard_id)?;
    if preds.next().is_some() {
        return None;
    }
    let check = match guard.term {
        Terminator::Branch {
            cond: check,
            then_bb: yes,
            else_bb: no,
        } if yes == bb.id && no == exit => Some(check),
        Terminator::Goto(yes) if yes == bb.id => None,
        _ => return None,
    };
    let (src, dst, src_is_cursor, dst_is_cursor, counter, count, const_count, is_ascending) =
        if let Some((src, dst, sc, dc, counter, count, const_count, asc)) =
            match_body(f, bb, guard, cond, check, cfg)
        {
            (src, dst, sc, dc, counter, count, const_count, asc)
        } else if let Some(chk) = check
            && let Some((src, dst, counter, count)) =
                match_indexed_body(f, bb, guard, cond, chk, cfg)
        {
            (src, dst, false, false, counter, count, None, true)
        } else {
            return None;
        };
    let is_cursor = src_is_cursor || dst_is_cursor;
    if src == counter
        || dst == counter
        || (is_cursor && (src == dst || (const_count.is_none() && (count == src || count == dst))))
        || [src, dst, counter, count]
            .iter()
            .any(|&s| escaped[s as usize])
    {
        return None;
    }
    // Replacing the loop must not change any observable final local
    // or remove an SSA definition used on an outgoing edge.
    // A cursor or counter slot that is coalesced with an outer-loop variable
    // is still safe to replace as long as it is dead on entry to `exit` (#680).
    let mut mutated: Vec<SlotId> = Vec::with_capacity(3);
    if src_is_cursor {
        mutated.push(src);
    }
    if dst_is_cursor {
        mutated.push(dst);
    }
    mutated.push(counter);
    if mutated
        .iter()
        .any(|&s| is_slot_live_at_block_entry(f, cfg, exit, s))
    {
        return None;
    }
    let defs: HashSet<_> = bb.insts.iter().filter_map(IrInst::dst).collect();
    for b in f.blocks.iter().filter(|b| b.id != bb.id) {
        for i in &b.insts {
            let mut external = false;
            i.for_each_use(|v| external |= defs.contains(&v));
            if external {
                return None;
            }
        }
        if matches!(b.term, Terminator::Return(Some(v)) | Terminator::Branch{cond:v,..} if defs.contains(&v))
        {
            return None;
        }
    }
    let is_volatile = bb.insts.iter().any(|i| {
        matches!(
            i,
            IrInst::LoadPtr { volatile: true, .. } | IrInst::StorePtr { volatile: true, .. }
        )
    });
    Some(VolatileCopy {
        body: bb.id,
        guard: guard.id,
        exit,
        src,
        dst,
        count,
        const_count,
        is_volatile,
        ascending_counter: (is_ascending || counter != count).then_some(counter),
    })
}

/// Returns `true` if `target` can be read on any CFG path starting at `start`
/// before being overwritten by a `StoreLocal` to `target`.
fn is_slot_live_at_block_entry(
    f: &IrFunction,
    cfg: &cfg::Cfg,
    start: BlockId,
    target: SlotId,
) -> bool {
    let mut visited = HashSet::new();
    let mut worklist = vec![start];
    visited.insert(start);
    while let Some(bid) = worklist.pop() {
        let Some(bb) = f.blocks.iter().find(|b| b.id == bid) else {
            continue;
        };
        let mut killed = false;
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } if *slot == target => return true,
                IrInst::StoreLocal { slot, .. } if *slot == target => {
                    killed = true;
                    break;
                }
                _ => {}
            }
        }
        if !killed {
            for &succ in cfg.succs(bid) {
                if visited.insert(succ) {
                    worklist.push(succ);
                }
            }
        }
    }
    false
}

#[allow(clippy::type_complexity)]
fn match_body(
    f: &IrFunction,
    bb: &BasicBlock,
    guard: &BasicBlock,
    cond: ValueId,
    check: Option<ValueId>,
    cfg: &cfg::Cfg,
) -> Option<(
    SlotId,
    SlotId,
    bool,
    bool,
    SlotId,
    SlotId,
    Option<u16>,
    bool,
)> {
    use IrInst::*;
    let const_val_of = |v: ValueId| -> Option<i64> {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find_map(|i| match i {
                ConstInt { dst, val, .. } if *dst == v => Some(*val),
                _ => None,
            })
    };
    let constant = |v, n| const_val_of(v) == Some(n);
    let mut load_ptr: Option<(usize, ValueId, ValueId)> = None;
    let mut store_ptr: Option<(usize, ValueId, ValueId)> = None;
    let mut store_locals: Vec<(usize, SlotId, ValueId)> = Vec::new();
    let mut def_map: std::collections::HashMap<ValueId, (usize, &IrInst)> =
        std::collections::HashMap::with_capacity(bb.insts.len());

    for (idx, inst) in bb.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_map.insert(d, (idx, inst));
        }
        match inst {
            ConstInt { .. }
            | LoadLocal { .. }
            | Cast { .. }
            | BinOp { .. }
            | IndexAddr { elem_size: 1, .. }
            | FieldAddr { byte_offset: 1, .. } => {}
            LoadPtr {
                dst,
                addr,
                ty: IrType::Int(IntType::U8),
                ..
            } => {
                if load_ptr.is_some() {
                    return None;
                }
                load_ptr = Some((idx, *dst, *addr));
            }
            StorePtr {
                addr,
                val,
                ty: IrType::Int(IntType::U8),
                ..
            } => {
                if store_ptr.is_some() {
                    return None;
                }
                store_ptr = Some((idx, *addr, *val));
            }
            StoreLocal { slot, val, .. } => {
                store_locals.push((idx, *slot, *val));
            }
            _ => return None,
        }
    }

    let (ld_idx, byte, s_addr) = load_ptr?;
    let (st_idx, d_addr, st_val) = store_ptr?;
    if ld_idx >= st_idx || st_val != byte || !(2..=3).contains(&store_locals.len()) {
        return None;
    }

    let direct_slot = |addr_v: ValueId| -> Option<(usize, SlotId)> {
        let &(i, inst) = def_map.get(&addr_v)?;
        match *inst {
            LoadLocal { slot, .. } => Some((i, slot)),
            _ => None,
        }
    };
    let s_direct = direct_slot(s_addr);
    let d_direct = direct_slot(d_addr);
    if s_direct.is_none() && d_direct.is_none() {
        return None;
    }
    if let (Some((_, s)), Some((_, d))) = (s_direct, d_direct)
        && s == d
    {
        return None;
    }

    let is_unit_step_ptr = |val: ValueId, target_slot: SlotId, st_i: usize| -> bool {
        let Some(&(vi, inst)) = def_map.get(&val) else {
            return false;
        };
        if vi >= st_i {
            return false;
        }
        let base = match *inst {
            BinOp {
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping | ArithMode::Checked,
                ty: IrType::Int(IntType::U16) | IrType::Ref { .. } | IrType::VolatileRef { .. },
                lhs,
                rhs,
                ..
            } => {
                if constant(rhs, 1) {
                    lhs
                } else if constant(lhs, 1) {
                    rhs
                } else {
                    return false;
                }
            }
            IndexAddr {
                base,
                index,
                elem_size: 1,
                ..
            } if constant(index, 1) => base,
            FieldAddr {
                base,
                byte_offset: 1,
                ..
            } => base,
            _ => return false,
        };
        def_map.get(&base).is_some_and(|&(bi, binst)| {
            bi < st_i && matches!(binst, LoadLocal { slot, .. } if *slot == target_slot)
        })
    };

    let mut src_updated = false;
    let mut dst_updated = false;
    let mut counter_store: Option<(usize, SlotId, ValueId)> = None;
    for &(si, slot, val) in &store_locals {
        if let Some((s_ld_idx, src)) = s_direct
            && slot == src
            && !src_updated
        {
            if si <= s_ld_idx || !is_unit_step_ptr(val, src, si) {
                return None;
            }
            src_updated = true;
        } else if let Some((d_ld_idx, dst)) = d_direct
            && slot == dst
            && !dst_updated
        {
            if si <= d_ld_idx || !is_unit_step_ptr(val, dst, si) {
                return None;
            }
            dst_updated = true;
        } else if counter_store.is_none() {
            counter_store = Some((si, slot, val));
        } else {
            return None;
        }
    }
    if s_direct.is_some() != src_updated || d_direct.is_some() != dst_updated {
        return None;
    }
    let (counter_st_idx, counter, next) = counter_store?;
    let &(next_idx, next_inst) = def_map.get(&next)?;
    if next_idx >= counter_st_idx {
        return None;
    }
    let BinOp {
        op,
        mode: ArithMode::Wrapping,
        ty: IrType::Int(IntType::U8 | IntType::U16),
        lhs: inc_l,
        rhs: inc_r,
        ..
    } = *next_inst
    else {
        return None;
    };
    if !constant(inc_r, 1)
        || !def_map.get(&inc_l).is_some_and(|&(ci, cinst)| {
            ci < counter_st_idx && matches!(cinst, LoadLocal { slot, .. } if *slot == counter)
        })
    {
        return None;
    }

    // Resolve any indexed side (`base +% (counter as u16)` or `base +% counter`, #832).
    let match_indexed_side = |addr_v: ValueId| -> Option<SlotId> {
        if op != IrBinOp::Add {
            return None;
        }
        let (_, inst) = *def_map.get(&addr_v)?;
        let BinOp {
            op: IrBinOp::Add,
            ty: IrType::Int(IntType::U16),
            lhs,
            rhs,
            ..
        } = *inst
        else {
            return None;
        };
        let is_cnt = |v: ValueId| -> bool {
            let Some(&(vi, i)) = def_map.get(&v) else {
                return false;
            };
            if vi >= counter_st_idx {
                return false;
            }
            match i {
                LoadLocal {
                    slot,
                    ty: IrType::Int(IntType::U16),
                    ..
                } => *slot == counter,
                Cast {
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                    ..
                } => def_map.get(val).is_some_and(|&(ci, cinst)| {
                    ci < counter_st_idx
                        && matches!(cinst, LoadLocal { slot, .. } if *slot == counter)
                }),
                _ => false,
            }
        };
        let base_v = if is_cnt(rhs) {
            lhs
        } else if is_cnt(lhs) {
            rhs
        } else {
            return None;
        };
        let (_, base_inst) = *def_map.get(&base_v)?;
        match *base_inst {
            LoadLocal {
                slot,
                ty: IrType::Int(IntType::U16),
                ..
            } if slot != counter => Some(slot),
            _ => None,
        }
    };
    let src = match s_direct {
        Some((_, s)) => s,
        None => match_indexed_side(s_addr)?,
    };
    let dst = match d_direct {
        Some((_, d)) => d,
        None => match_indexed_side(d_addr)?,
    };
    if src == dst {
        return None;
    }

    let is_zero_val = |v: ValueId| constant(v, 0);
    let &(_, cond_inst) = def_map.get(&cond)?;
    let BinOp {
        op: body_op,
        lhs: body_l,
        rhs: body_r,
        ..
    } = *cond_inst
    else {
        return None;
    };
    let body_l_is_counter = body_l == next
        || def_map.get(&body_l).is_some_and(|&(i, inst)| {
            i > counter_st_idx && matches!(inst, LoadLocal { slot, .. } if *slot == counter)
        });
    if !body_l_is_counter {
        return None;
    }

    let find_init = |search_end: usize| -> Option<ValueId> {
        if let Some(StoreLocal { val, .. }) = guard.insts[..search_end]
            .iter()
            .rev()
            .find(|i| matches!(i, StoreLocal { slot, .. } if *slot == counter))
        {
            Some(*val)
        } else {
            if cfg.entry_block() == Some(guard.id) {
                return None;
            }
            let [pre] = cfg.preds(guard.id) else {
                return None;
            };
            let pre = f.blocks.iter().find(|b| b.id == *pre)?;
            let StoreLocal { val, .. } = pre
                .insts
                .iter()
                .rev()
                .find(|i| matches!(i, StoreLocal { slot, .. } if *slot == counter))?
            else {
                return None;
            };
            Some(*val)
        }
    };

    let (count, const_count) = if let Some(check) = check {
        let guard_cmp_idx = guard.insts.iter().rposition(|i| i.dst() == Some(check))?;
        let BinOp {
            op: cmp,
            lhs: g_l,
            rhs: g_r,
            ..
        } = guard.insts[guard_cmp_idx]
        else {
            return None;
        };
        let start_load_idx = guard.insts[..guard_cmp_idx].iter().rposition(|i| {
            matches!(
                i,
                LoadLocal { dst, slot, .. } if *dst == g_l && *slot == counter
            )
        });
        let bound_inst = guard.insts[..guard_cmp_idx]
            .iter()
            .rev()
            .find(|i| i.dst() == Some(g_r))?;
        let init = find_init(start_load_idx.unwrap_or(guard_cmp_idx))?;

        let count = match (op, cmp, bound_inst) {
            (IrBinOp::Sub, IrBinOp::Ne, ConstInt { val: 0, .. })
                if start_load_idx.is_some() || g_l == init =>
            {
                if body_op != IrBinOp::Ne || !constant(body_r, 0) {
                    return None;
                }
                if start_load_idx.is_some() {
                    counter
                } else if let Some(LoadLocal { slot: w_slot, .. }) = guard.insts[..guard_cmp_idx]
                    .iter()
                    .rev()
                    .find(|i| i.dst() == Some(g_l))
                    && *w_slot != counter
                {
                    *w_slot
                } else {
                    counter
                }
            }
            (IrBinOp::Add, IrBinOp::Lt, LoadLocal { slot: count, .. })
                if *count != counter && (start_load_idx.is_some() || is_zero_val(g_l)) =>
            {
                if !is_zero_val(init) || body_op != IrBinOp::Lt {
                    return None;
                }
                if !def_map.get(&body_r).is_some_and(
                    |&(_, inst)| matches!(inst, LoadLocal { slot, .. } if *slot == *count),
                ) {
                    return None;
                }
                *count
            }
            (IrBinOp::Add, IrBinOp::Ne, ConstInt { val: 0, .. }) if is_zero_val(init) => {
                let LoadLocal { slot: count, .. } = *guard.insts[..guard_cmp_idx]
                    .iter()
                    .rev()
                    .find(|i| i.dst() == Some(g_l))?
                else {
                    return None;
                };
                if count == counter || body_op != IrBinOp::Lt {
                    return None;
                }
                if !def_map.get(&body_r).is_some_and(
                    |&(_, inst)| matches!(inst, LoadLocal { slot, .. } if *slot == count),
                ) {
                    return None;
                }
                count
            }
            _ => return None,
        };
        let cc = if op == IrBinOp::Sub {
            match const_val_of(init) {
                Some(k) if (1..=65535).contains(&k) => Some(k as u16),
                Some(0) if f.locals[counter as usize].ty == IrType::Int(IntType::U8) => Some(256),
                _ => None,
            }
        } else {
            None
        };
        (count, cc)
    } else {
        // Unconditional entry (`Terminator::Goto(bb.id)`): constant trip count (e.g. `0..8`)
        // or proven-nonzero runtime count (#743).
        let init = find_init(guard.insts.len())?;
        match op {
            IrBinOp::Sub if body_op == IrBinOp::Ne && constant(body_r, 0) => {
                if let Some(k) = const_val_of(init)
                    && (1..=65535).contains(&k)
                {
                    (counter, Some(k as u16))
                } else if const_val_of(init) == Some(0)
                    && f.locals[counter as usize].ty == IrType::Int(IntType::U8)
                {
                    // #832: Narrowed `0u16..256u16` countdown wraps `0u8 -> 255 -> ... -> 0` (256 trips).
                    (counter, Some(256))
                } else {
                    (counter, None)
                }
            }
            IrBinOp::Add if is_zero_val(init) && body_op == IrBinOp::Lt => {
                if let Some(k) = const_val_of(body_r)
                    && (1..=65535).contains(&k)
                {
                    (counter, Some(k as u16))
                } else if let Some(&(_, LoadLocal { slot: count, .. })) = def_map.get(&body_r)
                    && *count != counter
                {
                    (*count, None)
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    };
    Some((
        src,
        dst,
        src_updated,
        dst_updated,
        counter,
        count,
        const_count,
        op == IrBinOp::Add,
    ))
}

/// Recognizes the indexed volatile-copy form (#678):
/// `for i in 0..w { mem_write_u8_volatile(dst +% (i as u16), mem_read_u8_volatile(src +% (i as u16))); }`
/// (with either `u8` or `u16` induction variable `i`).
fn match_indexed_body(
    f: &IrFunction,
    bb: &BasicBlock,
    guard: &BasicBlock,
    cond: ValueId,
    check: ValueId,
    cfg: &cfg::Cfg,
) -> Option<(SlotId, SlotId, SlotId, SlotId)> {
    use IrInst::*;
    let is_const = |v: ValueId, n: i64| {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, ConstInt { dst, val, .. } if *dst == v && *val == n))
    };

    let mut load_ptr: Option<(usize, ValueId, ValueId)> = None;
    let mut store_ptr: Option<(usize, ValueId, ValueId)> = None;
    let mut store_local: Option<(usize, SlotId, ValueId)> = None;
    let mut def_map: std::collections::HashMap<ValueId, (usize, &IrInst)> =
        std::collections::HashMap::with_capacity(bb.insts.len());

    for (idx, inst) in bb.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_map.insert(d, (idx, inst));
        }
        match inst {
            ConstInt { .. } | LoadLocal { .. } | Cast { .. } | BinOp { .. } => {}
            LoadPtr {
                dst,
                addr,
                ty: IrType::Int(IntType::U8),
                ..
            } => {
                if load_ptr.is_some() {
                    return None;
                }
                load_ptr = Some((idx, *dst, *addr));
            }
            StorePtr {
                addr,
                val,
                ty: IrType::Int(IntType::U8),
                ..
            } => {
                if store_ptr.is_some() {
                    return None;
                }
                store_ptr = Some((idx, *addr, *val));
            }
            StoreLocal {
                slot,
                val,
                ty: IrType::Int(IntType::U8 | IntType::U16),
            } => {
                if store_local.is_some() {
                    return None;
                }
                store_local = Some((idx, *slot, *val));
            }
            _ => return None,
        }
    }

    let (ld_idx, byte, s_addr) = load_ptr?;
    let (st_idx, d_addr, st_val) = store_ptr?;
    let (counter_st_idx, counter, next) = store_local?;
    if ld_idx >= st_idx || st_val != byte {
        return None;
    }

    // Verify `next = LoadLocal(counter) +% 1` before `StoreLocal(counter, next)`.
    let (next_idx, next_inst) = *def_map.get(&next)?;
    if next_idx >= counter_st_idx {
        return None;
    }
    let BinOp {
        op: IrBinOp::Add,
        mode: ArithMode::Wrapping,
        lhs: inc_l,
        rhs: inc_r,
        ..
    } = *next_inst
    else {
        return None;
    };
    let cur_val = if is_const(inc_r, 1) {
        inc_l
    } else if is_const(inc_l, 1) {
        inc_r
    } else {
        return None;
    };
    let (cur_idx, cur_inst) = *def_map.get(&cur_val)?;
    if cur_idx >= counter_st_idx || !matches!(cur_inst, LoadLocal { slot, .. } if *slot == counter)
    {
        return None;
    }

    // Verify loop-back condition `counter < count`.
    let (_, cond_inst) = *def_map.get(&cond)?;
    let BinOp {
        op: IrBinOp::Lt,
        lhs: cmp_l,
        rhs: cmp_r,
        ..
    } = *cond_inst
    else {
        return None;
    };
    let cmp_l_ok = cmp_l == next
        || def_map.get(&cmp_l).is_some_and(|&(i, inst)| {
            i > counter_st_idx && matches!(inst, LoadLocal { slot, .. } if *slot == counter)
        });
    if !cmp_l_ok {
        return None;
    }
    let (_, r_inst) = *def_map.get(&cmp_r)?;
    let LoadLocal { slot: count, .. } = *r_inst else {
        return None;
    };
    if count == counter {
        return None;
    }

    // Verify guard: `counter` initialized to 0 and guard checks `0 < count` or `count != 0`.
    let guard_cmp_idx = guard.insts.iter().rposition(|i| i.dst() == Some(check))?;
    let BinOp {
        op: g_cmp,
        lhs: g_l,
        rhs: g_r,
        ..
    } = guard.insts[guard_cmp_idx]
    else {
        return None;
    };
    let start_load_idx = guard.insts[..guard_cmp_idx]
        .iter()
        .rposition(|i| matches!(i, LoadLocal { dst, slot, .. } if *dst == g_l && *slot == counter));
    let init_search_end = start_load_idx.unwrap_or(guard_cmp_idx);
    let init = if let Some(StoreLocal { val, .. }) = guard.insts[..init_search_end]
        .iter()
        .rev()
        .find(|i| matches!(i, StoreLocal { slot, .. } if *slot == counter))
    {
        *val
    } else {
        if cfg.entry_block() == Some(guard.id) {
            return None;
        }
        let [pre] = cfg.preds(guard.id) else {
            return None;
        };
        let pre = f.blocks.iter().find(|b| b.id == *pre)?;
        let StoreLocal { val, .. } = pre
            .insts
            .iter()
            .rev()
            .find(|i| matches!(i, StoreLocal { slot, .. } if *slot == counter))?
        else {
            return None;
        };
        *val
    };
    if !is_const(init, 0) {
        return None;
    }
    let guard_ok = match g_cmp {
        IrBinOp::Lt => {
            (start_load_idx.is_some() || is_const(g_l, 0))
                && guard.insts[..guard_cmp_idx]
                    .iter()
                    .rev()
                    .find(|i| i.dst() == Some(g_r))
                    .is_some_and(|i| matches!(i, LoadLocal { slot, .. } if *slot == count))
        }
        IrBinOp::Ne => {
            is_const(g_r, 0)
                && guard.insts[..guard_cmp_idx]
                    .iter()
                    .rev()
                    .find(|i| i.dst() == Some(g_l))
                    .is_some_and(|i| matches!(i, LoadLocal { slot, .. } if *slot == count))
        }
        _ => false,
    };
    if !guard_ok {
        return None;
    }

    // Match `base_slot +% (counter as u16)` (or `base_slot +% counter` for u16 counter).
    let is_counter_u16 = |v: ValueId| -> bool {
        let Some(&(vi, inst)) = def_map.get(&v) else {
            return false;
        };
        if vi >= counter_st_idx {
            return false;
        }
        match inst {
            LoadLocal {
                slot,
                ty: IrType::Int(IntType::U16),
                ..
            } => *slot == counter,
            Cast {
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
                ..
            } => def_map.get(val).is_some_and(|&(ci, cinst)| {
                ci < counter_st_idx && matches!(cinst, LoadLocal { slot, .. } if *slot == counter)
            }),
            _ => false,
        }
    };
    let match_base_slot = |addr_v: ValueId| -> Option<SlotId> {
        let (_, inst) = *def_map.get(&addr_v)?;
        let BinOp {
            op: IrBinOp::Add,
            ty: IrType::Int(IntType::U16),
            lhs,
            rhs,
            ..
        } = *inst
        else {
            return None;
        };
        let base_v = if is_counter_u16(rhs) {
            lhs
        } else if is_counter_u16(lhs) {
            rhs
        } else {
            return None;
        };
        let (_, base_inst) = *def_map.get(&base_v)?;
        match *base_inst {
            LoadLocal {
                slot,
                ty: IrType::Int(IntType::U16),
                ..
            } if slot != counter => Some(slot),
            _ => None,
        }
    };

    let src = match_base_slot(s_addr)?;
    let dst = match_base_slot(d_addr)?;
    Some((src, dst, counter, count))
}
