//! Recognize a rotated, guarded byte-copy loop. Keep volatile semantics
//! separate from MemCopy, which can reorder or elide accesses.
use crate::*;
use std::collections::HashSet;

pub struct VolatileCopy {
    pub body: BlockId,
    pub guard: BlockId,
    pub exit: BlockId,
    pub src: SlotId,
    pub dst: SlotId,
    pub count: SlotId,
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
    let Terminator::Branch {
        cond: check,
        then_bb: yes,
        else_bb: no,
    } = guard.term
    else {
        return None;
    };
    if yes != bb.id || no != exit {
        return None;
    }
    let (src, dst, counter, count, is_cursor, is_ascending) =
        if let Some((src, dst, counter, count, asc)) = match_body(f, bb, guard, cond, check, cfg) {
            (src, dst, counter, count, true, asc)
        } else if let Some((src, dst, counter, count)) =
            match_indexed_body(f, bb, guard, cond, check, cfg)
        {
            (src, dst, counter, count, false, true)
        } else {
            return None;
        };
    if src == counter
        || dst == counter
        || (is_cursor && (src == dst || count == src || count == dst))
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
    let mutated: &[SlotId] = if is_cursor {
        &[src, dst, counter]
    } else {
        &[counter]
    };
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
    Some(VolatileCopy {
        body: bb.id,
        guard: guard.id,
        exit,
        src,
        dst,
        count,
        ascending_counter: is_ascending.then_some(counter),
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

fn match_body(
    f: &IrFunction,
    bb: &BasicBlock,
    guard: &BasicBlock,
    cond: ValueId,
    check: ValueId,
    cfg: &cfg::Cfg,
) -> Option<(SlotId, SlotId, SlotId, SlotId, bool)> {
    use IrInst::*;
    let constant = |v, n| {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, ConstInt { dst, val, .. } if *dst == v && *val == n))
    };
    let mut ops = bb.insts.iter().filter(|i| !matches!(i, ConstInt { .. }));
    let LoadLocal {
        dst: s, slot: src, ..
    } = *ops.next()?
    else {
        return None;
    };
    let LoadPtr {
        dst: byte,
        addr,
        ty: IrType::Int(IntType::U8),
        volatile: true,
    } = *ops.next()?
    else {
        return None;
    };
    let LoadLocal {
        dst: d, slot: dst, ..
    } = *ops.next()?
    else {
        return None;
    };
    let StorePtr {
        addr: to,
        val,
        ty: IrType::Int(IntType::U8),
        volatile: true,
    } = *ops.next()?
    else {
        return None;
    };
    if addr != s || to != d || val != byte {
        return None;
    }
    for (ptr, slot) in [(s, src), (d, dst)] {
        let BinOp {
            dst: v,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U16),
            lhs,
            rhs,
            ..
        } = *ops.next()?
        else {
            return None;
        };
        if lhs != ptr
            || !constant(rhs, 1)
            || !matches!(ops.next()?,StoreLocal{slot:t,val,..} if *t==slot && *val==v)
        {
            return None;
        }
    }
    let LoadLocal {
        dst: cur,
        slot: counter,
        ty: IrType::Int(IntType::U8 | IntType::U16),
    } = *ops.next()?
    else {
        return None;
    };
    let BinOp {
        dst: next,
        op,
        mode: ArithMode::Wrapping,
        lhs,
        rhs,
        ..
    } = *ops.next()?
    else {
        return None;
    };
    if lhs != cur
        || !constant(rhs, 1)
        || !matches!(ops.next()?,StoreLocal{slot,val,..} if *slot==counter && *val==next)
    {
        return None;
    }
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
    let is_zero_val = |v: ValueId| {
        f.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, ConstInt { dst, val: 0, .. } if *dst == v))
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
    // The guard can run again in an outer loop. The induction variable
    // must be initialized afresh, since the transfer removes its updates.
    // The initialization may live earlier in `guard` itself (when CFG
    // simplification merged the preheader into `guard`, #680) or in its
    // unique predecessor block.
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
    let (left, right, count, body_cmp) = match (op, cmp, bound_inst) {
        (IrBinOp::Sub, IrBinOp::Ne, ConstInt { val: 0, .. }) if start_load_idx.is_some() => {
            let BinOp { rhs, .. } = bb.insts.last()? else {
                return None;
            };
            if !constant(*rhs, 0) {
                return None;
            }
            (next, *rhs, counter, IrBinOp::Ne)
        }
        (IrBinOp::Add, IrBinOp::Lt, LoadLocal { slot: count, .. })
            if *count != counter && (start_load_idx.is_some() || is_zero_val(g_l)) =>
        {
            // The ascending induction variable must start at zero.
            if !is_zero_val(init) {
                return None;
            }
            let (l, r) = match *ops.next()? {
                LoadLocal {
                    dst: l, slot: a, ..
                } if a == counter => {
                    let LoadLocal {
                        dst: r, slot: b, ..
                    } = *ops.next()?
                    else {
                        return None;
                    };
                    if b != *count {
                        return None;
                    }
                    (l, r)
                }
                LoadLocal {
                    dst: r, slot: b, ..
                } if b == *count => (next, r),
                _ => return None,
            };
            (l, r, *count, IrBinOp::Lt)
        }
        (IrBinOp::Add, IrBinOp::Ne, ConstInt { val: 0, .. }) if is_zero_val(init) => {
            // Simplified ascending guard: `count != 0` with `counter` initialized to 0.
            let LoadLocal { slot: count, .. } = *guard.insts[..guard_cmp_idx]
                .iter()
                .rev()
                .find(|i| i.dst() == Some(g_l))?
            else {
                return None;
            };
            if count == counter {
                return None;
            }
            let LoadLocal {
                dst: l, slot: a, ..
            } = *ops.next()?
            else {
                return None;
            };
            let LoadLocal {
                dst: r, slot: b, ..
            } = *ops.next()?
            else {
                return None;
            };
            if a != counter || b != count {
                return None;
            }
            (l, r, count, IrBinOp::Lt)
        }
        _ => return None,
    };
    if !matches!(ops.next()?,BinOp{dst,op,lhs,rhs,..} if *dst==cond && *op==body_cmp && *lhs==left && *rhs==right)
        || ops.next().is_some()
    {
        return None;
    }
    Some((src, dst, counter, count, op == IrBinOp::Add))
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
                volatile: true,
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
                volatile: true,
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
