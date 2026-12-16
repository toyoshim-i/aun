//! Recognize a rotated, guarded byte-copy loop. Keep volatile semantics
//! separate from MemCopy, which can reorder or elide accesses.
use crate::*;
use std::collections::HashSet;

pub struct VolatileCopy {
    pub body: BlockId,
    pub exit: BlockId,
    pub src: SlotId,
    pub dst: SlotId,
    pub count: SlotId,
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
    let (src, dst, counter, count) = match_body(f, bb, guard, cond, check, cfg)?;
    let private = [src, dst, counter];
    if src == dst
        || src == counter
        || dst == counter
        || count == src
        || count == dst
        || private.iter().chain([&count]).any(|&s| escaped[s as usize])
    {
        return None;
    }
    // Replacing the loop must not change any observable final local
    // or remove an SSA definition used on an outgoing edge.
    let defs: HashSet<_> = bb.insts.iter().filter_map(IrInst::dst).collect();
    for b in f.blocks.iter().filter(|b| b.id != bb.id) {
        for i in &b.insts {
            if let IrInst::LoadLocal { slot, .. } = i
                && private.contains(slot)
                && !(b.id == guard.id && *slot == counter)
            {
                return None;
            }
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
        exit,
        src,
        dst,
        count,
    })
}

fn match_body(
    f: &IrFunction,
    bb: &BasicBlock,
    guard: &BasicBlock,
    cond: ValueId,
    check: ValueId,
    cfg: &cfg::Cfg,
) -> Option<(SlotId, SlotId, SlotId, SlotId)> {
    use IrInst::*;
    let constant = |v, n| {
        bb.insts
            .iter()
            .any(|i| matches!(i,ConstInt{dst,val,..} if *dst==v && *val==n))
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
    let [
        LoadLocal {
            dst: start, slot, ..
        },
        bound,
        BinOp {
            dst: test,
            op: cmp,
            lhs: g_l,
            rhs: g_r,
            ..
        },
    ] = guard.insts.as_slice()
    else {
        return None;
    };
    if *slot != counter || *test != check || start != g_l {
        return None;
    }
    // The guard can run again in an outer loop. The induction variable
    // must be initialized afresh, since the transfer removes its updates.
    if cfg.entry_block() == Some(guard.id) {
        return None;
    }
    let [pre] = cfg.preds(guard.id) else {
        return None;
    };
    let pre = f.blocks.iter().find(|b| b.id == *pre)?;
    let StoreLocal { val: init, .. } = pre
        .insts
        .iter()
        .rev()
        .find(|i| matches!(i,StoreLocal{slot,..} if *slot==counter))?
    else {
        return None;
    };
    let (left, right, count) = match (op, cmp, bound) {
        (IrBinOp::Sub, IrBinOp::Ne, ConstInt { dst: z, val: 0, .. }) if z == g_r => {
            let BinOp { rhs, .. } = bb.insts.last()? else {
                return None;
            };
            if !constant(*rhs, 0) {
                return None;
            }
            (next, *rhs, counter)
        }
        (
            IrBinOp::Add,
            IrBinOp::Lt,
            LoadLocal {
                dst: limit,
                slot: count,
                ..
            },
        ) if limit == g_r && *count != counter => {
            // The ascending induction variable must start at zero.
            if !f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, ConstInt { dst, val: 0, .. } if dst == init))
            {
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
            if a != counter || b != *count {
                return None;
            }
            (l, r, *count)
        }
        _ => return None,
    };
    if !matches!(ops.next()?,BinOp{dst,op,lhs,rhs,..} if *dst==cond && op==cmp && *lhs==left && *rhs==right)
        || ops.next().is_some()
    {
        return None;
    }
    Some((src, dst, counter, count))
}
