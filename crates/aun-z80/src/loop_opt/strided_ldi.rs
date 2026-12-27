//! Lower small constant-width 2D strided byte-copy loops (`w = 2..=8`) to unrolled `LDI`
//! with Z80 `ld bc, stride; ldi...; add hl, bc` stride updates (#824).
//!
//! Recognizes single-block loops of the form:
//! ```aun
//! for _r in 0u8..h {
//!     DST[dst] = SRC[src];
//!     DST[dst +% 1u16] = SRC[src +% 1u16];
//!     // ... up to w <= 8 contiguous bytes
//!     src = src +% S_SRC;
//!     dst = dst +% S_DST;
//! }
//! ```
//! Because Z80's `LDI` decrements `BC` by 1 per transferred byte while incrementing both `HL`
//! and `DE` by 1, setting `BC = S_SRC` before `w` `LDI`s leaves `BC = S_SRC - w` (mod 65536),
//! so `add hl, bc` advances `HL` by exactly `+S_SRC` in a single 1-byte / 11-T instruction.
//! When `S_DST == w`, `DE` is already positioned at the next row with zero extra instructions!

use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, PartialEq, Eq)]
enum InvBase {
    Global(u32),
    Const(i64),
}

struct StridedLdiLoop {
    body: BlockId,
    guard: BlockId,
    exit: BlockId,
    src_slot: SlotId,
    dst_slot: SlotId,
    src_base: Option<InvBase>,
    dst_base: Option<InvBase>,
    width: u16,
    src_stride: u16,
    dst_stride: u16,
    count_slot: SlotId,
    counter: SlotId,
    const_rows: Option<u8>,
    ascending_counter: Option<SlotId>,
}

fn emit_inv_base(base: &InvBase, dst: ValueId, ty: IrType) -> IrInst {
    match *base {
        InvBase::Global(global) => IrInst::AddrGlobal { dst, global },
        InvBase::Const(val) => IrInst::ConstInt { dst, ty, val },
    }
}

fn is_slot_live_at_block_entry(f: &IrFunction, cfg: &Cfg, start: BlockId, target: SlotId) -> bool {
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

/// Decomposes an address value into `(optional invariant base, pointer slot, constant byte offset)`.
fn parse_addr_expr(
    val: ValueId,
    def_map: &HashMap<ValueId, (usize, &IrInst)>,
    all_defs: &HashMap<ValueId, &IrInst>,
    max_idx: usize,
    depth: u8,
) -> Option<(Option<InvBase>, SlotId, u16)> {
    if depth > 8 {
        return None;
    }
    let const_of = |v: ValueId| -> Option<i64> {
        match all_defs.get(&v) {
            Some(IrInst::ConstInt { val, .. }) => Some(*val),
            _ => None,
        }
    };
    let inv_base_of = |v: ValueId| -> Option<InvBase> {
        match all_defs.get(&v) {
            Some(IrInst::AddrGlobal { global, .. }) => Some(InvBase::Global(*global)),
            Some(IrInst::ConstInt { val, .. }) => Some(InvBase::Const(*val)),
            _ => None,
        }
    };

    let &(idx, inst) = def_map.get(&val)?;
    if idx >= max_idx {
        return None;
    }
    match *inst {
        IrInst::LoadLocal { slot, .. } => Some((None, slot, 0)),
        IrInst::Cast { val: inner, .. } => {
            parse_addr_expr(inner, def_map, all_defs, max_idx, depth + 1)
        }
        IrInst::FieldAddr {
            base, byte_offset, ..
        } => {
            let (b, s, off) = parse_addr_expr(base, def_map, all_defs, max_idx, depth + 1)?;
            Some((b, s, off.wrapping_add(byte_offset)))
        }
        IrInst::IndexAddr {
            base,
            index,
            elem_size: 1,
            ..
        } => {
            if let Some(c) = const_of(index) {
                let (b, s, off) = parse_addr_expr(base, def_map, all_defs, max_idx, depth + 1)?;
                return Some((b, s, off.wrapping_add(c as u16)));
            }
            if let Some(ib) = inv_base_of(base) {
                let (b, s, off) = parse_addr_expr(index, def_map, all_defs, max_idx, depth + 1)?;
                if b.is_none() {
                    return Some((Some(ib), s, off));
                }
            }
            if let Some(ib) = inv_base_of(index) {
                let (b, s, off) = parse_addr_expr(base, def_map, all_defs, max_idx, depth + 1)?;
                if b.is_none() {
                    return Some((Some(ib), s, off));
                }
            }
            None
        }
        IrInst::BinOp {
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping | ArithMode::Checked,
            ty:
                IrType::Int(IntType::U8 | IntType::U16)
                | IrType::Ref { .. }
                | IrType::VolatileRef { .. },
            lhs,
            rhs,
            ..
        } => {
            if let Some(c) = const_of(rhs)
                && let Some((b, s, off)) =
                    parse_addr_expr(lhs, def_map, all_defs, max_idx, depth + 1)
            {
                return Some((b, s, off.wrapping_add(c as u16)));
            }
            if let Some(c) = const_of(lhs)
                && let Some((b, s, off)) =
                    parse_addr_expr(rhs, def_map, all_defs, max_idx, depth + 1)
            {
                return Some((b, s, off.wrapping_add(c as u16)));
            }
            if let Some(ib) = inv_base_of(lhs)
                && let Some((None, s, off)) =
                    parse_addr_expr(rhs, def_map, all_defs, max_idx, depth + 1)
            {
                return Some((Some(ib), s, off));
            }
            if let Some(ib) = inv_base_of(rhs)
                && let Some((None, s, off)) =
                    parse_addr_expr(lhs, def_map, all_defs, max_idx, depth + 1)
            {
                return Some((Some(ib), s, off));
            }
            None
        }
        _ => None,
    }
}

fn recognize_strided_ldi(
    f: &IrFunction,
    bb: &BasicBlock,
    cfg: &Cfg,
    escaped: &[bool],
) -> Option<StridedLdiLoop> {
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
    if preds.next().is_some() {
        return None;
    }
    let guard = f.blocks.iter().find(|b| b.id == guard_id)?;
    let check = match guard.term {
        Terminator::Branch {
            cond: check,
            then_bb: yes,
            else_bb: no,
        } if yes == bb.id && no == exit => Some(check),
        Terminator::Goto(yes) if yes == bb.id => None,
        _ => return None,
    };

    let mut all_defs: HashMap<ValueId, &IrInst> = HashMap::new();
    for b in &f.blocks {
        for inst in &b.insts {
            if let Some(d) = inst.dst() {
                all_defs.insert(d, inst);
            }
        }
    }
    let const_val_of = |v: ValueId| -> Option<i64> {
        match all_defs.get(&v) {
            Some(IrInst::ConstInt { val, .. }) => Some(*val),
            _ => None,
        }
    };

    let mut def_map: HashMap<ValueId, (usize, &IrInst)> = HashMap::with_capacity(bb.insts.len());
    let mut pairs: Vec<(usize, ValueId, usize, ValueId)> = Vec::new();
    let mut mem_copy: Option<(usize, ValueId, ValueId, u16)> = None;
    let mut pending_load: Option<(usize, ValueId, ValueId)> = None;
    let mut store_locals: Vec<(usize, SlotId, ValueId)> = Vec::new();
    let mut last_mem_idx: usize = 0;

    for (idx, inst) in bb.insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_map.insert(d, (idx, inst));
        }
        match *inst {
            IrInst::ConstInt { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::Cast { .. }
            | IrInst::BinOp { .. }
            | IrInst::IndexAddr { elem_size: 1, .. }
            | IrInst::FieldAddr { .. }
            | IrInst::AddrGlobal { .. } => {}
            IrInst::LoadPtr {
                dst,
                addr,
                ty: IrType::Int(IntType::U8),
                ..
            } => {
                if pending_load.is_some() || mem_copy.is_some() {
                    // Interleaved loads cannot be lowered to sequential `ldi` without changing
                    // memory-access order / aliasing semantics.
                    return None;
                }
                pending_load = Some((idx, dst, addr));
            }
            IrInst::StorePtr {
                addr,
                val,
                ty: IrType::Int(IntType::U8),
                ..
            } => {
                let (ld_idx, ld_dst, s_addr) = pending_load.take()?;
                if val != ld_dst {
                    return None;
                }
                pairs.push((ld_idx, s_addr, idx, addr));
                last_mem_idx = idx;
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } if (2..=8).contains(&len) => {
                if pending_load.is_some() || !pairs.is_empty() || mem_copy.is_some() {
                    return None;
                }
                mem_copy = Some((idx, src_addr, dst_addr, len));
                last_mem_idx = idx;
            }
            IrInst::StoreLocal { slot, val, .. } => {
                store_locals.push((idx, slot, val));
            }
            _ => return None,
        }
    }
    if pending_load.is_some() || store_locals.len() != 3 {
        return None;
    }

    let (width, src_base, src_slot, dst_base, dst_slot) =
        if let Some((mc_idx, s_addr, d_addr, len)) = mem_copy {
            let (sb, ss, s0_off) = parse_addr_expr(s_addr, &def_map, &all_defs, mc_idx, 0)?;
            let (db, ds, d0_off) = parse_addr_expr(d_addr, &def_map, &all_defs, mc_idx, 0)?;
            if s0_off != 0 || d0_off != 0 || ss == ds {
                return None;
            }
            if escaped[ss as usize] || escaped[ds as usize] {
                return None;
            }
            (len, sb, ss, db, ds)
        } else {
            if pairs.len() < 2 || pairs.len() > 8 {
                return None;
            }
            let width = pairs.len() as u16;
            let (src_base, src_slot, s0_off) =
                parse_addr_expr(pairs[0].1, &def_map, &all_defs, pairs[0].0, 0)?;
            let (dst_base, dst_slot, d0_off) =
                parse_addr_expr(pairs[0].3, &def_map, &all_defs, pairs[0].2, 0)?;
            if s0_off != 0 || d0_off != 0 || src_slot == dst_slot {
                return None;
            }
            if escaped[src_slot as usize] || escaped[dst_slot as usize] {
                return None;
            }
            for (k, &(ld_idx, s_addr, st_idx, d_addr)) in pairs.iter().enumerate().skip(1) {
                let (sb, ss, so) = parse_addr_expr(s_addr, &def_map, &all_defs, ld_idx, 0)?;
                let (db, ds, doff) = parse_addr_expr(d_addr, &def_map, &all_defs, st_idx, 0)?;
                if sb != src_base
                    || ss != src_slot
                    || so != k as u16
                    || db != dst_base
                    || ds != dst_slot
                    || doff != k as u16
                {
                    return None;
                }
            }
            (width, src_base, src_slot, dst_base, dst_slot)
        };

    // Parse constant stride updates for `src_slot` and `dst_slot` (both must occur after all
    // memory accesses in the loop body) and identify the third `StoreLocal` as the row counter.
    let match_const_stride = |val: ValueId, target_slot: SlotId, st_idx: usize| -> Option<u16> {
        let (b, s, off) = parse_addr_expr(val, &def_map, &all_defs, st_idx, 0)?;
        if b.is_none() && s == target_slot {
            Some(off)
        } else {
            None
        }
    };

    let mut src_stride: Option<u16> = None;
    let mut dst_stride: Option<u16> = None;
    let mut counter_store: Option<(usize, SlotId, ValueId)> = None;
    for &(si, slot, val) in &store_locals {
        if slot == src_slot && src_stride.is_none() {
            if si <= last_mem_idx {
                return None;
            }
            src_stride = Some(match_const_stride(val, src_slot, si)?);
        } else if slot == dst_slot && dst_stride.is_none() {
            if si <= last_mem_idx {
                return None;
            }
            dst_stride = Some(match_const_stride(val, dst_slot, si)?);
        } else if counter_store.is_none() {
            counter_store = Some((si, slot, val));
        } else {
            return None;
        }
    }
    let src_stride = src_stride?;
    let dst_stride = dst_stride?;
    let (counter_st_idx, counter, next) = counter_store?;
    if counter == src_slot || counter == dst_slot || escaped[counter as usize] {
        return None;
    }

    // Match counter step: `counter = counter +/- 1`.
    let &(next_idx, next_inst) = def_map.get(&next)?;
    if next_idx >= counter_st_idx {
        return None;
    }
    let IrInst::BinOp {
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
    if const_val_of(inc_r) != Some(1)
        || !def_map.get(&inc_l).is_some_and(|&(ci, cinst)| {
            ci < counter_st_idx
                && matches!(cinst, IrInst::LoadLocal { slot, .. } if *slot == counter)
        })
    {
        return None;
    }

    let &(_, cond_inst) = def_map.get(&cond)?;
    let IrInst::BinOp {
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
            i > counter_st_idx && matches!(inst, IrInst::LoadLocal { slot, .. } if *slot == counter)
        });
    if !body_l_is_counter {
        return None;
    }

    let find_init = |search_end: usize| -> Option<ValueId> {
        if let Some(IrInst::StoreLocal { val, .. }) = guard.insts[..search_end]
            .iter()
            .rev()
            .find(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == counter))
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
            let IrInst::StoreLocal { val, .. } = pre
                .insts
                .iter()
                .rev()
                .find(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == counter))?
            else {
                return None;
            };
            Some(*val)
        }
    };

    let (count_slot, const_rows) = if let Some(check) = check {
        let guard_cmp_idx = guard.insts.iter().rposition(|i| i.dst() == Some(check))?;
        let IrInst::BinOp {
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
                IrInst::LoadLocal { dst, slot, .. } if *dst == g_l && *slot == counter
            )
        });
        let bound_inst = guard.insts[..guard_cmp_idx]
            .iter()
            .rev()
            .find(|i| i.dst() == Some(g_r))?;
        let init = find_init(start_load_idx.unwrap_or(guard_cmp_idx))?;

        let count_slot = match (op, cmp, bound_inst) {
            (IrBinOp::Sub, IrBinOp::Ne, IrInst::ConstInt { val: 0, .. })
                if start_load_idx.is_some() || g_l == init =>
            {
                if body_op != IrBinOp::Ne || const_val_of(body_r) != Some(0) {
                    return None;
                }
                if start_load_idx.is_some() {
                    counter
                } else if let Some(IrInst::LoadLocal { slot: w_slot, .. }) = guard.insts
                    [..guard_cmp_idx]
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
            (IrBinOp::Add, IrBinOp::Lt, IrInst::LoadLocal { slot: count, .. })
                if *count != counter
                    && (start_load_idx.is_some() || const_val_of(g_l) == Some(0)) =>
            {
                if const_val_of(init) != Some(0) || body_op != IrBinOp::Lt {
                    return None;
                }
                if !def_map.get(&body_r).is_some_and(
                    |&(_, inst)| matches!(inst, IrInst::LoadLocal { slot, .. } if *slot == *count),
                ) {
                    return None;
                }
                *count
            }
            (IrBinOp::Add, IrBinOp::Ne, IrInst::ConstInt { val: 0, .. })
                if const_val_of(init) == Some(0) =>
            {
                let IrInst::LoadLocal { slot: count, .. } = *guard.insts[..guard_cmp_idx]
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
                    |&(_, inst)| matches!(inst, IrInst::LoadLocal { slot, .. } if *slot == count),
                ) {
                    return None;
                }
                count
            }
            _ => return None,
        };
        (count_slot, None)
    } else {
        let init = find_init(guard.insts.len())?;
        match op {
            IrBinOp::Sub if body_op == IrBinOp::Ne && const_val_of(body_r) == Some(0) => {
                if let Some(k) = const_val_of(init)
                    && (1..=255).contains(&k)
                {
                    (counter, Some(k as u8))
                } else {
                    (counter, None)
                }
            }
            IrBinOp::Add if const_val_of(init) == Some(0) && body_op == IrBinOp::Lt => {
                if let Some(k) = const_val_of(body_r)
                    && (1..=255).contains(&k)
                {
                    (counter, Some(k as u8))
                } else if let Some(&(_, IrInst::LoadLocal { slot: count, .. })) =
                    def_map.get(&body_r)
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

    // Runtime row count must fit in `u8` (we loop in `A` via `dec a; jr nz`).
    if const_rows.is_none()
        && (count_slot == src_slot
            || count_slot == dst_slot
            || escaped[count_slot as usize]
            || f.locals[count_slot as usize].ty != IrType::Int(IntType::U8))
    {
        return None;
    }

    // Mutated slots must be dead at `exit`, and no SSA def in `bb` may escape `bb`.
    if [src_slot, dst_slot, counter]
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
        if matches!(
            b.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if defs.contains(&v)
        ) {
            return None;
        }
    }

    Some(StridedLdiLoop {
        body: bb.id,
        guard: guard.id,
        exit,
        src_slot,
        dst_slot,
        src_base,
        dst_base,
        width,
        src_stride,
        dst_stride,
        count_slot,
        counter,
        const_rows,
        ascending_counter: (op == IrBinOp::Add || counter != count_slot).then_some(counter),
    })
}

fn push_row_step(
    lines: &mut Vec<String>,
    width: u16,
    src_stride: u16,
    dst_stride: u16,
    is_last_unrolled: bool,
    b_is_zero: &mut bool,
) {
    if is_last_unrolled {
        for _ in 0..width {
            lines.push("ldi".to_string());
        }
        return;
    }
    let s_rem = src_stride.wrapping_sub(width);
    let d_rem = dst_stride.wrapping_sub(width);
    let load_stride = |lines: &mut Vec<String>, stride: u16, b_zero: &mut bool| {
        if *b_zero && stride <= 255 {
            lines.push(format!("ld c, 0x{:02X}", stride as u8));
        } else {
            lines.push(format!("ld bc, 0x{stride:04X}"));
        }
        // `width` consecutive `ldi`s only decrement `C` without borrowing from `B`
        // when `0 < width < stride <= 255` (#884).
        *b_zero = width > 0 && stride > width && stride <= 255;
    };
    match (s_rem != 0, d_rem != 0) {
        (false, false) => {
            for _ in 0..width {
                lines.push("ldi".to_string());
            }
            *b_is_zero = false;
        }
        (true, false) => {
            load_stride(lines, src_stride, b_is_zero);
            for _ in 0..width {
                lines.push("ldi".to_string());
            }
            lines.push("add hl, bc".to_string());
        }
        (false, true) => {
            load_stride(lines, dst_stride, b_is_zero);
            for _ in 0..width {
                lines.push("ldi".to_string());
            }
            lines.push("ex de, hl".to_string());
            lines.push("add hl, bc".to_string());
            lines.push("ex de, hl".to_string());
        }
        (true, true) if s_rem == d_rem => {
            load_stride(lines, src_stride, b_is_zero);
            for _ in 0..width {
                lines.push("ldi".to_string());
            }
            lines.push("add hl, bc".to_string());
            lines.push("ex de, hl".to_string());
            lines.push("add hl, bc".to_string());
            lines.push("ex de, hl".to_string());
        }
        (true, true) => {
            load_stride(lines, src_stride, b_is_zero);
            for _ in 0..width {
                lines.push("ldi".to_string());
            }
            lines.push("add hl, bc".to_string());
            if *b_is_zero && d_rem <= 255 {
                lines.push(format!("ld c, 0x{:02X}", d_rem as u8));
            } else {
                lines.push(format!("ld bc, 0x{d_rem:04X}"));
                *b_is_zero = d_rem <= 255;
            }
            lines.push("ex de, hl".to_string());
            lines.push("add hl, bc".to_string());
            lines.push("ex de, hl".to_string());
        }
    }
}

pub(super) fn lower_strided_ldi_loops(
    f: &mut IrFunction,
    is_speed: bool,
    local_ranges: &HashMap<(u32, SlotId), (i64, i64)>,
) {
    let cfg = Cfg::build(f);
    let escaped = f.escaped_locals();
    let matches: Vec<StridedLdiLoop> = f
        .blocks
        .iter()
        .filter_map(|bb| recognize_strided_ldi(f, bb, &cfg, &escaped))
        .collect();
    if matches.is_empty() {
        return;
    }

    let word = IrType::Int(IntType::U16);
    let u8_ty = IrType::Int(IntType::U8);

    for m in matches {
        let mut body_insts = Vec::new();
        let mut inputs = Vec::new();

        for (reg, slot, base_opt) in [
            ("de", m.dst_slot, &m.dst_base),
            ("hl", m.src_slot, &m.src_base),
        ] {
            let ty = f.locals[slot as usize].ty.clone();
            let mut ptr = f.next_val;
            f.next_val += 1;
            body_insts.push(IrInst::LoadLocal {
                dst: ptr,
                slot,
                ty: ty.clone(),
            });
            if ty != word && !matches!(ty, IrType::Ref { .. } | IrType::VolatileRef { .. }) {
                let val = ptr;
                ptr = f.next_val;
                f.next_val += 1;
                body_insts.push(IrInst::Cast {
                    dst: ptr,
                    val,
                    from_ty: ty,
                    to_ty: word.clone(),
                });
            }
            if let Some(base) = base_opt {
                let b_val = f.next_val;
                let sum_val = f.next_val + 1;
                f.next_val += 2;
                body_insts.push(emit_inv_base(base, b_val, word.clone()));
                body_insts.push(IrInst::BinOp {
                    dst: sum_val,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: word.clone(),
                    lhs: b_val,
                    rhs: ptr,
                    site_id: 0,
                });
                ptr = sum_val;
            }
            inputs.push((reg.to_string(), ptr, word.clone()));
        }

        let fn_speed = is_speed || f.is_hot;
        let unroll = m
            .const_rows
            .is_some_and(|rows| rows == 1 || (fn_speed && u16::from(rows) * m.width <= 16));

        let mut asm_lines = Vec::new();
        if unroll {
            let rows = m.const_rows.unwrap();
            let mut b_is_zero = false;
            for r in 0..rows {
                push_row_step(
                    &mut asm_lines,
                    m.width,
                    m.src_stride,
                    m.dst_stride,
                    r + 1 == rows,
                    &mut b_is_zero,
                );
            }
        } else {
            let cnt_val = f.next_val;
            f.next_val += 1;
            if let Some(rows) = m.const_rows {
                body_insts.push(IrInst::ConstInt {
                    dst: cnt_val,
                    ty: u8_ty.clone(),
                    val: i64::from(rows),
                });
            } else {
                body_insts.push(IrInst::LoadLocal {
                    dst: cnt_val,
                    slot: m.count_slot,
                    ty: u8_ty.clone(),
                });
            }
            inputs.push(("a".to_string(), cnt_val, u8_ty.clone()));
            let lbl = format!("__aun_sldi_{}_{}", f.id, m.body);
            // #868: When `0 < width < stride <= 255` and a single stride is used, `width`
            // consecutive `ldi`s only decrement `C` without borrowing from `B`, so hoist
            // `ld bc, 0x00XX` before the loop and reload only `ld c, 0xXX` inside (-3 T/row).
            let s_rem = m.src_stride.wrapping_sub(m.width);
            let d_rem = m.dst_stride.wrapping_sub(m.width);
            let hoisted_stride: Option<u8> = match (s_rem != 0, d_rem != 0) {
                (true, false) if m.width > 0 && m.src_stride > m.width && m.src_stride <= 255 => {
                    Some(m.src_stride as u8)
                }
                (false, true) if m.width > 0 && m.dst_stride > m.width && m.dst_stride <= 255 => {
                    Some(m.dst_stride as u8)
                }
                (true, true)
                    if s_rem == d_rem
                        && m.width > 0
                        && m.src_stride > m.width
                        && m.src_stride <= 255 =>
                {
                    Some(m.src_stride as u8)
                }
                _ => None,
            };
            if let Some(stride_u8) = hoisted_stride {
                asm_lines.push(format!("ld bc, 0x{:04X}", u16::from(stride_u8)));
                asm_lines.push(format!("{lbl}:"));
                for _ in 0..m.width {
                    asm_lines.push("ldi".to_string());
                }
                if s_rem != 0 {
                    asm_lines.push("add hl, bc".to_string());
                }
                if d_rem != 0 {
                    asm_lines.push("ex de, hl".to_string());
                    asm_lines.push("add hl, bc".to_string());
                    asm_lines.push("ex de, hl".to_string());
                }
                asm_lines.push(format!("ld c, 0x{stride_u8:02X}"));
            } else {
                asm_lines.push(format!("{lbl}:"));
                let mut b_is_zero = false;
                push_row_step(
                    &mut asm_lines,
                    m.width,
                    m.src_stride,
                    m.dst_stride,
                    false,
                    &mut b_is_zero,
                );
            }
            asm_lines.push("dec a".to_string());
            asm_lines.push(format!("jr nz, {lbl}"));
        }

        body_insts.push(IrInst::InlineAsm(Box::new(InlineAsmInst {
            template: asm_lines.join("\n"),
            inputs,
            outputs: vec![],
            dst: None,
            clobbers: Some(["af", "bc", "de", "hl"].map(String::from).into()),
        })));

        let bb = f.blocks.iter_mut().find(|b| b.id == m.body).unwrap();
        bb.insts = body_insts;
        bb.term = Terminator::Goto(m.exit);
        f.loop_bounds.remove(&m.body);
        f.branch_hints.remove(&m.body);

        if let Some(counter) = m.ascending_counter {
            let g_ty = f.locals[m.count_slot as usize].ty.clone();
            if let Some(guard_bb) = f.blocks.iter_mut().find(|b| b.id == m.guard)
                && let Terminator::Branch { cond, .. } = guard_bb.term
                && let Some(ci) = guard_bb.insts.iter().rposition(|i| i.dst() == Some(cond))
                && let IrInst::BinOp {
                    op: IrBinOp::Lt,
                    rhs,
                    ..
                } = guard_bb.insts[ci]
            {
                let z = f.next_val;
                f.next_val += 1;
                guard_bb.insts[ci] = IrInst::BinOp {
                    dst: cond,
                    op: IrBinOp::Ne,
                    mode: ArithMode::Checked,
                    ty: g_ty.clone(),
                    lhs: rhs,
                    rhs: z,
                    site_id: 0,
                };
                guard_bb.insts.insert(
                    ci,
                    IrInst::ConstInt {
                        dst: z,
                        ty: g_ty,
                        val: 0,
                    },
                );
                let mut used = HashSet::new();
                for inst in &guard_bb.insts {
                    inst.for_each_use(|v| {
                        used.insert(v);
                    });
                }
                guard_bb.insts.retain(|inst| {
                    !matches!(inst, IrInst::LoadLocal { dst, slot, .. } if *slot == counter && !used.contains(dst))
                });
            }
            let counter_still_read = f.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == counter))
            });
            if !counter_still_read {
                for b in &mut f.blocks {
                    b.insts.retain(
                        |i| !matches!(i, IrInst::StoreLocal { slot, .. } if *slot == counter),
                    );
                }
            }
        } else if m.const_rows.is_some() {
            let counter_still_read = f.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == m.counter))
            });
            if !counter_still_read {
                for b in &mut f.blocks {
                    b.insts.retain(
                        |i| !matches!(i, IrInst::StoreLocal { slot, .. } if *slot == m.counter),
                    );
                }
            }
        }

        let count_range = m
            .const_rows
            .map(|k| (i64::from(k), i64::from(k)))
            .or_else(|| super::resolve_slot_range(f, local_ranges, m.count_slot));
        if count_range.is_some_and(|(lo, _)| lo >= 1)
            && let Some(guard_bb) = f.blocks.iter_mut().find(|b| b.id == m.guard)
            && matches!(
                guard_bb.term,
                Terminator::Branch {
                    then_bb,
                    else_bb,
                    ..
                } if then_bb == m.body && else_bb == m.exit
            )
        {
            guard_bb.term = Terminator::Goto(m.body);
            super::prune_dead_pure_insts_in_block(f, m.guard);
        }
    }
}
