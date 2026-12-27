//! Outer row-loop optimization around lowered `LDIR` volatile copies (#689).
//!
//! When a lowered `LDIR` (`guard -> body -> exit`) sits directly inside an enclosing row loop
//! whose cursor `d` is stepped by a constant `stride` (`s = d +% stride; ...; d = s`) and every
//! use of `d` / `s` in the outer loop is `base +% d` and `base +% s` (for a loop-invariant
//! `AddrGlobal` or `ConstInt` base like `0xC000`):
//! 1. Bias `d` by `base` once on entry to the outer loop (`dp = d0 +% base`), eliminating the
//!    per-row `+ base` and duplicate `s` slot / memory-to-memory copy.
//! 2. When `copy.count` is loop-invariant and the outer loop has no other side effects, hoist
//!    the `count != 0` guard to the outer preheader edge and collapse `guard + body + exit`
//!    into a single-block `LDIR` loop.

use aun_ir::cfg::Cfg;
use aun_ir::loop_opt::VolatileCopy;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowStride {
    Const(i64),
    Slot(SlotId),
    Value(ValueId),
}

#[derive(Clone, PartialEq, Eq)]
enum InvBase {
    Global(u32),
    Const(i64),
}

fn match_inv_base(inst: &IrInst) -> Option<InvBase> {
    match inst {
        IrInst::AddrGlobal { global, .. } => Some(InvBase::Global(*global)),
        IrInst::ConstInt { val, .. } => Some(InvBase::Const(*val)),
        _ => None,
    }
}

fn emit_inv_base(base: &InvBase, dst: ValueId, ty: IrType) -> IrInst {
    match *base {
        InvBase::Global(global) => IrInst::AddrGlobal { dst, global },
        InvBase::Const(val) => IrInst::ConstInt { dst, ty, val },
    }
}

/// Checks whether `slot` is never loaded on any path reachable from `out_exit` (ignoring
/// blocks inside `outer_body`).
fn slot_dead_after(
    f: &IrFunction,
    out_exit: BlockId,
    outer_body: &HashSet<BlockId>,
    slot: SlotId,
) -> bool {
    let mut visited: HashSet<BlockId> = HashSet::new();
    let mut work = vec![out_exit];
    while let Some(bid) = work.pop() {
        if !visited.insert(bid) || outer_body.contains(&bid) {
            continue;
        }
        let Some(bb) = f.blocks.iter().find(|b| b.id == bid) else {
            continue;
        };
        if bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::LoadLocal { slot: s, .. } if *s == slot))
        {
            return false;
        }
        match bb.term {
            Terminator::Goto(t) => work.push(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                work.push(then_bb);
                work.push(else_bb);
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    true
}

/// Optimizes a single lowered `VolatileCopy` (`guard -> body(ldir) -> exit`) if it is the sole
/// body of an enclosing row loop with a constant-stride cursor biased by a fixed array base.
pub(super) fn optimize_nested_ldir_row_loop(
    f: &mut IrFunction,
    copy: &VolatileCopy,
    is_speed: bool,
    count_range: Option<(i64, i64)>,
    local_ranges: &HashMap<(u32, SlotId), (i64, i64)>,
) -> bool {
    let cfg = Cfg::build(f);
    let escaped = f.escaped_locals();

    // Find enclosing natural loop with `latch == copy.exit` and either:
    // - 3 blocks `{copy.guard, copy.body, copy.exit}` (`header == copy.guard`), or
    // - 4 blocks `{hdr, copy.guard, copy.body, copy.exit}` where `hdr` has `Goto(copy.guard)`
    //   and `copy.guard` has `hdr` as its sole predecessor.
    let outer_loop = cfg.natural_loops().iter().find_map(|lp| {
        if lp.latch != copy.exit {
            return None;
        }
        if lp.header == copy.guard && lp.body.len() == 3 {
            let expected: HashSet<BlockId> =
                [copy.guard, copy.body, copy.exit].into_iter().collect();
            if lp.body.iter().all(|b| expected.contains(b)) {
                return Some((copy.guard, None, expected));
            }
        }
        if lp.header != copy.guard && lp.body.len() == 4 {
            let hdr_bb = f.blocks.iter().find(|b| b.id == lp.header)?;
            if matches!(hdr_bb.term, Terminator::Goto(t) if t == copy.guard)
                && cfg.preds(copy.guard) == [lp.header]
            {
                let expected: HashSet<BlockId> = [lp.header, copy.guard, copy.body, copy.exit]
                    .into_iter()
                    .collect();
                if lp.body.iter().all(|b| expected.contains(b)) {
                    return Some((lp.header, Some(lp.header), expected));
                }
            }
        }
        None
    });
    let Some((outer_hdr, extra_hdr_opt, outer_body)) = outer_loop else {
        return false;
    };

    // Require single outside predecessor `pre_id` of `outer_hdr`.
    let outside_preds: Vec<BlockId> = cfg
        .preds(outer_hdr)
        .iter()
        .copied()
        .filter(|p| !outer_body.contains(p))
        .collect();
    if outside_preds.len() != 1 {
        return false;
    }
    let pre_id = outside_preds[0];

    let outer_hdr_idx = f.blocks.iter().position(|b| b.id == outer_hdr).unwrap();
    let guard_idx = f.blocks.iter().position(|b| b.id == copy.guard).unwrap();
    let body_idx = f.blocks.iter().position(|b| b.id == copy.body).unwrap();
    let exit_idx = f.blocks.iter().position(|b| b.id == copy.exit).unwrap();
    let pre_idx = f.blocks.iter().position(|b| b.id == pre_id).unwrap();

    // `copy.exit` must terminate with `Branch { cond, then_bb: outer_hdr, else_bb: out_exit }`.
    let Terminator::Branch {
        cond: outer_cond,
        then_bb: exit_then,
        else_bb: out_exit,
    } = f.blocks[exit_idx].term
    else {
        return false;
    };
    if exit_then != outer_hdr || outer_body.contains(&out_exit) {
        return false;
    }

    // `copy.guard` must branch on `count != 0` to `copy.body` / `copy.exit`, or jump
    // unconditionally to `copy.body` when the count is statically nonzero (#743).
    let guard_cond = match f.blocks[guard_idx].term {
        Terminator::Branch {
            cond: guard_cond,
            then_bb: g_then,
            else_bb: g_else,
        } if g_then == copy.body && g_else == copy.exit => Some(guard_cond),
        Terminator::Goto(t) if t == copy.body => None,
        _ => return false,
    };

    // Determine the loop-invariant count slot `eff_count_slot`: either `copy.count` itself (never
    // stored in `outer_body`), or `w_slot` when `copy.guard` copies `copy.count = LoadLocal(w_slot)`
    // (e.g. `let n: u16 = w as u16;` inside the outer loop, #689).
    let mut defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                defs.insert(d, inst.clone());
                def_block.insert(d, bb.id);
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
        }
    }
    let unwrap_cast = |mut v: ValueId| -> ValueId {
        while let Some(IrInst::Cast { val, .. }) = defs.get(&v) {
            v = *val;
        }
        v
    };
    let slot_invariant_in_outer = |sl: SlotId| -> bool {
        !escaped[sl as usize]
            && outer_body.iter().all(|&bid| {
                let bb = f.blocks.iter().find(|b| b.id == bid).unwrap();
                !bb.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == sl))
            })
    };
    // Combined straight-line instructions executed before the `ldir` guard in each outer iteration.
    let mut pre_ldir_insts: Vec<IrInst> = Vec::new();
    if let Some(eh) = extra_hdr_opt {
        let eh_idx = f.blocks.iter().position(|b| b.id == eh).unwrap();
        pre_ldir_insts.extend(f.blocks[eh_idx].insts.iter().cloned());
    }
    pre_ldir_insts.extend(f.blocks[guard_idx].insts.iter().cloned());

    let mut count_copy_slots: Vec<SlotId> = Vec::new();
    let mut cur_cnt = copy.count;
    if copy.const_count.is_some() {
        count_copy_slots.push(copy.count);
    } else {
        for _ in 0..4 {
            if slot_invariant_in_outer(cur_cnt) {
                break;
            }
            if escaped[cur_cnt as usize] {
                return false;
            }
            let other_store = [copy.body, copy.exit].iter().any(|&bid| {
                let bb = f.blocks.iter().find(|b| b.id == bid).unwrap();
                bb.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == cur_cnt))
            });
            if other_store {
                return false;
            }
            let g_stores: Vec<ValueId> = pre_ldir_insts
                .iter()
                .filter_map(|i| match i {
                    IrInst::StoreLocal { slot, val, .. } if *slot == cur_cnt => Some(*val),
                    _ => None,
                })
                .collect();
            if g_stores.len() != 1 {
                return false;
            }
            let Some(IrInst::LoadLocal { slot: w_slot, .. }) = defs.get(&unwrap_cast(g_stores[0]))
            else {
                return false;
            };
            count_copy_slots.push(cur_cnt);
            cur_cnt = *w_slot;
        }
        if !slot_invariant_in_outer(cur_cnt) {
            return false;
        }
    }
    let eff_count_slot = cur_cnt;
    let eff_range = local_ranges.get(&(f.id, eff_count_slot)).copied();
    let count_range = match (count_range, eff_range) {
        (Some((lo1, hi1)), Some((lo2, hi2))) => Some((lo1.max(lo2), hi1.min(hi2))),
        (a, b) => a.or(b),
    };

    // Verify `guard_cond` (when present) is `LoadLocal(copy.count | count_copy_slots | eff_count_slot) != 0`.
    let is_count_val = |v: ValueId| -> bool {
        let u = unwrap_cast(v);
        matches!(defs.get(&u), Some(IrInst::LoadLocal { slot, .. }) if *slot == copy.count || *slot == eff_count_slot || count_copy_slots.contains(slot))
    };
    let guard_cond_ok = match guard_cond {
        None => true,
        Some(gc) => match defs.get(&gc) {
            Some(IrInst::BinOp {
                op: IrBinOp::Ne,
                lhs,
                rhs,
                ..
            }) => {
                (is_count_val(*lhs) && consts.get(rhs) == Some(&0))
                    || (is_count_val(*rhs) && consts.get(lhs) == Some(&0))
            }
            _ => false,
        },
    };
    if !guard_cond_ok {
        return false;
    }

    // Locate `StoreLocal(copy.dst, dst_v)` and `StoreLocal(copy.src, src_v)` in `pre_ldir_insts`.
    let g_insts = pre_ldir_insts.as_slice();
    let Some(dst_v) = g_insts.iter().rev().find_map(|i| {
        matches!(i, IrInst::StoreLocal { slot, .. } if *slot == copy.dst).then(|| match i {
            IrInst::StoreLocal { val, .. } => *val,
            _ => unreachable!(),
        })
    }) else {
        return false;
    };
    let Some(src_v) = g_insts.iter().rev().find_map(|i| {
        matches!(i, IrInst::StoreLocal { slot, .. } if *slot == copy.src).then(|| match i {
            IrInst::StoreLocal { val, .. } => *val,
            _ => unreachable!(),
        })
    }) else {
        return false;
    };

    // Match `v = base +% idx` or `IndexAddr(base, idx, 1)`.
    let match_base_plus_val = |v: ValueId| -> Option<(InvBase, ValueId)> {
        match defs.get(&unwrap_cast(v))? {
            IrInst::IndexAddr {
                base,
                index,
                elem_size: 1,
                ..
            } => Some((match_inv_base(defs.get(&unwrap_cast(*base))?)?, *index)),
            IrInst::BinOp {
                op: IrBinOp::Add,
                lhs,
                rhs,
                ..
            } => {
                if let Some(b) = defs.get(&unwrap_cast(*lhs)).and_then(match_inv_base) {
                    Some((b, *rhs))
                } else {
                    defs.get(&unwrap_cast(*rhs))
                        .and_then(match_inv_base)
                        .map(|b| (b, *lhs))
                }
            }
            _ => None,
        }
    };
    let match_base_plus_slot = |v: ValueId| -> Option<(InvBase, SlotId)> {
        let (b, idx) = match_base_plus_val(v)?;
        let IrInst::LoadLocal { slot, .. } = defs.get(&unwrap_cast(idx))? else {
            return None;
        };
        Some((b, *slot))
    };

    let Some((inv_base, d_slot)) = match_base_plus_slot(dst_v) else {
        return false;
    };
    if escaped[d_slot as usize]
        || d_slot == copy.dst
        || d_slot == copy.src
        || d_slot == copy.count
        || f.locals[d_slot as usize].ty != IrType::Int(IntType::U16)
    {
        return false;
    }
    let d_live_after = !slot_dead_after(f, out_exit, &outer_body, d_slot);

    // Match a constant or loop-invariant `u16` runtime stride operand (#689, #696).
    let match_stride_val = |v: ValueId| -> Option<RowStride> {
        let u = unwrap_cast(v);
        if let Some(&k) = consts.get(&u) {
            return (k != 0).then_some(RowStride::Const(k));
        }
        if let Some(IrInst::LoadLocal { slot, .. }) = defs.get(&u)
            && *slot != d_slot
            && *slot != copy.dst
            && *slot != copy.src
            && f.locals[*slot as usize].ty == IrType::Int(IntType::U16)
            && slot_invariant_in_outer(*slot)
        {
            return Some(RowStride::Slot(*slot));
        }
        if let Some(&dbid) = def_block.get(&u)
            && !outer_body.contains(&dbid)
            && cfg.dominates(dbid, outer_hdr)
        {
            return Some(RowStride::Value(u));
        }
        None
    };

    // Match `src_v` as `dst_v +% stride` (or `base +% (d_slot +% stride)`).
    let match_add_stride = |v: ValueId, target: ValueId| -> Option<RowStride> {
        match defs.get(&unwrap_cast(v))? {
            IrInst::BinOp {
                op: IrBinOp::Add,
                lhs,
                rhs,
                ..
            } => {
                if unwrap_cast(*lhs) == unwrap_cast(target) {
                    match_stride_val(*rhs)
                } else if unwrap_cast(*rhs) == unwrap_cast(target) {
                    match_stride_val(*lhs)
                } else {
                    None
                }
            }
            IrInst::FieldAddr {
                base, byte_offset, ..
            } if unwrap_cast(*base) == unwrap_cast(target) && *byte_offset != 0 => {
                Some(RowStride::Const(i64::from(*byte_offset)))
            }
            IrInst::IndexAddr {
                base,
                index,
                elem_size: 1,
                ..
            } if unwrap_cast(*base) == unwrap_cast(target) => match_stride_val(*index),
            _ => None,
        }
    };

    let stride = if let Some(st) = match_add_stride(src_v, dst_v) {
        st
    } else if let Some((b2, src_idx)) = match_base_plus_val(src_v)
        && b2 == inv_base
    {
        // Either `src_idx` is `LoadLocal(s_load)` stored in `guard` as `(d_slot|s_load) +% stride`,
        // or `src_idx` is directly `(d_slot|s_load) +% stride` (when local forwarding eliminated
        // the reload of `s_load`, #696).
        let (s_val, s_load_opt) = if let Some(IrInst::LoadLocal { slot: s_load, .. }) =
            defs.get(&unwrap_cast(src_idx))
        {
            let Some(sv) = g_insts.iter().rev().find_map(|i| {
                matches!(i, IrInst::StoreLocal { slot, .. } if *slot == *s_load).then(|| match i {
                    IrInst::StoreLocal { val, .. } => *val,
                    _ => unreachable!(),
                })
            }) else {
                return false;
            };
            (sv, Some(*s_load))
        } else {
            let s_load_opt = g_insts.iter().rev().find_map(|i| {
                    matches!(i, IrInst::StoreLocal { val, .. } if unwrap_cast(*val) == unwrap_cast(src_idx))
                        .then(|| match i {
                            IrInst::StoreLocal { slot, .. } => *slot,
                            _ => unreachable!(),
                        })
                });
            (src_idx, s_load_opt)
        };
        let Some(IrInst::BinOp {
            op: IrBinOp::Add,
            lhs,
            rhs,
            ..
        }) = defs.get(&unwrap_cast(s_val))
        else {
            return false;
        };
        let is_cursor_load = |v: ValueId| matches!(defs.get(&unwrap_cast(v)), Some(IrInst::LoadLocal { slot, .. }) if *slot == d_slot || s_load_opt == Some(*slot));
        if is_cursor_load(*lhs)
            && let Some(st) = match_stride_val(*rhs)
        {
            st
        } else if is_cursor_load(*rhs)
            && let Some(st) = match_stride_val(*lhs)
        {
            st
        } else {
            return false;
        }
    } else {
        return false;
    };

    // Verify how `d_slot` is updated in `outer` (either directly `d = d +% stride`, or via
    // `s_slot`: `s_slot = (s_slot | d_slot) +% stride` in `guard` and `d_slot = s_slot` in `exit`).
    let e_insts = &f.blocks[exit_idx].insts;
    let mut s_slot_opt: Option<SlotId> = None;
    let mut d_update_ok = false;

    // Check `StoreLocal(d_slot, val)` in `exit`.
    if let Some(d_new) = e_insts.iter().rev().find_map(|i| {
        matches!(i, IrInst::StoreLocal { slot, .. } if *slot == d_slot).then(|| match i {
            IrInst::StoreLocal { val, .. } => *val,
            _ => unreachable!(),
        })
    }) {
        if let Some(IrInst::LoadLocal { slot: s_slot, .. }) = defs.get(&unwrap_cast(d_new))
            && *s_slot != d_slot
            && !escaped[*s_slot as usize]
            && slot_dead_after(f, out_exit, &outer_body, *s_slot)
        {
            let s_slot = *s_slot;
            // Verify `s_slot` is updated in `guard` as `(d_slot | s_slot) +% stride`.
            let s_step_ok = g_insts.iter().any(|i| {
                let IrInst::StoreLocal { slot, val, .. } = i else {
                    return false;
                };
                if *slot != s_slot {
                    return false;
                }
                let Some(IrInst::BinOp {
                    op: IrBinOp::Add,
                    lhs,
                    rhs,
                    ..
                }) = defs.get(&unwrap_cast(*val))
                else {
                    return false;
                };
                let (base_op, c_op) = if match_stride_val(*rhs) == Some(stride) {
                    (*lhs, *rhs)
                } else if match_stride_val(*lhs) == Some(stride) {
                    (*rhs, *lhs)
                } else {
                    return false;
                };
                let _ = c_op;
                match defs.get(&unwrap_cast(base_op)) {
                    Some(IrInst::LoadLocal { slot: bs, .. }) if *bs == d_slot => true,
                    Some(IrInst::LoadLocal { slot: bs, .. }) if *bs == s_slot => {
                        // Also verify `d_slot` was initialized in `pre` to `s_slot` (e.g. param 0
                        // copied to `d_slot`) or both were initialized to the same value.
                        let pre_init = |sl: SlotId| -> Option<ValueId> {
                            f.blocks[pre_idx].insts.iter().rev().find_map(|pi| {
                                matches!(pi, IrInst::StoreLocal { slot, .. } if *slot == sl).then(
                                    || match pi {
                                        IrInst::StoreLocal { val, .. } => *val,
                                        _ => unreachable!(),
                                    },
                                )
                            })
                        };
                        let d_init = pre_init(d_slot);
                        let s_init = pre_init(s_slot);
                        (s_init.is_some() && s_init == d_init)
                            || d_init.is_some_and(|dv| {
                                matches!(defs.get(&unwrap_cast(dv)), Some(IrInst::LoadLocal { slot, .. }) if *slot == s_slot)
                            })
                    }
                    _ => false,
                }
            });
            if s_step_ok {
                s_slot_opt = Some(s_slot);
                d_update_ok = true;
            }
        } else if let Some(IrInst::BinOp {
            op: IrBinOp::Add,
            lhs,
            rhs,
            ..
        }) = defs.get(&unwrap_cast(d_new))
        {
            let is_d_plus_stride = (matches!(defs.get(&unwrap_cast(*lhs)), Some(IrInst::LoadLocal { slot, .. }) if *slot == d_slot)
                && match_stride_val(*rhs) == Some(stride))
                || (matches!(defs.get(&unwrap_cast(*rhs)), Some(IrInst::LoadLocal { slot, .. }) if *slot == d_slot)
                    && match_stride_val(*lhs) == Some(stride));
            d_update_ok = is_d_plus_stride;
        }
    }
    if !d_update_ok {
        return false;
    }

    // Ensure `guard` and `exit` have NO side effects other than stores to `d_slot`, `s_slot_opt`,
    // `copy.dst`, `copy.src`, and the outer loop counter slot(s) in `exit` (which must be dead
    // outside `outer_body`).
    let mut allowed_guard_stores: HashSet<SlotId> = [copy.dst, copy.src].into_iter().collect();
    allowed_guard_stores.extend(count_copy_slots.iter().copied());
    if let Some(ss) = s_slot_opt {
        allowed_guard_stores.insert(ss);
    }
    for inst in g_insts {
        match inst {
            IrInst::StoreLocal { slot, .. } if allowed_guard_stores.contains(slot) => {}
            IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::BinOp { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. } => {}
            _ => return false,
        }
    }

    let mut exit_counter_insts: Vec<IrInst> = Vec::new();
    for inst in e_insts {
        match inst {
            IrInst::StoreLocal { slot, .. } if *slot == d_slot => {
                // Dropped: replaced by `StoreLocal(d_slot, src)` in the merged loop body.
            }
            IrInst::StoreLocal { slot, .. } => {
                if escaped[*slot as usize] || !slot_dead_after(f, out_exit, &outer_body, *slot) {
                    return false;
                }
                exit_counter_insts.push(inst.clone());
            }
            IrInst::LoadLocal { slot, .. } if Some(*slot) == s_slot_opt => {
                // Only fed `StoreLocal(d_slot, ...)`.
            }
            IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::BinOp { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. } => {
                exit_counter_insts.push(inst.clone());
            }
            _ => return false,
        }
    }
    // Verify `exit_counter_insts` still defines `outer_cond` and does not reference `d_slot`/`s_slot`.
    if !exit_counter_insts
        .iter()
        .any(|i| i.dst() == Some(outer_cond))
    {
        return false;
    }
    if exit_counter_insts.iter().any(|i| {
        matches!(i, IrInst::LoadLocal { slot, .. } if *slot == d_slot || Some(*slot) == s_slot_opt)
    }) {
        return false;
    }

    // Perform the transformation!
    let mut next_val = f.next_val;
    let mut alloc = || {
        let v = next_val;
        next_val += 1;
        v
    };
    let word = IrType::Int(IntType::U16);
    let u8_ty = IrType::Int(IntType::U8);
    let count_ty = f.locals[eff_count_slot as usize].ty.clone();

    let next_bb_id = f.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
    let pre_count_bb = next_bb_id;
    let pre_bias_bb = next_bb_id + 1;
    let unbias_bb = next_bb_id + 2;
    let zero_count_bb = next_bb_id + 3;

    // When `d_slot` is live after the loop (#712), keep the biased loop cursor in a dedicated
    // local slot `dp_slot`, unbias back into `d_slot` on loop exit (`unbias_bb`), and preserve
    // `d_slot` advancement on the cold `count == 0` path (`zero_count_bb`).
    let dp_slot = if d_live_after {
        let id = f.locals.len() as SlotId;
        f.locals.push(LocalSlot {
            id,
            name: format!("__ldir_dp_{id}"),
            ty: word.clone(),
            mutable: true,
        });
        id
    } else {
        d_slot
    };
    let count_proven_nonzero = copy.const_count.is_some()
        || count_range.is_some_and(|(lo, _)| lo >= 1)
        || aun_ir::loop_opt::is_slot_proven_nonzero_at(f, &cfg, pre_id, eff_count_slot);
    let zero_exit_target = if d_live_after {
        zero_count_bb
    } else {
        out_exit
    };
    let loop_exit_target = if d_live_after { unbias_bb } else { out_exit };
    let pre_target = if count_proven_nonzero {
        pre_bias_bb
    } else {
        pre_count_bb
    };

    // 1. Redirect `pre -> outer_hdr` to `pre -> pre_target`.
    match &mut f.blocks[pre_idx].term {
        Terminator::Goto(t) if *t == outer_hdr => *t = pre_target,
        Terminator::Branch {
            then_bb, else_bb, ..
        } => {
            if *then_bb == outer_hdr {
                *then_bb = pre_target;
            }
            if *else_bb == outer_hdr {
                *else_bb = pre_target;
            }
        }
        _ => return false,
    }

    // 2. Build `pre_count_bb`: `if count != 0 { goto pre_bias_bb } else { goto out_exit }`.
    let pc_cnt = alloc();
    let pc_zero = alloc();
    let pc_nz = alloc();
    let pre_count_block = BasicBlock {
        id: pre_count_bb,
        insts: vec![
            IrInst::LoadLocal {
                dst: pc_cnt,
                slot: eff_count_slot,
                ty: count_ty.clone(),
            },
            IrInst::ConstInt {
                dst: pc_zero,
                ty: count_ty.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: pc_nz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: count_ty.clone(),
                lhs: pc_cnt,
                rhs: pc_zero,
                site_id: 0,
            },
        ],
        term: Terminator::Branch {
            cond: pc_nz,
            then_bb: pre_bias_bb,
            else_bb: zero_exit_target,
        },
    };

    // 3. Build `pre_bias_bb`: `dp = d_slot +% base; StoreLocal(dp_slot, dp); Goto(outer_hdr)`.
    let pb_d = alloc();
    let pb_base = alloc();
    let pb_dp = alloc();
    let has_unroll_hint = f.unroll_hints.get(&copy.body).is_some_and(|&p| p > 0)
        || f.unroll_hints.get(&copy.guard).is_some_and(|&p| p > 0)
        || f.unroll_hints.get(&outer_hdr).is_some_and(|&p| p > 0);
    let fn_speed = is_speed || f.is_hot || has_unroll_hint;
    let use_const_ldi = copy
        .const_count
        .is_some_and(|k| (fn_speed && k <= 16) || (!fn_speed && k <= 2));
    let bounded_ldi_max: Option<u16> = if copy.const_count.is_none()
        && fn_speed
        && let Some((lo, hi)) = count_range
        && lo >= 1
        && (1..=16).contains(&hi)
    {
        Some(hi as u16)
    } else {
        None
    };
    let ldi_run_lbl = bounded_ldi_max.map(|_| format!("__aun_ldi_run_{}_{}", f.id, outer_hdr));

    let mut pre_bias_insts = Vec::new();
    if let (Some(max_n), Some(run_lbl)) = (bounded_ldi_max, &ldi_run_lbl) {
        // #743 / #771: Compute computed-entry `ldi` run address ONCE before the row loop
        // (`iy = run_lbl + 2 * (max_n - count)`), emitted BEFORE `dp_slot = d_slot +% base`
        // so `ld (M_dp), hl` lands immediately before `outer_hdr` for `keep_ldir_row_cursor_in_hl`.
        let mut c_val = alloc();
        pre_bias_insts.push(IrInst::LoadLocal {
            dst: c_val,
            slot: eff_count_slot,
            ty: count_ty.clone(),
        });
        if count_ty != u8_ty {
            let narrowed = alloc();
            pre_bias_insts.push(IrInst::Cast {
                dst: narrowed,
                val: c_val,
                from_ty: count_ty.clone(),
                to_ty: u8_ty.clone(),
            });
            c_val = narrowed;
        }
        pre_bias_insts.push(IrInst::InlineAsm(Box::new(InlineAsmInst {
            template: format!(
                "ld a, {max_n}\nsub e\nadd a, a\nld e, a\nld d, 0\nld iy, {run_lbl}\nadd iy, de"
            ),
            inputs: vec![("e".to_string(), c_val, u8_ty.clone())],
            outputs: vec![],
            dst: None,
            clobbers: Some(["af", "de", "iy"].map(String::from).into()),
        })));
    }
    pre_bias_insts.extend([
        IrInst::LoadLocal {
            dst: pb_d,
            slot: d_slot,
            ty: word.clone(),
        },
        emit_inv_base(&inv_base, pb_base, word.clone()),
        IrInst::BinOp {
            dst: pb_dp,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: word.clone(),
            lhs: pb_d,
            rhs: pb_base,
            site_id: 0,
        },
        IrInst::StoreLocal {
            slot: dp_slot,
            val: pb_dp,
            ty: word.clone(),
        },
    ]);
    let pre_bias_block = BasicBlock {
        id: pre_bias_bb,
        insts: pre_bias_insts,
        term: Terminator::Goto(outer_hdr),
    };

    // 4. Build merged single-block loop body in `outer_hdr`.
    let lp_dst = alloc();
    let lp_stride = alloc();
    let lp_src = alloc();
    let mut merged_insts = vec![IrInst::LoadLocal {
        dst: lp_dst,
        slot: dp_slot,
        ty: word.clone(),
    }];
    let stride_val = match stride {
        RowStride::Const(val) => {
            merged_insts.push(IrInst::ConstInt {
                dst: lp_stride,
                ty: word.clone(),
                val,
            });
            lp_stride
        }
        RowStride::Slot(slot) => {
            merged_insts.push(IrInst::LoadLocal {
                dst: lp_stride,
                slot,
                ty: word.clone(),
            });
            lp_stride
        }
        RowStride::Value(v) => v,
    };
    merged_insts.push(IrInst::BinOp {
        dst: lp_src,
        op: IrBinOp::Add,
        mode: ArithMode::Wrapping,
        ty: word.clone(),
        lhs: lp_dst,
        rhs: stride_val,
        site_id: 0,
    });
    merged_insts.push(IrInst::StoreLocal {
        slot: dp_slot,
        val: lp_src,
        ty: word.clone(),
    });
    let mut inputs = vec![
        ("de".to_string(), lp_dst, word.clone()),
        ("hl".to_string(), lp_src, word.clone()),
    ];
    let template: String = if let Some(k) = copy.const_count {
        if use_const_ldi {
            super::ldi_run_template(k)
        } else {
            let c_val = alloc();
            merged_insts.push(IrInst::ConstInt {
                dst: c_val,
                ty: word.clone(),
                val: i64::from(k),
            });
            inputs.push(("bc".to_string(), c_val, word.clone()));
            "ldir".into()
        }
    } else if let (Some(max_n), Some(run_lbl)) = (bounded_ldi_max, &ldi_run_lbl) {
        format!("jp (iy)\n{run_lbl}:\n{}", super::ldi_run_template(max_n))
    } else if count_ty == u8_ty {
        let c_val = alloc();
        let z_val = alloc();
        merged_insts.push(IrInst::LoadLocal {
            dst: c_val,
            slot: eff_count_slot,
            ty: u8_ty.clone(),
        });
        merged_insts.push(IrInst::ConstInt {
            dst: z_val,
            ty: u8_ty.clone(),
            val: 0,
        });
        inputs.push(("c".to_string(), c_val, u8_ty.clone()));
        inputs.push(("b".to_string(), z_val, u8_ty));
        "ldir".into()
    } else {
        let mut c_val = alloc();
        merged_insts.push(IrInst::LoadLocal {
            dst: c_val,
            slot: eff_count_slot,
            ty: count_ty.clone(),
        });
        if count_ty != word {
            let widened = alloc();
            merged_insts.push(IrInst::Cast {
                dst: widened,
                val: c_val,
                from_ty: count_ty,
                to_ty: word.clone(),
            });
            c_val = widened;
        }
        inputs.push(("bc".to_string(), c_val, word.clone()));
        "ldir".into()
    };
    merged_insts.push(IrInst::InlineAsm(Box::new(InlineAsmInst {
        template,
        inputs,
        outputs: vec![],
        dst: None,
        clobbers: Some(["af", "bc", "de", "hl"].map(String::from).into()),
    })));
    let extra_live_blocks: Vec<BasicBlock> = if d_live_after {
        // Unbias `dp_slot` back into `d_slot` on loop exit.
        let ub_dp = alloc();
        let ub_base = alloc();
        let ub_d = alloc();
        let unbias_block = BasicBlock {
            id: unbias_bb,
            insts: vec![
                IrInst::LoadLocal {
                    dst: ub_dp,
                    slot: dp_slot,
                    ty: word.clone(),
                },
                emit_inv_base(&inv_base, ub_base, word.clone()),
                IrInst::BinOp {
                    dst: ub_d,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: word.clone(),
                    lhs: ub_dp,
                    rhs: ub_base,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    slot: d_slot,
                    val: ub_d,
                    ty: word.clone(),
                },
            ],
            term: Terminator::Goto(out_exit),
        };
        // Cold `count == 0` fallback loop that still advances `d_slot` across all rows.
        let zc_d = alloc();
        let zc_stride_dst = alloc();
        let zc_next = alloc();
        let mut zc_insts = vec![IrInst::LoadLocal {
            dst: zc_d,
            slot: d_slot,
            ty: word.clone(),
        }];
        let zc_stride_val = match stride {
            RowStride::Const(val) => {
                zc_insts.push(IrInst::ConstInt {
                    dst: zc_stride_dst,
                    ty: word.clone(),
                    val,
                });
                zc_stride_dst
            }
            RowStride::Slot(slot) => {
                zc_insts.push(IrInst::LoadLocal {
                    dst: zc_stride_dst,
                    slot,
                    ty: word.clone(),
                });
                zc_stride_dst
            }
            RowStride::Value(v) => v,
        };
        zc_insts.push(IrInst::BinOp {
            dst: zc_next,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: word.clone(),
            lhs: zc_d,
            rhs: zc_stride_val,
            site_id: 0,
        });
        zc_insts.push(IrInst::StoreLocal {
            slot: d_slot,
            val: zc_next,
            ty: word.clone(),
        });
        let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
        for ci in &exit_counter_insts {
            let mut cloned = ci.clone();
            cloned.for_each_use_mut(|v| {
                if let Some(&nv) = val_map.get(v) {
                    *v = nv;
                }
            });
            if let Some(d) = cloned.dst_mut() {
                let nv = alloc();
                val_map.insert(*d, nv);
                *d = nv;
            }
            zc_insts.push(cloned);
        }
        let zc_cond = val_map.get(&outer_cond).copied().unwrap_or(outer_cond);
        let zero_count_block = BasicBlock {
            id: zero_count_bb,
            insts: zc_insts,
            term: Terminator::Branch {
                cond: zc_cond,
                then_bb: zero_count_bb,
                else_bb: out_exit,
            },
        };
        vec![unbias_block, zero_count_block]
    } else {
        Vec::new()
    };

    merged_insts.extend(exit_counter_insts);

    f.blocks[outer_hdr_idx].insts = merged_insts;
    f.blocks[outer_hdr_idx].term = Terminator::Branch {
        cond: outer_cond,
        then_bb: outer_hdr,
        else_bb: loop_exit_target,
    };
    f.next_val = next_val;

    // Insert preheader blocks right before `outer_hdr`, append `unbias_bb` right after `outer_hdr`
    // (so `djnz` falls straight into `unbias_bb`), and drop unreachable blocks.
    let mut extra_iter = extra_live_blocks.into_iter();
    if let Some(unbias_block) = extra_iter.next() {
        f.blocks.insert(outer_hdr_idx + 1, unbias_block);
    }
    if !count_proven_nonzero && let Some(zero_count_block) = extra_iter.next() {
        f.blocks.push(zero_count_block);
    }
    f.blocks.insert(outer_hdr_idx, pre_bias_block);
    if !count_proven_nonzero {
        f.blocks.insert(outer_hdr_idx, pre_count_block);
    }
    let mut drop_ids: HashSet<BlockId> = [copy.body, copy.exit].into_iter().collect();
    if extra_hdr_opt.is_some() {
        drop_ids.insert(copy.guard);
    }
    f.blocks.retain(|b| !drop_ids.contains(&b.id));
    let _ = body_idx;

    // Drop any dead stores to `s_slot_opt`, `copy.dst`, `copy.src` if they are no longer read.
    for dead_slot in [Some(copy.dst), Some(copy.src), s_slot_opt]
        .into_iter()
        .flatten()
    {
        let still_read = f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == dead_slot))
        });
        if !still_read {
            for b in &mut f.blocks {
                b.insts.retain(
                    |i| !matches!(i, IrInst::StoreLocal { slot, .. } if *slot == dead_slot),
                );
            }
        }
    }

    true
}
