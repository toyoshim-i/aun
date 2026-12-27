//! Runtime-bound `0u8..bound` countdown loop conversion (#684).

use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

use super::countdown::slot_live_out_at_any_exit;

/// Returns `true` when `hdr_insts` is a top-tested `u8` countdown guard (`rem != 0` or `rem > 0`)
/// and `latch_insts` ends with `rem = rem -% 1`, so rotating `hdr_insts` into `latch` turns a
/// multi-block `while rem != 0 { if ... { ... } rem -%= 1; }` loop into a bottom-tested
/// `djnz`-eligible countdown loop (#952).
pub(super) fn is_u8_countdown_header_and_latch(
    func: &IrFunction,
    body: &BTreeSet<BlockId>,
    hdr_insts: &[IrInst],
    latch_id: BlockId,
    latch_insts: &[IrInst],
) -> bool {
    let Some(IrInst::BinOp {
        op: cmp_op @ (IrBinOp::Ne | IrBinOp::Gt | IrBinOp::Lt),
        ty: IrType::Int(IntType::U8),
        lhs,
        rhs,
        ..
    }) = hdr_insts.last()
    else {
        return false;
    };
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
        }
    }
    let val_op = if consts.get(rhs) == Some(&0) && matches!(cmp_op, IrBinOp::Ne | IrBinOp::Gt) {
        *lhs
    } else if consts.get(lhs) == Some(&0) && matches!(cmp_op, IrBinOp::Ne | IrBinOp::Lt) {
        *rhs
    } else {
        return false;
    };
    let Some((hdr_load_dst, rem_slot)) = hdr_insts.iter().find_map(|i| match i {
        IrInst::LoadLocal {
            dst,
            slot,
            ty: IrType::Int(IntType::U8),
        } if *dst == val_op => Some((*dst, *slot)),
        _ => None,
    }) else {
        return false;
    };
    // Find the sole `StoreLocal(rem_slot, dec)` in `body` (must be in `latch_insts`) where
    // `dec = BinOp(Sub, U8, cur, 1)` and `cur` is either `hdr_load_dst` or a `LoadLocal(rem_slot)`
    // earlier in `latch_insts` (handles other Phi stores interleaved by `destruct_ssa`, #952).
    let mut store_count = 0usize;
    let mut latch_store: Option<(usize, ValueId)> = None;
    for bb in &func.blocks {
        if !body.contains(&bb.id) {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal {
                slot,
                val,
                ty: IrType::Int(IntType::U8),
            } = inst
                && *slot == rem_slot
            {
                store_count += 1;
                if bb.id != latch_id {
                    return false;
                }
                latch_store = Some((ii, *val));
            }
        }
    }
    let Some((st_ii, dec_val)) = latch_store else {
        return false;
    };
    if store_count != 1 {
        return false;
    }
    let Some((
        sub_ii,
        IrInst::BinOp {
            op: IrBinOp::Sub,
            ty: IrType::Int(IntType::U8),
            lhs: sub_l,
            rhs: sub_r,
            ..
        },
    )) = latch_insts[..st_ii]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, i)| i.dst() == Some(dec_val))
    else {
        return false;
    };
    if consts.get(sub_r) != Some(&1) {
        return false;
    }
    *sub_l == hdr_load_dst
        || latch_insts[..sub_ii].iter().any(|i| {
            matches!(
                i,
                IrInst::LoadLocal {
                    dst,
                    slot,
                    ty: IrType::Int(IntType::U8),
                } if *dst == *sub_l && *slot == rem_slot
            )
        })
}

/// Rematerializes any header `LoadLocal` values used inside `body` (not outside `body`) at the
/// start of `then_bb` so non-Phi loop rotation remains valid when the loop body reads the
/// header-loaded counter directly (e.g. `while rem != 0 { if (rem ^ p) & 4 == 0 { .. } rem -= 1; }`).
pub(super) fn rematerialize_header_loads_into_then_bb(
    func: &mut IrFunction,
    bb_idx_map: &HashMap<BlockId, usize>,
    header: BlockId,
    then_bb: BlockId,
    body: &BTreeSet<BlockId>,
    hdr_loads_in_body: &[(ValueId, SlotId, IrType)],
    next_val: &mut ValueId,
) {
    if hdr_loads_in_body.is_empty() {
        return;
    }
    let Some(&then_idx) = bb_idx_map.get(&then_bb) else {
        return;
    };
    let mut remap: HashMap<ValueId, ValueId> = HashMap::with_capacity(hdr_loads_in_body.len());
    let mut new_loads = Vec::with_capacity(hdr_loads_in_body.len());
    for (old_v, slot, ty) in hdr_loads_in_body {
        let nv = *next_val;
        *next_val += 1;
        remap.insert(*old_v, nv);
        new_loads.push(IrInst::LoadLocal {
            dst: nv,
            slot: *slot,
            ty: ty.clone(),
        });
    }
    let phi_end = func.blocks[then_idx]
        .insts
        .iter()
        .position(|i| !matches!(i, IrInst::Phi { .. }))
        .unwrap_or(func.blocks[then_idx].insts.len());
    func.blocks[then_idx]
        .insts
        .splice(phi_end..phi_end, new_loads);
    for &bid in body {
        if bid == header {
            continue;
        }
        if let Some(&bi) = bb_idx_map.get(&bid) {
            for inst in &mut func.blocks[bi].insts {
                inst.for_each_use_mut(|v| {
                    if let Some(&nv) = remap.get(v) {
                        *v = nv;
                    }
                });
            }
            match &mut func.blocks[bi].term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&nv) = remap.get(v) {
                        *v = nv;
                    }
                }
                _ => {}
            }
        }
    }
}

/// Converts rotated `0u8..bound` loops with a runtime loop-invariant `u8` bound slot and a
/// dead induction variable into `u8` countdowns
/// (`rem = bound; if rem != 0 { do { ..; rem -= 1 } while rem != 0 }`)
/// so the bound is not reloaded from memory on every outer iteration (#684).
pub(super) fn convert_runtime_u8_trip_counters_to_countdown(func: &mut IrFunction) -> bool {
    let mut any_changed = false;
    let mut processed: HashSet<BlockId> = HashSet::new();
    loop {
        let cfg = cfg::Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let e = by_header.entry(lp.header).or_default();
            e.0.push(lp.latch);
            e.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));
        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let guard_id = outside_preds[0];
        let bb_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let (Some(&latch_idx), Some(&guard_idx)) = (bb_idx.get(&latch), bb_idx.get(&guard_id))
        else {
            continue;
        };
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
        let Terminator::Branch {
            cond: g_cond,
            then_bb: g_then,
            else_bb: g_else,
        } = func.blocks[guard_idx].term
        else {
            continue;
        };
        if g_then != header || g_else != else_bb {
            continue;
        }
        // Leave single-block volatile-copy loops (both a volatile load and a volatile store)
        // intact so backend `volatile_copy` can lower them directly to Z80 `LDIR`
        // (#666, #678, #679, #680), while allowing non-copy loops with volatile stores (#695)
        // to rotate into runtime `u8` countdowns.
        if body.len() == 1 {
            let insts = &func.blocks[latch_idx].insts;
            let has_vol_load = insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadPtr { volatile: true, .. }));
            let has_vol_store = insts
                .iter()
                .any(|i| matches!(i, IrInst::StorePtr { volatile: true, .. }));
            if has_vol_load && has_vol_store {
                continue;
            }
        }
        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut global_ptr: HashMap<ValueId, (u32, u16)> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        global_ptr.insert(*dst, (*global, 0));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(g, off)) = global_ptr.get(base)
                            && let Some(noff) = off.checked_add(*byte_offset)
                        {
                            global_ptr.insert(*dst, (g, noff));
                        }
                    }
                    _ => {}
                }
            }
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BoundSource {
            Local(SlotId),
            GlobalByte(u32, u16),
        }
        // Match `iv = iv +% 1; iv < bound` in `latch`.
        let l_insts = &func.blocks[latch_idx].insts;
        let Some(l_cmp_i) = l_insts.iter().rposition(|i| i.dst() == Some(l_cond)) else {
            continue;
        };
        let IrInst::BinOp {
            op: IrBinOp::Lt,
            ty: IrType::Int(IntType::U8),
            lhs: l_lhs,
            rhs: l_rhs,
            ..
        } = l_insts[l_cmp_i]
        else {
            continue;
        };
        let Some(bound_src) = l_insts[..l_cmp_i]
            .iter()
            .rev()
            .find(|i| i.dst() == Some(l_rhs))
            .and_then(|inst| match inst {
                IrInst::LoadLocal {
                    slot,
                    ty: IrType::Int(IntType::U8),
                    ..
                } if !escaped[*slot as usize] => Some(BoundSource::Local(*slot)),
                IrInst::LoadPtr {
                    addr,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                    ..
                } => global_ptr
                    .get(addr)
                    .map(|&(g, off)| BoundSource::GlobalByte(g, off)),
                _ => None,
            })
        else {
            continue;
        };
        // Locate `StoreLocal(iv_slot, next)` and `next = LoadLocal(iv_slot) +% 1`.
        let iv_info = l_insts[..l_cmp_i]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(si, i)| {
                let IrInst::StoreLocal {
                    slot: iv_slot,
                    val: next,
                    ty: IrType::Int(IntType::U8),
                } = *i
                else {
                    return None;
                };
                if bound_src == BoundSource::Local(iv_slot) || escaped[iv_slot as usize] {
                    return None;
                }
                let lhs_ok = l_lhs == next
                    || l_insts[si + 1..l_cmp_i].iter().any(|li| {
                        matches!(li, IrInst::LoadLocal { dst, slot, .. } if *dst == l_lhs && *slot == iv_slot)
                    });
                if !lhs_ok {
                    return None;
                }
                let (ai, add_inst) = l_insts[..si]
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, x)| x.dst() == Some(next))?;
                let IrInst::BinOp {
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    lhs: inc_l,
                    rhs: inc_r,
                    ..
                } = *add_inst
                else {
                    return None;
                };
                let cur_v = if consts.get(&inc_r) == Some(&1) {
                    inc_l
                } else if consts.get(&inc_l) == Some(&1) {
                    inc_r
                } else {
                    return None;
                };
                let cur_ok = l_insts[..ai].iter().any(|li| {
                    matches!(li, IrInst::LoadLocal { dst, slot, .. } if *dst == cur_v && *slot == iv_slot)
                });
                cur_ok.then_some((iv_slot, si, cur_v, next))
            });
        let Some((iv_slot, latch_store_i, cur_v, next_v)) = iv_info else {
            continue;
        };
        // Ensure `bound_src` is loop-invariant and `iv_slot` is dead everywhere except latch step/cmp.
        let mut ok = !slot_live_out_at_any_exit(func, &cfg, &body, iv_slot);
        let mut iv_loads_in_latch = 0usize;
        for &bid in &body {
            let Some(&bi) = bb_idx.get(&bid) else {
                ok = false;
                break;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, .. } if bound_src == BoundSource::Local(*slot) => {
                        ok = false;
                    }
                    IrInst::StorePtr { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::PoolAlloc { .. }
                    | IrInst::PoolFree { .. }
                    | IrInst::QueuePush { .. }
                    | IrInst::QueuePop { .. }
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. }
                        if matches!(bound_src, BoundSource::GlobalByte(..)) =>
                    {
                        ok = false;
                    }
                    IrInst::StoreLocal { slot, .. }
                        if *slot == iv_slot && (bid != latch || ii != latch_store_i) =>
                    {
                        ok = false;
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                        if bid == latch && (*dst == cur_v || *dst == l_lhs) {
                            iv_loads_in_latch += 1;
                        } else {
                            ok = false;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ok || iv_loads_in_latch == 0 {
            continue;
        }
        // Verify guard checks `(K | LoadLocal(iv_slot)) < LoadLocal(bound_slot)` with
        // constant `iv_slot = K` (`0 <= K < 255`).
        let g_insts = &func.blocks[guard_idx].insts;
        let Some(g_cmp_i) = g_insts.iter().rposition(|i| i.dst() == Some(g_cond)) else {
            continue;
        };
        let IrInst::BinOp {
            op: IrBinOp::Lt,
            ty: IrType::Int(IntType::U8),
            lhs: g_lhs,
            rhs: g_rhs,
            ..
        } = g_insts[g_cmp_i]
        else {
            continue;
        };
        let g_rhs_ok = g_insts[..g_cmp_i]
            .iter()
            .rev()
            .find(|i| i.dst() == Some(g_rhs))
            .is_some_and(|i| match (bound_src, i) {
                (BoundSource::Local(bs), IrInst::LoadLocal { slot, .. }) => *slot == bs,
                (
                    BoundSource::GlobalByte(bg, boff),
                    IrInst::LoadPtr {
                        addr,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                        ..
                    },
                ) => global_ptr.get(addr) == Some(&(bg, boff)),
                _ => false,
            });
        let g_lhs_load = g_insts[..g_cmp_i].iter().rposition(|i| {
            matches!(i, IrInst::LoadLocal { dst, slot, .. } if *dst == g_lhs && *slot == iv_slot)
        });
        let g_lhs_const = consts
            .get(&g_lhs)
            .copied()
            .filter(|&v| (0..255).contains(&v));
        if !g_rhs_ok || (g_lhs_load.is_none() && g_lhs_const.is_none()) {
            continue;
        }
        let find_init = |insts: &[IrInst]| -> Option<(usize, i64)> {
            insts.iter().enumerate().rev().find_map(|(si, i)| {
                let IrInst::StoreLocal { slot, val, .. } = i else {
                    return None;
                };
                if *slot != iv_slot {
                    return None;
                }
                let k = consts
                    .get(val)
                    .copied()
                    .filter(|&v| (0..255).contains(&v))?;
                if g_lhs_load.is_none() && g_lhs_const != Some(k) {
                    return None;
                }
                Some((si, k))
            })
        };
        let init_loc = if let Some((si, k)) = find_init(&g_insts[..g_lhs_load.unwrap_or(g_cmp_i)]) {
            Some((guard_idx, si, k, true))
        } else {
            // Walk up at most 2 single-predecessor blocks (e.g. `bb0 (iv=0, br front) -> pre -> guard`
            // after loop unswitching, #697), stopping if any intermediate block writes `iv_slot`.
            let mut cur_id = guard_id;
            let mut all_goto = true;
            let mut found = None;
            for _ in 0..2 {
                if cfg.preds(cur_id).len() != 1 {
                    break;
                }
                let pre_id = cfg.preds(cur_id)[0];
                let Some(&pi) = bb_idx.get(&pre_id) else {
                    break;
                };
                let is_goto = matches!(func.blocks[pi].term, Terminator::Goto(t) if t == cur_id);
                let is_branch = matches!(
                    func.blocks[pi].term,
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } if then_bb == cur_id || else_bb == cur_id
                );
                if !is_goto && !is_branch {
                    break;
                }
                all_goto &= is_goto;
                if let Some((si, k)) = find_init(&func.blocks[pi].insts) {
                    found = Some((pi, si, k, all_goto));
                    break;
                }
                if func.blocks[pi]
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot))
                {
                    break;
                }
                cur_id = pre_id;
            }
            found
        };
        let Some((init_bi, init_ii, init_val, drop_init)) = init_loc else {
            continue;
        };
        // Ensure `cur_v`, `next_v`, `l_lhs`, `l_cond` have no unexpected external uses.
        let drop_l: HashSet<ValueId> = [cur_v, next_v, l_lhs, l_cond].into_iter().collect();
        let mut ext_use = false;
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                let is_l = bi == latch_idx
                    && (ii == latch_store_i || inst.dst().is_some_and(|d| drop_l.contains(&d)));
                if !is_l {
                    inst.for_each_use(|v| {
                        if drop_l.contains(&v) {
                            ext_use = true;
                        }
                    });
                }
            }
            if bi != latch_idx
                && matches!(bb.term, Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if drop_l.contains(&v))
            {
                ext_use = true;
            }
        }
        if ext_use {
            continue;
        }

        // Rewrite guard: `b = LoadLocal(bound_slot); StoreLocal(iv_slot, b); g_cond = (b != 0)`.
        let u8_ty = IrType::Int(IntType::U8);
        let mut nv = func.next_val;
        let mut alloc = || {
            let v = nv;
            nv += 1;
            v
        };
        if drop_init && init_bi != guard_idx {
            func.blocks[init_bi].insts.remove(init_ii);
        }
        let g_b = alloc();
        let g_bb = &mut func.blocks[guard_idx];
        let mut new_g = Vec::with_capacity(g_bb.insts.len() + 5);
        for (ii, inst) in g_bb.insts.drain(..).enumerate() {
            if (init_bi == guard_idx && ii == init_ii) || ii == g_cmp_i {
                continue;
            }
            new_g.push(inst);
        }
        match bound_src {
            BoundSource::Local(bound_slot) => {
                new_g.push(IrInst::LoadLocal {
                    dst: g_b,
                    slot: bound_slot,
                    ty: u8_ty.clone(),
                });
            }
            BoundSource::GlobalByte(g, off) => {
                let ga = alloc();
                new_g.push(IrInst::AddrGlobal { dst: ga, global: g });
                let ptr_v = if off == 0 {
                    ga
                } else {
                    let fa = alloc();
                    new_g.push(IrInst::FieldAddr {
                        dst: fa,
                        base: ga,
                        byte_offset: off,
                    });
                    fa
                };
                new_g.push(IrInst::LoadPtr {
                    dst: g_b,
                    addr: ptr_v,
                    ty: u8_ty.clone(),
                    volatile: false,
                });
            }
        }
        let g_cond_new = if init_val == 0 {
            let g_z = alloc();
            let g_nz = alloc();
            new_g.extend([
                IrInst::StoreLocal {
                    slot: iv_slot,
                    val: g_b,
                    ty: u8_ty.clone(),
                },
                IrInst::ConstInt {
                    dst: g_z,
                    ty: u8_ty.clone(),
                    val: 0,
                },
                IrInst::BinOp {
                    dst: g_nz,
                    op: IrBinOp::Ne,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: g_b,
                    rhs: g_z,
                    site_id: 0,
                },
            ]);
            g_nz
        } else {
            let g_k = alloc();
            let g_rem = alloc();
            let g_gt = alloc();
            new_g.extend([
                IrInst::ConstInt {
                    dst: g_k,
                    ty: u8_ty.clone(),
                    val: init_val,
                },
                IrInst::BinOp {
                    dst: g_rem,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: g_b,
                    rhs: g_k,
                    site_id: 0,
                },
                IrInst::StoreLocal {
                    slot: iv_slot,
                    val: g_rem,
                    ty: u8_ty.clone(),
                },
                IrInst::BinOp {
                    dst: g_gt,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: g_k,
                    rhs: g_b,
                    site_id: 0,
                },
            ]);
            g_gt
        };
        g_bb.insts = new_g;
        g_bb.term = Terminator::Branch {
            cond: g_cond_new,
            then_bb: header,
            else_bb,
        };

        // Rewrite latch: `c = LoadLocal(iv_slot); d = c -% 1; StoreLocal(iv_slot, d); d != 0`.
        let c_ld = alloc();
        let c_1 = alloc();
        let c_dec = alloc();
        let c_0 = alloc();
        let c_nz = alloc();
        let l_bb = &mut func.blocks[latch_idx];
        let mut new_l = Vec::with_capacity(l_bb.insts.len() + 2);
        for (ii, inst) in l_bb.insts.drain(..).enumerate() {
            if ii == latch_store_i || inst.dst().is_some_and(|d| drop_l.contains(&d)) {
                continue;
            }
            new_l.push(inst);
        }
        new_l.extend([
            IrInst::LoadLocal {
                dst: c_ld,
                slot: iv_slot,
                ty: u8_ty.clone(),
            },
            IrInst::ConstInt {
                dst: c_1,
                ty: u8_ty.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: c_dec,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: c_ld,
                rhs: c_1,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: iv_slot,
                val: c_dec,
                ty: u8_ty.clone(),
            },
            IrInst::ConstInt {
                dst: c_0,
                ty: u8_ty.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: c_nz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: c_dec,
                rhs: c_0,
                site_id: 0,
            },
        ]);
        l_bb.insts = new_l;
        l_bb.term = Terminator::Branch {
            cond: c_nz,
            then_bb,
            else_bb,
        };
        func.next_val = nv;
        any_changed = true;
    }
    any_changed
}

/// Simplifies unsigned `0 < rhs` / `iv < rhs` branch guards where `iv` is provably `0`
/// (from a preceding `StoreLocal(iv, 0)` in the same block or its unique `Goto` predecessor)
/// into `rhs != 0` (#626). Runs after countdown conversion so `countdown_u8_rt` sees the
/// canonical `0 < bound` guard first, and before `nonzero_guard`.
pub fn simplify_zero_init_unsigned_guards(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = cfg::Cfg::build(func);
    let escaped = func.escaped_locals();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            inst.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        match bb.term {
            Terminator::Return(Some(u)) | Terminator::Branch { cond: u, .. } => {
                *use_counts.entry(u).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    let bb_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    struct GuardRewrite {
        bi: usize,
        cmp_i: usize,
        drop_load: Option<usize>,
        dst: ValueId,
        rhs: ValueId,
        ty: IrType,
        site_id: u16,
    }
    let mut rewrites: Vec<GuardRewrite> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let Terminator::Branch { cond, .. } = bb.term else {
            continue;
        };
        let Some(cmp_i) = bb.insts.iter().rposition(|i| i.dst() == Some(cond)) else {
            continue;
        };
        let IrInst::BinOp {
            dst,
            op: IrBinOp::Lt,
            ty: ty @ IrType::Int(IntType::U8),
            lhs,
            rhs,
            site_id,
            ..
        } = &bb.insts[cmp_i]
        else {
            continue;
        };
        let mut drop_load: Option<usize> = None;
        let lhs_is_zero = if consts.get(lhs) == Some(&0) {
            true
        } else if let Some(li) = bb.insts[..cmp_i]
            .iter()
            .rposition(|i| i.dst() == Some(*lhs))
            && let IrInst::LoadLocal { slot, .. } = bb.insts[li]
            && !escaped.get(slot as usize).copied().unwrap_or(true)
        {
            // Check latest store to `slot` before `li` in `bb`, or in unique `Goto` predecessor.
            let mut found_zero = false;
            let mut saw_store = false;
            for inst in bb.insts[..li].iter().rev() {
                if let IrInst::StoreLocal { slot: s, val, .. } = inst
                    && *s == slot
                {
                    saw_store = true;
                    found_zero = consts.get(val) == Some(&0);
                    break;
                }
            }
            if !saw_store {
                let preds = cfg.reachable_preds(bb.id);
                if preds.len() == 1
                    && let Some(&pi) = bb_idx.get(&preds[0])
                    && matches!(func.blocks[pi].term, Terminator::Goto(t) if t == bb.id)
                {
                    for inst in func.blocks[pi].insts.iter().rev() {
                        if let IrInst::StoreLocal { slot: s, val, .. } = inst
                            && *s == slot
                        {
                            found_zero = consts.get(val) == Some(&0);
                            break;
                        }
                    }
                }
            }
            if found_zero && use_counts.get(lhs).copied() == Some(1) {
                drop_load = Some(li);
            }
            found_zero
        } else {
            false
        };
        if lhs_is_zero {
            rewrites.push(GuardRewrite {
                bi,
                cmp_i,
                drop_load,
                dst: *dst,
                rhs: *rhs,
                ty: ty.clone(),
                site_id: *site_id,
            });
        }
    }
    if rewrites.is_empty() {
        return false;
    }
    let mut next_val = func.next_val;
    for GuardRewrite {
        bi,
        cmp_i,
        drop_load,
        dst,
        rhs,
        ty,
        site_id,
    } in rewrites
    {
        let zero_v = next_val;
        next_val += 1;
        let bb = &mut func.blocks[bi];
        bb.insts[cmp_i] = IrInst::BinOp {
            dst,
            op: IrBinOp::Ne,
            mode: ArithMode::Wrapping,
            ty: ty.clone(),
            lhs: rhs,
            rhs: zero_v,
            site_id,
        };
        bb.insts.insert(
            cmp_i,
            IrInst::ConstInt {
                dst: zero_v,
                ty,
                val: 0,
            },
        );
        if let Some(li) = drop_load {
            bb.insts.remove(li);
        }
    }
    func.next_val = next_val;
    true
}

/// Normalizes `1..=256`-iteration `u8` countdown loops of the form
/// `loop { body; if rem == 0 { break; } rem = rem -% 1; }` into standard post-decrement
/// countdown form (`rem = rem +% 1` in preheader; `rem = rem -% 1; if rem != 0 { goto header }`
/// at the tail) so Z80 lowers them directly to `djnz` (and 6502/MCS-51/etc. to `dex; bne` /
/// `djnz`) without a separate zero-check block (#838, #839).
pub(super) fn normalize_u8_countdown_break_loops(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = cfg::Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let e = by_header.entry(lp.header).or_default();
            e.0.push(lp.latch);
            e.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));
        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed.insert(header);

        if latch == header {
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
        let pre_id = outside_preds[0];
        let bb_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let (Some(&pre_idx), Some(&latch_idx)) = (bb_idx.get(&pre_id), bb_idx.get(&latch)) else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }
        if !matches!(func.blocks[latch_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }
        let latch_preds = cfg.reachable_preds(latch);
        if latch_preds.len() != 1 {
            continue;
        }
        let test_id = latch_preds[0];
        if !body.contains(&test_id) {
            continue;
        }
        let Some(&test_idx) = bb_idx.get(&test_id) else {
            continue;
        };
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[test_idx].term
        else {
            continue;
        };
        let (break_on_true, exit_bb) = if else_bb == latch && !body.contains(&then_bb) {
            (true, then_bb)
        } else if then_bb == latch && !body.contains(&else_bb) {
            (false, else_bb)
        } else {
            continue;
        };

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
            }
        }

        // Verify `latch` decrements `rem_slot` (`u8`) by 1, optionally alongside pure
        // `LoadLocal`/`StoreLocal` backedge copies to non-escaped slots dead at loop exit.
        let l_insts = &func.blocks[latch_idx].insts;
        let mut l_sub_idx: Option<usize> = None;
        let mut l_load_idx: Option<usize> = None;
        let mut l_store_idx: Option<usize> = None;
        let mut rem_slot_opt: Option<SlotId> = None;
        for (ii, inst) in l_insts.iter().enumerate() {
            if let IrInst::StoreLocal {
                slot,
                val,
                ty: IrType::Int(IntType::U8),
            } = *inst
                && let Some(si) = l_insts[..ii].iter().rposition(|x| x.dst() == Some(val))
                && let IrInst::BinOp {
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } = l_insts[si]
                && consts.get(&rhs) == Some(&1)
                && let Some(li) = l_insts[..si].iter().rposition(|x| {
                    matches!(
                        x,
                        IrInst::LoadLocal {
                            dst,
                            slot: ls,
                            ty: IrType::Int(IntType::U8)
                        } if *dst == lhs && *ls == slot
                    )
                })
            {
                rem_slot_opt = Some(slot);
                l_load_idx = Some(li);
                l_sub_idx = Some(si);
                l_store_idx = Some(ii);
                break;
            }
        }
        let (Some(rem_slot), Some(l_load_i), Some(l_sub_i), Some(l_store_i)) =
            (rem_slot_opt, l_load_idx, l_sub_idx, l_store_idx)
        else {
            continue;
        };
        if escaped.get(rem_slot as usize).copied().unwrap_or(true) {
            continue;
        }
        if slot_live_out_at_any_exit(func, &cfg, &body, rem_slot) {
            continue;
        }
        let mut extra_latch_insts: Vec<IrInst> = Vec::new();
        let mut latch_ok = true;
        for (ii, inst) in l_insts.iter().enumerate() {
            if ii == l_load_i || ii == l_sub_i || ii == l_store_i {
                continue;
            }
            match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {
                    extra_latch_insts.push(inst.clone());
                }
                IrInst::LoadLocal { slot, .. } if *slot != rem_slot => {
                    extra_latch_insts.push(inst.clone());
                }
                IrInst::StoreLocal { slot, .. }
                    if *slot != rem_slot
                        && !escaped.get(*slot as usize).copied().unwrap_or(true)
                        && !slot_live_out_at_any_exit(func, &cfg, &body, *slot) =>
                {
                    extra_latch_insts.push(inst.clone());
                }
                _ => {
                    latch_ok = false;
                    break;
                }
            }
        }
        if !latch_ok {
            continue;
        }

        // Verify `test_bb` checks `rem_slot == 0` (when `break_on_true`) or `rem_slot != 0`
        // (when `!break_on_true`) using a single-use load of `rem_slot`.
        let t_insts = &func.blocks[test_idx].insts;
        let Some(t_cmp_i) = t_insts.iter().rposition(|i| i.dst() == Some(cond)) else {
            continue;
        };
        let want_op = if break_on_true {
            IrBinOp::Eq
        } else {
            IrBinOp::Ne
        };
        let IrInst::BinOp {
            op,
            ty: IrType::Int(IntType::U8),
            lhs: t_lhs,
            rhs: t_rhs,
            ..
        } = t_insts[t_cmp_i]
        else {
            continue;
        };
        if op != want_op {
            continue;
        }
        let rem_cmp_v = if consts.get(&t_rhs) == Some(&0) {
            t_lhs
        } else if consts.get(&t_lhs) == Some(&0) {
            t_rhs
        } else {
            continue;
        };
        let Some(t_load_i) = t_insts[..t_cmp_i].iter().rposition(|i| {
            matches!(
                i,
                IrInst::LoadLocal {
                    dst,
                    slot,
                    ty: IrType::Int(IntType::U8)
                } if *dst == rem_cmp_v && *slot == rem_slot
            )
        }) else {
            continue;
        };

        // Ensure `rem_slot` is never otherwise read or written inside `body`, and `rem_cmp_v`
        // / `cond` are not used outside `test_bb`'s branch.
        let mut body_ok = true;
        for &bid in &body {
            let Some(&bi) = bb_idx.get(&bid) else {
                body_ok = false;
                break;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if bid == latch {
                    continue;
                }
                if bid == test_id && (ii == t_load_i || ii == t_cmp_i) {
                    continue;
                }
                if matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                        if *slot == rem_slot
                ) {
                    body_ok = false;
                    break;
                }
                inst.for_each_use(|u| {
                    if u == rem_cmp_v || u == cond {
                        body_ok = false;
                    }
                });
            }
            if !body_ok {
                break;
            }
        }
        if !body_ok {
            continue;
        }

        // Rewrite preheader: `rem = rem +% 1u8`.
        let u8_ty = IrType::Int(IntType::U8);
        let mut nv = func.next_val;
        let mut alloc = || {
            let v = nv;
            nv += 1;
            v
        };
        let p_cur = alloc();
        let p_one = alloc();
        let p_inc = alloc();
        func.blocks[pre_idx].insts.extend([
            IrInst::LoadLocal {
                dst: p_cur,
                slot: rem_slot,
                ty: u8_ty.clone(),
            },
            IrInst::ConstInt {
                dst: p_one,
                ty: u8_ty.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: p_inc,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: p_cur,
                rhs: p_one,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: rem_slot,
                val: p_inc,
                ty: u8_ty.clone(),
            },
        ]);

        // Rewrite `test_bb`: carry over dead-at-exit latch copies, then
        // `rem = rem -% 1u8; if rem != 0 { goto header } else { goto exit_bb }`.
        let mut new_t =
            Vec::with_capacity(func.blocks[test_idx].insts.len() + extra_latch_insts.len() + 6);
        for (ii, inst) in func.blocks[test_idx].insts.drain(..).enumerate() {
            if ii == t_load_i || ii == t_cmp_i {
                continue;
            }
            new_t.push(inst);
        }
        new_t.extend(extra_latch_insts);
        let t_cur = alloc();
        let t_one = alloc();
        let t_dec = alloc();
        let t_zero = alloc();
        let t_nz = alloc();
        new_t.extend([
            IrInst::LoadLocal {
                dst: t_cur,
                slot: rem_slot,
                ty: u8_ty.clone(),
            },
            IrInst::ConstInt {
                dst: t_one,
                ty: u8_ty.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: t_dec,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: t_cur,
                rhs: t_one,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: rem_slot,
                val: t_dec,
                ty: u8_ty.clone(),
            },
            IrInst::ConstInt {
                dst: t_zero,
                ty: u8_ty.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: t_nz,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: t_dec,
                rhs: t_zero,
                site_id: 0,
            },
        ]);
        func.blocks[test_idx].insts = new_t;
        func.blocks[test_idx].term = Terminator::Branch {
            cond: t_nz,
            then_bb: header,
            else_bb: exit_bb,
        };
        func.next_val = nv;
        super::countdown::remove_dead_unreachable_blocks(func);
        any_changed = true;
    }

    any_changed
}
