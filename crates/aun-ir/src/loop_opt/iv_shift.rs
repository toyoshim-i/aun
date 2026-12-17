//! Derived constant-offset `u8` IV elimination and OR-accumulator live-range splitting (#683).

use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

use super::countdown::slot_live_out_at_any_exit;

/// Shifts a rotated `u8` counted loop `for i in init..bound` by a constant offset `k` when
/// every non-step/non-compare use of `i` in the loop body is `k +% i` (with `bound + k <= 255`)
/// and `i` is dead on all loop exits (#683).
///
/// Example: `for i in 0u8..8u8 { let port = 0x54u8 +% i; io_out(port, ...); }`
/// becomes `for port in 0x54u8..0x5Cu8 { io_out(port, ...); }`, eliminating the
/// per-iteration `add a, 0x54` and freeing a register.
pub fn shift_derived_u8_iv(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = cfg::Cfg::build(func);
    let Some(entry_id) = cfg.entry_block() else {
        return false;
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
    let bb_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
    for lp in cfg.natural_loops() {
        let e = by_header.entry(lp.header).or_default();
        e.0.push(lp.latch);
        e.1.extend(&lp.body);
    }

    let mut any_changed = false;
    for (header, (latches, body)) in by_header {
        if header == entry_id || latches.len() != 1 {
            continue;
        }
        let latch = latches[0];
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
        let (Some(&latch_idx), Some(&pre_idx)) = (bb_idx.get(&latch), bb_idx.get(&pre_id)) else {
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
        // Preheader must be unconditional (no guard to keep in sync; constant-bound rotated loops
        // have their entry guard eliminated by `rotate_counted_loops_with_options`).
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }

        // Match `iv = iv +% 1; iv < bound_c` (or `!= bound_c`) in `latch`.
        let l_insts = &func.blocks[latch_idx].insts;
        let Some(l_cmp_i) = l_insts.iter().rposition(|i| i.dst() == Some(l_cond)) else {
            continue;
        };
        let IrInst::BinOp {
            op: cmp_op @ (IrBinOp::Lt | IrBinOp::Ne),
            ty: IrType::Int(IntType::U8),
            lhs: l_lhs,
            rhs: l_rhs,
            ..
        } = l_insts[l_cmp_i]
        else {
            continue;
        };
        let Some(&bound_c) = consts.get(&l_rhs) else {
            continue;
        };
        if !(1..=255).contains(&bound_c) {
            continue;
        }
        let iv_info = l_insts[..l_cmp_i].iter().enumerate().rev().find_map(|(si, i)| {
            let IrInst::StoreLocal {
                slot: iv_slot,
                val: next,
                ty: IrType::Int(IntType::U8),
            } = *i
            else {
                return None;
            };
            if escaped[iv_slot as usize] {
                return None;
            }
            let cmp_load_v = if l_lhs == next {
                None
            } else {
                l_insts[si + 1..l_cmp_i].iter().find_map(|li| {
                    matches!(li, IrInst::LoadLocal { dst, slot, .. } if *dst == l_lhs && *slot == iv_slot)
                        .then_some(l_lhs)
                })
            };
            if l_lhs != next && cmp_load_v.is_none() {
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
            cur_ok.then_some((iv_slot, si, ai, cur_v, cmp_load_v))
        });
        let Some((iv_slot, latch_store_i, latch_add_i, _step_load_v, cmp_load_v)) = iv_info else {
            continue;
        };
        if slot_live_out_at_any_exit(func, &cfg, &body, iv_slot) {
            continue;
        }
        // Find constant `init_c` stored to `iv_slot` in `pre_idx`.
        let Some((init_ii, init_c)) = func.blocks[pre_idx]
            .insts
            .iter()
            .enumerate()
            .rev()
            .find_map(|(ii, inst)| {
                if let IrInst::StoreLocal { slot, val, .. } = inst
                    && *slot == iv_slot
                    && let Some(&c) = consts.get(val)
                {
                    Some((ii, c))
                } else {
                    None
                }
            })
        else {
            continue;
        };
        if init_c < 0 || init_c >= bound_c {
            continue;
        }

        // Collect all `LoadLocal(iv_slot)` inside `body` (excluding latch step/cmp loads)
        // and verify every use of every such load is `BinOp(Add, _, const_k)` with the SAME `k`.
        let mut body_iv_loads: HashSet<ValueId> = HashSet::new();
        let mut store_ok = true;
        for &bid in &body {
            let Some(&bi) = bb_idx.get(&bid) else {
                store_ok = false;
                break;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, .. }
                        if *slot == iv_slot && (bid != latch || ii != latch_store_i) =>
                    {
                        store_ok = false;
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                        if bid == latch && Some(*dst) == cmp_load_v {
                            continue;
                        }
                        body_iv_loads.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !store_ok || body_iv_loads.is_empty() {
            continue;
        }

        let mut common_k: Option<i64> = None;
        let mut derived_adds: Vec<(usize, usize, ValueId, ValueId)> = Vec::new();
        let mut uses_ok = true;
        for (bi, bb) in func.blocks.iter().enumerate() {
            let in_body = body.contains(&bb.id);
            for (ii, inst) in bb.insts.iter().enumerate() {
                let mut uses_iv = false;
                inst.for_each_use(|v| {
                    if body_iv_loads.contains(&v) {
                        uses_iv = true;
                    }
                });
                if !uses_iv {
                    continue;
                }
                if bb.id == latch && (ii == latch_add_i || ii == l_cmp_i) {
                    continue;
                }
                if !in_body {
                    uses_ok = false;
                    break;
                }
                if let IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping | ArithMode::Checked,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } = *inst
                {
                    let pair = if body_iv_loads.contains(&lhs) {
                        consts.get(&rhs).copied().map(|k| (lhs, k))
                    } else if body_iv_loads.contains(&rhs) {
                        consts.get(&lhs).copied().map(|k| (rhs, k))
                    } else {
                        None
                    };
                    if let Some((iv_v, k)) = pair
                        && k > 0
                        && bound_c + k <= 255
                    {
                        if let Some(prev_k) = common_k {
                            if prev_k != k {
                                uses_ok = false;
                                break;
                            }
                        } else {
                            common_k = Some(k);
                        }
                        derived_adds.push((bi, ii, dst, iv_v));
                    } else {
                        uses_ok = false;
                        break;
                    }
                } else {
                    uses_ok = false;
                    break;
                }
            }
            if !uses_ok {
                break;
            }
            if matches!(bb.term, Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if body_iv_loads.contains(&v))
            {
                uses_ok = false;
                break;
            }
        }
        let Some(k) = common_k else {
            continue;
        };
        if !uses_ok || derived_adds.is_empty() {
            continue;
        }

        // Apply shift by `k`:
        // 1. Update preheader init to `init_c + k`.
        let u8_ty = IrType::Int(IntType::U8);
        let new_init_v = func.next_val;
        let new_bound_v = func.next_val + 1;
        func.next_val += 2;
        func.blocks[pre_idx].insts.insert(
            init_ii,
            IrInst::ConstInt {
                dst: new_init_v,
                ty: u8_ty.clone(),
                val: init_c + k,
            },
        );
        if let IrInst::StoreLocal { val, .. } = &mut func.blocks[pre_idx].insts[init_ii + 1] {
            *val = new_init_v;
        }
        // 2. Update latch compare bound to `bound_c + k`.
        func.blocks[latch_idx].insts.insert(
            l_cmp_i,
            IrInst::ConstInt {
                dst: new_bound_v,
                ty: u8_ty,
                val: bound_c + k,
            },
        );
        if let IrInst::BinOp { rhs, op, .. } = &mut func.blocks[latch_idx].insts[l_cmp_i + 1] {
            *rhs = new_bound_v;
            let _ = (op, cmp_op);
        }
        // 3. Replace every derived `dst = k +% iv_v` with `iv_v` and drop the add.
        let mut alias: HashMap<ValueId, ValueId> = HashMap::new();
        let mut drop_set: HashSet<(usize, usize)> = HashSet::new();
        for (bi, ii, dst, iv_v) in derived_adds {
            alias.insert(dst, iv_v);
            // Adjust index if in `pre_idx` or `latch_idx` after our insert.
            let adj_ii = if (bi == pre_idx && ii >= init_ii) || (bi == latch_idx && ii >= l_cmp_i) {
                ii + 1
            } else {
                ii
            };
            drop_set.insert((bi, adj_ii));
        }
        for (bi, bb) in func.blocks.iter_mut().enumerate() {
            let mut kept = Vec::with_capacity(bb.insts.len());
            for (ii, mut inst) in std::mem::take(&mut bb.insts).into_iter().enumerate() {
                if drop_set.contains(&(bi, ii)) {
                    continue;
                }
                inst.for_each_use_mut(|v| {
                    if let Some(&nv) = alias.get(v) {
                        *v = nv;
                    }
                });
                kept.push(inst);
            }
            bb.insts = kept;
        }
        consts.insert(new_init_v, init_c + k);
        consts.insert(new_bound_v, bound_c + k);
        any_changed = true;
    }
    any_changed
}

/// Splits associative `u8` bitwise-OR accumulator updates of the form
/// `acc = acc | (e1 | e2)` when `e1` depends on an earlier value `src1` (separated from
/// `e2` by a `PortOut` or `LoadPtr`), moving `acc |= e1` right after `src1`'s last prior
/// use so `src1` dies before `e2`'s inputs are loaded (#683).
pub fn split_or_accumulators(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let escaped = func.escaped_locals();
    let mut consts: HashMap<ValueId, (IrType, i64)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, ty, val } = inst {
                consts.insert(*dst, (ty.clone(), *val));
            }
        }
    }

    let mut any_changed = false;
    for bb in &mut func.blocks {
        // Repeat up to 4 times per block for multi-term OR chains.
        for _ in 0..4 {
            let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
            let mut use_count: HashMap<ValueId, usize> = HashMap::new();
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(d) = inst.dst() {
                    def_pos.insert(d, ii);
                }
                inst.for_each_use(|v| {
                    *use_count.entry(v).or_insert(0) += 1;
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
                *use_count.entry(v).or_insert(0) += 1;
            }

            // Look for `StoreLocal(acc, upd)` where `upd = BitOr(LoadLocal(acc), BitOr(e1, e2))`.
            struct OrSplitCand {
                acc: SlotId,
                upd_i: usize,
                comb_i: usize,
                e1_idx: usize,
                insert_after: usize,
                c_l: ValueId,
                c_r: ValueId,
            }
            let mut found: Option<OrSplitCand> = None;
            for (st_i, inst) in bb.insts.iter().enumerate() {
                let IrInst::StoreLocal {
                    slot: acc,
                    val: upd,
                    ty: IrType::Int(IntType::U8),
                } = *inst
                else {
                    continue;
                };
                if escaped[acc as usize] {
                    continue;
                }
                let Some(&upd_i) = def_pos.get(&upd) else {
                    continue;
                };
                let IrInst::BinOp {
                    op: IrBinOp::BitOr,
                    ty: IrType::Int(IntType::U8),
                    lhs: u_l,
                    rhs: u_r,
                    ..
                } = bb.insts[upd_i]
                else {
                    continue;
                };
                let is_acc_load = |v: ValueId| {
                    def_pos.get(&v).is_some_and(
                        |&li| matches!(bb.insts[li], IrInst::LoadLocal { slot, .. } if slot == acc),
                    )
                };
                let comb_v = if is_acc_load(u_l) {
                    u_r
                } else if is_acc_load(u_r) {
                    u_l
                } else {
                    continue;
                };
                if use_count.get(&comb_v).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(&comb_i) = def_pos.get(&comb_v) else {
                    continue;
                };
                let IrInst::BinOp {
                    op: IrBinOp::BitOr,
                    ty: IrType::Int(IntType::U8),
                    lhs: c_l,
                    rhs: c_r,
                    ..
                } = bb.insts[comb_i]
                else {
                    continue;
                };
                // Check if `c_l` is a single-use pure op `BinOp(BitAnd/BitXor/Shr/Shl, src1, const)`
                // (or `src1` directly) whose `src1` is defined strictly earlier than `c_r`'s root,
                // with a `PortOut` or `LoadPtr` in between.
                let resolve_term = |v: ValueId| -> Option<(Option<usize>, ValueId)> {
                    if let Some(&ti) = def_pos.get(&v)
                        && use_count.get(&v).copied().unwrap_or(0) == 1
                        && let IrInst::BinOp {
                            op: IrBinOp::BitAnd | IrBinOp::BitXor | IrBinOp::Shr | IrBinOp::Shl,
                            ty: IrType::Int(IntType::U8),
                            lhs,
                            rhs,
                            ..
                        } = bb.insts[ti]
                    {
                        if consts.contains_key(&rhs) {
                            return Some((Some(ti), lhs));
                        }
                        if consts.contains_key(&lhs) {
                            return Some((Some(ti), rhs));
                        }
                    }
                    Some((None, v))
                };
                let (Some((e1_op_i, src1)), Some((_, src2))) =
                    (resolve_term(c_l), resolve_term(c_r))
                else {
                    continue;
                };
                let (Some(&s1_i), Some(&s2_i)) = (def_pos.get(&src1), def_pos.get(&src2)) else {
                    continue;
                };
                if s1_i >= s2_i {
                    continue;
                }
                // Find the last use of `src1` strictly before `s2_i` (e.g. `PortOut(port, rb)`).
                let mut insert_after = s1_i;
                for (ui, uinst) in bb.insts.iter().enumerate().take(s2_i).skip(s1_i + 1) {
                    let mut uses_s1 = false;
                    uinst.for_each_use(|v| {
                        if v == src1 {
                            uses_s1 = true;
                        }
                    });
                    if uses_s1 {
                        insert_after = ui;
                    }
                }
                // Only split if there is a `LoadPtr` or `PortOut` between `insert_after` and `st_i`
                // and `acc` is not touched between `insert_after + 1` and `st_i`.
                let has_barrier_load_or_out = bb.insts[insert_after + 1..st_i]
                    .iter()
                    .any(|x| matches!(x, IrInst::LoadPtr { .. } | IrInst::PortOut { .. }));
                let acc_untouched = bb.insts[insert_after + 1..st_i].iter().all(|x| {
                    !matches!(x, IrInst::StoreLocal { slot, .. } if *slot == acc)
                        && !matches!(x, IrInst::LoadLocal { dst, slot, .. } if *slot == acc && *dst != u_l && *dst != u_r)
                });
                if !has_barrier_load_or_out || !acc_untouched {
                    continue;
                }
                // Ensure `e1_op_i` (if present) has no uses other than `comb_i`, and its const
                // operand is available at `insert_after` (we'll clone the ConstInt if needed).
                let e1_idx = e1_op_i.unwrap_or(s1_i);
                if e1_op_i.is_some() && e1_idx <= insert_after {
                    continue;
                }
                found = Some(OrSplitCand {
                    acc,
                    upd_i,
                    comb_i,
                    e1_idx,
                    insert_after,
                    c_l,
                    c_r,
                });
                break;
            }

            let Some(OrSplitCand {
                acc,
                upd_i,
                comb_i,
                e1_idx,
                insert_after,
                c_l,
                c_r,
            }) = found
            else {
                break;
            };
            let u8_ty = IrType::Int(IntType::U8);
            let mut nv = func.next_val;
            let mut alloc = || {
                let v = nv;
                nv += 1;
                v
            };

            // Build the hoisted `acc |= e1` sequence to insert right after `insert_after`.
            let mut hoisted: Vec<IrInst> = Vec::new();
            let e1_val = if bb.insts[e1_idx].dst() == Some(c_l) && e1_idx > insert_after {
                let mut op_inst = bb.insts[e1_idx].clone();
                if let IrInst::BinOp { lhs, rhs, .. } = &mut op_inst {
                    for opnd in [lhs, rhs] {
                        if let Some((cty, cval)) = consts.get(opnd)
                            && def_pos.get(opnd).is_none_or(|&ci| ci > insert_after)
                        {
                            let cv = alloc();
                            hoisted.push(IrInst::ConstInt {
                                dst: cv,
                                ty: cty.clone(),
                                val: *cval,
                            });
                            consts.insert(cv, (cty.clone(), *cval));
                            *opnd = cv;
                        }
                    }
                }
                hoisted.push(op_inst);
                c_l
            } else {
                c_l
            };
            let f_ld = alloc();
            let f_or = alloc();
            hoisted.push(IrInst::LoadLocal {
                dst: f_ld,
                slot: acc,
                ty: u8_ty.clone(),
            });
            hoisted.push(IrInst::BinOp {
                dst: f_or,
                op: IrBinOp::BitOr,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: e1_val,
                rhs: f_ld,
                site_id: 0,
            });
            hoisted.push(IrInst::StoreLocal {
                slot: acc,
                val: f_or,
                ty: u8_ty,
            });

            // Rewrite `upd_i` to `BitOr(c_r, acc_load)` so `c_r` (already in `A`) is the LHS,
            // avoiding a scratch `ld d, a` move on Z80 (#683), and drop `comb_i` + moved `e1_idx`.
            let moved_e1 = bb.insts[e1_idx].dst() == Some(c_l) && e1_idx > insert_after;
            let comb_v = bb.insts[comb_i].dst().unwrap();
            if let IrInst::BinOp { lhs, rhs, .. } = &mut bb.insts[upd_i] {
                let acc_v = if *lhs == comb_v { *rhs } else { *lhs };
                *lhs = c_r;
                *rhs = acc_v;
            }
            let mut new_insts = Vec::with_capacity(bb.insts.len() + hoisted.len());
            for (ii, inst) in std::mem::take(&mut bb.insts).into_iter().enumerate() {
                if ii == comb_i || (moved_e1 && ii == e1_idx) {
                    continue;
                }
                new_insts.push(inst);
                if ii == insert_after {
                    new_insts.append(&mut hoisted);
                }
            }
            bb.insts = new_insts;
            func.next_val = nv;
            any_changed = true;
        }
    }
    any_changed
}
