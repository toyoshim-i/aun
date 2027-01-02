//! 32-bit unsigned count-up -> rotated countdown conversion (`aun-ir::loop_opt::countdown_u32`).
//!
//! Converts top-tested `u32` loops (`i = 0; while i < bound { ...; i += step }`) whose induction
//! variable is dead inside the body (after pointer OSR) and dead after the loop into rotated
//! countdown loops (`rem = trips; if rem != 0 { do { ...; rem -= 1; } while rem != 0 }`).
//!
//! Supports `step == 1` (for any `u32` bound, `trips = bound`) and `step == 2` when `bound` is
//! statically known to be even (e.g. `limit & !1` produced by `unroll_hot_runtime_loops_2x`,
//! `trips = bound >> 1`). On `pi32v2` this eliminates both the loop-bound reload and the
//! separate increment, lowering the latch directly to 1-instruction `if (--rN != 0) transit L`.

use super::*;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{HashMap, HashSet};

/// Converts dead `u32` count-up loops (`i = 0; i < bound; i += 1|2`) into rotated `u32`
/// countdown loops (`rem = trips; rem -= 1; rem != 0`).
pub fn convert_u32_countup_to_countdown(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();
    let u32t = IrType::Int(IntType::U32);

    loop {
        let cfg = Cfg::build(func);
        let Some(lp) = super::scev::next_unprocessed_single_latch_loop(&cfg, &processed_headers)
        else {
            break;
        };
        let (header, latch, body) = (lp.header, lp.latch, lp.body);
        processed_headers.insert(header);

        if header == latch {
            continue;
        }
        let Some(preheader_id) = lp.preheader else {
            continue;
        };
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let (Some(&hdr_idx), Some(&latch_idx), Some(&pre_idx)) = (
            bb_idx_map.get(&header),
            bb_idx_map.get(&latch),
            bb_idx_map.get(&preheader_id),
        ) else {
            continue;
        };

        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header)
            || !matches!(func.blocks[latch_idx].term, Terminator::Goto(t) if t == header)
        {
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
        let (body_entry, exit_bb, inverted) = if body.contains(&then_bb) && !body.contains(&else_bb)
        {
            (then_bb, else_bb, false)
        } else if body.contains(&else_bb) && !body.contains(&then_bb) {
            (else_bb, then_bb, true)
        } else {
            continue;
        };
        if cfg.preds(body_entry) != [header] {
            continue;
        }
        if func.blocks[hdr_idx]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Phi { .. }))
        {
            continue;
        }
        let Some(&body_entry_idx) = bb_idx_map.get(&body_entry) else {
            continue;
        };
        if func.blocks[body_entry_idx]
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Phi { .. }))
        {
            continue;
        }

        // Header must contain only pure compare/load/const instructions, ending with
        // `cond = iv < bound` (or `cond = iv >= bound` if inverted) on `u32`.
        let hdr_insts = &func.blocks[hdr_idx].insts;
        let hdr_pure = hdr_insts.iter().all(|inst| {
            matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Lt | IrBinOp::Ge,
                        ..
                    }
            )
        });
        if !hdr_pure {
            continue;
        }
        let Some(IrInst::BinOp {
            dst: cmp_dst,
            op: cmp_op,
            ty: cmp_ty,
            lhs: cmp_lhs,
            rhs: cmp_rhs,
            ..
        }) = hdr_insts.last()
        else {
            continue;
        };
        let op_ok = if inverted {
            *cmp_op == IrBinOp::Ge
        } else {
            *cmp_op == IrBinOp::Lt
        };
        if *cmp_dst != cond || !op_ok || *cmp_ty != u32t {
            continue;
        }

        let mut hdr_by_dst: HashMap<ValueId, &IrInst> = HashMap::new();
        for inst in hdr_insts {
            if let Some(d) = inst.dst() {
                hdr_by_dst.insert(d, inst);
            }
        }
        let Some(IrInst::LoadLocal {
            dst: iv_hdr_val,
            slot: iv_slot,
            ty: iv_load_ty,
        }) = hdr_by_dst.get(cmp_lhs).copied()
        else {
            continue;
        };
        if *iv_load_ty != u32t {
            continue;
        }
        let iv_slot = *iv_slot;
        let iv_hdr_val = *iv_hdr_val;
        let bound_val = *cmp_rhs;

        let escaped = func.escaped_locals();
        if (iv_slot as usize) < escaped.len() && escaped[iv_slot as usize] {
            continue;
        }
        if !func.locals.iter().any(|l| l.id == iv_slot && l.ty == u32t) {
            continue;
        }

        // Collect global SSA definitions, constants, and loop-body local stores.
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        let mut def_inst: HashMap<ValueId, IrInst> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                    def_inst.insert(d, inst.clone());
                }
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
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

        // Check `bound_val` is loop-invariant and can be materialized in `preheader`.
        enum BoundSrc {
            ExternalVal(ValueId),
            Const(i64),
            InvariantLocal(SlotId),
        }
        let bound_src = match def_bb.get(&bound_val).copied() {
            Some(db) if !body.contains(&db) && cfg.dominates(db, preheader_id) => {
                BoundSrc::ExternalVal(bound_val)
            }
            Some(db) if db == header => match hdr_by_dst.get(&bound_val).copied() {
                Some(IrInst::ConstInt { val, ty, .. }) if *ty == u32t => BoundSrc::Const(*val),
                Some(IrInst::LoadLocal {
                    slot: b_slot, ty, ..
                }) if *ty == u32t
                    && *b_slot != iv_slot
                    && ((*b_slot as usize) >= escaped.len() || !escaped[*b_slot as usize])
                    && !body_slot_stores.contains(b_slot) =>
                {
                    BoundSrc::InvariantLocal(*b_slot)
                }
                _ => continue,
            },
            _ => continue,
        };

        // No header-defined value other than `iv_hdr_val` may be used outside `header`.
        let hdr_other_defs: HashSet<ValueId> = hdr_insts
            .iter()
            .filter_map(|i| i.dst())
            .filter(|&d| d != iv_hdr_val)
            .collect();
        if super::scev::defs_used_outside_block(func, header, &hdr_other_defs) {
            continue;
        }

        // Verify `iv_slot` is initialized to constant `0` entering `header`.
        if find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts) != Some(0) {
            continue;
        }

        // Verify `iv_slot` is dead at every exit of the loop.
        if slot_live_out_at_any_exit(func, &cfg, &body, iv_slot) {
            continue;
        }

        // Locate the unique `StoreLocal(iv_slot, next_v)` inside `body` (must be in `latch`).
        let mut iv_stores: Vec<(BlockId, usize, ValueId)> = Vec::new();
        let mut iv_load_vals: HashSet<ValueId> = HashSet::new();
        let mut latch_iv_loads: Vec<(usize, ValueId)> = Vec::new();
        for &bid in &body {
            let Some(&bi) = bb_idx_map.get(&bid) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => {
                        iv_stores.push((bid, ii, *val));
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                        iv_load_vals.insert(*dst);
                        if bid == latch {
                            latch_iv_loads.push((ii, *dst));
                        }
                    }
                    _ => {}
                }
            }
        }
        if iv_stores.len() != 1 {
            continue;
        }
        let (store_bid, store_ii, iv_next_val) = iv_stores[0];
        if store_bid != latch {
            continue;
        }

        // Verify `iv_next_val = iv_load + step` in `latch` with `step in {1, 2}`.
        let mut add_ii_opt: Option<(usize, i64)> = None;
        for (ii, inst) in func.blocks[latch_idx].insts.iter().enumerate() {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && *dst == iv_next_val
                && *ty == u32t
            {
                let step_opt = if iv_load_vals.contains(lhs) {
                    consts.get(rhs).copied()
                } else if iv_load_vals.contains(rhs) {
                    consts.get(lhs).copied()
                } else {
                    None
                };
                if let Some(st) = step_opt
                    && (st == 1 || st == 2)
                {
                    add_ii_opt = Some((ii, st));
                }
                break;
            }
        }
        let Some((add_ii, step)) = add_ii_opt else {
            continue;
        };

        // For `step == 2`, require `bound_val` to be statically known even so `trips = bound >> 1`
        // is exact without overflow for all `u32` values (`0, 2, ..., 0xFFFF_FFFE`).
        if step == 2 && !is_statically_even_u32(bound_val, &consts, &def_inst) {
            continue;
        }

        // Verify every use of any `iv_load_vals` across the ENTIRE function is ONLY:
        // - the header compare `(header, hdr_insts.len() - 1)`, or
        // - the latch step `(latch, add_ii)`.
        // And every use of `iv_next_val` across the ENTIRE function is ONLY `(latch, store_ii)`.
        let hdr_cmp_ii = hdr_insts.len() - 1;
        let mut extra_use = false;
        for bb in &func.blocks {
            for (ii, inst) in bb.insts.iter().enumerate() {
                let is_hdr_cmp = bb.id == header && ii == hdr_cmp_ii;
                let is_latch_add = bb.id == latch && ii == add_ii;
                let is_latch_store = bb.id == latch && ii == store_ii;
                inst.for_each_use(|v| {
                    if iv_load_vals.contains(&v) && !is_hdr_cmp && !is_latch_add {
                        extra_use = true;
                    }
                    if v == iv_next_val && !is_latch_store {
                        extra_use = true;
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if iv_load_vals.contains(&v) || v == iv_next_val {
                        extra_use = true;
                    }
                }
                _ => {}
            }
        }
        if extra_use {
            continue;
        }

        // All preconditions verified! Rewrite preheader, header (entry guard), and latch (countdown).
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };

        // 1. Preheader: compute `trips = bound` (step 1) or `bound >> 1` (step 2) and store into `iv_slot`.
        let pre_bound = match bound_src {
            BoundSrc::ExternalVal(v) => v,
            BoundSrc::Const(c) => {
                let v = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                    dst: v,
                    ty: u32t.clone(),
                    val: c,
                });
                v
            }
            BoundSrc::InvariantLocal(b_slot) => {
                let v = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::LoadLocal {
                    dst: v,
                    slot: b_slot,
                    ty: u32t.clone(),
                });
                v
            }
        };
        let init_rem = if step == 2 {
            let one_v = alloc_val();
            let shr_v = alloc_val();
            func.blocks[pre_idx].insts.push(IrInst::ConstInt {
                dst: one_v,
                ty: u32t.clone(),
                val: 1,
            });
            func.blocks[pre_idx].insts.push(IrInst::BinOp {
                dst: shr_v,
                op: IrBinOp::Shr,
                mode: ArithMode::Wrapping,
                ty: u32t.clone(),
                lhs: pre_bound,
                rhs: one_v,
                site_id: 0,
            });
            shr_v
        } else {
            pre_bound
        };
        func.blocks[pre_idx].insts.push(IrInst::StoreLocal {
            slot: iv_slot,
            val: init_rem,
            ty: u32t.clone(),
        });

        // 2. Header: becomes a single-entry `rem != 0` entry guard jumping to `body_entry` or `exit_bb`.
        let rem0 = alloc_val();
        let zero0 = alloc_val();
        let cond0 = alloc_val();
        func.blocks[hdr_idx].insts = vec![
            IrInst::LoadLocal {
                dst: rem0,
                slot: iv_slot,
                ty: u32t.clone(),
            },
            IrInst::ConstInt {
                dst: zero0,
                ty: u32t.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: cond0,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u32t.clone(),
                lhs: rem0,
                rhs: zero0,
                site_id: 0,
            },
        ];
        func.blocks[hdr_idx].term = Terminator::Branch {
            cond: cond0,
            then_bb: body_entry,
            else_bb: exit_bb,
        };

        // 3. Latch: remove old `iv + step` / `StoreLocal(iv_slot, ...)` / dead `LoadLocal(iv_slot)`s,
        //    and append `rem = rem - 1; StoreLocal; rem_chk = LoadLocal; if rem_chk != 0 goto body_entry`
        //    at the very end (after all OSR pointer increments) so `rem += -1` sits adjacent to
        //    `if (rem != 0) goto body_entry` for 1-insn DJNZ folding.
        let mut drop_indices: Vec<usize> = vec![store_ii, add_ii];
        for (ii, _) in latch_iv_loads {
            drop_indices.push(ii);
        }
        drop_indices.sort_unstable();
        drop_indices.dedup();
        for idx in drop_indices.into_iter().rev() {
            func.blocks[latch_idx].insts.remove(idx);
        }

        let rem_cur = alloc_val();
        let one_l = alloc_val();
        let rem_next = alloc_val();
        let rem_chk = alloc_val();
        let zero_l = alloc_val();
        let cond_l = alloc_val();
        func.blocks[latch_idx].insts.extend([
            IrInst::LoadLocal {
                dst: rem_cur,
                slot: iv_slot,
                ty: u32t.clone(),
            },
            IrInst::ConstInt {
                dst: one_l,
                ty: u32t.clone(),
                val: 1,
            },
            IrInst::BinOp {
                dst: rem_next,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u32t.clone(),
                lhs: rem_cur,
                rhs: one_l,
                site_id: 0,
            },
            IrInst::StoreLocal {
                slot: iv_slot,
                val: rem_next,
                ty: u32t.clone(),
            },
            IrInst::LoadLocal {
                dst: rem_chk,
                slot: iv_slot,
                ty: u32t.clone(),
            },
            IrInst::ConstInt {
                dst: zero_l,
                ty: u32t.clone(),
                val: 0,
            },
            IrInst::BinOp {
                dst: cond_l,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u32t.clone(),
                lhs: rem_chk,
                rhs: zero_l,
                site_id: 0,
            },
        ]);
        func.blocks[latch_idx].term = Terminator::Branch {
            cond: cond_l,
            then_bb: body_entry,
            else_bb: exit_bb,
        };

        if let Some(&bound) = func.loop_bounds.get(&header) {
            func.loop_bounds.entry(body_entry).or_insert(bound);
        }
        // Also drop any dead `LoadLocal(iv_slot)` left in non-latch body blocks (none should
        // exist since `extra_use` checked all uses, except zero-use loads).
        for &bid in &body {
            if bid == header || bid == latch {
                continue;
            }
            if let Some(&bi) = bb_idx_map.get(&bid) {
                func.blocks[bi]
                    .insts
                    .retain(|i| !matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot));
            }
        }

        func.next_val = next_val;
        any_changed = true;
    }

    any_changed
}

fn is_statically_even_u32(
    bound_val: ValueId,
    consts: &HashMap<ValueId, i64>,
    def_inst: &HashMap<ValueId, IrInst>,
) -> bool {
    if let Some(&c) = consts.get(&bound_val) {
        return c >= 0 && (c & 1) == 0;
    }
    match def_inst.get(&bound_val) {
        Some(IrInst::BinOp {
            op: IrBinOp::BitAnd,
            lhs,
            rhs,
            ..
        }) => {
            consts.get(rhs).is_some_and(|&c| (c & 1) == 0)
                || consts.get(lhs).is_some_and(|&c| (c & 1) == 0)
        }
        Some(IrInst::BinOp {
            op: IrBinOp::Shl,
            rhs,
            ..
        }) => consts.get(rhs).is_some_and(|&c| c >= 1),
        _ => false,
    }
}

/// Hoists dead constant-stride `LocalSlot` induction variables out of single-exit counted loops
/// after SSA destruction (#631).
///
/// Mirrors [`hoist_dead_counted_loop_phi_ivs`] for post-`destruct_ssa` loops where pointer OSR
/// replaced `dst[pos]` / `dst[pos + 1]` with a stepped pointer, leaving `pos` (`LoadLocal` in
/// header + `pos += stride` + `StoreLocal` in latch) dead inside the loop body yet still live
/// after the loop exits. Computes `pos_exit = pos_init ± (stride * trip_count)` in the preheader,
/// stores it back to `pos`'s slot, and reloads it at the loop exit block (avoiding extending a
/// cross-loop SSA live range) so the inner loop frees a callee-saved register.
pub fn hoist_dead_counted_loop_slot_ivs(func: &mut IrFunction, is_release: bool) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let facts = super::scev::FnLoopFacts::collect(func);
    let bb_idx = &facts.bb_idx;
    let const_ints = &facts.consts;

    let mut escaped: HashSet<SlotId> = HashSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                escaped.insert(*slot);
            }
        }
    }

    let natural_loops = cfg.natural_loops();
    let loops: Vec<super::scev::SingleLatchLoop> = super::scev::collect_single_latch_loops(&cfg)
        .into_iter()
        .filter(|lp| lp.latch != lp.header)
        .collect();

    let mut changed = false;
    for lp in loops {
        let Some(preheader) = lp.preheader else {
            continue;
        };
        let (header, latch, body) = (lp.header, lp.latch, lp.body);
        let Some(&h_bi) = bb_idx.get(&header) else {
            continue;
        };
        let Some(&p_bi) = bb_idx.get(&preheader) else {
            continue;
        };

        // Single exit must be from `header`.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[h_bi].term
        else {
            continue;
        };
        let then_in = body.contains(&then_bb);
        let else_in = body.contains(&else_bb);
        if then_in == else_in {
            continue;
        }
        let exit_bb = if then_in { else_bb } else { then_bb };
        let Some(&exit_bi) = bb_idx.get(&exit_bb) else {
            continue;
        };
        if body
            .iter()
            .filter(|&&b| b != header)
            .any(|&b| cfg.succs(b).iter().any(|s| !body.contains(s)))
        {
            continue;
        }

        // Collect blocks belonging to any strictly nested inner loop inside `body`.
        let mut nested_blocks: HashSet<BlockId> = HashSet::new();
        for lp in natural_loops {
            if lp.header != header && lp.body.iter().all(|b| body.contains(b)) {
                nested_blocks.extend(&lp.body);
            }
        }

        // Identify exact constant trip count from `header`'s branch condition.
        let Some((cnt_load, excl_bound)) = super::scev::match_const_excl_bound(
            &func.blocks[h_bi].insts,
            cond,
            then_in,
            const_ints,
        ) else {
            continue;
        };

        let Some((cnt_slot, cnt_it)) = func.blocks[h_bi].insts.iter().find_map(|inst| {
            let IrInst::LoadLocal {
                dst,
                slot,
                ty: IrType::Int(it),
            } = inst
            else {
                return None;
            };
            (*dst == cnt_load && !escaped.contains(slot)).then_some((*slot, *it))
        }) else {
            continue;
        };

        // `cnt_slot` must be initialized to a constant in `preheader`.
        let Some(init_c) = func.blocks[p_bi].insts.iter().rev().find_map(|inst| {
            let IrInst::StoreLocal { slot, val, .. } = inst else {
                return None;
            };
            if *slot != cnt_slot {
                return None;
            }
            const_ints.get(val).copied()
        }) else {
            continue;
        };
        if !super::scev::fits_int(init_c, cnt_it)
            || !super::scev::fits_int(excl_bound, cnt_it)
            || excl_bound <= init_c
        {
            continue;
        }

        // Verify `cnt_slot` has a unique unconditional StoreLocal in `body` dominating `latch`
        // (not in `header` or a nested loop) and trace its constant step from either `cnt_load`
        // in `header` or a dominating pre-store reload in `body`.
        let mut cnt_stores: Vec<(BlockId, usize, ValueId)> = Vec::new();
        for &b_id in &body {
            let Some(&bi) = bb_idx.get(&b_id) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if let IrInst::StoreLocal { slot, val, .. } = inst
                    && *slot == cnt_slot
                {
                    cnt_stores.push((b_id, ii, *val));
                }
            }
        }
        if cnt_stores.len() != 1 {
            continue;
        }
        let (cnt_store_bb, cnt_store_ii, cnt_next_v) = cnt_stores[0];
        if cnt_store_bb == header
            || nested_blocks.contains(&cnt_store_bb)
            || !cfg.dominates(cnt_store_bb, latch)
        {
            continue;
        }

        let mut cnt_step_loads: Vec<ValueId> = vec![cnt_load];
        for &b_id in &body {
            if b_id == header || nested_blocks.contains(&b_id) {
                continue;
            }
            let Some(&bi) = bb_idx.get(&b_id) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && *slot == cnt_slot
                    && ((b_id == cnt_store_bb && ii < cnt_store_ii)
                        || (b_id != cnt_store_bb && cfg.dominates(b_id, cnt_store_bb)))
                {
                    cnt_step_loads.push(*dst);
                }
            }
        }

        let Some((step_c, _, _)) = cnt_step_loads.iter().find_map(|&start_v| {
            super::scev::trace_affine_step_chain(
                &func.blocks,
                &cfg,
                &body,
                latch,
                bb_idx,
                const_ints,
                start_v,
                cnt_next_v,
                Some(&nested_blocks),
                false,
                is_release,
            )
        }) else {
            continue;
        };
        if step_c <= 0 {
            continue;
        }
        let span = excl_bound - init_c;
        if span % step_c != 0 {
            continue;
        }
        let trip_count = span / step_c;
        if trip_count < 1 {
            continue;
        }

        // Scan header and latch-dominating loop-body `LoadLocal`s for dead constant-stride
        // `LocalSlot` IVs (e.g. an index `k` left dead in the inner loop after pointer OSR
        // replaced `src[k]` with a stepped pointer, whose `k += 1` lives in the body block).
        let mut candidates: Vec<(BlockId, usize, usize, ValueId, SlotId, IntType)> = Vec::new();
        for &b_id in &body {
            if nested_blocks.contains(&b_id) || !cfg.dominates(b_id, latch) {
                continue;
            }
            let Some(&bi) = bb_idx.get(&b_id) else {
                continue;
            };
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                let IrInst::LoadLocal {
                    dst,
                    slot,
                    ty: IrType::Int(it),
                } = inst
                else {
                    continue;
                };
                if *slot != cnt_slot && !escaped.contains(slot) {
                    candidates.push((b_id, bi, ii, *dst, *slot, *it));
                }
            }
        }

        for (load_bb, load_bi, _orig_load_ii, dead_load, dead_slot, it) in candidates {
            let Some(load_ii) = func.blocks[load_bi]
                .insts
                .iter()
                .position(|inst| inst.dst() == Some(dead_load))
            else {
                continue;
            };
            let mut slot_loads = 0usize;
            let mut slot_stores: Vec<(BlockId, usize, usize, ValueId)> = Vec::new();
            for &b_id in &body {
                let Some(&bi) = bb_idx.get(&b_id) else {
                    continue;
                };
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::LoadLocal { slot, .. } if *slot == dead_slot => slot_loads += 1,
                        IrInst::StoreLocal { slot, val, .. } if *slot == dead_slot => {
                            slot_stores.push((b_id, bi, ii, *val));
                        }
                        _ => {}
                    }
                }
            }
            if slot_loads != 1 || slot_stores.len() != 1 {
                continue;
            }
            let (store_bb, store_bi, store_ii, next_v) = slot_stores[0];
            if store_bb == header
                || nested_blocks.contains(&store_bb)
                || !cfg.dominates(store_bb, latch)
            {
                continue;
            }
            if load_bb == store_bb {
                if load_ii >= store_ii {
                    continue;
                }
            } else if !cfg.dominates(load_bb, store_bb) {
                continue;
            }

            let Some((signed_stride, upd_mode, chain)) = super::scev::trace_affine_step_chain(
                &func.blocks,
                &cfg,
                &body,
                latch,
                bb_idx,
                const_ints,
                dead_load,
                next_v,
                Some(&nested_blocks),
                true,
                is_release,
            ) else {
                continue;
            };
            let (upd_op, stride_c) = if signed_stride >= 0 {
                (IrBinOp::Add, signed_stride)
            } else {
                let Some(abs_s) = signed_stride.checked_neg() else {
                    continue;
                };
                (IrBinOp::Sub, abs_s)
            };
            let Some(total_delta) = stride_c.checked_mul(trip_count) else {
                continue;
            };
            if !super::scev::fits_int(total_delta, it) {
                continue;
            }

            let chain_vals: HashSet<ValueId> = chain.iter().map(|&(_, v)| v).collect();
            let mut valid = true;
            let mut has_outside_use = false;
            let mut has_outside_slot_load = false;
            for b in &func.blocks {
                let in_body = body.contains(&b.id);
                for inst in &b.insts {
                    if !in_body
                        && matches!(inst, IrInst::LoadLocal { slot, .. } if *slot == dead_slot)
                    {
                        has_outside_slot_load = true;
                    }
                    let is_chain_inst = inst.dst().is_some_and(|d| chain_vals.contains(&d));
                    let is_the_store = matches!(
                        inst,
                        IrInst::StoreLocal { slot, val, .. }
                            if b.id == store_bb && *slot == dead_slot && *val == next_v
                    );
                    inst.for_each_use(|v| {
                        if chain_vals.contains(&v) && !is_chain_inst && !is_the_store {
                            valid = false;
                        }
                        if v == dead_load {
                            if in_body {
                                if !is_chain_inst {
                                    valid = false;
                                }
                            } else {
                                has_outside_use = true;
                            }
                        }
                    });
                }
                match &b.term {
                    Terminator::Branch { cond: v, .. } | Terminator::Return(Some(v)) => {
                        let v = *v;
                        if chain_vals.contains(&v) {
                            valid = false;
                        }
                        if v == dead_load {
                            if in_body {
                                valid = false;
                            } else {
                                has_outside_use = true;
                            }
                        }
                    }
                    Terminator::Switch(sw) => {
                        let v = sw.discr;
                        if chain_vals.contains(&v) {
                            valid = false;
                        }
                        if v == dead_load {
                            if in_body {
                                valid = false;
                            } else {
                                has_outside_use = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            if !valid || (has_outside_use && load_bb != header) {
                continue;
            }

            // #1073: When `dead_slot` is never read outside the loop (and `dead_load` has no
            // outside SSA uses), emitting an exit `pos_init ± stride * trip_count` update only
            // creates dead exit arithmetic and extends the initializer's live range across the
            // loop. Skip the exit update and delete all now-unread stores to `dead_slot`.
            if has_outside_use || has_outside_slot_load {
                // Compute `pos_exit = pos_init ± (stride * trip_count)` and store it into `dead_slot`.
                // For body-loaded dead IVs with a dedicated single-predecessor `exit_bb` (e.g. an
                // outer-loop index `k` whose preheader reads `k` for pointer OSR setup), place the
                // collapsed update at `exit_bb` entry so it does not compete with inner-loop preheader
                // setup; otherwise place it at the end of `preheader`.
                let exit_single_pred = cfg.preds(exit_bb) == [header];
                let init_v = func.next_val;
                let delta_v = func.next_val + 1;
                let exit_v = func.next_val + 2;
                func.next_val += 3;
                let ty = IrType::Int(it);
                let update_insts = [
                    IrInst::LoadLocal {
                        dst: init_v,
                        slot: dead_slot,
                        ty: ty.clone(),
                    },
                    IrInst::ConstInt {
                        dst: delta_v,
                        val: total_delta,
                        ty: ty.clone(),
                    },
                    IrInst::BinOp {
                        dst: exit_v,
                        op: upd_op,
                        mode: upd_mode,
                        ty: ty.clone(),
                        lhs: init_v,
                        rhs: delta_v,
                        site_id: 0,
                    },
                    IrInst::StoreLocal {
                        slot: dead_slot,
                        val: exit_v,
                        ty: ty.clone(),
                    },
                ];
                if load_bb != header && exit_single_pred {
                    let insert_pos = func.blocks[exit_bi]
                        .insts
                        .iter()
                        .take_while(|inst| matches!(inst, IrInst::Phi { .. }))
                        .count();
                    func.blocks[exit_bi]
                        .insts
                        .splice(insert_pos..insert_pos, update_insts);
                } else {
                    func.blocks[p_bi].insts.extend(update_insts);
                }

                if has_outside_use {
                    let exit_phi_uses_dead = func.blocks[exit_bi].insts.iter().any(|inst| {
                        matches!(inst, IrInst::Phi { incoming, .. } if incoming.iter().any(|&(_, v)| v == dead_load))
                    });
                    if exit_single_pred && !exit_phi_uses_dead {
                        // Reload `dead_load` from `dead_slot` at `exit_bb` entry so `exit_v` does not
                        // stay live across the inner loop.
                        let insert_pos = func.blocks[exit_bi]
                            .insts
                            .iter()
                            .take_while(|inst| matches!(inst, IrInst::Phi { .. }))
                            .count();
                        func.blocks[exit_bi].insts.insert(
                            insert_pos,
                            IrInst::LoadLocal {
                                dst: dead_load,
                                slot: dead_slot,
                                ty,
                            },
                        );
                    } else {
                        for b in &mut func.blocks {
                            if body.contains(&b.id) {
                                continue;
                            }
                            for inst in &mut b.insts {
                                inst.for_each_use_mut(|v| {
                                    if *v == dead_load {
                                        *v = exit_v;
                                    }
                                });
                            }
                            match &mut b.term {
                                Terminator::Branch { cond: v, .. }
                                | Terminator::Return(Some(v)) => {
                                    if *v == dead_load {
                                        *v = exit_v;
                                    }
                                }
                                Terminator::Switch(sw) => {
                                    if sw.discr == dead_load {
                                        sw.discr = exit_v;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            func.blocks[load_bi]
                .insts
                .retain(|inst| !matches!(inst, IrInst::LoadLocal { dst, .. } if *dst == dead_load));
            if has_outside_use || has_outside_slot_load {
                func.blocks[store_bi].insts.retain(|inst| {
                    !matches!(
                        inst,
                        IrInst::StoreLocal { slot, val, .. } if *slot == dead_slot && *val == next_v
                    )
                });
            } else {
                // `dead_slot` is non-escaped and now has zero reads anywhere in `func`.
                for b in &mut func.blocks {
                    b.insts.retain(|inst| {
                        !matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == dead_slot)
                    });
                }
            }
            for (bi, v) in chain {
                func.blocks[bi].insts.retain(|inst| inst.dst() != Some(v));
            }
            changed = true;
        }
    }
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;

    fn make_u32_loop_fn(step: i64, even_bound: bool, read_iv_after: bool) -> IrProgram {
        let u32t = IrType::Int(IntType::U32);
        let mut bb0_insts = vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u32t.clone(),
            },
            IrInst::ConstInt {
                dst: 1,
                ty: u32t.clone(),
                val: 0,
            },
            IrInst::StoreLocal {
                slot: 1,
                val: 1,
                ty: u32t.clone(),
            },
        ];
        let bound_v = if even_bound {
            bb0_insts.push(IrInst::ConstInt {
                dst: 2,
                ty: u32t.clone(),
                val: 0xFFFF_FFFE,
            });
            bb0_insts.push(IrInst::BinOp {
                dst: 3,
                op: IrBinOp::BitAnd,
                mode: ArithMode::Wrapping,
                ty: u32t.clone(),
                lhs: 0,
                rhs: 2,
                site_id: 0,
            });
            3
        } else {
            0
        };
        let exit_insts = if read_iv_after {
            vec![IrInst::LoadLocal {
                dst: 20,
                slot: 1,
                ty: u32t.clone(),
            }]
        } else {
            vec![IrInst::ConstInt {
                dst: 20,
                ty: u32t.clone(),
                val: 0,
            }]
        };
        let func = IrFunction {
            id: 0,
            name: "f".into(),
            is_pub: true,
            inline_hint: crate::InlineHint::default(),
            is_hot: true,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 1,
            ret_ty: u32t.clone(),
            locals: vec![
                LocalSlot::new(0, "len".into(), u32t.clone(), false),
                LocalSlot::new(1, "i".into(), u32t.clone(), true),
                LocalSlot::new(2, "acc".into(), u32t.clone(), true),
            ],
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: bb0_insts,
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 1,
                            ty: u32t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: bound_v,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 2,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 7,
                            ty: u32t.clone(),
                            val: 3,
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 6,
                            rhs: 7,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 8,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 9,
                            ty: u32t.clone(),
                            val: step,
                        },
                        IrInst::BinOp {
                            dst: 10,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 9,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 10,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: exit_insts,
                    term: Terminator::Return(Some(20)),
                },
            ],
            next_val: 21,
            loop_bounds: HashMap::new(),
            ..Default::default()
        };
        IrProgram {
            functions: vec![func],
            ..IrProgram::default()
        }
    }

    #[test]
    fn converts_u32_step2_even_bound_loop_to_rotated_countdown() {
        let mut prog = make_u32_loop_fn(2, true, false);
        assert!(convert_u32_countup_to_countdown(&mut prog.functions[0]));
        verify_program(&prog).expect("MIR must verify after u32 countdown conversion");
        let f = &prog.functions[0];
        // Preheader computes `bound >> 1`.
        assert!(f.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Shr,
                ..
            }
        )));
        // Header is now an entry guard (`rem != 0`), latch jumps back directly to bb2.
        assert!(matches!(
            f.blocks[2].term,
            Terminator::Branch {
                then_bb: 2,
                else_bb: 3,
                ..
            }
        ));
        assert!(f.blocks[2].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Sub,
                ..
            }
        )));
    }

    #[test]
    fn rejects_u32_step2_when_bound_not_proven_even() {
        let mut prog = make_u32_loop_fn(2, false, false);
        assert!(!convert_u32_countup_to_countdown(&mut prog.functions[0]));
    }

    #[test]
    fn rejects_u32_countdown_when_iv_live_at_exit() {
        let mut prog = make_u32_loop_fn(2, true, true);
        assert!(!convert_u32_countup_to_countdown(&mut prog.functions[0]));
    }

    #[test]
    fn converts_u32_step1_dead_iv_loop_to_rotated_countdown() {
        let mut prog = make_u32_loop_fn(1, false, false);
        assert!(convert_u32_countup_to_countdown(&mut prog.functions[0]));
        verify_program(&prog).expect("MIR must verify after step-1 countdown conversion");
        assert!(matches!(
            prog.functions[0].blocks[2].term,
            Terminator::Branch {
                then_bb: 2,
                else_bb: 3,
                ..
            }
        ));
    }

    #[test]
    fn issue631_hoists_dead_counted_loop_slot_iv_to_preheader() {
        let u32t = IrType::Int(IntType::U32);
        let mut prog = IrProgram {
            functions: vec![IrFunction {
                id: 0,
                name: "hoist_slot_iv".into(),
                is_pub: true,
                inline_hint: crate::InlineHint::default(),
                is_hot: true,
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                allow_regs: Vec::new(),
                requires_banks: vec![],
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                branch_hints: HashMap::new(),
                unroll_hints: Default::default(),
                param_count: 1,
                ret_ty: u32t.clone(),
                locals: vec![
                    LocalSlot::new(0, "pos".into(), u32t.clone(), true),
                    LocalSlot::new(1, "k".into(), u32t.clone(), true),
                ],
                blocks: vec![
                    BasicBlock {
                        id: 0,
                        insts: vec![
                            IrInst::ConstInt {
                                dst: 0,
                                ty: u32t.clone(),
                                val: 0,
                            },
                            IrInst::ConstInt {
                                dst: 1,
                                ty: u32t.clone(),
                                val: 12,
                            },
                            IrInst::StoreLocal {
                                slot: 1,
                                val: 0,
                                ty: u32t.clone(),
                            },
                        ],
                        term: Terminator::Goto(1),
                    },
                    BasicBlock {
                        id: 1,
                        insts: vec![
                            IrInst::LoadLocal {
                                dst: 2,
                                slot: 0,
                                ty: u32t.clone(),
                            },
                            IrInst::LoadLocal {
                                dst: 3,
                                slot: 1,
                                ty: u32t.clone(),
                            },
                            IrInst::BinOp {
                                dst: 4,
                                op: IrBinOp::Lt,
                                mode: ArithMode::Checked,
                                ty: u32t.clone(),
                                lhs: 3,
                                rhs: 1,
                                site_id: 0,
                            },
                        ],
                        term: Terminator::Branch {
                            cond: 4,
                            then_bb: 2,
                            else_bb: 3,
                        },
                    },
                    BasicBlock {
                        id: 2,
                        insts: vec![
                            IrInst::ConstInt {
                                dst: 5,
                                ty: u32t.clone(),
                                val: 2,
                            },
                            IrInst::BinOp {
                                dst: 6,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 2,
                                rhs: 5,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 0,
                                val: 6,
                                ty: u32t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 7,
                                ty: u32t.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: 8,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 3,
                                rhs: 7,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 1,
                                val: 8,
                                ty: u32t.clone(),
                            },
                        ],
                        term: Terminator::Goto(1),
                    },
                    BasicBlock {
                        id: 3,
                        insts: vec![],
                        term: Terminator::Return(Some(2)),
                    },
                ],
                next_val: 9,
                loop_bounds: HashMap::new(),
                ..Default::default()
            }],
            ..IrProgram::default()
        };
        assert!(hoist_dead_counted_loop_slot_ivs(
            &mut prog.functions[0],
            true
        ));
        verify_program(&prog).expect("MIR must verify after hoisting dead slot IV");
        let f = &prog.functions[0];
        // Preheader must compute `pos + 24` and store to slot 0.
        assert!(
            f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 24, .. }))
        );
        assert!(
            f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 0, .. }))
        );
        // Inner loop header and body must no longer touch slot 0.
        assert!(
            !f.blocks[1]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::LoadLocal { slot: 0, .. }))
        );
        assert!(
            !f.blocks[2]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 0, .. }))
        );
        // Exit block reloads `dst: 2` from slot 0 so no SSA live range crosses the loop.
        assert!(f.blocks[3].insts.iter().any(|i| matches!(
            i,
            IrInst::LoadLocal {
                dst: 2,
                slot: 0,
                ..
            }
        )));
    }

    #[test]
    fn hoist_dead_slot_iv_loaded_in_body_with_reloaded_counter() {
        let u8t = IrType::Int(IntType::U8);
        // slot 0: k (dead inside inner loop, read after exit)
        // slot 1: q (0..4, loaded in header AND reloaded in latch)
        let mut prog = IrProgram {
            functions: vec![IrFunction {
                id: 0,
                name: "f".into(),
                param_count: 1,
                locals: vec![
                    LocalSlot::new(0, "k".into(), u8t.clone(), true),
                    LocalSlot::new(1, "q".into(), u8t.clone(), true),
                ],
                ret_ty: u8t.clone(),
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
                                slot: 1,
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
                                slot: 1,
                                ty: u8t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 2,
                                ty: u8t.clone(),
                                val: 4,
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
                            IrInst::LoadLocal {
                                dst: 4,
                                slot: 0,
                                ty: u8t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 5,
                                ty: u8t.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: 6,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u8t.clone(),
                                lhs: 4,
                                rhs: 5,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 0,
                                val: 6,
                                ty: u8t.clone(),
                            },
                            IrInst::LoadLocal {
                                dst: 7,
                                slot: 1,
                                ty: u8t.clone(),
                            },
                            IrInst::BinOp {
                                dst: 8,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u8t.clone(),
                                lhs: 7,
                                rhs: 5,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 1,
                                val: 8,
                                ty: u8t.clone(),
                            },
                        ],
                        term: Terminator::Goto(1),
                    },
                    BasicBlock {
                        id: 3,
                        insts: vec![IrInst::LoadLocal {
                            dst: 9,
                            slot: 0,
                            ty: u8t.clone(),
                        }],
                        term: Terminator::Return(Some(9)),
                    },
                ],
                next_val: 10,
                ..Default::default()
            }],
            ..IrProgram::default()
        };
        assert!(hoist_dead_counted_loop_slot_ivs(
            &mut prog.functions[0],
            true
        ));
        verify_program(&prog).expect("MIR must verify after hoisting body-loaded dead slot IV");
        let f = &prog.functions[0];
        assert!(
            f.blocks[3]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 4, .. }))
        );
        assert!(!f.blocks[2].insts.iter().any(|i| matches!(
            i,
            IrInst::LoadLocal { slot: 0, .. } | IrInst::StoreLocal { slot: 0, .. }
        )));
    }

    #[test]
    fn issue1073_skips_exit_update_and_init_store_when_dead_slot_iv_unread_after_loop() {
        let u32t = IrType::Int(IntType::U32);
        // slot 0: dead IV initialized to 0 before loop, incremented by 1 in body, never read outside.
        // slot 1: loop counter 0..64.
        let mut prog = IrProgram {
            functions: vec![IrFunction {
                id: 0,
                name: "f".into(),
                param_count: 0,
                locals: vec![
                    LocalSlot::new(0, "dead_iv".into(), u32t.clone(), true),
                    LocalSlot::new(1, "q".into(), u32t.clone(), true),
                ],
                ret_ty: IrType::Unit,
                blocks: vec![
                    BasicBlock {
                        id: 0,
                        insts: vec![
                            IrInst::ConstInt {
                                dst: 0,
                                ty: u32t.clone(),
                                val: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 0,
                                val: 0,
                                ty: u32t.clone(),
                            },
                            IrInst::StoreLocal {
                                slot: 1,
                                val: 0,
                                ty: u32t.clone(),
                            },
                        ],
                        term: Terminator::Goto(1),
                    },
                    BasicBlock {
                        id: 1,
                        insts: vec![
                            IrInst::LoadLocal {
                                dst: 1,
                                slot: 1,
                                ty: u32t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 2,
                                ty: u32t.clone(),
                                val: 64,
                            },
                            IrInst::BinOp {
                                dst: 3,
                                op: IrBinOp::Lt,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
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
                            IrInst::LoadLocal {
                                dst: 4,
                                slot: 0,
                                ty: u32t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 5,
                                ty: u32t.clone(),
                                val: 1,
                            },
                            IrInst::BinOp {
                                dst: 6,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 4,
                                rhs: 5,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 0,
                                val: 6,
                                ty: u32t.clone(),
                            },
                            IrInst::LoadLocal {
                                dst: 7,
                                slot: 1,
                                ty: u32t.clone(),
                            },
                            IrInst::BinOp {
                                dst: 8,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 7,
                                rhs: 5,
                                site_id: 0,
                            },
                            IrInst::StoreLocal {
                                slot: 1,
                                val: 8,
                                ty: u32t.clone(),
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
                next_val: 9,
                ..Default::default()
            }],
            ..IrProgram::default()
        };
        assert!(hoist_dead_counted_loop_slot_ivs(
            &mut prog.functions[0],
            true
        ));
        verify_program(&prog).expect("MIR must verify after dropping unread dead slot IV");
        let f = &prog.functions[0];
        // Exit block must remain completely empty (no dead `init + 64` update).
        assert!(
            f.blocks[3].insts.is_empty(),
            "unexpected exit update: {:?}",
            f.blocks[3].insts
        );
        // No block anywhere in the function may touch slot 0 (including pre-loop init store).
        for b in &f.blocks {
            assert!(
                !b.insts.iter().any(|i| matches!(
                    i,
                    IrInst::LoadLocal { slot: 0, .. } | IrInst::StoreLocal { slot: 0, .. }
                )),
                "unexpected remaining access to dead slot 0 in bb{}: {:?}",
                b.id,
                b.insts
            );
        }
    }
}
