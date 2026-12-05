use super::*;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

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
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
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

        let is_u16_slot =
            |slot: SlotId| -> bool { func.locals.iter().any(|l| l.id == slot && l.ty == u16t) };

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
            let hdr_defs: HashSet<ValueId> = hdr_insts.iter().filter_map(|i| i.dst()).collect();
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
            struct CanInvHdrCtx<'a> {
                header: BlockId,
                pre_id: BlockId,
                iv_slot: SlotId,
                cfg: &'a Cfg,
                def_bb: &'a HashMap<ValueId, BlockId>,
                hdr_by_dst: &'a HashMap<ValueId, IrInst>,
                escaped: &'a [bool],
                body_slot_stores: &'a HashSet<SlotId>,
            }
            fn can_inv_hdr(v: ValueId, ctx: &CanInvHdrCtx<'_>) -> bool {
                if ctx.def_bb.get(&v).copied() != Some(ctx.header) {
                    return ctx
                        .def_bb
                        .get(&v)
                        .is_some_and(|db| ctx.cfg.dominates(*db, ctx.pre_id));
                }
                match ctx.hdr_by_dst.get(&v) {
                    Some(IrInst::ConstInt { .. } | IrInst::ConstBool { .. }) => true,
                    Some(IrInst::LoadLocal { slot, .. }) => {
                        *slot != ctx.iv_slot
                            && ((*slot as usize) >= ctx.escaped.len()
                                || !ctx.escaped[*slot as usize])
                            && !ctx.body_slot_stores.contains(slot)
                    }
                    Some(IrInst::SliceLen { slice, .. }) => can_inv_hdr(*slice, ctx),
                    Some(IrInst::Cast { val, .. }) => can_inv_hdr(*val, ctx),
                    _ => false,
                }
            }
            let inv_ctx = CanInvHdrCtx {
                header,
                pre_id: pre_or_guard_id,
                iv_slot,
                cfg: &cfg,
                def_bb: &def_bb,
                hdr_by_dst: &hdr_by_dst,
                escaped: &escaped,
                body_slot_stores: &body_slot_stores,
            };
            if !can_inv_hdr(*rhs, &inv_ctx) {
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
                && let Some(pos) = pre_insts
                    .iter()
                    .rposition(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot))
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
            if let IrInst::BinOp {
                op,
                lhs: al,
                rhs: ar,
                ..
            } = &mut func.blocks[latch_idx].insts[latch_add_ii]
            {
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
                            if bid != latch
                                || store_pos.is_some()
                                || add1_defs.get(val) != Some(&iv_slot)
                            {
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
            let drop_vals: HashSet<ValueId> = [other_loads[0], old_add_val, other_loads[1], cond]
                .into_iter()
                .collect();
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
            let pg_kind = if matches!(func.blocks[pg_idx].term, Terminator::Goto(t) if t == header)
            {
                let Some(bc) = bound_const else {
                    continue;
                };
                let Some(start_c) =
                    find_loop_iv_init(func, &cfg, pre_or_guard_id, iv_slot, &consts)
                else {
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
        let has_call = body
            .iter()
            .filter_map(|bid| bb_idx_map.get(bid))
            .any(|&bi| {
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
                        let store_ii = latch_insts.iter().rposition(
                            |i| matches!(i, IrInst::StoreLocal { val, .. } if val == l_lhs),
                        )?;
                        let IrInst::StoreLocal { slot, .. } = latch_insts[store_ii] else {
                            return None;
                        };
                        (slot, None)
                    }
                };
                let store_ii = latch_insts.iter().rposition(
                    |i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot),
                )?;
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

/// Narrows unrotated `u16` count-up loop induction variables (`for i in 0u16..16u16`) directly
/// in-place to `u8` when every value `iv_slot` can hold is statically proven in `0..=255` (#239).
///
/// Works on unrotated loops (including loops with calls or inner loops, as on MCS-51) without
/// introducing a second countdown slot. `IndexAddr` uses accept the narrowed `u8` directly; any
/// remaining `u16` use receives a local `Cast(U8 -> U16)`.
pub fn narrow_u16_countup_ivs(func: &mut IrFunction) -> bool {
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
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (_, body))| {
                (h != entry_id && !processed_headers.contains(&h)).then_some((h, body))
            })
            .collect();
        loops.sort_by_key(|(h, body)| (body.len(), *h));

        let Some((header, body)) = loops.into_iter().next() else {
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
        let preheader = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let (Some(&hdr_idx), Some(&pre_idx)) =
            (bb_idx_map.get(&header), bb_idx_map.get(&preheader))
        else {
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
        if !body.contains(&then_bb) || body.contains(&else_bb) {
            continue;
        }

        let mut defs: HashMap<ValueId, (usize, usize)> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(d) = inst.dst() {
                    defs.insert(d, (bi, ii));
                }
            }
        }

        // Header condition must be `iv < lim` or `iv <= lim` (u16).
        let Some(&(cmp_bi, cmp_ii)) = defs.get(&cond) else {
            continue;
        };
        if cmp_bi != hdr_idx {
            continue;
        }
        let (cmp_op, cmp_lhs, cmp_rhs) = match &func.blocks[cmp_bi].insts[cmp_ii] {
            IrInst::BinOp {
                op: op @ (IrBinOp::Lt | IrBinOp::Le),
                ty,
                lhs,
                rhs,
                ..
            } if *ty == u16t => (*op, *lhs, *rhs),
            _ => continue,
        };
        let Some(&(lhs_bi, lhs_ii)) = defs.get(&cmp_lhs) else {
            continue;
        };
        if lhs_bi != hdr_idx {
            continue;
        }
        let IrInst::LoadLocal {
            slot: iv_slot,
            ty: lhs_ty,
            ..
        } = &func.blocks[lhs_bi].insts[lhs_ii]
        else {
            continue;
        };
        if *lhs_ty != u16t {
            continue;
        }
        let iv_slot = *iv_slot;
        let escaped = func.escaped_locals();
        let Some(slot_idx) = func.locals.iter().position(|l| l.id == iv_slot) else {
            continue;
        };
        if slot_idx < func.param_count || escaped.get(slot_idx).copied().unwrap_or(true) {
            continue;
        }

        // Upper bound on `iv` inside the loop body.
        enum LimSource {
            Const(i64),
            ZextU8(ValueId),
        }
        let (lim_src, max_in_body): (LimSource, i64) = match defs.get(&cmp_rhs) {
            Some(&(rbi, rii)) => match &func.blocks[rbi].insts[rii] {
                IrInst::ConstInt { val, ty, .. } if *ty == u16t && *val >= 0 => {
                    let max_b = if cmp_op == IrBinOp::Lt {
                        *val - 1
                    } else {
                        *val
                    };
                    if max_b > 254 {
                        continue;
                    }
                    (LimSource::Const(*val), max_b.max(0))
                }
                IrInst::Cast {
                    val,
                    from_ty,
                    to_ty,
                    ..
                } if *from_ty == u8t && *to_ty == u16t && cmp_op == IrBinOp::Lt => {
                    (LimSource::ZextU8(*val), 254)
                }
                _ => continue,
            },
            None => continue,
        };

        // Collect every StoreLocal to `iv_slot` across the entire function.
        // Require exactly 2: init in `preheader`, and step `iv + step_c` in `body`.
        let mut all_stores: Vec<(usize, usize, ValueId)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::StoreLocal { slot, val, .. } = inst
                    && *slot == iv_slot
                {
                    all_stores.push((bi, ii, *val));
                }
            }
        }
        if all_stores.len() != 2 {
            continue;
        }
        let (init_store, step_store) = if all_stores[0].0 == pre_idx
            && body.contains(&func.blocks[all_stores[1].0].id)
        {
            (all_stores[0], all_stores[1])
        } else if all_stores[1].0 == pre_idx && body.contains(&func.blocks[all_stores[0].0].id) {
            (all_stores[1], all_stores[0])
        } else {
            continue;
        };

        // Verify init value is in 0..=255.
        let init_src: LimSource = match defs.get(&init_store.2) {
            Some(&(ibi, iii)) => match &func.blocks[ibi].insts[iii] {
                IrInst::ConstInt { val, ty, .. } if *ty == u16t && (0..=255).contains(val) => {
                    LimSource::Const(*val)
                }
                IrInst::Cast {
                    val,
                    from_ty,
                    to_ty,
                    ..
                } if *from_ty == u8t && *to_ty == u16t => LimSource::ZextU8(*val),
                _ => continue,
            },
            None => continue,
        };

        // Verify step is `LoadLocal(iv_slot) + step_c` with `max_in_body + step_c <= 255`.
        let Some(&(add_bi, add_ii)) = defs.get(&step_store.2) else {
            continue;
        };
        if add_bi != step_store.0 {
            continue;
        }
        let (step_load_val, step_c) = match &func.blocks[add_bi].insts[add_ii] {
            IrInst::BinOp {
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } if *ty == u16t => {
                let is_iv_load = |v: &ValueId| {
                    *v == cmp_lhs
                        || defs.get(v).is_some_and(|&(bi, ii)| {
                            (bi == add_bi || bi == hdr_idx)
                                && matches!(
                                    func.blocks[bi].insts[ii],
                                    IrInst::LoadLocal { slot, .. } if slot == iv_slot
                                )
                        })
                };
                let lhs_is_iv = is_iv_load(lhs);
                let rhs_is_iv = is_iv_load(rhs);
                if lhs_is_iv
                    && let Some(&(cbi, cii)) = defs.get(rhs)
                    && let IrInst::ConstInt { val, .. } = func.blocks[cbi].insts[cii]
                    && val >= 1
                {
                    (*lhs, val)
                } else if rhs_is_iv
                    && let Some(&(cbi, cii)) = defs.get(lhs)
                    && let IrInst::ConstInt { val, .. } = func.blocks[cbi].insts[cii]
                    && val >= 1
                {
                    (*rhs, val)
                } else {
                    continue;
                }
            }
            _ => continue,
        };
        if max_in_body + step_c > 255 {
            continue;
        }

        // All soundness checks passed! Narrow `iv_slot` from u16 to u8 in-place.
        func.locals[slot_idx].ty = u8t.clone();
        let mut next_val = func.next_val;
        let mut fresh = || {
            let v = next_val;
            next_val += 1;
            v
        };

        // 1. Rewrite init StoreLocal in preheader.
        let init_val8 = match init_src {
            LimSource::Const(c) => {
                let v = fresh();
                func.blocks[init_store.0].insts.insert(
                    init_store.1,
                    IrInst::ConstInt {
                        dst: v,
                        ty: u8t.clone(),
                        val: c,
                    },
                );
                v
            }
            LimSource::ZextU8(v) => v,
        };
        let init_store_pos = if matches!(init_src, LimSource::Const(_)) {
            init_store.1 + 1
        } else {
            init_store.1
        };
        if let IrInst::StoreLocal { val, ty, .. } =
            &mut func.blocks[init_store.0].insts[init_store_pos]
        {
            *val = init_val8;
            *ty = u8t.clone();
        }

        // 2. Rewrite header comparison (`cmp_bi == hdr_idx`).
        let lim_val8 = match lim_src {
            LimSource::Const(c) => {
                let v = fresh();
                func.blocks[cmp_bi].insts.insert(
                    cmp_ii,
                    IrInst::ConstInt {
                        dst: v,
                        ty: u8t.clone(),
                        val: c,
                    },
                );
                v
            }
            LimSource::ZextU8(v) => v,
        };
        let cmp_pos = if matches!(lim_src, LimSource::Const(_)) {
            cmp_ii + 1
        } else {
            cmp_ii
        };
        if let IrInst::BinOp { ty, rhs, .. } = &mut func.blocks[cmp_bi].insts[cmp_pos] {
            *ty = u8t.clone();
            *rhs = lim_val8;
        }

        // 3. Rewrite step add + StoreLocal in `step_store.0`.
        let step_c8 = fresh();
        let add_pos = func.blocks[add_bi]
            .insts
            .iter()
            .position(|i| i.dst() == Some(step_store.2))
            .unwrap();
        func.blocks[add_bi].insts.insert(
            add_pos,
            IrInst::ConstInt {
                dst: step_c8,
                ty: u8t.clone(),
                val: step_c,
            },
        );
        if let IrInst::BinOp { ty, lhs, rhs, .. } = &mut func.blocks[add_bi].insts[add_pos + 1] {
            *ty = u8t.clone();
            *lhs = step_load_val;
            *rhs = step_c8;
        }
        for inst in &mut func.blocks[step_store.0].insts {
            if let IrInst::StoreLocal { slot, val, ty } = inst
                && *slot == iv_slot
                && *val == step_store.2
            {
                *ty = u8t.clone();
            }
        }

        // 4. Rewrite all `LoadLocal { slot: iv_slot }` to `u8`, inserting `Cast(U8 -> U16)` only
        //    for non-`IndexAddr` uses that still expect `u16` (excluding the narrowed header cmp
        //    and step add).
        let mut narrow_loads: HashSet<ValueId> = HashSet::new();
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let IrInst::LoadLocal { dst, slot, ty } = inst
                    && *slot == iv_slot
                {
                    *ty = u8t.clone();
                    narrow_loads.insert(*dst);
                }
            }
        }
        let narrowed_binops: HashSet<ValueId> = HashSet::from([cond, step_store.2]);
        let mut needs_wide: HashSet<ValueId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if inst.dst().is_some_and(|d| narrowed_binops.contains(&d)) {
                    continue;
                }
                match inst {
                    IrInst::IndexAddr { base, index, .. } => {
                        if narrow_loads.contains(base) {
                            needs_wide.insert(*base);
                        }
                        let _ = index; // IndexAddr natively accepts u8!
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if narrow_loads.contains(&v) {
                                needs_wide.insert(v);
                            }
                        });
                    }
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && narrow_loads.contains(&v)
            {
                needs_wide.insert(v);
            }
        }
        if !needs_wide.is_empty() {
            let mut wide_map: HashMap<ValueId, ValueId> = HashMap::new();
            for bb in &mut func.blocks {
                let mut i = 0;
                while i < bb.insts.len() {
                    if let IrInst::LoadLocal { dst, slot, .. } = bb.insts[i]
                        && slot == iv_slot
                        && needs_wide.contains(&dst)
                    {
                        let w = fresh();
                        wide_map.insert(dst, w);
                        bb.insts.insert(
                            i + 1,
                            IrInst::Cast {
                                dst: w,
                                val: dst,
                                from_ty: u8t.clone(),
                                to_ty: u16t.clone(),
                            },
                        );
                        i += 2;
                        continue;
                    }
                    i += 1;
                }
            }
            for bb in &mut func.blocks {
                for inst in &mut bb.insts {
                    if inst.dst().is_some_and(|d| narrowed_binops.contains(&d)) {
                        continue;
                    }
                    match inst {
                        IrInst::Cast {
                            val,
                            from_ty,
                            to_ty,
                            ..
                        } if *from_ty == u8t && *to_ty == u16t && wide_map.contains_key(val) => {}
                        IrInst::IndexAddr { base, .. } => {
                            if let Some(&w) = wide_map.get(base) {
                                *base = w;
                            }
                        }
                        _ => {
                            inst.for_each_use_mut(|v| {
                                if let Some(&w) = wide_map.get(v) {
                                    *v = w;
                                }
                            });
                        }
                    }
                }
                match &mut bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        if let Some(&w) = wide_map.get(v) {
                            *v = w;
                        }
                    }
                    _ => {}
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

/// Narrows `u16` countdown locals (such as `Cursor`/`CursorMut` `rem_slot` on `<= 255`-byte
/// buffers) directly in-place to `u8` when initialized to a value statically proven in `0..=255`
/// (`ConstInt(0..=255)`, `Cast(U8 -> U16)`, or non-underflowing `ConstInt(<= 255) - Cast(U8 -> U16)`)
/// and only decremented by small constants (`1..=4`) inside loops (#246).
pub fn narrow_u16_countdown_locals(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let escaped = func.escaped_locals();
    let mut any_changed = false;

    let n_locals = func.locals.len();
    for slot_idx in func.param_count..n_locals {
        if func.locals[slot_idx].ty != u16t || escaped.get(slot_idx).copied().unwrap_or(true) {
            continue;
        }
        let slot_id = func.locals[slot_idx].id;

        let mut defs: HashMap<ValueId, (usize, usize)> = HashMap::new();
        let mut stores: Vec<(usize, usize, ValueId)> = Vec::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let Some(d) = inst.dst() {
                    defs.insert(d, (bi, ii));
                }
                if let IrInst::StoreLocal { slot, val, .. } = inst
                    && *slot == slot_id
                {
                    stores.push((bi, ii, *val));
                }
            }
        }
        if stores.len() < 2 {
            continue;
        }

        enum CountdownInit {
            Const(i64),
            ZextU8(ValueId),
            SubFromConst {
                c: i64,
                rhs_u8: ValueId,
                mode: ArithMode,
            },
        }
        // Partition stores into: 1 init store (value in 0..=255) and >=1 decrement stores
        // (`LoadLocal(slot_id) - k` with `1 <= k <= 4`).
        let mut init_store: Option<(usize, usize, ValueId, CountdownInit)> = None;
        let mut dec_stores: Vec<(usize, usize, ValueId, ValueId, i64)> = Vec::new(); // (sbi, sii, add_dst, load_v, k)
        let mut ok = true;
        for &(sbi, sii, sval) in &stores {
            let Some(&(dbi, dii)) = defs.get(&sval) else {
                ok = false;
                break;
            };
            match &func.blocks[dbi].insts[dii] {
                IrInst::ConstInt { val, ty, .. } if *ty == u16t && (0..=255).contains(val) => {
                    if init_store.is_some() {
                        ok = false;
                        break;
                    }
                    init_store = Some((sbi, sii, sval, CountdownInit::Const(*val)));
                }
                IrInst::Cast {
                    val,
                    from_ty,
                    to_ty,
                    ..
                } if *from_ty == u8t && *to_ty == u16t => {
                    if init_store.is_some() {
                        ok = false;
                        break;
                    }
                    init_store = Some((sbi, sii, sval, CountdownInit::ZextU8(*val)));
                }
                IrInst::BinOp {
                    op: IrBinOp::Sub,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *ty == u16t => {
                    // Check if this is a decrement: `LoadLocal(slot_id) - k` (`1 <= k <= 4`).
                    let lhs_is_self = defs.get(lhs).is_some_and(|&(bi, ii)| {
                        matches!(
                            func.blocks[bi].insts[ii],
                            IrInst::LoadLocal { slot, .. } if slot == slot_id
                        )
                    });
                    if lhs_is_self
                        && let Some(&(rbi, rii)) = defs.get(rhs)
                        && let IrInst::ConstInt { val: k, .. } = func.blocks[rbi].insts[rii]
                        && (1..=4).contains(&k)
                    {
                        dec_stores.push((sbi, sii, sval, *lhs, k));
                    } else if *mode != ArithMode::Wrapping
                        && let Some(&(lbi, lii)) = defs.get(lhs)
                        && let IrInst::ConstInt { val: c, .. } = func.blocks[lbi].insts[lii]
                        && (0..=255).contains(&c)
                        && let Some(&(rbi, rii)) = defs.get(rhs)
                        && let IrInst::Cast {
                            val: rhs_u8,
                            from_ty,
                            to_ty,
                            ..
                        } = &func.blocks[rbi].insts[rii]
                        && *from_ty == u8t
                        && *to_ty == u16t
                    {
                        if init_store.is_some() {
                            ok = false;
                            break;
                        }
                        init_store = Some((
                            sbi,
                            sii,
                            sval,
                            CountdownInit::SubFromConst {
                                c,
                                rhs_u8: *rhs_u8,
                                mode: *mode,
                            },
                        ));
                    } else {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        let Some((init_bi, init_ii, _init_val, init_kind)) = init_store else {
            continue;
        };
        if !ok || dec_stores.is_empty() {
            continue;
        }

        // Narrow `slot_id` to `u8`!
        func.locals[slot_idx].ty = u8t.clone();
        let mut next_val = func.next_val;
        let mut fresh = || {
            let v = next_val;
            next_val += 1;
            v
        };

        // 1. Rewrite init store.
        let init_v8 = match init_kind {
            CountdownInit::Const(c) => {
                let v = fresh();
                func.blocks[init_bi].insts.insert(
                    init_ii,
                    IrInst::ConstInt {
                        dst: v,
                        ty: u8t.clone(),
                        val: c,
                    },
                );
                v
            }
            CountdownInit::ZextU8(v) => v,
            CountdownInit::SubFromConst { c, rhs_u8, mode } => {
                let cv = fresh();
                let sub_v = fresh();
                func.blocks[init_bi].insts.splice(
                    init_ii..init_ii,
                    [
                        IrInst::ConstInt {
                            dst: cv,
                            ty: u8t.clone(),
                            val: c,
                        },
                        IrInst::BinOp {
                            dst: sub_v,
                            op: IrBinOp::Sub,
                            mode,
                            ty: u8t.clone(),
                            lhs: cv,
                            rhs: rhs_u8,
                            site_id: 0,
                        },
                    ],
                );
                sub_v
            }
        };
        let init_shift = match init_kind {
            CountdownInit::Const(_) => 1,
            CountdownInit::ZextU8(_) => 0,
            CountdownInit::SubFromConst { .. } => 2,
        };
        if let IrInst::StoreLocal { val, ty, .. } =
            &mut func.blocks[init_bi].insts[init_ii + init_shift]
        {
            *val = init_v8;
            *ty = u8t.clone();
        }

        // 2. Rewrite each decrement `Sub` and its `StoreLocal`.
        let mut narrowed_insts: HashSet<ValueId> = HashSet::new();
        for &(sbi, _, sub_dst, load_v, k) in &dec_stores {
            narrowed_insts.insert(sub_dst);
            if let Some(sub_pos) = func.blocks[sbi]
                .insts
                .iter()
                .position(|i| i.dst() == Some(sub_dst))
            {
                let kc = fresh();
                func.blocks[sbi].insts.insert(
                    sub_pos,
                    IrInst::ConstInt {
                        dst: kc,
                        ty: u8t.clone(),
                        val: k,
                    },
                );
                if let IrInst::BinOp { ty, lhs, rhs, .. } = &mut func.blocks[sbi].insts[sub_pos + 1]
                {
                    *ty = u8t.clone();
                    *lhs = load_v;
                    *rhs = kc;
                }
            }
            for inst in &mut func.blocks[sbi].insts {
                if let IrInst::StoreLocal { slot, val, ty } = inst
                    && *slot == slot_id
                    && *val == sub_dst
                {
                    *ty = u8t.clone();
                }
            }
        }

        // 3. Rewrite all `LoadLocal(slot_id)` to `u8`, narrow comparisons against `0..=255`
        //    constants directly to `u8`, and insert `Cast(U8 -> U16)` only for any other use.
        let mut load_vals: HashSet<ValueId> = HashSet::new();
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                if let IrInst::LoadLocal { dst, slot, ty } = inst
                    && *slot == slot_id
                {
                    *ty = u8t.clone();
                    load_vals.insert(*dst);
                }
            }
        }
        // Narrow `BinOp(Eq/Ne/Lt/Le/Gt/Ge, load_v, ConstInt(0..=255))` to `u8`.
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
            }
        }
        for bb in &mut func.blocks {
            let mut i = 0;
            while i < bb.insts.len() {
                let cmp_rewrite = match &bb.insts[i] {
                    IrInst::BinOp {
                        dst,
                        op:
                            IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *ty == u16t => {
                        if load_vals.contains(lhs)
                            && let Some(&c) = consts.get(rhs)
                            && (0..=255).contains(&c)
                        {
                            Some((*dst, true, c))
                        } else if load_vals.contains(rhs)
                            && let Some(&c) = consts.get(lhs)
                            && (0..=255).contains(&c)
                        {
                            Some((*dst, false, c))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((cdst, is_rhs_const, c)) = cmp_rewrite {
                    let cv = fresh();
                    bb.insts.insert(
                        i,
                        IrInst::ConstInt {
                            dst: cv,
                            ty: u8t.clone(),
                            val: c,
                        },
                    );
                    if let IrInst::BinOp { ty, lhs, rhs, .. } = &mut bb.insts[i + 1] {
                        *ty = u8t.clone();
                        if is_rhs_const {
                            *rhs = cv;
                        } else {
                            *lhs = cv;
                        }
                    }
                    narrowed_insts.insert(cdst);
                    i += 2;
                    continue;
                }
                i += 1;
            }
        }

        // Insert `Cast(U8 -> U16)` only for `load_vals` that still have a non-narrowed use.
        let mut needs_wide: HashSet<ValueId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if inst.dst().is_some_and(|d| narrowed_insts.contains(&d)) {
                    continue;
                }
                inst.for_each_use(|v| {
                    if load_vals.contains(&v) {
                        needs_wide.insert(v);
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && load_vals.contains(&v)
            {
                needs_wide.insert(v);
            }
        }
        if !needs_wide.is_empty() {
            let mut wide_map: HashMap<ValueId, ValueId> = HashMap::new();
            for bb in &mut func.blocks {
                let mut i = 0;
                while i < bb.insts.len() {
                    if let IrInst::LoadLocal { dst, slot, .. } = bb.insts[i]
                        && slot == slot_id
                        && needs_wide.contains(&dst)
                    {
                        let w = fresh();
                        wide_map.insert(dst, w);
                        bb.insts.insert(
                            i + 1,
                            IrInst::Cast {
                                dst: w,
                                val: dst,
                                from_ty: u8t.clone(),
                                to_ty: u16t.clone(),
                            },
                        );
                        i += 2;
                        continue;
                    }
                    i += 1;
                }
            }
            for bb in &mut func.blocks {
                for inst in &mut bb.insts {
                    if inst.dst().is_some_and(|d| narrowed_insts.contains(&d)) {
                        continue;
                    }
                    if let IrInst::Cast {
                        val,
                        from_ty,
                        to_ty,
                        ..
                    } = inst
                        && *from_ty == u8t
                        && *to_ty == u16t
                        && wide_map.contains_key(val)
                    {
                        continue;
                    }
                    inst.for_each_use_mut(|v| {
                        if let Some(&w) = wide_map.get(v) {
                            *v = w;
                        }
                    });
                }
                if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } =
                    &mut bb.term
                    && let Some(&w) = wide_map.get(v)
                {
                    *v = w;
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
