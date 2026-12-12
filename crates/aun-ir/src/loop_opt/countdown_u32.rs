//! 32-bit unsigned count-up -> rotated countdown conversion (`aun-ir::loop_opt::countdown_u32`).
//!
//! Converts top-tested `u32` loops (`i = 0; while i < bound { ...; i += step }`) whose induction
//! variable is dead inside the body (after pointer OSR) and dead after the loop into rotated
//! countdown loops (`rem = trips; if rem != 0 { do { ...; rem -= 1; } while rem != 0 }`).
//!
//! Supports `step == 1` (for any `u32` bound, `trips = bound`) and `step == 2` when `bound` is
//! statically known to be even (e.g. `limit & !1` produced by `unroll_hot_runtime_loops_2x`,
//! `trips = bound >> 1`). On `pi32v2` this eliminates both the loop-bound reload and the
//! separate increment, lowering the latch directly to 1-instruction `if (--rN != 0) goto L`.

use super::*;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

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

        if header == latch {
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
        let preheader_id = outside_preds[0];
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
        let hdr_other_used_outside = func.blocks.iter().any(|bb| {
            bb.id != header
                && (bb.insts.iter().any(|inst| {
                    let mut hit = false;
                    inst.for_each_use(|v| {
                        if hdr_other_defs.contains(&v) {
                            hit = true;
                        }
                    });
                    hit
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                    if hdr_other_defs.contains(&v)
                ))
        });
        if hdr_other_used_outside {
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
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            branch_hints: HashMap::new(),
            param_count: 1,
            ret_ty: u32t.clone(),
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "len".into(),
                    ty: u32t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "i".into(),
                    ty: u32t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 2,
                    name: "acc".into(),
                    ty: u32t.clone(),
                    mutable: true,
                },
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
}
