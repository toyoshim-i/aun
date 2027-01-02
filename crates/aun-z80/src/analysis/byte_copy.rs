use super::*;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

pub(crate) fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(it) | IrType::Fixed { base: it, .. } => it.is_signed(),
        _ => false,
    }
}

pub(crate) fn count_val_uses(func: &IrFunction, target: ValueId) -> usize {
    let mut n = 0usize;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst.uses_val(target) {
                n += 1;
            }
        }
        if matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
        ) {
            n += 1;
        }
    }
    n
}

/// Value of `val` in `func` when it is defined by a constant instruction.
pub(crate) fn const_value_of(func: &IrFunction, val: ValueId) -> Option<i64> {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| match i {
            IrInst::ConstInt { dst, val: c, .. } if *dst == val => Some(*c),
            IrInst::ConstBool { dst, val: c } if *dst == val => Some(i64::from(*c)),
            _ => None,
        })
}

/// Detects pure leaf `fn(v: i16) -> i16 { if v < 0 { 0 -% v } else { v } }` (or `v >= 0`)
/// so codegen can emit a 10-byte `HL`-only body without clobbering `BC`/`DE` (#198).
pub(super) fn detect_abs_i16_leaf(func: &IrFunction) -> bool {
    if func.is_test
        || func.interrupt_source.is_some()
        || func.param_count != 1
        || func.locals.is_empty()
        || func.locals[0].ty != IrType::Int(IntType::I16)
        || func.ret_ty != IrType::Int(IntType::I16)
        || !(3..=4).contains(&func.blocks.len())
    {
        return false;
    }
    let bb_map: HashMap<BlockId, &BasicBlock> = func.blocks.iter().map(|b| (b.id, b)).collect();
    let entry = &func.blocks[0];
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = entry.term
    else {
        return false;
    };
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut param0_vals: HashSet<ValueId> = HashSet::new();
    let mut cmp_op: Option<IrBinOp> = None;
    for inst in &entry.insts {
        match inst {
            IrInst::ConstInt { dst, val, .. } => {
                consts.insert(*dst, *val);
            }
            IrInst::LoadLocal { dst, slot: 0, .. } => {
                param0_vals.insert(*dst);
            }
            IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::Lt | IrBinOp::Ge),
                ty: IrType::Int(IntType::I16),
                lhs,
                rhs,
                ..
            } if *dst == cond && param0_vals.contains(lhs) && consts.get(rhs) == Some(&0) => {
                cmp_op = Some(*op);
            }
            _ => return false,
        }
    }
    let Some(op) = cmp_op else {
        return false;
    };
    let (neg_id, pos_id) = match op {
        IrBinOp::Lt => (then_bb, else_bb),
        IrBinOp::Ge => (else_bb, then_bb),
        _ => return false,
    };
    let (Some(&neg_bb), Some(&pos_bb)) = (bb_map.get(&neg_id), bb_map.get(&pos_id)) else {
        return false;
    };

    // Helper: check a block evaluates either `v` (`expect_neg == false`) or `0 -% v` (`expect_neg == true`),
    // returning `Some(None)` if it returns directly, or `Some(Some((ret_slot, join_id)))` if it stores and jumps.
    let check_arm = |bb: &BasicBlock, expect_neg: bool| -> Option<Option<(SlotId, BlockId)>> {
        let mut lconsts = consts.clone();
        let mut lp0 = param0_vals.clone();
        let mut neg_vals: HashSet<ValueId> = HashSet::new();
        let mut stored: Option<(SlotId, ValueId)> = None;
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    lconsts.insert(*dst, *val);
                }
                IrInst::LoadLocal { dst, slot: 0, .. } => {
                    lp0.insert(*dst);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I16),
                    lhs,
                    rhs,
                    ..
                } if expect_neg && lconsts.get(lhs) == Some(&0) && lp0.contains(rhs) => {
                    neg_vals.insert(*dst);
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I16),
                    val,
                    ..
                } if expect_neg && lp0.contains(val) => {
                    neg_vals.insert(*dst);
                }
                IrInst::StoreLocal { slot, val, .. } if *slot != 0 && stored.is_none() => {
                    stored = Some((*slot, *val));
                }
                _ => return None,
            }
        }
        let is_expected = |v: ValueId| {
            if expect_neg {
                neg_vals.contains(&v)
            } else {
                lp0.contains(&v)
            }
        };
        match (stored, &bb.term) {
            (None, &Terminator::Return(Some(v))) if is_expected(v) => Some(None),
            (Some((s, v)), &Terminator::Goto(join)) if is_expected(v) => Some(Some((s, join))),
            _ => None,
        }
    };

    let (Some(neg_res), Some(pos_res)) = (check_arm(neg_bb, true), check_arm(pos_bb, false)) else {
        return false;
    };
    match (neg_res, pos_res) {
        (None, None) => func.blocks.len() == 3,
        (Some((s1, j1)), Some((s2, j2))) if s1 == s2 && j1 == j2 && func.blocks.len() == 4 => {
            let Some(&join_bb) = bb_map.get(&j1) else {
                return false;
            };
            matches!(
                (join_bb.insts.as_slice(), &join_bb.term),
                ([IrInst::LoadLocal { dst, slot, .. }], &Terminator::Return(Some(rv)))
                    if *slot == s1 && *dst == rv
            )
        }
        _ => false,
    }
}

/// Detects canonical walking-pointer byte-copy loops produced by `loop_opt::osr_byte_copy_loops`
/// so Z80 codegen keeps `src` in `HL`, `dst` in `DE`, `cnt` in `B`/`BC`, and `ch` in `A`.
pub(crate) fn detect_byte_copy_loops(program: &IrProgram, func: &IrFunction) -> Vec<ByteCopyLoop> {
    if func.blocks.is_empty() {
        return Vec::new();
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let escaped = func.escaped_locals();
    let bb_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }
    let mut out = Vec::new();
    let mut seen_hdrs: HashSet<BlockId> = HashSet::new();

    for lp in cfg.natural_loops() {
        if !seen_hdrs.insert(lp.header) {
            continue;
        }
        if lp.body.len() > 2 || !lp.body.contains(&lp.header) || !lp.body.contains(&lp.latch) {
            continue;
        }
        let hdr_bb = lp.header;
        let step_bb = lp.latch;
        if lp.body.len() == 2 && hdr_bb == step_bb {
            continue;
        }
        let Some(&hdr_idx) = bb_map.get(&hdr_bb) else {
            continue;
        };
        let Some(&step_idx) = bb_map.get(&step_bb) else {
            continue;
        };

        let outside_preds: Vec<BlockId> = cfg
            .preds(hdr_bb)
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if outside_preds.is_empty()
            || !outside_preds.iter().all(|p| {
                bb_map.get(p).is_some_and(
                    |&pi| matches!(func.blocks[pi].term, Terminator::Goto(t) if t == hdr_bb),
                )
            })
        {
            continue;
        }

        // Match `hdr_bb`:
        //   p_src = LoadLocal(src_slot)
        //   ch = LoadPtr(p_src, u8/i8/bool, volatile=false)
        //   [optional sentinel check + Branch(..., step_bb / exit_sentinel_bb)]
        let hdr_insts = &func.blocks[hdr_idx].insts;
        if hdr_insts.len() < 2 {
            continue;
        }
        let (
            IrInst::LoadLocal {
                dst: p_src,
                slot: src_slot,
                ..
            },
            IrInst::LoadPtr {
                dst: ch_val,
                addr: load_addr,
                ty: load_ty,
                volatile: false,
            },
        ) = (&hdr_insts[0], &hdr_insts[1])
        else {
            continue;
        };
        let src_slot = *src_slot;
        let ch_val = *ch_val;
        if *load_addr != *p_src || program.type_size(load_ty) != 1 {
            continue;
        }

        let (sentinel, exit_sentinel_bb, step_start_idx) = if hdr_bb != step_bb {
            if cfg.preds(step_bb) != [hdr_bb] {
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
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs,
                rhs,
                ..
            }) = hdr_insts.last()
            else {
                continue;
            };
            if *cmp_dst != cond || program.type_size(cmp_ty) != 1 || *cmp_ty == IrType::Bool {
                continue;
            }
            // Allow only optional ConstInt between LoadPtr and BinOp
            if !hdr_insts[2..hdr_insts.len() - 1]
                .iter()
                .all(|i| matches!(i, IrInst::ConstInt { .. }))
            {
                continue;
            }
            let sval = if *lhs == ch_val {
                const_ints.get(rhs).copied()
            } else if *rhs == ch_val {
                const_ints.get(lhs).copied()
            } else {
                None
            };
            let Some(sval) = sval.filter(|&v| (0..=255).contains(&v)) else {
                continue;
            };
            let (exit_s, exit_on_eq) = if then_bb == step_bb && !lp.body.contains(&else_bb) {
                (else_bb, *cmp_op == IrBinOp::Ne)
            } else if else_bb == step_bb && !lp.body.contains(&then_bb) {
                (then_bb, *cmp_op == IrBinOp::Eq)
            } else {
                continue;
            };
            (Some((sval as u8, exit_on_eq)), Some(exit_s), 0usize)
        } else {
            (None, None, 2usize)
        };

        // Match `step_bb[step_start_idx..]`:
        //   LoadLocal(p_dst, dst_slot)
        //   StorePtr(p_dst, ch_val, 1B, volatile=false)
        //   LoadLocal(s1, src_slot); ConstInt(1); Add; StoreLocal(src_slot)
        //   LoadLocal(d1, dst_slot); ConstInt(1); Add; StoreLocal(dst_slot)
        //   LoadLocal(c1, cnt_slot); ConstInt(1); Sub; StoreLocal(cnt_slot); ConstInt(0); Ne
        //   Branch(nz, hdr_bb, exit_bound_bb)
        let step_insts = &func.blocks[step_idx].insts[step_start_idx..];
        if step_insts.len() != 16 {
            continue;
        }
        let Terminator::Branch {
            cond: step_cond,
            then_bb: step_then,
            else_bb: exit_bound_bb,
        } = func.blocks[step_idx].term
        else {
            continue;
        };
        if step_then != hdr_bb || lp.body.contains(&exit_bound_bb) {
            continue;
        }
        let (
            IrInst::LoadLocal {
                dst: p_dst,
                slot: dst_slot,
                ..
            },
            IrInst::StorePtr {
                addr: st_addr,
                val: st_val,
                ty: st_ty,
                volatile: false,
            },
        ) = (&step_insts[0], &step_insts[1])
        else {
            continue;
        };
        let dst_slot = *dst_slot;
        if *st_addr != *p_dst || *st_val != ch_val || program.type_size(st_ty) != 1 {
            continue;
        }

        let check_inc1 = |insts: &[IrInst], expected_slot: SlotId| -> bool {
            let [
                IrInst::LoadLocal {
                    dst: l, slot: s1, ..
                },
                IrInst::ConstInt { dst: o, val: 1, .. },
                IrInst::BinOp {
                    dst: a,
                    op: IrBinOp::Add,
                    lhs,
                    rhs,
                    ..
                },
                IrInst::StoreLocal {
                    slot: s2, val: sv, ..
                },
            ] = insts
            else {
                return false;
            };
            *s1 == expected_slot
                && *s2 == expected_slot
                && *sv == *a
                && ((*lhs == *l && *rhs == *o) || (*lhs == *o && *rhs == *l))
        };
        if !check_inc1(&step_insts[2..6], src_slot) || !check_inc1(&step_insts[6..10], dst_slot) {
            continue;
        }

        let [
            IrInst::LoadLocal {
                dst: c_cur,
                slot: cnt_slot,
                ty: cnt_ty,
            },
            IrInst::ConstInt {
                dst: c_one, val: 1, ..
            },
            IrInst::BinOp {
                dst: c_dec,
                op: IrBinOp::Sub,
                lhs: sub_l,
                rhs: sub_r,
                ..
            },
            IrInst::StoreLocal {
                slot: cnt_s2,
                val: cnt_sv,
                ..
            },
            IrInst::ConstInt {
                dst: c_zero,
                val: 0,
                ..
            },
            IrInst::BinOp {
                dst: c_nz,
                op: IrBinOp::Ne,
                lhs: ne_l,
                rhs: ne_r,
                ..
            },
        ] = &step_insts[10..16]
        else {
            continue;
        };
        let cnt_slot = *cnt_slot;
        let cnt_sz = program.type_size(cnt_ty);
        if *cnt_s2 != cnt_slot
            || *cnt_sv != *c_dec
            || *sub_l != *c_cur
            || *sub_r != *c_one
            || *c_nz != step_cond
            || !((*ne_l == *c_dec && *ne_r == *c_zero) || (*ne_l == *c_zero && *ne_r == *c_dec))
            || !matches!(cnt_sz, 1 | 2)
        {
            continue;
        }
        if src_slot == dst_slot || src_slot == cnt_slot || dst_slot == cnt_slot {
            continue;
        }
        if [src_slot, dst_slot, cnt_slot].iter().any(|&s| {
            (s as usize) < func.param_count || (s as usize) >= escaped.len() || escaped[s as usize]
        }) {
            continue;
        }
        if program.type_size(&func.locals[src_slot as usize].ty) != 2
            || program.type_size(&func.locals[dst_slot as usize].ty) != 2
        {
            continue;
        }

        // Verify `src_slot` and `cnt_slot` are never read outside `lp.body`,
        // and no value defined in `lp.body` is used outside `lp.body`.
        let mut outside_reads_src_or_cnt = false;
        let mut dst_live_out = false;
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        for &bid in &lp.body {
            for inst in &func.blocks[bb_map[&bid]].insts {
                if let Some(d) = inst.dst() {
                    body_defs.insert(d);
                }
            }
        }
        for bb in &func.blocks {
            if lp.body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } if *slot == src_slot || *slot == cnt_slot => {
                        outside_reads_src_or_cnt = true;
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == dst_slot => {
                        dst_live_out = true;
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    if body_defs.contains(&v) {
                        outside_reads_src_or_cnt = true;
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && body_defs.contains(&v)
            {
                outside_reads_src_or_cnt = true;
            }
        }
        if outside_reads_src_or_cnt {
            continue;
        }

        let dst_name = &func.locals[dst_slot as usize].name;
        let is_u8_cnt = cnt_sz == 1;
        let inc_e_fixed = is_u8_cnt && dst_name.starts_with("__bcl_dst256_fixed_");
        let inc_e_ram_global = is_u8_cnt && dst_name.starts_with("__bcl_dst256_global_");

        out.push(ByteCopyLoop {
            hdr_bb,
            step_bb,
            src_slot,
            dst_slot,
            cnt_slot,
            is_u8_cnt,
            sentinel,
            exit_sentinel_bb,
            exit_bound_bb,
            dst_live_out,
            inc_e_fixed,
            inc_e_ram_global,
        });
    }
    out
}
