//! MIR if-conversion: folds pure scalar branch diamonds into `IrInst::Select`.
//!
//! Runs late in `aun-ir::pipeline` only for targets with `TargetOptProfile::has_native_select = true`
//! (e.g. WASM `select`, AArch64 `csel`, ARM Thumb-2 `it`/`ite`/`ssat`/`usat`).
//!
//! Handles both:
//! - **1-arm (side-arm) diamonds**: `cond_bb -> (side_bb -> merge_bb, merge_bb)`, even when
//!   `merge_bb` has additional predecessors (which allows nested `if / else if / else` clamp
//!   chains to collapse bottom-up into straight-line `Select` chains).
//! - **2-arm diamonds**: `cond_bb -> (then_bb -> merge_bb, else_bb -> merge_bb)`.

use crate::cfg::Cfg;
use crate::{
    ArithMode, BlockId, IrBinOp, IrFunction, IrInst, IrProgram, IrType, IrUnOp, Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

const MAX_ARM_INSTS: usize = 4;
const MAX_DIFF_PHIS: usize = 2;

fn non_const_inst_count(insts: &[IrInst]) -> usize {
    insts
        .iter()
        .filter(|i| !matches!(i, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }))
        .count()
}

fn is_pure_cheap_select_inst(inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::Cast { .. }
        | IrInst::BitCount { .. }
        | IrInst::AddCarry { .. }
        | IrInst::FixedInt { .. }
        | IrInst::LoadLocal { .. }
        | IrInst::Select { .. } => true,
        IrInst::UnOp { op, mode, .. } => *op == IrUnOp::Not || *mode == ArithMode::Wrapping,
        IrInst::BinOp { op, mode, .. } => {
            matches!(
                op,
                IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor
            ) || (*mode == ArithMode::Wrapping
                && matches!(
                    op,
                    IrBinOp::Add | IrBinOp::Sub | IrBinOp::Shl | IrBinOp::Shr
                ))
        }
        _ => false,
    }
}

/// Folds pure scalar branch diamonds into `IrInst::Select` across all functions in `program`.
pub fn form_selects(program: &mut IrProgram, max_scalar_bytes: u16) -> bool {
    let mut any_changed = false;
    for func in &mut program.functions {
        if form_selects_fn(func, max_scalar_bytes, false) {
            any_changed = true;
        }
    }
    any_changed
}

/// Folds pure scalar branch diamonds (including 2-arm return diamonds) into `IrInst::Select`
/// on post-`destruct_ssa` functions by temporarily promoting locals to SSA, folding diamonds,
/// and re-running `destruct_ssa` only when at least one diamond was folded.
pub fn form_selects_with_ssa_repromote(program: &mut IrProgram, max_scalar_bytes: u16) -> bool {
    form_selects_with_ssa_repromote_opts(program, max_scalar_bytes, true, true)
}

/// Configurable version of [`form_selects_with_ssa_repromote`] preserving target-specific
/// `remat_loads` and 2-return-diamond policies.
pub fn form_selects_with_ssa_repromote_opts(
    program: &mut IrProgram,
    max_scalar_bytes: u16,
    remat_loads: bool,
    allow_two_return: bool,
) -> bool {
    let mut any_changed = false;
    for func in &mut program.functions {
        let has_branch = func
            .blocks
            .iter()
            .any(|b| matches!(b.term, Terminator::Branch { .. }));
        if !has_branch {
            continue;
        }
        let has_phi = func
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, IrInst::Phi { .. })));
        if has_phi {
            if form_selects_fn(func, max_scalar_bytes, allow_two_return) {
                any_changed = true;
            }
        } else {
            let mut cand = func.clone();
            crate::ssa::mem2reg(&mut cand);
            if form_selects_fn(&mut cand, max_scalar_bytes, allow_two_return) {
                crate::ssa::destruct_ssa_with_options(&mut cand, remat_loads, false);
                *func = cand;
                any_changed = true;
            }
        }
    }
    any_changed
}

fn scalar_type_size(ty: &IrType) -> Option<u16> {
    match ty {
        IrType::Bool => Some(1),
        IrType::Int(it) => Some(it.byte_size()),
        IrType::Fixed { base, .. } => Some(base.byte_size()),
        _ => None,
    }
}

fn arm_defs_only_used_in_arm_or_merge_phis(
    func: &IrFunction,
    arm_ids: &[BlockId],
    merge_id: BlockId,
) -> bool {
    let mut arm_defs: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        if arm_ids.contains(&bb.id) {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    arm_defs.insert(d);
                }
            }
        }
    }
    if arm_defs.is_empty() {
        return true;
    }
    for bb in &func.blocks {
        if arm_ids.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            if bb.id == merge_id && matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            let mut leaked = false;
            inst.for_each_use(|v| {
                if arm_defs.contains(&v) {
                    leaked = true;
                }
            });
            if leaked {
                return false;
            }
        }
        let mut leaked_term = false;
        bb.term.for_each_use(|v| {
            if arm_defs.contains(&v) {
                leaked_term = true;
            }
        });
        if leaked_term {
            return false;
        }
    }
    true
}

fn form_selects_fn(func: &mut IrFunction, max_scalar_bytes: u16, allow_two_return: bool) -> bool {
    let mut any_changed = false;

    loop {
        let cfg = Cfg::build(func);
        let bb_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        // Find a candidate branch block to collapse.
        enum Candidate {
            OneArm {
                cond_bb: BlockId,
                cond: ValueId,
                side_bb: BlockId,
                merge_bb: BlockId,
                side_is_then: bool,
            },
            TwoArm {
                cond_bb: BlockId,
                cond: ValueId,
                then_bb: BlockId,
                else_bb: BlockId,
                merge_bb: BlockId,
            },
            TwoReturn {
                cond_bb: BlockId,
                cond: ValueId,
                then_bb: BlockId,
                else_bb: BlockId,
                then_val: ValueId,
                else_val: ValueId,
                ret_ty: IrType,
            },
        }

        let mut found: Option<Candidate> = None;

        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                continue;
            };
            if then_bb == else_bb || then_bb == bb.id || else_bb == bb.id {
                continue;
            }
            let (Some(&ti), Some(&ei)) = (bb_idx.get(&then_bb), bb_idx.get(&else_bb)) else {
                continue;
            };

            // Check 1-arm: `then_bb` -> `else_bb` (or `else_bb` -> `then_bb`).
            let try_one_arm = |side_bb: BlockId,
                               side_idx: usize,
                               merge_bb: BlockId,
                               merge_idx: usize,
                               side_is_then: bool|
             -> Option<Candidate> {
                if cfg.preds(side_bb) != [bb.id] {
                    return None;
                }
                if !matches!(func.blocks[side_idx].term, Terminator::Goto(g) if g == merge_bb) {
                    return None;
                }
                let side_insts = &func.blocks[side_idx].insts;
                if non_const_inst_count(side_insts) > MAX_ARM_INSTS
                    || !side_insts.iter().all(is_pure_cheap_select_inst)
                {
                    return None;
                }
                if !arm_defs_only_used_in_arm_or_merge_phis(func, &[side_bb], merge_bb) {
                    return None;
                }
                let mut diff_phis = 0usize;
                for inst in &func.blocks[merge_idx].insts {
                    let IrInst::Phi { ty, incoming, .. } = inst else {
                        break;
                    };
                    if scalar_type_size(ty).is_none_or(|sz| sz == 0 || sz > max_scalar_bytes) {
                        return None;
                    }
                    let side_v = incoming
                        .iter()
                        .find(|&&(p, _)| p == side_bb)
                        .map(|&(_, v)| v)?;
                    let cond_v = incoming
                        .iter()
                        .find(|&&(p, _)| p == bb.id)
                        .map(|&(_, v)| v)?;
                    if side_v != cond_v {
                        diff_phis += 1;
                    }
                }
                if diff_phis > MAX_DIFF_PHIS {
                    return None;
                }
                Some(Candidate::OneArm {
                    cond_bb: bb.id,
                    cond,
                    side_bb,
                    merge_bb,
                    side_is_then,
                })
            };

            if let Some(c) = try_one_arm(then_bb, ti, else_bb, ei, true)
                .or_else(|| try_one_arm(else_bb, ei, then_bb, ti, false))
            {
                found = Some(c);
                break;
            }

            // Check 2-arm: `then_bb` -> `merge_bb` and `else_bb` -> `merge_bb`.
            if cfg.preds(then_bb) == [bb.id]
                && cfg.preds(else_bb) == [bb.id]
                && let Terminator::Goto(mt) = func.blocks[ti].term
                && let Terminator::Goto(me) = func.blocks[ei].term
                && mt == me
                && mt != bb.id
                && mt != then_bb
                && mt != else_bb
                && let Some(&mi) = bb_idx.get(&mt)
            {
                let t_insts = &func.blocks[ti].insts;
                let e_insts = &func.blocks[ei].insts;
                if non_const_inst_count(t_insts) <= MAX_ARM_INSTS
                    && non_const_inst_count(e_insts) <= MAX_ARM_INSTS
                    && t_insts.iter().all(is_pure_cheap_select_inst)
                    && e_insts.iter().all(is_pure_cheap_select_inst)
                    && arm_defs_only_used_in_arm_or_merge_phis(func, &[then_bb, else_bb], mt)
                {
                    let mut ok = true;
                    let mut diff_phis = 0usize;
                    for inst in &func.blocks[mi].insts {
                        let IrInst::Phi { ty, incoming, .. } = inst else {
                            break;
                        };
                        if scalar_type_size(ty).is_none_or(|sz| sz == 0 || sz > max_scalar_bytes) {
                            ok = false;
                            break;
                        }
                        let tv = incoming
                            .iter()
                            .find(|&&(p, _)| p == then_bb)
                            .map(|&(_, v)| v);
                        let ev = incoming
                            .iter()
                            .find(|&&(p, _)| p == else_bb)
                            .map(|&(_, v)| v);
                        match (tv, ev) {
                            (Some(t), Some(e)) => {
                                if t != e {
                                    diff_phis += 1;
                                }
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok && diff_phis <= MAX_DIFF_PHIS {
                        found = Some(Candidate::TwoArm {
                            cond_bb: bb.id,
                            cond,
                            then_bb,
                            else_bb,
                            merge_bb: mt,
                        });
                        break;
                    }
                }
            }

            // Check 2-return: `then_bb` -> `Return(Some(tv))` and `else_bb` -> `Return(Some(ev))`.
            if allow_two_return
                && cfg.preds(then_bb) == [bb.id]
                && cfg.preds(else_bb) == [bb.id]
                && let Terminator::Return(Some(tv)) = func.blocks[ti].term
                && let Terminator::Return(Some(ev)) = func.blocks[ei].term
                && scalar_type_size(&func.ret_ty).is_some_and(|sz| sz > 0 && sz <= max_scalar_bytes)
            {
                let t_insts = &func.blocks[ti].insts;
                let e_insts = &func.blocks[ei].insts;
                if non_const_inst_count(t_insts) <= MAX_ARM_INSTS
                    && non_const_inst_count(e_insts) <= MAX_ARM_INSTS
                    && t_insts.iter().all(is_pure_cheap_select_inst)
                    && e_insts.iter().all(is_pure_cheap_select_inst)
                {
                    found = Some(Candidate::TwoReturn {
                        cond_bb: bb.id,
                        cond,
                        then_bb,
                        else_bb,
                        then_val: tv,
                        else_val: ev,
                        ret_ty: func.ret_ty.clone(),
                    });
                    break;
                }
            }
        }

        let Some(cand) = found else {
            break;
        };

        let take_trailing_cmp = |insts: &mut Vec<IrInst>, cond: ValueId, hoisted: &[IrInst]| {
            let is_trailing_cmp = matches!(
                insts.last(),
                Some(IrInst::BinOp {
                    dst,
                    op: IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                }) if *dst == cond
            );
            if is_trailing_cmp && !hoisted.iter().any(|i| i.uses_val(cond)) {
                insts.pop()
            } else {
                None
            }
        };

        let mut next_val = func.next_val;
        let merge_bb_id = match cand {
            Candidate::OneArm {
                cond_bb,
                cond,
                side_bb,
                merge_bb,
                side_is_then,
            } => {
                let ci = bb_idx[&cond_bb];
                let si = bb_idx[&side_bb];
                let mi = bb_idx[&merge_bb];
                let hoisted = std::mem::take(&mut func.blocks[si].insts);
                let sunk_cond = take_trailing_cmp(&mut func.blocks[ci].insts, cond, &hoisted);
                func.blocks[ci].insts.extend(hoisted);
                if let Some(c_inst) = sunk_cond {
                    func.blocks[ci].insts.push(c_inst);
                }

                let mut selects = Vec::new();
                for inst in &mut func.blocks[mi].insts {
                    let IrInst::Phi { ty, incoming, .. } = inst else {
                        break;
                    };
                    let side_v = incoming
                        .iter()
                        .find(|&&(p, _)| p == side_bb)
                        .map(|&(_, v)| v)
                        .unwrap();
                    let cond_v = incoming
                        .iter()
                        .find(|&&(p, _)| p == cond_bb)
                        .map(|&(_, v)| v)
                        .unwrap();
                    let new_v = if side_v == cond_v {
                        cond_v
                    } else {
                        let sel_dst = next_val;
                        next_val += 1;
                        let (true_val, false_val) = if side_is_then {
                            (side_v, cond_v)
                        } else {
                            (cond_v, side_v)
                        };
                        selects.push(IrInst::Select {
                            dst: sel_dst,
                            ty: ty.clone(),
                            cond,
                            true_val,
                            false_val,
                        });
                        sel_dst
                    };
                    incoming.retain(|&(p, _)| p != side_bb);
                    for (p, v) in incoming.iter_mut() {
                        if *p == cond_bb {
                            *v = new_v;
                        }
                    }
                }
                func.blocks[ci].insts.extend(selects);
                func.blocks[ci].term = Terminator::Goto(merge_bb);
                Some(merge_bb)
            }
            Candidate::TwoArm {
                cond_bb,
                cond,
                then_bb,
                else_bb,
                merge_bb,
            } => {
                let ci = bb_idx[&cond_bb];
                let ti = bb_idx[&then_bb];
                let ei = bb_idx[&else_bb];
                let mi = bb_idx[&merge_bb];
                let t_hoisted = std::mem::take(&mut func.blocks[ti].insts);
                let e_hoisted = std::mem::take(&mut func.blocks[ei].insts);
                let sunk_cond = if !t_hoisted.iter().any(|i| i.uses_val(cond)) {
                    take_trailing_cmp(&mut func.blocks[ci].insts, cond, &e_hoisted)
                } else {
                    None
                };
                func.blocks[ci].insts.extend(t_hoisted);
                func.blocks[ci].insts.extend(e_hoisted);
                if let Some(c_inst) = sunk_cond {
                    func.blocks[ci].insts.push(c_inst);
                }

                let mut selects = Vec::new();
                for inst in &mut func.blocks[mi].insts {
                    let IrInst::Phi { ty, incoming, .. } = inst else {
                        break;
                    };
                    let tv = incoming
                        .iter()
                        .find(|&&(p, _)| p == then_bb)
                        .map(|&(_, v)| v)
                        .unwrap();
                    let ev = incoming
                        .iter()
                        .find(|&&(p, _)| p == else_bb)
                        .map(|&(_, v)| v)
                        .unwrap();
                    let new_v = if tv == ev {
                        tv
                    } else {
                        let sel_dst = next_val;
                        next_val += 1;
                        selects.push(IrInst::Select {
                            dst: sel_dst,
                            ty: ty.clone(),
                            cond,
                            true_val: tv,
                            false_val: ev,
                        });
                        sel_dst
                    };
                    incoming.retain(|&(p, _)| p != then_bb && p != else_bb);
                    incoming.push((cond_bb, new_v));
                }
                func.blocks[ci].insts.extend(selects);
                func.blocks[ci].term = Terminator::Goto(merge_bb);
                Some(merge_bb)
            }
            Candidate::TwoReturn {
                cond_bb,
                cond,
                then_bb,
                else_bb,
                then_val,
                else_val,
                ret_ty,
            } => {
                let ci = bb_idx[&cond_bb];
                let ti = bb_idx[&then_bb];
                let ei = bb_idx[&else_bb];
                let hoisted_t = std::mem::take(&mut func.blocks[ti].insts);
                let hoisted_e = std::mem::take(&mut func.blocks[ei].insts);
                let sunk_cond = if !hoisted_t.iter().any(|i| i.uses_val(cond)) {
                    take_trailing_cmp(&mut func.blocks[ci].insts, cond, &hoisted_e)
                } else {
                    None
                };
                func.blocks[ci].insts.extend(hoisted_t);
                func.blocks[ci].insts.extend(hoisted_e);
                if let Some(c_inst) = sunk_cond {
                    func.blocks[ci].insts.push(c_inst);
                }
                let res_v = if then_val == else_val {
                    then_val
                } else {
                    let sel_dst = next_val;
                    next_val += 1;
                    func.blocks[ci].insts.push(IrInst::Select {
                        dst: sel_dst,
                        ty: ret_ty,
                        cond,
                        true_val: then_val,
                        false_val: else_val,
                    });
                    sel_dst
                };
                func.blocks[ci].term = Terminator::Return(Some(res_v));
                None
            }
        };

        func.next_val = next_val;
        crate::loop_opt::remove_dead_unreachable_blocks(func);
        if let Some(merge_bb_id) = merge_bb_id {
            merge_single_pred_block(func, merge_bb_id);
        }
        any_changed = true;
    }

    any_changed
}

/// If `merge_id` now has a single predecessor `pred_id` ending in `Goto(merge_id)`,
/// eliminates trivial 1-incoming `Phi`s in `merge_id` and merges `merge_id` into `pred_id`.
fn merge_single_pred_block(func: &mut IrFunction, merge_id: BlockId) {
    let cfg = Cfg::build(func);
    if cfg.entry_block() == Some(merge_id) {
        return;
    }
    let preds = cfg.preds(merge_id);
    if preds.len() != 1 {
        return;
    }
    let pred_id = preds[0];
    if pred_id == merge_id {
        return;
    }
    let Some(pi) = cfg.block_idx(pred_id) else {
        return;
    };
    let Some(mi) = cfg.block_idx(merge_id) else {
        return;
    };
    if !matches!(func.blocks[pi].term, Terminator::Goto(g) if g == merge_id) {
        return;
    }

    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut kept = Vec::with_capacity(func.blocks[mi].insts.len());
    for inst in std::mem::take(&mut func.blocks[mi].insts) {
        if let IrInst::Phi { dst, incoming, .. } = inst {
            if let Some(&(_, v)) = incoming.first() {
                remap.insert(dst, v);
                continue;
            }
            kept.push(IrInst::Phi {
                dst,
                ty: IrType::Bool,
                incoming,
            });
        } else {
            kept.push(inst);
        }
    }
    let merge_term = func.blocks[mi].term.clone();
    func.blocks[pi].insts.extend(kept);
    func.blocks[pi].term = merge_term;
    if let Some(hint) = func.branch_hints.remove(&merge_id) {
        func.branch_hints.insert(pred_id, hint);
    }
    func.blocks.remove(mi);

    // Update any Phi in successors of `merge_id` that referenced `merge_id` -> `pred_id`.
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrInst::Phi { incoming, .. } = inst {
                for (p, _) in incoming.iter_mut() {
                    if *p == merge_id {
                        *p = pred_id;
                    }
                }
            }
        }
    }

    if !remap.is_empty() {
        let resolve = |mut v: ValueId| -> ValueId {
            while let Some(&n) = remap.get(&v) {
                if n == v {
                    break;
                }
                v = n;
            }
            v
        };
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                inst.for_each_use_mut(|v| *v = resolve(*v));
            }
            bb.term.remap_uses(&resolve);
        }
    }
}

fn is_mem_write_or_barrier(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::StorePtr { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemFill { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::InlineAsm(_)
            | IrInst::BcdFromInt { .. }
            | IrInst::BcdChain { .. }
            | IrInst::BcdChainConst { .. }
            | IrInst::Panic { .. }
            | IrInst::LoadPtr { volatile: true, .. }
    )
}

fn vals_equiv_ro(
    a: ValueId,
    b: ValueId,
    def_inst: &HashMap<ValueId, &IrInst>,
    def_block: &HashMap<ValueId, BlockId>,
    b0: BlockId,
    m1: BlockId,
    depth: u8,
) -> bool {
    if a == b {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let (Some(ia), Some(ib)) = (def_inst.get(&a), def_inst.get(&b)) else {
        return false;
    };
    match (ia, ib) {
        (
            IrInst::ConstInt {
                ty: t1, val: v1, ..
            },
            IrInst::ConstInt {
                ty: t2, val: v2, ..
            },
        ) => t1 == t2 && v1 == v2,
        (IrInst::ConstBool { val: v1, .. }, IrInst::ConstBool { val: v2, .. }) => v1 == v2,
        (IrInst::AddrGlobal { global: g1, .. }, IrInst::AddrGlobal { global: g2, .. }) => g1 == g2,
        (
            IrInst::LoadPtr {
                addr: a1,
                ty: t1,
                volatile: false,
                ..
            },
            IrInst::LoadPtr {
                addr: a2,
                ty: t2,
                volatile: false,
                ..
            },
        ) => {
            // Only equate non-volatile LoadPtrs when `a` is defined in `B0` and `b` in `M1`
            // (so caller's mem-write check guarantees no store occurred between them).
            t1 == t2
                && def_block.get(&a) == Some(&b0)
                && def_block.get(&b) == Some(&m1)
                && vals_equiv_ro(*a1, *a2, def_inst, def_block, b0, m1, depth - 1)
        }
        (
            IrInst::BinOp {
                op: o1,
                mode: m1_,
                ty: t1,
                lhs: l1,
                rhs: r1,
                ..
            },
            IrInst::BinOp {
                op: o2,
                mode: m2_,
                ty: t2,
                lhs: l2,
                rhs: r2,
                ..
            },
        ) => {
            o1 == o2
                && m1_ == m2_
                && t1 == t2
                && vals_equiv_ro(*l1, *l2, def_inst, def_block, b0, m1, depth - 1)
                && vals_equiv_ro(*r1, *r2, def_inst, def_block, b0, m1, depth - 1)
        }
        (
            IrInst::UnOp {
                op: o1,
                mode: m1_,
                ty: t1,
                val: v1,
                ..
            },
            IrInst::UnOp {
                op: o2,
                mode: m2_,
                ty: t2,
                val: v2,
                ..
            },
        ) => {
            o1 == o2
                && m1_ == m2_
                && t1 == t2
                && vals_equiv_ro(*v1, *v2, def_inst, def_block, b0, m1, depth - 1)
        }
        _ => false,
    }
}

fn is_pure_hoistable_mid_inst(inst: &IrInst, allow_ro_load: bool) -> bool {
    match inst {
        IrInst::LoadPtr {
            volatile: false, ..
        } => allow_ro_load,
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::BitCount { .. }
        | IrInst::AddCarry { .. }
        | IrInst::FixedInt { .. }
        | IrInst::Select { .. }
        | IrInst::MakeSlice { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::UnOp { op, mode, .. } => *op == IrUnOp::Not || *mode != ArithMode::Checked,
        IrInst::BinOp { op, mode, .. } => {
            matches!(
                op,
                IrBinOp::Eq
                    | IrBinOp::Ne
                    | IrBinOp::Lt
                    | IrBinOp::Le
                    | IrBinOp::Gt
                    | IrBinOp::Ge
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor
                    | IrBinOp::Shl
                    | IrBinOp::Shr
            ) || (*mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem))
        }
        _ => false,
    }
}

fn replace_val_in_inst(inst: &mut IrInst, map: &HashMap<ValueId, ValueId>) {
    inst.for_each_use_mut(|u| {
        if let Some(&nv) = map.get(u) {
            *u = nv;
        }
    });
}

fn replace_val_in_term(term: &mut Terminator, map: &HashMap<ValueId, ValueId>) {
    term.remap_uses(|u| map.get(&u).copied().unwrap_or(u));
}

/// Collapses trivial single-predecessor `A -> Goto(B)` chains in SSA form (where `B` has no
/// `Phi`s and `A` is `B`'s sole predecessor) so inner `else if` merge blocks become directly
/// adjacent to the following `Branch` for `fuse_same_cond_diamonds` (#573).
fn merge_single_pred_gotos_ssa(func: &mut IrFunction) -> bool {
    let n = func.blocks.len();
    if n < 2 {
        return false;
    }
    let cfg = Cfg::build(func);
    let Some(entry_id) = cfg.entry_block() else {
        return false;
    };
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let reachable: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| cfg.is_reachable(bb.id))
        .collect();
    let in_deg: Vec<usize> = func
        .blocks
        .iter()
        .map(|bb| cfg.preds(bb.id).len())
        .collect();
    let has_phi: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| bb.insts.iter().any(|i| matches!(i, IrInst::Phi { .. })))
        .collect();

    let mut dead = vec![false; n];
    let mut pred_remap: HashMap<BlockId, BlockId> = HashMap::new();
    let mut any = false;
    for i in 0..n {
        if dead[i] || !reachable[i] {
            continue;
        }
        let src_id = func.blocks[i].id;
        while let Terminator::Goto(succ) = func.blocks[i].term {
            if succ == src_id || succ == entry_id {
                break;
            }
            let Some(&si) = id_to_idx.get(&succ) else {
                break;
            };
            if dead[si] || in_deg[si] != 1 || has_phi[si] {
                break;
            }
            let b_insts = std::mem::take(&mut func.blocks[si].insts);
            let b_term = func.blocks[si].term.clone();
            func.blocks[i].insts.extend(b_insts);
            func.blocks[i].term = b_term;
            dead[si] = true;
            pred_remap.insert(succ, src_id);
            any = true;
        }
    }
    if any {
        let mut idx = 0usize;
        func.blocks.retain(|_| {
            let keep = !dead[idx];
            idx += 1;
            keep
        });
        let mut resolved: HashMap<BlockId, BlockId> = HashMap::with_capacity(pred_remap.len());
        let mut resolve_pred = |b: BlockId| -> BlockId {
            if let Some(&r) = resolved.get(&b) {
                return r;
            }
            let mut cur = b;
            while let Some(&next) = pred_remap.get(&cur) {
                if let Some(&r) = resolved.get(&next) {
                    cur = r;
                    break;
                }
                cur = next;
            }
            let mut node = b;
            while node != cur {
                resolved.insert(node, cur);
                let Some(&next) = pred_remap.get(&node) else {
                    break;
                };
                node = next;
            }
            cur
        };
        for blk in &mut func.blocks {
            for inst in &mut blk.insts {
                let IrInst::Phi { incoming, .. } = inst else {
                    break;
                };
                for (pred, _) in incoming.iter_mut() {
                    if pred_remap.contains_key(pred) {
                        *pred = resolve_pred(*pred);
                    }
                }
                incoming.sort_by_key(|&(p, _)| p);
            }
        }
    }
    any
}

/// Fuses adjacent SSA CFG branch diamonds (and nested `if / else if / else` ladders) that test
/// the same boolean condition (or its `UnOp::Not` negation) into a single branch (#573).
///
/// Runs inside `optimize_function_ssa_with_config` so `gvn` + `forward_memory_loads` have already
/// unified identical pure conditions (including repeated static loads like `fuma_act != 0`).
pub fn fuse_same_cond_diamonds(func: &mut IrFunction) -> bool {
    let mut any_changed = false;

    for _ in 0..32 {
        let cfg = Cfg::build(func);
        let bb_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
        let mut def_inst: HashMap<ValueId, &IrInst> = HashMap::new();
        let mut not_of: HashMap<ValueId, ValueId> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bb.id);
                    def_inst.insert(d, inst);
                }
                if let IrInst::UnOp {
                    dst,
                    op: IrUnOp::Not,
                    val,
                    ..
                } = inst
                {
                    not_of.insert(*dst, *val);
                }
            }
        }

        let bb_has_mem_write: Vec<bool> = func
            .blocks
            .iter()
            .map(|bb| bb.insts.iter().any(is_mem_write_or_barrier))
            .collect();
        let mut dom_subtree_mem_write = bb_has_mem_write.clone();
        for &bid in cfg.rpo().iter().rev() {
            let bi = bb_idx[&bid];
            for &child in cfg.dom_children(bid) {
                if dom_subtree_mem_write[bb_idx[&child]] {
                    dom_subtree_mem_write[bi] = true;
                }
            }
        }

        let mut branches: Vec<(BlockId, ValueId, BlockId, BlockId)> = Vec::new();
        let mut branch_info: Vec<Option<(ValueId, BlockId, BlockId)>> =
            vec![None; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            if let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
                && then_bb != else_bb
                && then_bb != bb.id
                && else_bb != bb.id
            {
                branches.push((bb.id, cond, then_bb, else_bb));
                branch_info[bi] = Some((cond, then_bb, else_bb));
            }
        }

        let mut fused_one = false;

        'outer: for &(b0, c1, t1, e1) in &branches {
            if cfg.preds(t1) != [b0] || cfg.preds(e1) != [b0] {
                continue;
            }
            let b0i = bb_idx[&b0];
            let t1i = bb_idx[&t1];
            let e1i = bb_idx[&e1];
            // Any valid merge `m1` with predecessors in both `dom(t1)` and `dom(e1)` must
            // have `idom(m1) == b0`; sort by block index to preserve first-match fusion order.
            let mut m1_cands: Vec<_> = cfg
                .dom_children(b0)
                .iter()
                .filter_map(|&m1| {
                    if m1 == b0 || m1 == t1 || m1 == e1 {
                        return None;
                    }
                    let m1i = bb_idx[&m1];
                    let (c2, t2_raw, e2_raw) = branch_info[m1i]?;
                    Some((m1i, m1, c2, t2_raw, e2_raw))
                })
                .collect();
            m1_cands.sort_unstable_by_key(|&(m1i, _, _, _, _)| m1i);
            for (m1i, m1, c2, t2_raw, e2_raw) in m1_cands {
                let region_is_mem_ro = !(bb_has_mem_write[b0i]
                    || dom_subtree_mem_write[t1i]
                    || dom_subtree_mem_write[e1i]
                    || bb_has_mem_write[m1i]);
                let swapped = if c2 == c1 {
                    false
                } else if not_of.get(&c2) == Some(&c1) || not_of.get(&c1) == Some(&c2) {
                    true
                } else if region_is_mem_ro
                    && vals_equiv_ro(c1, c2, &def_inst, &def_block, b0, m1, 4)
                {
                    false
                } else if region_is_mem_ro
                    && not_of.get(&c2).is_some_and(|&inner| {
                        vals_equiv_ro(c1, inner, &def_inst, &def_block, b0, m1, 4)
                    })
                {
                    true
                } else {
                    continue;
                };
                let (t2, e2) = if swapped {
                    (e2_raw, t2_raw)
                } else {
                    (t2_raw, e2_raw)
                };
                if [b0, t1, e1, m1].contains(&t2) || [b0, t1, e1, m1].contains(&e2) {
                    continue;
                }
                if cfg.preds(t2) != [m1] || cfg.preds(e2) != [m1] {
                    continue;
                }

                let m1_preds = cfg.preds(m1);
                if m1_preds.len() < 2 {
                    continue;
                }
                let mut then_preds_1: Vec<BlockId> = Vec::new();
                let mut else_preds_1: Vec<BlockId> = Vec::new();
                let mut preds_ok = true;
                for &p in m1_preds {
                    if cfg.dominates(m1, p) {
                        preds_ok = false;
                        break;
                    }
                    let Some(&pi) = bb_idx.get(&p) else {
                        preds_ok = false;
                        break;
                    };
                    if !matches!(func.blocks[pi].term, Terminator::Goto(g) if g == m1) {
                        preds_ok = false;
                        break;
                    }
                    let in_t = cfg.dominates(t1, p);
                    let in_e = cfg.dominates(e1, p);
                    if in_t && !in_e {
                        then_preds_1.push(p);
                    } else if in_e && !in_t {
                        else_preds_1.push(p);
                    } else {
                        preds_ok = false;
                        break;
                    }
                }
                if !preds_ok || then_preds_1.is_empty() || else_preds_1.is_empty() {
                    continue;
                }

                let phi_count = func.blocks[m1i]
                    .insts
                    .iter()
                    .take_while(|i| matches!(i, IrInst::Phi { .. }))
                    .count();
                let m1_phis = &func.blocks[m1i].insts[..phi_count];
                let mid_insts = &func.blocks[m1i].insts[phi_count..];

                let m1_phi_ids: HashSet<ValueId> = m1_phis.iter().filter_map(IrInst::dst).collect();
                let mut phi_inputs_ok = true;
                for phi in m1_phis {
                    if let IrInst::Phi { incoming, .. } = phi {
                        for &(_, v) in incoming {
                            if m1_phi_ids.contains(&v) {
                                phi_inputs_ok = false;
                                break;
                            }
                        }
                    }
                }
                if !phi_inputs_ok {
                    continue;
                }

                let mut hoisted_defs: HashSet<ValueId> = HashSet::new();
                let mut mid_ok = true;
                for inst in mid_insts {
                    if !is_pure_hoistable_mid_inst(inst, region_is_mem_ro) {
                        mid_ok = false;
                        break;
                    }
                    let mut ops_ok = true;
                    inst.for_each_use(|u| {
                        if hoisted_defs.contains(&u) {
                            return;
                        }
                        if let Some(&db) = def_block.get(&u)
                            && !cfg.dominates(db, b0)
                        {
                            ops_ok = false;
                        }
                    });
                    if !ops_ok {
                        mid_ok = false;
                        break;
                    }
                    if let Some(d) = inst.dst() {
                        hoisted_defs.insert(d);
                    }
                }
                if !mid_ok {
                    continue;
                }

                let collect_dom_subtree = |root: BlockId| -> HashSet<BlockId> {
                    let mut set = HashSet::new();
                    let mut stack = vec![root];
                    while let Some(b) = stack.pop() {
                        if set.insert(b) {
                            stack.extend_from_slice(cfg.dom_children(b));
                        }
                    }
                    set
                };
                let dom_t2 = collect_dom_subtree(t2);
                let dom_e2 = collect_dom_subtree(e2);
                let mut exit_targets: BTreeSet<BlockId> = BTreeSet::new();
                for &b in dom_t2.iter().chain(dom_e2.iter()) {
                    for &s in cfg.succs(b) {
                        if !dom_t2.contains(&s) && !dom_e2.contains(&s) {
                            exit_targets.insert(s);
                        }
                    }
                }

                let mut has_outside_non_phi_use = false;
                let mut has_outside_phi_use = false;
                let mut outside_use_bbs: Vec<BlockId> = Vec::new();
                let mut outside_phi_bbs: BTreeSet<BlockId> = BTreeSet::new();
                let mut outside_phi_preds: Vec<BlockId> = Vec::new();
                let mut outside_phi_only_from_t2e2 = true;

                if !m1_phi_ids.is_empty() {
                    for bb in &func.blocks {
                        if bb.id == m1 || dom_t2.contains(&bb.id) || dom_e2.contains(&bb.id) {
                            continue;
                        }
                        for inst in &bb.insts {
                            if let IrInst::Phi { incoming, .. } = inst {
                                for &(pred, v) in incoming {
                                    if m1_phi_ids.contains(&v) {
                                        has_outside_phi_use = true;
                                        outside_phi_bbs.insert(bb.id);
                                        outside_phi_preds.push(pred);
                                        if !dom_t2.contains(&pred) && !dom_e2.contains(&pred) {
                                            outside_phi_only_from_t2e2 = false;
                                        }
                                    }
                                }
                            } else {
                                let mut used = false;
                                inst.for_each_use(|u| {
                                    if m1_phi_ids.contains(&u) {
                                        used = true;
                                    }
                                });
                                if used {
                                    has_outside_non_phi_use = true;
                                    outside_use_bbs.push(bb.id);
                                }
                            }
                        }
                        bb.term.for_each_use(|v| {
                            if m1_phi_ids.contains(&v) {
                                has_outside_non_phi_use = true;
                                outside_use_bbs.push(bb.id);
                            }
                        });
                    }
                }

                enum OutsideStrategy {
                    None,
                    RewriteM2PhisOnly(BlockId),
                    PlacePhisAtM2(BlockId),
                }

                let strategy = if !has_outside_non_phi_use && !has_outside_phi_use {
                    OutsideStrategy::None
                } else if !has_outside_non_phi_use
                    && outside_phi_only_from_t2e2
                    && outside_phi_bbs.len() == 1
                {
                    let m2 = *outside_phi_bbs.iter().next().unwrap();
                    if m2 == b0 || m2 == m1 || cfg.dominates(m2, b0) {
                        continue;
                    }
                    OutsideStrategy::RewriteM2PhisOnly(m2)
                } else if exit_targets.len() == 1 {
                    let m2 = *exit_targets.iter().next().unwrap();
                    if m2 == b0
                        || m2 == m1
                        || cfg.dominates(m2, b0)
                        || !cfg.dominates(m1, m2)
                        || cfg
                            .preds(m2)
                            .iter()
                            .any(|p| !dom_t2.contains(p) && !dom_e2.contains(p))
                        || outside_use_bbs.iter().any(|&u| !cfg.dominates(m2, u))
                        || outside_phi_preds.iter().any(|&p| {
                            !dom_t2.contains(&p) && !dom_e2.contains(&p) && !cfg.dominates(m2, p)
                        })
                    {
                        continue;
                    }
                    OutsideStrategy::PlacePhisAtM2(m2)
                } else {
                    continue;
                };

                struct PhiInfo {
                    dst: ValueId,
                    ty: IrType,
                    incoming: Vec<(BlockId, ValueId)>,
                }
                let m1_phis_owned: Vec<PhiInfo> = m1_phis
                    .iter()
                    .map(|inst| match inst {
                        IrInst::Phi { dst, ty, incoming } => PhiInfo {
                            dst: *dst,
                            ty: ty.clone(),
                            incoming: incoming.clone(),
                        },
                        _ => unreachable!(),
                    })
                    .collect();
                let mid_owned: Vec<IrInst> = mid_insts.to_vec();

                if !mid_owned.is_empty() {
                    func.blocks[bb_idx[&b0]].insts.extend(mid_owned);
                }

                let mut then_map: HashMap<ValueId, ValueId> = HashMap::new();
                let mut else_map: HashMap<ValueId, ValueId> = HashMap::new();
                let mut t2_new_phis: Vec<IrInst> = Vec::new();
                let mut e2_new_phis: Vec<IrInst> = Vec::new();

                for PhiInfo { dst, ty, incoming } in &m1_phis_owned {
                    let mut t_inc: Vec<(BlockId, ValueId)> = incoming
                        .iter()
                        .copied()
                        .filter(|(p, _)| then_preds_1.contains(p))
                        .collect();
                    t_inc.sort_by_key(|&(p, _)| p);
                    let t_val = if t_inc.len() == 1 || t_inc.windows(2).all(|w| w[0].1 == w[1].1) {
                        t_inc[0].1
                    } else {
                        let nv = func.next_val;
                        func.next_val += 1;
                        t2_new_phis.push(IrInst::Phi {
                            dst: nv,
                            ty: ty.clone(),
                            incoming: t_inc,
                        });
                        nv
                    };
                    then_map.insert(*dst, t_val);

                    let mut e_inc: Vec<(BlockId, ValueId)> = incoming
                        .iter()
                        .copied()
                        .filter(|(p, _)| else_preds_1.contains(p))
                        .collect();
                    e_inc.sort_by_key(|&(p, _)| p);
                    let e_val = if e_inc.len() == 1 || e_inc.windows(2).all(|w| w[0].1 == w[1].1) {
                        e_inc[0].1
                    } else {
                        let nv = func.next_val;
                        func.next_val += 1;
                        e2_new_phis.push(IrInst::Phi {
                            dst: nv,
                            ty: ty.clone(),
                            incoming: e_inc,
                        });
                        nv
                    };
                    else_map.insert(*dst, e_val);
                }

                if !t2_new_phis.is_empty() {
                    let t2i = bb_idx[&t2];
                    func.blocks[t2i].insts.splice(0..0, t2_new_phis);
                }
                if !e2_new_phis.is_empty() {
                    let e2i = bb_idx[&e2];
                    func.blocks[e2i].insts.splice(0..0, e2_new_phis);
                }

                for bb in &mut func.blocks {
                    if dom_t2.contains(&bb.id) {
                        for inst in &mut bb.insts {
                            replace_val_in_inst(inst, &then_map);
                        }
                        replace_val_in_term(&mut bb.term, &then_map);
                    } else if dom_e2.contains(&bb.id) {
                        for inst in &mut bb.insts {
                            replace_val_in_inst(inst, &else_map);
                        }
                        replace_val_in_term(&mut bb.term, &else_map);
                    }
                }

                match strategy {
                    OutsideStrategy::None => {}
                    OutsideStrategy::RewriteM2PhisOnly(m2) => {
                        let m2i = bb_idx[&m2];
                        for inst in &mut func.blocks[m2i].insts {
                            let IrInst::Phi { incoming, .. } = inst else {
                                break;
                            };
                            for (pred, v) in incoming.iter_mut() {
                                if dom_t2.contains(pred) {
                                    if let Some(&nv) = then_map.get(v) {
                                        *v = nv;
                                    }
                                } else if dom_e2.contains(pred)
                                    && let Some(&nv) = else_map.get(v)
                                {
                                    *v = nv;
                                }
                            }
                        }
                    }
                    OutsideStrategy::PlacePhisAtM2(m2) => {
                        let m2i = bb_idx[&m2];
                        for inst in &mut func.blocks[m2i].insts {
                            let IrInst::Phi { incoming, .. } = inst else {
                                break;
                            };
                            for (pred, v) in incoming.iter_mut() {
                                if dom_t2.contains(pred) {
                                    if let Some(&nv) = then_map.get(v) {
                                        *v = nv;
                                    }
                                } else if dom_e2.contains(pred)
                                    && let Some(&nv) = else_map.get(v)
                                {
                                    *v = nv;
                                }
                            }
                        }
                        let m2_preds: Vec<BlockId> = cfg.preds(m2).to_vec();
                        let mut carried_phis: Vec<IrInst> = Vec::with_capacity(m1_phis_owned.len());
                        for PhiInfo { dst, ty, .. } in &m1_phis_owned {
                            let mut inc: Vec<(BlockId, ValueId)> = m2_preds
                                .iter()
                                .map(|&q| {
                                    let v = if dom_t2.contains(&q) {
                                        then_map[dst]
                                    } else {
                                        else_map[dst]
                                    };
                                    (q, v)
                                })
                                .collect();
                            inc.sort_by_key(|&(p, _)| p);
                            carried_phis.push(IrInst::Phi {
                                dst: *dst,
                                ty: ty.clone(),
                                incoming: inc,
                            });
                        }
                        func.blocks[m2i].insts.splice(0..0, carried_phis);
                    }
                }

                for &p in &then_preds_1 {
                    func.blocks[bb_idx[&p]].term = Terminator::Goto(t2);
                }
                for &p in &else_preds_1 {
                    func.blocks[bb_idx[&p]].term = Terminator::Goto(e2);
                }
                func.blocks.retain(|b| b.id != m1);
                merge_single_pred_gotos_ssa(func);

                any_changed = true;
                fused_one = true;
                break 'outer;
            }
        }

        if !fused_one {
            break;
        }
    }

    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IntType, LocalSlot};

    #[test]
    fn collapses_two_bound_clamp_diamond_into_straight_line_selects() {
        let i32t = IrType::Int(IntType::I32);
        // if x < -32768 { -32768 } else if x > 32767 { 32767 } else { x }
        let func = IrFunction {
            id: 0,
            name: "clamp16".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), i32t.clone(), false)],
            ret_ty: i32t.clone(),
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
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: i32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: i32t.clone(),
                            val: -32768,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: i32t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 3,
                        ty: i32t.clone(),
                        val: -32768,
                    }],
                    term: Terminator::Goto(4),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 4,
                            ty: i32t.clone(),
                            val: 32767,
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Gt,
                            mode: ArithMode::Wrapping,
                            ty: i32t.clone(),
                            lhs: 0,
                            rhs: 4,
                            site_id: 1,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::ConstInt {
                        dst: 6,
                        ty: i32t.clone(),
                        val: 32767,
                    }],
                    term: Terminator::Goto(4),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::Phi {
                        dst: 7,
                        ty: i32t,
                        incoming: vec![(1, 3), (3, 6), (2, 0)],
                    }],
                    term: Terminator::Return(Some(7)),
                },
            ],
            next_val: 8,
            ..Default::default()
        };
        let mut prog = IrProgram {
            functions: vec![func],
            ..Default::default()
        };
        assert!(form_selects(&mut prog, 4));
        // Entire 5-block clamp collapses into 1 branchless block with 2 Selects!
        assert_eq!(prog.functions[0].blocks.len(), 1);
        let sel_count = prog.functions[0].blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::Select { .. }))
            .count();
        assert_eq!(sel_count, 2);
        assert!(crate::verify::verify_program(&prog).is_ok());
    }

    #[test]
    fn issue573_fuses_adjacent_same_cond_diamonds() {
        let u8t = IrType::Int(IntType::U8);
        let func = IrFunction {
            id: 0,
            name: "fuse_two".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "is_sm".into(), IrType::Bool, false)],
            ret_ty: u8t.clone(),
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
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Bool,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 3,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 4,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::Phi {
                        dst: 3,
                        ty: u8t.clone(),
                        incoming: vec![(1, 1), (2, 2)],
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 4,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 20,
                    }],
                    term: Terminator::Goto(6),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 28,
                    }],
                    term: Terminator::Goto(6),
                },
                BasicBlock {
                    id: 6,
                    insts: vec![
                        IrInst::Phi {
                            dst: 6,
                            ty: u8t.clone(),
                            incoming: vec![(4, 4), (5, 5)],
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t,
                            lhs: 3,
                            rhs: 6,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(7)),
                },
            ],
            next_val: 8,
            ..Default::default()
        };
        let mut prog = IrProgram {
            functions: vec![func],
            ..Default::default()
        };
        assert!(fuse_same_cond_diamonds(&mut prog.functions[0]));
        crate::verify::verify_program(&prog).expect("fused diamonds must verify");
        let branch_count = prog.functions[0]
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Terminator::Branch { .. }))
            .count();
        assert_eq!(
            branch_count, 1,
            "two same-cond diamonds must fuse to 1 branch"
        );
    }

    #[test]
    fn issue667_form_selects_sinks_trailing_cmp_adjacent_to_select() {
        let u32t = IrType::Int(crate::IntType::U32);
        let func = IrFunction {
            id: 0,
            name: "f".into(),
            param_count: 2,
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            locals: vec![
                crate::LocalSlot::new(0, "reg".into(), u32t.clone(), false),
                crate::LocalSlot::new(1, "next".into(), u32t.clone(), false),
            ],
            ret_ty: u32t.clone(),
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
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u32t.clone(),
                            val: 0xE000,
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u32t.clone(),
                            val: 3,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Checked,
                            ty: u32t.clone(),
                            lhs: 0,
                            rhs: 3,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u32t.clone(),
                            val: 16,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::BitAnd,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 1,
                            rhs: 5,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::BitOr,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 2,
                            rhs: 6,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::Phi {
                        dst: 8,
                        ty: u32t.clone(),
                        incoming: vec![(0, 2), (1, 7)],
                    }],
                    term: Terminator::Return(Some(8)),
                },
            ],
            next_val: 9,
            ..Default::default()
        };
        let mut prog = IrProgram {
            functions: vec![func],
            ..Default::default()
        };
        assert!(form_selects(&mut prog, 4));
        crate::verify::verify_program(&prog).expect("sunk cmp select must verify");
        let insts = &prog.functions[0].blocks[0].insts;
        let sel_pos = insts
            .iter()
            .position(|i| matches!(i, IrInst::Select { cond: 4, .. }))
            .expect("expected Select on cond 4");
        let cmp_pos = insts
            .iter()
            .position(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Eq,
                        ..
                    }
                )
            })
            .expect("expected Eq cmp 4");
        assert_eq!(
            cmp_pos + 1,
            sel_pos,
            "trailing cmp must be sunk immediately before Select: {insts:?}"
        );
    }
}
