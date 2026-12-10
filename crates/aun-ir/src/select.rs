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
use std::collections::{HashMap, HashSet};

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
            if form_selects_fn(func, max_scalar_bytes, true) {
                any_changed = true;
            }
        } else {
            let mut cand = func.clone();
            crate::ssa::mem2reg(&mut cand);
            if form_selects_fn(&mut cand, max_scalar_bytes, true) {
                crate::ssa::destruct_ssa_with_options(&mut cand, true, false);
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
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && arm_defs.contains(&v)
        {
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
                func.blocks[ci].insts.extend(hoisted);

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
                func.blocks[ci].insts.extend(t_hoisted);
                func.blocks[ci].insts.extend(e_hoisted);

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
                func.blocks[ci].insts.extend(hoisted_t);
                func.blocks[ci].insts.extend(hoisted_e);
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
    let Some(pi) = func.blocks.iter().position(|b| b.id == pred_id) else {
        return;
    };
    let Some(mi) = func.blocks.iter().position(|b| b.id == merge_id) else {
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
            match &mut bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    *v = resolve(*v);
                }
                _ => {}
            }
        }
    }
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
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: i32t.clone(),
                mutable: false,
            }],
            ret_ty: i32t.clone(),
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
}
