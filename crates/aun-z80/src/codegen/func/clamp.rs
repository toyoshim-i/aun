//! Fused 16-bit to `u8 in lo..=hi` saturating clamp lowering (#609).
//!
//! Recognizes `i16 as| u8 in lo..=hi` and `u16 as| u8 in lo..=hi` (`0 <= lo <= hi <= 255`)
//! CFG diamonds emitted by `aun-front` and lowers them via a single `H == 0` check + 8-bit `cp`
//! instead of two `__aun_cmp_s16` / 16-bit subtract-compare helper calls.

use super::super::{EmitCtx, fmt_uchiguri_mem};
use super::prepass::ret_live_annot;
use crate::analysis::FnAnalysis;
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::RegMask;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub(super) enum Clamp16Sink {
    Return,
    StoreLocal { slot: SlotId, join_bb: BlockId },
}

#[derive(Debug, Clone)]
pub(super) struct Clamp16Plan {
    pub(super) head_bb: BlockId,
    /// Instruction indices in `head_bb` to skip (the folded comparison and its dead const).
    pub(super) skip_head_insts: HashSet<usize>,
    /// Blocks completely absorbed by this fused clamp (not emitted separately).
    pub(super) skip_blocks: HashSet<BlockId>,
    pub(super) val: ValueId,
    pub(super) signed: bool,
    pub(super) lo: u8,
    pub(super) hi: u8,
    pub(super) sink: Clamp16Sink,
}

#[derive(Debug, Clone, Copy)]
enum BoundKind {
    /// Clamps values strictly below `bound` (or `<= bound` when `inclusive`).
    Lo { bound: i64, inclusive: bool },
    /// Clamps values strictly above `bound` (or `>= bound` when `inclusive`).
    Hi { bound: i64, inclusive: bool },
}

impl BoundKind {
    fn matches_const_output(self, out_val: u8) -> bool {
        let y = i64::from(out_val);
        match self {
            BoundKind::Lo { bound, inclusive } => {
                if inclusive {
                    y == bound || y == bound + 1
                } else {
                    y == bound
                }
            }
            BoundKind::Hi { bound, inclusive } => {
                if inclusive {
                    y == bound || y == bound - 1
                } else {
                    y == bound
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum ArmValue {
    ConstU8(u8),
    NarrowedVal,
}

#[derive(Debug, Clone)]
struct ParsedArm {
    val: ArmValue,
    sink: Clamp16Sink,
}

/// Normalizes `(op, lhs, rhs, then_bb, else_bb)` into `(val, signed, bound, clamp_bb, cont_bb)`
/// for a 16-bit comparison against a constant `0..=255` (or `-1..=255` for `<=` / `>=`).
fn extract_cmp16_bound(
    op: IrBinOp,
    ty: &IrType,
    lhs: ValueId,
    rhs: ValueId,
    then_bb: BlockId,
    else_bb: BlockId,
    fn_consts: &HashMap<ValueId, i64>,
) -> Option<(ValueId, bool, BoundKind, BlockId, BlockId)> {
    let signed = match ty {
        IrType::Int(IntType::I16) => true,
        IrType::Int(IntType::U16) => false,
        _ => return None,
    };
    let (val, norm_op, k) = if let Some(&c) = fn_consts.get(&rhs) {
        (lhs, op, c)
    } else if let Some(&c) = fn_consts.get(&lhs) {
        let flipped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            IrBinOp::Eq => IrBinOp::Eq,
            IrBinOp::Ne => IrBinOp::Ne,
            _ => return None,
        };
        (rhs, flipped, c)
    } else {
        return None;
    };
    let k_in_u8_range = (-1..=256).contains(&k);
    if !k_in_u8_range {
        return None;
    }
    match norm_op {
        IrBinOp::Lt => Some((
            val,
            signed,
            BoundKind::Lo {
                bound: k,
                inclusive: false,
            },
            then_bb,
            else_bb,
        )),
        IrBinOp::Le => Some((
            val,
            signed,
            BoundKind::Lo {
                bound: k,
                inclusive: true,
            },
            then_bb,
            else_bb,
        )),
        IrBinOp::Ge => Some((
            val,
            signed,
            BoundKind::Lo {
                bound: k,
                inclusive: false,
            },
            else_bb,
            then_bb,
        )),
        IrBinOp::Gt => Some((
            val,
            signed,
            BoundKind::Hi {
                bound: k,
                inclusive: false,
            },
            then_bb,
            else_bb,
        )),
        // `aun-front` lowers unsigned `val < 1` as `val == 0`.
        IrBinOp::Eq if !signed && k == 0 => Some((
            val,
            signed,
            BoundKind::Lo {
                bound: 1,
                inclusive: false,
            },
            then_bb,
            else_bb,
        )),
        IrBinOp::Ne if !signed && k == 0 => Some((
            val,
            signed,
            BoundKind::Lo {
                bound: 1,
                inclusive: false,
            },
            else_bb,
            then_bb,
        )),
        _ => None,
    }
}

/// Also tries the flipped interpretation where `Ge`/`Le` acts as an upper/lower clamp on `then_bb`.
fn extract_cmp16_bound_candidates(
    op: IrBinOp,
    ty: &IrType,
    lhs: ValueId,
    rhs: ValueId,
    then_bb: BlockId,
    else_bb: BlockId,
    fn_consts: &HashMap<ValueId, i64>,
) -> Vec<(ValueId, bool, BoundKind, BlockId, BlockId)> {
    let mut out = Vec::new();
    if let Some(c) = extract_cmp16_bound(op, ty, lhs, rhs, then_bb, else_bb, fn_consts) {
        out.push(c);
    }
    // `val >= hi` (with `then_bb` clamping to `hi`) or `val <= hi` (with `else_bb` clamping to `hi`).
    let signed = match ty {
        IrType::Int(IntType::I16) => true,
        IrType::Int(IntType::U16) => false,
        _ => return out,
    };
    let (val, norm_op, k) = if let Some(&c) = fn_consts.get(&rhs) {
        (lhs, op, c)
    } else if let Some(&c) = fn_consts.get(&lhs) {
        let flipped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            _ => return out,
        };
        (rhs, flipped, c)
    } else {
        return out;
    };
    if !(-1..=256).contains(&k) {
        return out;
    }
    match norm_op {
        IrBinOp::Ge => out.push((
            val,
            signed,
            BoundKind::Hi {
                bound: k,
                inclusive: true,
            },
            then_bb,
            else_bb,
        )),
        IrBinOp::Lt => out.push((
            val,
            signed,
            BoundKind::Hi {
                bound: k,
                inclusive: true,
            },
            else_bb,
            then_bb,
        )),
        IrBinOp::Le => out.push((
            val,
            signed,
            BoundKind::Hi {
                bound: k,
                inclusive: false,
            },
            else_bb,
            then_bb,
        )),
        _ => {}
    }
    out
}

fn find_val_source_slot(func: &IrFunction, val: ValueId) -> Option<SlotId> {
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && *dst == val
            {
                return Some(*slot);
            }
        }
    }
    None
}

fn is_same_value(
    v: ValueId,
    target_val: ValueId,
    target_slot: Option<SlotId>,
    local_loads: &HashMap<ValueId, SlotId>,
) -> bool {
    v == target_val || (target_slot.is_some() && local_loads.get(&v).copied() == target_slot)
}

struct ClampArmCtx<'a> {
    program: &'a IrProgram,
    func: &'a IrFunction,
    fa: &'a FnAnalysis,
    fn_consts: &'a HashMap<ValueId, i64>,
    fn_casts: &'a HashMap<ValueId, ValueId>,
    val_use_counts: &'a HashMap<ValueId, usize>,
}

fn parse_clamp_arm(
    ctx: &ClampArmCtx<'_>,
    bb: &BasicBlock,
    target_val: ValueId,
    target_slot: Option<SlotId>,
) -> Option<ParsedArm> {
    let program = ctx.program;
    let func = ctx.func;
    let fa = ctx.fa;
    let fn_consts = ctx.fn_consts;
    let fn_casts = ctx.fn_casts;
    let val_use_counts = ctx.val_use_counts;
    let mut local_consts: HashMap<ValueId, u8> = HashMap::new();
    let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
    let mut local_casts: HashMap<ValueId, ValueId> = HashMap::new();
    let mut store_local: Option<(SlotId, ValueId)> = None;
    let mut local_defs: HashSet<ValueId> = HashSet::new();

    for inst in &bb.insts {
        if let Some(d) = inst.dst() {
            local_defs.insert(d);
        }
        match inst {
            IrInst::ConstInt { dst, ty, val } if program.type_size(ty) == 1 => {
                local_consts.insert(*dst, *val as u8);
            }
            IrInst::LoadLocal { dst, slot, .. } if Some(*slot) == target_slot => {
                local_loads.insert(*dst, *slot);
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if program.type_size(from_ty) == 2 && program.type_size(to_ty) == 1 => {
                local_casts.insert(*dst, *val);
            }
            IrInst::StoreLocal { slot, val, ty }
                if store_local.is_none()
                    && program.type_size(ty) == 1
                    && !fa.is_ix_alias_slot(*slot)
                    && !fa.is_iy_alias_slot(*slot)
                    && !fa.is_ix_local_slot(*slot)
                    && !fa.is_iy_stepped_slot(*slot)
                    && !fa.remat_global_slots.contains_key(slot)
                    && fa.iy_local_slot.is_none_or(|(s, _)| s != *slot) =>
            {
                store_local = Some((*slot, *val));
            }
            _ => return None,
        }
    }

    // Ensure every value defined in this arm is only used within this arm (1 use).
    for &d in &local_defs {
        if val_use_counts.get(&d).copied().unwrap_or(0) > 1 {
            return None;
        }
    }

    let (sink, out_v) = match (&bb.term, store_local) {
        (Terminator::Return(Some(v)), None)
            if func.interrupt_source.is_none() && program.type_size(&func.ret_ty) == 1 =>
        {
            (Clamp16Sink::Return, *v)
        }
        (Terminator::Goto(join_bb), Some((slot, v))) => (
            Clamp16Sink::StoreLocal {
                slot,
                join_bb: *join_bb,
            },
            v,
        ),
        _ => return None,
    };

    let arm_val = if let Some(&c) = local_consts.get(&out_v) {
        ArmValue::ConstU8(c)
    } else if let Some(&c) = fn_consts.get(&out_v)
        && (0..=255).contains(&c)
    {
        ArmValue::ConstU8(c as u8)
    } else if let Some(&src) = local_casts.get(&out_v).or_else(|| fn_casts.get(&out_v))
        && is_same_value(src, target_val, target_slot, &local_loads)
    {
        ArmValue::NarrowedVal
    } else if is_same_value(out_v, target_val, target_slot, &local_loads) {
        ArmValue::NarrowedVal
    } else {
        return None;
    };

    Some(ParsedArm { val: arm_val, sink })
}

fn sinks_match(a: &Clamp16Sink, b: &Clamp16Sink) -> bool {
    match (a, b) {
        (Clamp16Sink::Return, Clamp16Sink::Return) => true,
        (
            Clamp16Sink::StoreLocal {
                slot: s1,
                join_bb: j1,
            },
            Clamp16Sink::StoreLocal {
                slot: s2,
                join_bb: j2,
            },
        ) => s1 == s2 && j1 == j2,
        _ => false,
    }
}

/// Detects 16-bit -> `u8 in lo..=hi` saturating clamp CFGs across `func`.
pub(super) fn detect_clamp16_to_u8(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    fn_consts: &HashMap<ValueId, i64>,
    bb_preds: &HashMap<BlockId, Vec<BlockId>>,
    forbidden_bbs: &HashSet<BlockId>,
) -> HashMap<BlockId, Clamp16Plan> {
    let mut plans: HashMap<BlockId, Clamp16Plan> = HashMap::new();
    let mut claimed: HashSet<BlockId> = HashSet::new();

    let bb_by_id: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, bb)| (bb.id, i))
        .collect();
    let mut val_use_counts: HashMap<ValueId, usize> = HashMap::new();
    let mut fn_casts: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *val_use_counts.entry(v).or_insert(0) += 1);
            if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && program.type_size(from_ty) == 2
                && program.type_size(to_ty) == 1
            {
                fn_casts.insert(*dst, *val);
            }
        }
        match &bb.term {
            Terminator::Return(Some(v)) => *val_use_counts.entry(*v).or_insert(0) += 1,
            Terminator::Branch { cond, .. } => *val_use_counts.entry(*cond).or_insert(0) += 1,
            _ => {}
        }
    }

    let inner_reg = fa.ix_inner_region.as_ref().filter(|r| !r.use_iy);
    let block_ok = |id: BlockId, head_in_inner: bool, claimed: &HashSet<BlockId>| -> bool {
        if forbidden_bbs.contains(&id) || claimed.contains(&id) {
            return false;
        }
        if let Some(reg) = inner_reg
            && (reg.inner_bbs.contains(&id) != head_in_inner
                || reg.pure_exit_bbs.contains(&id)
                || reg.mixed_exit_bbs.contains(&id)
                || reg.pre_branch_skip_bb == Some(id)
                || func.blocks[reg.pre_bb_idx].id == id)
        {
            return false;
        }
        true
    };
    let entry_id = func.blocks.first().map(|b| b.id);
    let single_pred_from = |id: BlockId, expected_pred: BlockId| -> bool {
        Some(id) != entry_id
            && bb_preds
                .get(&id)
                .is_some_and(|ps| ps.len() == 1 && ps[0] == expected_pred)
    };

    let arm_ctx = ClampArmCtx {
        program,
        func,
        fa,
        fn_consts,
        fn_casts: &fn_casts,
        val_use_counts: &val_use_counts,
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        let head_in_inner = inner_reg.is_some_and(|r| r.inner_bbs.contains(&bb.id));
        if !block_ok(bb.id, head_in_inner, &claimed) {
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
        if val_use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            continue;
        }
        // Locate the defining BinOp for `cond` inside `bb`.
        let Some((cmp1_ii, op1, ty1, lhs1, rhs1)) =
            bb.insts.iter().enumerate().find_map(|(ii, inst)| {
                if let IrInst::BinOp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                    ..
                } = inst
                    && *dst == cond
                {
                    Some((ii, *op, ty.clone(), *lhs, *rhs))
                } else {
                    None
                }
            })
        else {
            continue;
        };
        // Ensure `cond` isn't followed by any side-effecting instruction in `bb` that could
        // affect the clamp or depend on `cond` ordering.
        if bb.insts[cmp1_ii + 1..].iter().any(|inst| {
            !matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::Cast { .. }
                    | IrInst::StoreLocal { .. }
            )
        }) {
            continue;
        }

        let mut matched: Option<Clamp16Plan> = None;
        for (val, signed, bound1, clamp1_bb, cont_bb) in
            extract_cmp16_bound_candidates(op1, &ty1, lhs1, rhs1, then_bb, else_bb, fn_consts)
        {
            let target_slot = find_val_source_slot(func, val);
            // If `val` came from a local slot, make sure `bb` didn't overwrite that slot AFTER `val` was loaded.
            if let Some(ts) = target_slot {
                let load_ii = bb
                    .insts
                    .iter()
                    .position(|i| i.dst() == Some(val))
                    .map(|p| p + 1)
                    .unwrap_or(0);
                if bb.insts[load_ii..]
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == ts))
                {
                    continue;
                }
            }
            if !block_ok(clamp1_bb, head_in_inner, &claimed)
                || !block_ok(cont_bb, head_in_inner, &claimed)
                || !single_pred_from(clamp1_bb, bb.id)
                || !single_pred_from(cont_bb, bb.id)
            {
                continue;
            }
            let Some(&clamp1_bi) = bb_by_id.get(&clamp1_bb) else {
                continue;
            };
            let Some(&cont_bi) = bb_by_id.get(&cont_bb) else {
                continue;
            };
            let Some(arm1) = parse_clamp_arm(&arm_ctx, &func.blocks[clamp1_bi], val, target_slot)
            else {
                continue;
            };
            let ArmValue::ConstU8(out1) = arm1.val else {
                continue;
            };
            if !bound1.matches_const_output(out1) {
                continue;
            }

            // Case A: Two-sided clamp (`cont_bb` checks the opposite bound).
            let cont = &func.blocks[cont_bi];
            if let Terminator::Branch {
                cond: cond2,
                then_bb: t2,
                else_bb: e2,
            } = cont.term
                && val_use_counts.get(&cond2).copied().unwrap_or(0) == 1
            {
                let mut cont_loads: HashMap<ValueId, SlotId> = HashMap::new();
                let mut cont_casts: HashMap<ValueId, ValueId> = HashMap::new();
                let mut cont_defs: HashSet<ValueId> = HashSet::new();
                let mut cont_store_local: Option<(SlotId, ValueId)> = None;
                let mut cmp2_info = None;
                let mut cont_pure = true;
                for inst in &cont.insts {
                    if let Some(d) = inst.dst() {
                        cont_defs.insert(d);
                    }
                    match inst {
                        IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
                        IrInst::LoadLocal { dst, slot, .. } if Some(*slot) == target_slot => {
                            cont_loads.insert(*dst, *slot);
                        }
                        IrInst::Cast {
                            dst,
                            val: cval,
                            from_ty,
                            to_ty,
                        } if program.type_size(from_ty) == 2 && program.type_size(to_ty) == 1 => {
                            cont_casts.insert(*dst, *cval);
                        }
                        IrInst::StoreLocal {
                            slot,
                            val: sval,
                            ty,
                        } if cont_store_local.is_none() && program.type_size(ty) == 1 => {
                            cont_store_local = Some((*slot, *sval));
                        }
                        IrInst::BinOp {
                            dst,
                            op,
                            ty,
                            lhs,
                            rhs,
                            ..
                        } if *dst == cond2 && cmp2_info.is_none() => {
                            cmp2_info = Some((*op, ty.clone(), *lhs, *rhs));
                        }
                        _ => {
                            cont_pure = false;
                            break;
                        }
                    }
                }
                let ty2_vrp_unsigned = matches!(bound1, BoundKind::Lo { bound, .. } if bound >= 0)
                    && ty1 == IrType::Int(IntType::I16);
                if cont_pure
                    && cont_defs
                        .iter()
                        .all(|d| val_use_counts.get(d).copied().unwrap_or(0) <= 1)
                    && let Some((op2, ty2, lhs2, rhs2)) = cmp2_info
                    && (ty2 == ty1 || (ty2_vrp_unsigned && ty2 == IrType::Int(IntType::U16)))
                {
                    // Check if `head_bb` already stored `Cast(val -> u8)` into `slot` (with no
                    // later store to `slot`), allowing `else2_bb == join_bb`.
                    let head_prestored_narrow = |dst_slot: SlotId| -> Option<usize> {
                        let mut found = None;
                        for (ii, inst) in bb.insts.iter().enumerate() {
                            if let IrInst::StoreLocal { slot, val: sv, ty } = inst
                                && *slot == dst_slot
                            {
                                if program.type_size(ty) == 1
                                    && fn_casts.get(sv).copied().is_some_and(|src| src == val)
                                {
                                    found = Some(ii);
                                } else {
                                    found = None;
                                }
                            }
                        }
                        found
                    };
                    for (val2, signed2, bound2, clamp2_bb, else2_bb) in
                        extract_cmp16_bound_candidates(op2, &ty2, lhs2, rhs2, t2, e2, fn_consts)
                    {
                        if ((signed2 || !ty2_vrp_unsigned) && signed2 != signed)
                            || !is_same_value(val2, val, target_slot, &cont_loads)
                            || !block_ok(clamp2_bb, head_in_inner, &claimed)
                            || !single_pred_from(clamp2_bb, cont_bb)
                        {
                            continue;
                        }
                        let Some(&clamp2_bi) = bb_by_id.get(&clamp2_bb) else {
                            continue;
                        };
                        let Some(arm2) =
                            parse_clamp_arm(&arm_ctx, &func.blocks[clamp2_bi], val, target_slot)
                        else {
                            continue;
                        };
                        let ArmValue::ConstU8(out2) = arm2.val else {
                            continue;
                        };
                        if !bound2.matches_const_output(out2)
                            || !sinks_match(&arm1.sink, &arm2.sink)
                        {
                            continue;
                        }
                        // Validate the in-range arm: either a dedicated single-pred `else2_bb`
                        // storing `Cast(val -> u8)`, or `else2_bb == join_bb` when `head_bb` or
                        // `cont_bb` already stored `Cast(val -> u8)` into `slot`.
                        let mut extra_skip_head: Option<usize> = None;
                        let skip_else2 = if let Clamp16Sink::StoreLocal { slot, join_bb } =
                            arm1.sink
                            && else2_bb == join_bb
                        {
                            let cont_stored = cont_store_local.is_some_and(|(s, sv)| {
                                s == slot
                                    && cont_casts
                                        .get(&sv)
                                        .or_else(|| fn_casts.get(&sv))
                                        .copied()
                                        .is_some_and(|src| {
                                            is_same_value(src, val, target_slot, &cont_loads)
                                        })
                            });
                            if cont_stored {
                                false
                            } else if let Some(h_ii) = head_prestored_narrow(slot) {
                                extra_skip_head = Some(h_ii);
                                false
                            } else {
                                continue;
                            }
                        } else {
                            if cont_store_local.is_some()
                                || !block_ok(else2_bb, head_in_inner, &claimed)
                                || !single_pred_from(else2_bb, cont_bb)
                            {
                                continue;
                            }
                            let Some(&else2_bi) = bb_by_id.get(&else2_bb) else {
                                continue;
                            };
                            let Some(arm_else) =
                                parse_clamp_arm(&arm_ctx, &func.blocks[else2_bi], val, target_slot)
                            else {
                                continue;
                            };
                            if !matches!(arm_else.val, ArmValue::NarrowedVal)
                                || !sinks_match(&arm1.sink, &arm_else.sink)
                            {
                                continue;
                            }
                            true
                        };
                        let (lo, hi) = match (bound1, bound2) {
                            (BoundKind::Lo { .. }, BoundKind::Hi { .. }) => (out1, out2),
                            (BoundKind::Hi { .. }, BoundKind::Lo { .. }) => (out2, out1),
                            _ => continue,
                        };
                        if lo > hi {
                            continue;
                        }
                        let mut skip_head_insts = HashSet::new();
                        skip_head_insts.insert(cmp1_ii);
                        if let Some(h_ii) = extra_skip_head {
                            skip_head_insts.insert(h_ii);
                        }
                        let mut skip_blocks = HashSet::new();
                        skip_blocks.insert(clamp1_bb);
                        skip_blocks.insert(cont_bb);
                        skip_blocks.insert(clamp2_bb);
                        if skip_else2 {
                            skip_blocks.insert(else2_bb);
                        }
                        // Make sure join_bb isn't one of the skipped blocks.
                        if let Clamp16Sink::StoreLocal { join_bb, .. } = arm1.sink
                            && (join_bb == bb.id || skip_blocks.contains(&join_bb))
                        {
                            continue;
                        }
                        matched = Some(Clamp16Plan {
                            head_bb: bb.id,
                            skip_head_insts,
                            skip_blocks,
                            val,
                            signed,
                            lo,
                            hi,
                            sink: arm1.sink.clone(),
                        });
                        break;
                    }
                }
            }
            if matched.is_some() {
                break;
            }

            // Case B: One-sided unsigned upper clamp (`u16 as| u8 in 0..=hi`).
            if !signed
                && matches!(bound1, BoundKind::Hi { .. })
                && let Some(arm_else) = parse_clamp_arm(&arm_ctx, cont, val, target_slot)
                && matches!(arm_else.val, ArmValue::NarrowedVal)
                && sinks_match(&arm1.sink, &arm_else.sink)
            {
                let mut skip_head_insts = HashSet::new();
                skip_head_insts.insert(cmp1_ii);
                let mut skip_blocks = HashSet::new();
                skip_blocks.insert(clamp1_bb);
                skip_blocks.insert(cont_bb);
                if let Clamp16Sink::StoreLocal { join_bb, .. } = arm1.sink
                    && (join_bb == bb.id || skip_blocks.contains(&join_bb))
                {
                    continue;
                }
                matched = Some(Clamp16Plan {
                    head_bb: bb.id,
                    skip_head_insts,
                    skip_blocks,
                    val,
                    signed: false,
                    lo: 0,
                    hi: out1,
                    sink: arm1.sink.clone(),
                });
                break;
            }
        }

        if let Some(plan) = matched {
            // Also skip dead ConstInt(k1) inside `bb` if only used by `cmp1`.
            let _ = bi;
            claimed.insert(plan.head_bb);
            for &sb in &plan.skip_blocks {
                claimed.insert(sb);
            }
            plans.insert(plan.head_bb, plan);
        }
    }

    plans
}

impl<'a> EmitCtx<'a> {
    /// Emits the compact `H == 0` fast-path + 8-bit `cp` saturating clamp (#609).
    pub(super) fn emit_clamp16_to_u8(
        &mut self,
        plan: &Clamp16Plan,
        fname: &str,
        next_bb_id: Option<BlockId>,
        fn_clobber_mask: RegMask,
        save_iy: bool,
        in_inner_ix_region: bool,
    ) {
        self.emit_load_hl_from(plan.val);
        self.last_a_val = None;
        self.entry_a_val = None;

        let lo = plan.lo;
        let hi = plan.hi;

        let emit_ld_a_imm = |ctx: &mut Self, v: u8| {
            if v == 0 {
                emit_inst!(ctx.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::arg(&v)).unwrap();
            }
        };

        if lo == hi {
            emit_ld_a_imm(self, lo);
        } else if plan.signed {
            // Signed i16 -> u8 in lo..=hi (0 <= lo < hi <= 255).
            let lbl_out = self.fresh_label("clamp16_out");
            let lbl_lo = self.fresh_label("clamp16_lo");
            let lbl_done = self.fresh_label("clamp16_done");

            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl_out)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            if lo > 0 {
                emit_inst!(self.asm, Cp, b::arg(&lo)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("c".to_string()), b::arg(&lbl_lo)).unwrap();
            }
            if hi < 255 {
                let hi_plus_1 = hi + 1;
                emit_inst!(self.asm, Cp, b::arg(&hi_plus_1)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("c".to_string()), b::arg(&lbl_done)).unwrap();
                emit_ld_a_imm(self, hi);
            }
            emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();

            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_out))
                .unwrap();
            emit_inst!(self.asm, Rlca).unwrap();
            debug_assert!(hi > 0);
            emit_ld_a_imm(self, hi);
            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done)).unwrap();

            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_lo))
                .unwrap();
            emit_ld_a_imm(self, lo);

            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_done))
                .unwrap();
        } else {
            // Unsigned u16 -> u8 in lo..=hi (0 <= lo < hi <= 255): H != 0 always clamps to `hi`.
            let lbl_hi = self.fresh_label("clamp16_hi");
            let lbl_done = self.fresh_label("clamp16_done");

            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl_hi)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            if lo > 0 {
                emit_inst!(self.asm, Cp, b::arg(&lo)).unwrap();
                if hi < 255 {
                    let lbl_chk_hi = self.fresh_label("clamp16_chk");
                    emit_inst!(
                        self.asm,
                        Jr,
                        b::symbol("nc".to_string()),
                        b::arg(&lbl_chk_hi)
                    )
                    .unwrap();
                    emit_ld_a_imm(self, lo);
                    emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lbl_chk_hi))
                        .unwrap();
                } else {
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done))
                        .unwrap();
                    emit_ld_a_imm(self, lo);
                    emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();
                }
            }
            if hi < 255 {
                let hi_plus_1 = hi + 1;
                emit_inst!(self.asm, Cp, b::arg(&hi_plus_1)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("c".to_string()), b::arg(&lbl_done)).unwrap();
            } else if lo == 0 {
                emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();
            }
            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_hi))
                .unwrap();
            emit_ld_a_imm(self, hi);
            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_done))
                .unwrap();
        }

        match plan.sink {
            Clamp16Sink::Return => {
                if save_iy {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
                if in_inner_ix_region {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if self.body_save_ix {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                self.asm
                    .emit_annotated(
                        b::build(b::Opcode::Ret, vec![]),
                        None,
                        ret_live_annot(1, fn_clobber_mask),
                    )
                    .unwrap();
            }
            Clamp16Sink::StoreLocal { slot, join_bb } => {
                if let Some(reg) = self.fa.reg_alloc.slot_reg(slot) {
                    let r = reg.reg8_name();
                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
                } else {
                    let mem = fmt_uchiguri_mem(
                        self.layout.ram_base,
                        self.layout.slot_addrs[&(self.func.id, slot)],
                    );
                    emit_inst!(self.asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
                }
                if next_bb_id != Some(join_bb) {
                    emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, join_bb)))
                        .unwrap();
                }
            }
        }
    }
}

/// Fused `u8` absolute-difference diamond (`a >= b ? a -% b : b -% a` or `a < b` mirror) (#801),
/// lowered directly to `sub <rhs>; jr nc, done; neg` (or `sub <rhs>; ret nc; neg; ret`).
#[derive(Debug, Clone)]
pub(super) struct AbsDiffU8Plan {
    pub(super) skip_head_insts: HashSet<usize>,
    pub(super) skip_blocks: HashSet<BlockId>,
    pub(super) lhs: ValueId,
    pub(super) rhs: ValueId,
    pub(super) sink: Clamp16Sink,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn detect_abs_diff_u8(
    func: &IrFunction,
    fa: &FnAnalysis,
    bb_preds: &HashMap<BlockId, Vec<BlockId>>,
    forbidden_bbs: &HashSet<BlockId>,
) -> HashMap<BlockId, AbsDiffU8Plan> {
    let mut plans: HashMap<BlockId, AbsDiffU8Plan> = HashMap::new();
    let mut claimed: HashSet<BlockId> = HashSet::new();
    let bb_by_id: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut val_use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *val_use_counts.entry(v).or_insert(0) += 1);
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *val_use_counts.entry(*v).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    let inner_reg = fa.ix_inner_region.as_ref().filter(|r| !r.use_iy);
    let block_ok = |id: BlockId, head_in_inner: bool, claimed: &HashSet<BlockId>| -> bool {
        if forbidden_bbs.contains(&id) || claimed.contains(&id) {
            return false;
        }
        if let Some(reg) = inner_reg
            && (reg.inner_bbs.contains(&id) != head_in_inner
                || reg.pure_exit_bbs.contains(&id)
                || reg.mixed_exit_bbs.contains(&id)
                || reg.pre_branch_skip_bb == Some(id)
                || func.blocks[reg.pre_bb_idx].id == id)
        {
            return false;
        }
        true
    };
    let entry_id = func.blocks.first().map(|b| b.id);
    let single_pred_from = |id: BlockId, expected_pred: BlockId| -> bool {
        Some(id) != entry_id
            && bb_preds
                .get(&id)
                .is_some_and(|ps| ps.len() == 1 && ps[0] == expected_pred)
    };

    // Map values loaded from non-escaping local slots in the same head block so arms that reload
    // the same slot still match.
    let parse_sub_arm = |arm_bb: &BasicBlock,
                         exp_a: ValueId,
                         exp_a_slot: Option<SlotId>,
                         exp_b: ValueId,
                         exp_b_slot: Option<SlotId>|
     -> Option<Clamp16Sink> {
        let mut arm_loads: HashMap<ValueId, SlotId> = HashMap::new();
        let mut sub_dst: Option<ValueId> = None;
        let mut store_slot: Option<SlotId> = None;
        for inst in &arm_bb.insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. }
                    if Some(*slot) == exp_a_slot || Some(*slot) == exp_b_slot =>
                {
                    arm_loads.insert(*dst, *slot);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Sub,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } if sub_dst.is_none() => {
                    let a_ok = *lhs == exp_a
                        || (exp_a_slot.is_some() && arm_loads.get(lhs).copied() == exp_a_slot);
                    let b_ok = *rhs == exp_b
                        || (exp_b_slot.is_some() && arm_loads.get(rhs).copied() == exp_b_slot);
                    if !a_ok || !b_ok {
                        return None;
                    }
                    sub_dst = Some(*dst);
                }
                IrInst::StoreLocal {
                    slot,
                    val,
                    ty: IrType::Int(IntType::U8),
                } if sub_dst == Some(*val) && store_slot.is_none() => {
                    store_slot = Some(*slot);
                }
                _ => return None,
            }
        }
        let d = sub_dst?;
        if val_use_counts.get(&d).copied().unwrap_or(0) != 1 {
            return None;
        }
        match arm_bb.term {
            Terminator::Return(Some(rv)) if rv == d && store_slot.is_none() => {
                Some(Clamp16Sink::Return)
            }
            Terminator::Goto(join_bb) => {
                store_slot.map(|slot| Clamp16Sink::StoreLocal { slot, join_bb })
            }
            _ => None,
        }
    };

    for bb in &func.blocks {
        let head_in_inner = inner_reg.is_some_and(|r| r.inner_bbs.contains(&bb.id));
        if !block_ok(bb.id, head_in_inner, &claimed) {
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
        if then_bb == else_bb || val_use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some((cmp_ii, op, lhs, rhs)) = bb.insts.iter().enumerate().find_map(|(ii, inst)| {
            if let IrInst::BinOp {
                dst,
                op,
                ty: IrType::Int(IntType::U8),
                lhs,
                rhs,
                ..
            } = inst
                && *dst == cond
                && matches!(op, IrBinOp::Ge | IrBinOp::Gt | IrBinOp::Lt | IrBinOp::Le)
            {
                Some((ii, *op, *lhs, *rhs))
            } else {
                None
            }
        }) else {
            continue;
        };
        // Ensure no instruction after `cmp_ii` in `head_bb` has side effects.
        if bb.insts[cmp_ii + 1..]
            .iter()
            .any(|i| !matches!(i, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }))
        {
            continue;
        }
        let (ge_bb_id, lt_bb_id) = match op {
            IrBinOp::Ge | IrBinOp::Gt => (then_bb, else_bb),
            IrBinOp::Lt | IrBinOp::Le => (else_bb, then_bb),
            _ => unreachable!(),
        };
        if !block_ok(ge_bb_id, head_in_inner, &claimed)
            || !block_ok(lt_bb_id, head_in_inner, &claimed)
            || !single_pred_from(ge_bb_id, bb.id)
            || !single_pred_from(lt_bb_id, bb.id)
        {
            continue;
        }
        let (Some(&ge_bi), Some(&lt_bi)) = (bb_by_id.get(&ge_bb_id), bb_by_id.get(&lt_bb_id))
        else {
            continue;
        };
        let slot_of = |v: ValueId| -> Option<SlotId> {
            bb.insts.iter().find_map(|i| match i {
                IrInst::LoadLocal { dst, slot, .. } if *dst == v => Some(*slot),
                _ => None,
            })
        };
        let a_slot = slot_of(lhs);
        let b_slot = slot_of(rhs);
        let Some(sink_ge) = parse_sub_arm(&func.blocks[ge_bi], lhs, a_slot, rhs, b_slot) else {
            continue;
        };
        let Some(sink_lt) = parse_sub_arm(&func.blocks[lt_bi], rhs, b_slot, lhs, a_slot) else {
            continue;
        };
        if !sinks_match(&sink_ge, &sink_lt) {
            continue;
        }
        if let Clamp16Sink::StoreLocal { slot, .. } = sink_ge
            && (fa.is_ix_slot(slot)
                || fa.is_ix_alias_slot(slot)
                || fa.iy_param_slot == Some(slot)
                || fa.is_iy_alias_slot(slot)
                || fa.iy_local_slot.is_some_and(|(s, _)| s == slot)
                || fa.is_iy_stepped_slot(slot)
                || fa.remat_global_slots.contains_key(&slot))
        {
            continue;
        }
        let skip_blocks = HashSet::from([ge_bb_id, lt_bb_id]);
        claimed.insert(bb.id);
        claimed.extend(skip_blocks.iter().copied());
        plans.insert(
            bb.id,
            AbsDiffU8Plan {
                skip_head_insts: HashSet::from([cmp_ii]),
                skip_blocks,
                lhs,
                rhs,
                sink: sink_ge,
            },
        );
    }
    plans
}

impl<'a> EmitCtx<'a> {
    pub(super) fn emit_abs_diff_u8(
        &mut self,
        plan: &AbsDiffU8Plan,
        fname: &str,
        next_bb_id: Option<BlockId>,
        fn_clobber_mask: RegMask,
        save_iy: bool,
        in_inner_ix_region: bool,
    ) {
        let direct_sub_arg = |ctx: &Self, v: ValueId| -> Option<b::Arg> {
            if let Some(&c) = ctx.const_vals.get(&v) {
                return Some(b::imm((c as u8) as u16));
            }
            if let Some(&reg) = ctx.val_in_reg.get(&v) {
                return Some(b::arg(&reg.reg8_name()));
            }
            if let Some(&(disp, _)) = ctx.ix_val_loads.get(&v) {
                return Some(b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false));
            }
            None
        };
        let (a_val, b_arg) = if let Some(ba) = direct_sub_arg(self, plan.rhs) {
            (plan.lhs, Some(ba))
        } else if let Some(aa) = direct_sub_arg(self, plan.lhs) {
            (plan.rhs, Some(aa))
        } else {
            (plan.lhs, None)
        };
        if let Some(ba) = b_arg {
            self.emit_load_a_from(a_val);
            emit_inst!(self.asm, Sub, ba).unwrap();
        } else {
            self.emit_load_a_from(plan.rhs);
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.val_in_reg
                .retain(|_, &mut vr| !vr.mask().intersects(RegMask::D));
            self.emit_load_a_from(plan.lhs);
            emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
        }
        self.last_a_val = None;

        match plan.sink {
            Clamp16Sink::Return => {
                let plain_ret = !save_iy
                    && !in_inner_ix_region
                    && !self.body_save_ix
                    && self.func.interrupt_source.is_none();
                if plain_ret {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![b::symbol("nc".to_string())]),
                            None,
                            ret_live_annot(1, fn_clobber_mask),
                        )
                        .unwrap();
                    emit_inst!(self.asm, Neg).unwrap();
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![]),
                            None,
                            ret_live_annot(1, fn_clobber_mask),
                        )
                        .unwrap();
                } else {
                    let lbl_done = self.fresh_label("absdiff");
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done))
                        .unwrap();
                    emit_inst!(self.asm, Neg).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lbl_done))
                        .unwrap();
                    if save_iy {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    }
                    if in_inner_ix_region {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    if self.body_save_ix {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![]),
                            None,
                            ret_live_annot(1, fn_clobber_mask),
                        )
                        .unwrap();
                }
            }
            Clamp16Sink::StoreLocal { slot, join_bb } => {
                let lbl_done = self.fresh_label("absdiff");
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done)).unwrap();
                emit_inst!(self.asm, Neg).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl_done))
                    .unwrap();
                if let Some(reg) = self.fa.reg_alloc.slot_reg(slot) {
                    let r = reg.reg8_name();
                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
                } else {
                    let mem = fmt_uchiguri_mem(
                        self.layout.ram_base,
                        self.layout.slot_addrs[&(self.func.id, slot)],
                    );
                    emit_inst!(self.asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
                }
                if next_bb_id != Some(join_bb) {
                    emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, join_bb)))
                        .unwrap();
                }
            }
        }
    }
}
