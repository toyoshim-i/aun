//! ARM Cortex-M33 saturating clamp lowering (`ssat` / `usat`) (#617).
//!
//! Collapses 2-sided signed 32-bit saturating clamp CFG diamonds (such as `x as| i16`,
//! `x as| i8`, `x as| u8`, `x as| u16`, or `x as| i32 in -2^k..=2^k-1`) into canonical
//! straight-line `IrInst::Select` pairs *before* layout and cross-block register allocation,
//! merging the join block so the clamp does not inflate CFG/regalloc pressure, and then
//! lowers those `Select` clamp chains directly to single-cycle `ssat`/`usat` in codegen.

use super::reg::ValExt;
use super::{Codegen, ValueId};
use aun_ir::{
    ArithMode, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Decoded single-cycle Thumb-2 `ssat`/`usat` operation ready for emission at a `Select`.
#[derive(Clone, Copy)]
pub(super) struct SatClampEmit {
    pub(super) src: ValueId,
    pub(super) src_sz: u16,
    pub(super) src_signed: bool,
    pub(super) dst: ValueId,
    pub(super) dst_sz: u16,
    pub(super) mn: &'static str,
    pub(super) width: u32,
    pub(super) val_ext: ValExt,
}

/// Returns `Some(("ssat" | "usat", width))` if signed `i32` range `[lo, hi]` matches a
/// single-cycle Thumb-2 `ssat`/`usat` instruction.
fn sat_op_for_bounds(lo: i32, hi: i32) -> Option<(&'static str, u32)> {
    if lo == 0 && hi >= 0 {
        let span = (hi as u32).wrapping_add(1);
        if span.is_power_of_two() {
            let k = span.trailing_zeros();
            if (1..=31).contains(&k) {
                return Some(("usat", k));
            }
        }
    }
    if lo < 0 && hi > 0 && lo == -(hi + 1) {
        let half = (hi as u32).wrapping_add(1);
        if half.is_power_of_two() {
            let k = half.trailing_zeros() + 1;
            if (2..=31).contains(&k) {
                return Some(("ssat", k));
            }
        }
    }
    None
}

/// Checks whether a `sat_mn`/`sat_w` result fits cleanly in `to_it` and returns the
/// resulting `ValExt` guaranteed by the hardware `ssat`/`usat` instruction.
fn sat_val_ext_for_target(mn: &str, width: u32, to_it: IntType) -> Option<ValExt> {
    match (mn, to_it) {
        ("ssat", IntType::I8) if width <= 8 => Some(ValExt::SignExt8),
        ("ssat", IntType::I16) if width <= 16 => Some(ValExt::SignExt16),
        ("ssat", IntType::I32) if width <= 31 => Some(ValExt::Full),
        ("usat", IntType::U8) if width <= 8 => Some(ValExt::ZeroExt8),
        ("usat", IntType::U16) if width <= 16 => Some(ValExt::ZeroExt16),
        ("usat", IntType::I16) if width <= 15 => Some(ValExt::SignExt16),
        ("usat", IntType::I32 | IntType::U32) if width <= 31 => {
            if width <= 8 {
                Some(ValExt::ZeroExt8)
            } else if width <= 16 {
                Some(ValExt::ZeroExt16)
            } else {
                Some(ValExt::Full)
            }
        }
        _ => None,
    }
}

/// Checks if constant value `raw` (of type `to_it`) represents the exact integer `bound`.
fn const_matches_bound(raw: i64, bound: i32, to_it: IntType) -> bool {
    let b = i64::from(bound);
    match to_it {
        IntType::I8 => (raw as i8 as i64) == b,
        IntType::U8 => (raw as u8 as i64) == b,
        IntType::I16 => (raw as i16 as i64) == b,
        IntType::U16 => (raw as u16 as i64) == b,
        IntType::I32 => (raw as i32 as i64) == b,
        IntType::U32 => (raw as u32 as i64) == b,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundDir {
    /// Branch taken when `x < bound`.
    Lt(i32),
    /// Branch taken when `x > bound`.
    Gt(i32),
}

impl BoundDir {
    fn invert(self) -> Option<Self> {
        match self {
            Self::Lt(b) => b.checked_sub(1).map(Self::Gt),
            Self::Gt(b) => b.checked_add(1).map(Self::Lt),
        }
    }
}

/// Extracts `(x, BoundDir)` from a signed 32-bit comparison `BinOp` defining `cond`.
fn parse_i32_cmp(
    insts: &[IrInst],
    cond: ValueId,
    consts: &HashMap<ValueId, (i64, IntType)>,
) -> Option<(ValueId, BoundDir, usize)> {
    let (idx, inst) = insts
        .iter()
        .enumerate()
        .find(|(_, i)| i.dst() == Some(cond))?;
    let IrInst::BinOp {
        op,
        ty: IrType::Int(IntType::I32),
        lhs,
        rhs,
        ..
    } = inst
    else {
        return None;
    };
    let (x, eff_op, k) = if let Some(&(c, IntType::I32)) = consts.get(rhs) {
        (*lhs, *op, c as i32)
    } else if let Some(&(c, IntType::I32)) = consts.get(lhs) {
        let swapped = match *op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            _ => return None,
        };
        (*rhs, swapped, c as i32)
    } else {
        return None;
    };
    let dir = match eff_op {
        IrBinOp::Lt => BoundDir::Lt(k),
        IrBinOp::Le => BoundDir::Lt(k.checked_add(1)?),
        IrBinOp::Gt => BoundDir::Gt(k),
        IrBinOp::Ge => BoundDir::Gt(k.checked_sub(1)?),
        _ => return None,
    };
    Some((x, dir, idx))
}

/// Extracts `(x, cmp_int_ty, BoundDir, cmp_idx)` from a signed (`i8`/`i16`/`i32`) or
/// unsigned (`u8`/`u16`, or `u32` with non-negative `i32` bound for VRP-narrowed #793 clamps)
/// comparison defining `cond` (#653).
fn parse_int_cmp(
    insts: &[IrInst],
    cond: ValueId,
    consts: &HashMap<ValueId, (i64, IntType)>,
    allow_u32_pos: bool,
) -> Option<(ValueId, IntType, BoundDir, usize)> {
    let (idx, inst) = insts
        .iter()
        .enumerate()
        .find(|(_, i)| i.dst() == Some(cond))?;
    let IrInst::BinOp {
        op,
        ty: IrType::Int(it),
        lhs,
        rhs,
        ..
    } = *inst
    else {
        return None;
    };
    if matches!(it, IntType::U32) && !allow_u32_pos {
        return None;
    }
    let to_i32 = |c: i64| -> Option<i32> {
        match it {
            IntType::I8 => Some(i32::from(c as i8)),
            IntType::I16 => Some(i32::from(c as i16)),
            IntType::I32 => Some(c as i32),
            IntType::U8 => Some(i32::from(c as u8)),
            IntType::U16 => Some(i32::from(c as u16)),
            IntType::U32 => {
                if (0..=i64::from(i32::MAX)).contains(&c) {
                    Some(c as i32)
                } else {
                    None
                }
            }
        }
    };
    let (x, eff_op, k) = if let Some(&(c, ct)) = consts.get(&rhs)
        && (ct == it || (it == IntType::U32 && ct == IntType::I32))
    {
        (lhs, op, to_i32(c)?)
    } else if let Some(&(c, ct)) = consts.get(&lhs)
        && (ct == it || (it == IntType::U32 && ct == IntType::I32))
    {
        let swapped = match op {
            IrBinOp::Lt => IrBinOp::Gt,
            IrBinOp::Le => IrBinOp::Ge,
            IrBinOp::Gt => IrBinOp::Lt,
            IrBinOp::Ge => IrBinOp::Le,
            _ => return None,
        };
        (rhs, swapped, to_i32(c)?)
    } else {
        return None;
    };
    let dir = match eff_op {
        IrBinOp::Lt => BoundDir::Lt(k),
        IrBinOp::Le => BoundDir::Lt(k.checked_add(1)?),
        IrBinOp::Gt => BoundDir::Gt(k),
        IrBinOp::Ge => BoundDir::Gt(k.checked_sub(1)?),
        _ => return None,
    };
    Some((x, it, dir, idx))
}

#[derive(Clone, Copy)]
enum ArmKind {
    StoreConst {
        slot: SlotId,
        to_it: IntType,
        val: i64,
        join_bb: BlockId,
    },
    ReturnConst {
        to_it: IntType,
        val: i64,
    },
}

fn parse_const_arm(
    bb: &aun_ir::BasicBlock,
    consts: &HashMap<ValueId, (i64, IntType)>,
) -> Option<ArmKind> {
    let mut store: Option<(SlotId, ValueId, IntType)> = None;
    for inst in &bb.insts {
        match inst {
            IrInst::ConstInt { .. } => {}
            IrInst::StoreLocal {
                slot,
                val,
                ty: IrType::Int(to_it),
            } if store.is_none() => {
                store = Some((*slot, *val, *to_it));
            }
            _ => return None,
        }
    }
    match (store, &bb.term) {
        (Some((slot, v, to_it)), Terminator::Goto(join_bb)) => {
            let &(raw, _) = consts.get(&v)?;
            Some(ArmKind::StoreConst {
                slot,
                to_it,
                val: raw,
                join_bb: *join_bb,
            })
        }
        (None, Terminator::Return(Some(v))) => {
            let &(raw, to_it) = consts.get(v)?;
            Some(ArmKind::ReturnConst { to_it, val: raw })
        }
        _ => None,
    }
}

fn parse_else_arm_store(
    bb: &aun_ir::BasicBlock,
    x: ValueId,
    slot: SlotId,
    to_it: IntType,
    join_bb: BlockId,
) -> bool {
    if !matches!(bb.term, Terminator::Goto(j) if j == join_bb) {
        return false;
    }
    let mut cast_dst: Option<ValueId> = None;
    let mut saw_store = false;
    for inst in &bb.insts {
        match inst {
            IrInst::ConstInt { .. } => {}
            IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::I32),
                to_ty: IrType::Int(t),
            } if *val == x && *t == to_it && cast_dst.is_none() && !saw_store => {
                cast_dst = Some(*dst);
            }
            IrInst::StoreLocal {
                slot: s,
                val,
                ty: IrType::Int(t),
            } if *s == slot && *t == to_it && !saw_store => {
                let ok = if to_it == IntType::I32 {
                    *val == x || Some(*val) == cast_dst
                } else {
                    Some(*val) == cast_dst
                };
                if !ok {
                    return false;
                }
                saw_store = true;
            }
            _ => return false,
        }
    }
    saw_store
}

fn parse_else_arm_return(bb: &aun_ir::BasicBlock, x: ValueId, to_it: IntType) -> bool {
    let Terminator::Return(Some(ret_v)) = bb.term else {
        return false;
    };
    let mut cast_dst: Option<ValueId> = None;
    for inst in &bb.insts {
        match inst {
            IrInst::ConstInt { .. } => {}
            IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::I32),
                to_ty: IrType::Int(t),
            } if *val == x && *t == to_it && cast_dst.is_none() => {
                cast_dst = Some(*dst);
            }
            _ => return false,
        }
    }
    if to_it == IntType::I32 {
        ret_v == x || Some(ret_v) == cast_dst
    } else {
        Some(ret_v) == cast_dst
    }
}

fn check2_is_pure_cmp(bb: &aun_ir::BasicBlock, cond2: ValueId) -> bool {
    bb.insts.iter().all(|inst| {
        matches!(inst, IrInst::ConstInt { .. })
            || (inst.dst() == Some(cond2) && matches!(inst, IrInst::BinOp { .. }))
    })
}

fn next_fresh_val_id(func: &IrFunction) -> ValueId {
    let mut max_id = 0u32;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                max_id = max_id.max(d + 1);
            }
        }
    }
    max_id
}

fn defs_do_not_escape(func: &IrFunction, removed_bbs: &[BlockId]) -> bool {
    let mut defs: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        if removed_bbs.contains(&bb.id) {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    defs.insert(d);
                }
            }
        }
    }
    if defs.is_empty() {
        return true;
    }
    for bb in &func.blocks {
        if removed_bbs.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            let mut leaked = false;
            inst.for_each_use(|u| {
                if defs.contains(&u) {
                    leaked = true;
                }
            });
            if leaked {
                return false;
            }
        }
        if let Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) = bb.term
            && defs.contains(&cond)
        {
            return false;
        }
    }
    true
}

fn replace_val_everywhere(func: &mut IrFunction, from: ValueId, to: ValueId) {
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.for_each_use_mut(|u| {
                if *u == from {
                    *u = to;
                }
            });
        }
        match &mut bb.term {
            Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) if *cond == from => {
                *cond = to;
            }
            _ => {}
        }
    }
}

fn build_preds(func: &IrFunction) -> HashMap<BlockId, Vec<BlockId>> {
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for bb in &func.blocks {
        match bb.term {
            Terminator::Goto(t) => preds.entry(t).or_default().push(bb.id),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                preds.entry(then_bb).or_default().push(bb.id);
                if else_bb != then_bb {
                    preds.entry(else_bb).or_default().push(bb.id);
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }
    preds
}

/// Collapses 2-sided signed 32-bit saturating clamp diamonds across `program` into
/// straight-line `Select` chains (and merges single-predecessor join blocks) so ARM
/// layout, cross-block regalloc, and codegen see a single-instruction `ssat`/`usat` (#617).
pub(super) fn collapse_arm_sat_clamps(program: &mut IrProgram) {
    for func in &mut program.functions {
        collapse_arm_sat_clamps_fn(func);
    }
}

fn collapse_arm_sat_clamps_fn(func: &mut IrFunction) {
    loop {
        let preds = build_preds(func);
        let bb_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut consts: HashMap<ValueId, (i64, IntType)> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(it),
                    val,
                } = inst
                {
                    consts.insert(*dst, (*val, *it));
                }
                inst.for_each_use(|u| *val_uses.entry(u).or_default() += 1);
            }
            if let Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) = bb.term {
                *val_uses.entry(cond).or_default() += 1;
            }
        }

        struct Match {
            cond1_bb: BlockId,
            c1_idx: usize,
            x: ValueId,
            lo: i32,
            hi: i32,
            to_it: IntType,
            out_slot: Option<(SlotId, BlockId)>,
            removed_bbs: [BlockId; 4],
        }

        let mut found: Option<Match> = None;

        'search: for bb in &func.blocks {
            let Terminator::Branch {
                cond: c1,
                then_bb: t1,
                else_bb: e1,
            } = bb.term
            else {
                continue;
            };
            if t1 == e1 || val_uses.get(&c1).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some((x, dir1_raw, c1_idx)) = parse_i32_cmp(&bb.insts, c1, &consts) else {
                continue;
            };
            for (arm1_bb, check2_bb, invert1) in [(t1, e1, false), (e1, t1, true)] {
                if arm1_bb == bb.id || check2_bb == bb.id || arm1_bb == check2_bb {
                    continue;
                }
                if preds.get(&arm1_bb).map(Vec::as_slice) != Some(&[bb.id])
                    || preds.get(&check2_bb).map(Vec::as_slice) != Some(&[bb.id])
                {
                    continue;
                }
                let Some(dir1) = (if invert1 {
                    dir1_raw.invert()
                } else {
                    Some(dir1_raw)
                }) else {
                    continue;
                };
                let (Some(&a1_i), Some(&c2_i)) = (bb_idx.get(&arm1_bb), bb_idx.get(&check2_bb))
                else {
                    continue;
                };
                let Some(arm1) = parse_const_arm(&func.blocks[a1_i], &consts) else {
                    continue;
                };
                let Terminator::Branch {
                    cond: c2,
                    then_bb: t2,
                    else_bb: e2,
                } = func.blocks[c2_i].term
                else {
                    continue;
                };
                if t2 == e2
                    || val_uses.get(&c2).copied().unwrap_or(0) != 1
                    || !check2_is_pure_cmp(&func.blocks[c2_i], c2)
                {
                    continue;
                }
                let Some((x2, dir2_raw, _)) = parse_i32_cmp(&func.blocks[c2_i].insts, c2, &consts)
                else {
                    continue;
                };
                if x2 != x {
                    continue;
                }
                for (arm2_bb, else_bb, invert2) in [(t2, e2, false), (e2, t2, true)] {
                    if arm2_bb == bb.id
                        || else_bb == bb.id
                        || arm2_bb == check2_bb
                        || else_bb == check2_bb
                        || arm2_bb == arm1_bb
                        || else_bb == arm1_bb
                        || arm2_bb == else_bb
                    {
                        continue;
                    }
                    if preds.get(&arm2_bb).map(Vec::as_slice) != Some(&[check2_bb])
                        || preds.get(&else_bb).map(Vec::as_slice) != Some(&[check2_bb])
                    {
                        continue;
                    }
                    let Some(dir2) = (if invert2 {
                        dir2_raw.invert()
                    } else {
                        Some(dir2_raw)
                    }) else {
                        continue;
                    };
                    let (lo, hi, b1, b2) = match (dir1, dir2) {
                        (BoundDir::Lt(lo), BoundDir::Gt(hi)) => (lo, hi, lo, hi),
                        (BoundDir::Gt(hi), BoundDir::Lt(lo)) => (lo, hi, hi, lo),
                        _ => continue,
                    };
                    let Some((sat_mn, sat_w)) = sat_op_for_bounds(lo, hi) else {
                        continue;
                    };
                    let (Some(&a2_i), Some(&el_i)) = (bb_idx.get(&arm2_bb), bb_idx.get(&else_bb))
                    else {
                        continue;
                    };
                    let Some(arm2) = parse_const_arm(&func.blocks[a2_i], &consts) else {
                        continue;
                    };
                    let (to_it, out_slot) = match (arm1, arm2) {
                        (
                            ArmKind::StoreConst {
                                slot: s1,
                                to_it: it1,
                                val: v1,
                                join_bb: j1,
                            },
                            ArmKind::StoreConst {
                                slot: s2,
                                to_it: it2,
                                val: v2,
                                join_bb: j2,
                            },
                        ) if s1 == s2
                            && it1 == it2
                            && j1 == j2
                            && const_matches_bound(v1, b1, it1)
                            && const_matches_bound(v2, b2, it2)
                            && parse_else_arm_store(&func.blocks[el_i], x, s1, it1, j1) =>
                        {
                            (it1, Some((s1, j1)))
                        }
                        (
                            ArmKind::ReturnConst {
                                to_it: it1,
                                val: v1,
                            },
                            ArmKind::ReturnConst {
                                to_it: it2,
                                val: v2,
                            },
                        ) if it1 == it2
                            && const_matches_bound(v1, b1, it1)
                            && const_matches_bound(v2, b2, it2)
                            && parse_else_arm_return(&func.blocks[el_i], x, it1) =>
                        {
                            (it1, None)
                        }
                        _ => continue,
                    };
                    if sat_val_ext_for_target(sat_mn, sat_w, to_it).is_none() {
                        continue;
                    }
                    let removed_bbs = [arm1_bb, check2_bb, arm2_bb, else_bb];
                    if !defs_do_not_escape(func, &removed_bbs) {
                        continue;
                    }
                    found = Some(Match {
                        cond1_bb: bb.id,
                        c1_idx,
                        x,
                        lo,
                        hi,
                        to_it,
                        out_slot,
                        removed_bbs,
                    });
                    break 'search;
                }
            }
        }

        let Some(m) = found else {
            break;
        };

        let mut next_v = func.next_val.max(next_fresh_val_id(func));
        let mut fresh = || {
            let v = next_v;
            next_v += 1;
            v
        };
        let i32_ty = IrType::Int(IntType::I32);
        let to_ty = IrType::Int(m.to_it);

        let c_lo = fresh();
        let cmp_lo = fresh();
        let c_hi = fresh();
        let cmp_hi = fresh();
        let k_lo = fresh();
        let k_hi = fresh();
        let x_val = if m.to_it == IntType::I32 {
            m.x
        } else {
            fresh()
        };
        let s_hi = fresh();
        let s_lo = fresh();
        func.next_val = next_v;

        let cond1_i = bb_idx[&m.cond1_bb];
        // Drop the old `c1` comparison instruction (its sole use was the replaced branch).
        func.blocks[cond1_i].insts.remove(m.c1_idx);

        let ins = &mut func.blocks[cond1_i].insts;
        ins.push(IrInst::ConstInt {
            dst: c_lo,
            ty: i32_ty.clone(),
            val: i64::from(m.lo),
        });
        ins.push(IrInst::BinOp {
            dst: cmp_lo,
            op: IrBinOp::Lt,
            mode: ArithMode::Wrapping,
            ty: i32_ty.clone(),
            lhs: m.x,
            rhs: c_lo,
            site_id: 0,
        });
        ins.push(IrInst::ConstInt {
            dst: c_hi,
            ty: i32_ty.clone(),
            val: i64::from(m.hi),
        });
        ins.push(IrInst::BinOp {
            dst: cmp_hi,
            op: IrBinOp::Gt,
            mode: ArithMode::Wrapping,
            ty: i32_ty.clone(),
            lhs: m.x,
            rhs: c_hi,
            site_id: 0,
        });
        ins.push(IrInst::ConstInt {
            dst: k_lo,
            ty: to_ty.clone(),
            val: i64::from(m.lo),
        });
        ins.push(IrInst::ConstInt {
            dst: k_hi,
            ty: to_ty.clone(),
            val: i64::from(m.hi),
        });
        if m.to_it != IntType::I32 {
            ins.push(IrInst::Cast {
                dst: x_val,
                val: m.x,
                from_ty: i32_ty,
                to_ty: to_ty.clone(),
            });
        }
        ins.push(IrInst::Select {
            dst: s_hi,
            ty: to_ty.clone(),
            cond: cmp_hi,
            true_val: k_hi,
            false_val: x_val,
        });
        ins.push(IrInst::Select {
            dst: s_lo,
            ty: to_ty.clone(),
            cond: cmp_lo,
            true_val: k_lo,
            false_val: s_hi,
        });

        match m.out_slot {
            Some((slot, join_bb)) => {
                ins.push(IrInst::StoreLocal {
                    slot,
                    val: s_lo,
                    ty: to_ty,
                });
                func.blocks[cond1_i].term = Terminator::Goto(join_bb);
            }
            None => {
                func.blocks[cond1_i].term = Terminator::Return(Some(s_lo));
            }
        }

        // Remove the 4 dead diamond blocks.
        func.blocks.retain(|b| !m.removed_bbs.contains(&b.id));

        // If `join_bb` now has `cond1_bb` as its sole predecessor (and is not entry),
        // merge `join_bb` into `cond1_bb` and forward any single-use `__clamp_tmp` slot!
        if let Some((slot, join_bb)) = m.out_slot
            && join_bb != m.cond1_bb
            && func.blocks.first().is_some_and(|e| e.id != join_bb)
        {
            let new_preds = build_preds(func);
            if new_preds.get(&join_bb).map(Vec::as_slice) == Some(&[m.cond1_bb])
                && let Some(ji) = func.blocks.iter().position(|b| b.id == join_bb)
                && !func.blocks[ji]
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::Phi { .. }))
            {
                let join_blk = func.blocks.remove(ji);
                if let Some(ci) = func.blocks.iter().position(|b| b.id == m.cond1_bb) {
                    let store_pos = func.blocks[ci].insts.len() - 1;
                    func.blocks[ci].insts.extend(join_blk.insts);
                    func.blocks[ci].term = join_blk.term;
                    // Check if `slot` is an unescaped temporary whose only store is `store_pos`
                    // and whose only load is right after at `store_pos + 1`.
                    let mut n_stores = 0usize;
                    let mut n_loads = 0usize;
                    let mut escaped = false;
                    for b in &func.blocks {
                        for inst in &b.insts {
                            match inst {
                                IrInst::StoreLocal { slot: s, .. } if *s == slot => n_stores += 1,
                                IrInst::LoadLocal { slot: s, .. } if *s == slot => n_loads += 1,
                                IrInst::AddrLocal { slot: s, .. } if *s == slot => escaped = true,
                                _ => {}
                            }
                        }
                    }
                    if !escaped
                        && n_stores == 1
                        && n_loads == 1
                        && let Some(&IrInst::LoadLocal {
                            dst: loaded,
                            slot: ls,
                            ..
                        }) = func.blocks[ci].insts.get(store_pos + 1)
                        && ls == slot
                    {
                        func.blocks[ci].insts.remove(store_pos + 1);
                        func.blocks[ci].insts.remove(store_pos);
                        replace_val_everywhere(func, loaded, s_lo);
                    }
                }
            }
        }
    }
}

impl<'a> Codegen<'a> {
    /// Detects straight-line `Select` saturating clamp chains within `insts` and marks their
    /// helper instructions in `skip` so `emit_sat_clamp` emits a single `ssat`/`usat` (#617).
    pub(super) fn detect_sat_clamps(
        &mut self,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
    ) -> (HashSet<usize>, HashMap<usize, SatClampEmit>) {
        let mut skip: HashSet<usize> = HashSet::new();
        let mut emit: HashMap<usize, SatClampEmit> = HashMap::new();
        let mut def_idx: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_idx.insert(d, ii);
            }
        }
        let mut const_i64: HashMap<ValueId, (i64, IntType)> = HashMap::new();
        for inst in insts {
            if let IrInst::ConstInt {
                dst,
                ty: IrType::Int(it),
                val,
            } = inst
            {
                const_i64.insert(*dst, (*val, *it));
            }
        }

        for (ii, inst) in insts.iter().enumerate() {
            let IrInst::Select {
                dst: s_out,
                ty: IrType::Int(to_it),
                cond: cond_outer,
                true_val: tv_outer,
                false_val: fv_outer,
            } = *inst
            else {
                continue;
            };
            // Outer select: `if cond_outer { k_outer } else { s_inner }` (or swapped).
            let outer_parts = if let Some(&(kv, _)) = const_i64.get(&tv_outer) {
                Some((kv, fv_outer, false))
            } else if let Some(&(kv, _)) = const_i64.get(&fv_outer) {
                Some((kv, tv_outer, true))
            } else {
                None
            };
            let Some((k_outer_raw, s_inner_v, outer_inv)) = outer_parts else {
                continue;
            };
            if total_uses.get(&cond_outer).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some((x_outer, src_it, dir_o_raw, cmp_o_i)) =
                parse_int_cmp(insts, cond_outer, &const_i64, false)
            else {
                continue;
            };
            let Some(dir_o) = (if outer_inv {
                dir_o_raw.invert()
            } else {
                Some(dir_o_raw)
            }) else {
                continue;
            };

            // Case 1 (#653): 1-sided unsigned upper clamp on `u8`/`u16` (`value as| u8 in 0..=63`
            // or `0..=127` -> single-cycle `usat rD, #width, rS`). Safe because zero-extended
            // `u8`/`u16` inputs are non-negative in signed 32-bit.
            if matches!(src_it, IntType::U8 | IntType::U16)
                && let BoundDir::Gt(hi_b) = dir_o
            {
                let hi_opt = if const_matches_bound(k_outer_raw, hi_b, to_it) {
                    Some(hi_b)
                } else if let Some(hi_p1) = hi_b.checked_add(1)
                    && const_matches_bound(k_outer_raw, hi_p1, to_it)
                {
                    Some(hi_p1)
                } else {
                    None
                };
                if let Some(hi) = hi_opt
                    && hi >= 1
                    && let Some((mn, width)) = sat_op_for_bounds(0, hi)
                    && let Some(val_ext) = sat_val_ext_for_target(mn, width, to_it)
                {
                    let mut cast_skip: Option<usize> = None;
                    let base_ok = if to_it == src_it && s_inner_v == x_outer {
                        true
                    } else if let Some(&ci) = def_idx.get(&s_inner_v)
                        && total_uses.get(&s_inner_v).copied().unwrap_or(0) == 1
                        && let IrInst::Cast {
                            val,
                            from_ty: IrType::Int(ft),
                            to_ty: IrType::Int(ct),
                            ..
                        } = insts[ci]
                        && val == x_outer
                        && ft == src_it
                        && ct == to_it
                    {
                        cast_skip = Some(ci);
                        true
                    } else {
                        false
                    };
                    if base_ok {
                        skip.insert(cmp_o_i);
                        if let Some(ci) = cast_skip {
                            skip.insert(ci);
                        }
                        if let Some(rem) = self.reg.local_rem.get_mut(&x_outer) {
                            *rem = rem.saturating_sub(1);
                        }
                        emit.insert(
                            ii,
                            SatClampEmit {
                                src: x_outer,
                                src_sz: src_it.byte_size(),
                                src_signed: false,
                                dst: s_out,
                                dst_sz: to_it.byte_size(),
                                mn,
                                width,
                                val_ext,
                            },
                        );
                        continue;
                    }
                }
            }

            // Case 2 (#617 / #653): 2-sided signed clamp on `i8`/`i16`/`i32` (`ssat`/`usat`).
            if !matches!(src_it, IntType::I8 | IntType::I16 | IntType::I32) {
                continue;
            }
            if total_uses.get(&s_inner_v).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(&s_inner_i) = def_idx.get(&s_inner_v) else {
                continue;
            };
            let IrInst::Select {
                ty: IrType::Int(inner_it),
                cond: cond_inner,
                true_val: tv_inner,
                false_val: fv_inner,
                ..
            } = insts[s_inner_i]
            else {
                continue;
            };
            if inner_it != to_it || total_uses.get(&cond_inner).copied().unwrap_or(0) != 1 {
                continue;
            }
            let inner_parts = if let Some(&(kv, _)) = const_i64.get(&tv_inner) {
                Some((kv, fv_inner, false))
            } else if let Some(&(kv, _)) = const_i64.get(&fv_inner) {
                Some((kv, tv_inner, true))
            } else {
                None
            };
            let Some((k_inner_raw, base_v, inner_inv)) = inner_parts else {
                continue;
            };
            let Some((x_inner, src_it_i, dir_i_raw, cmp_i_i)) =
                parse_int_cmp(insts, cond_inner, &const_i64, src_it == IntType::I32)
            else {
                continue;
            };
            let Some(dir_i) = (if inner_inv {
                dir_i_raw.invert()
            } else {
                Some(dir_i_raw)
            }) else {
                continue;
            };
            let types_ok = src_it == src_it_i
                || (src_it == IntType::I32
                    && src_it_i == IntType::U32
                    && matches!(dir_o, BoundDir::Lt(lo) if lo >= 0)
                    && matches!(dir_i, BoundDir::Gt(hi) if hi >= 0));
            if x_outer != x_inner || !types_ok {
                continue;
            }
            let (k_lo, lo_b, k_hi, hi_b) = match (dir_o, dir_i) {
                (BoundDir::Lt(lo_b), BoundDir::Gt(hi_b)) => (k_outer_raw, lo_b, k_inner_raw, hi_b),
                (BoundDir::Gt(hi_b), BoundDir::Lt(lo_b)) => (k_inner_raw, lo_b, k_outer_raw, hi_b),
                _ => continue,
            };
            let Some(lo) = (if const_matches_bound(k_lo, lo_b, to_it) {
                Some(lo_b)
            } else if let Some(lo_m1) = lo_b.checked_sub(1)
                && const_matches_bound(k_lo, lo_m1, to_it)
            {
                Some(lo_m1)
            } else {
                None
            }) else {
                continue;
            };
            let Some(hi) = (if const_matches_bound(k_hi, hi_b, to_it) {
                Some(hi_b)
            } else if let Some(hi_p1) = hi_b.checked_add(1)
                && const_matches_bound(k_hi, hi_p1, to_it)
            {
                Some(hi_p1)
            } else {
                None
            }) else {
                continue;
            };
            let Some((mn, width)) = sat_op_for_bounds(lo, hi) else {
                continue;
            };
            let Some(val_ext) = sat_val_ext_for_target(mn, width, to_it) else {
                continue;
            };

            // Verify `base_v` is either `x_outer` directly (`to_it == src_it`) or a single-use
            // `Cast(x_outer, src_it -> to_it)` in this block.
            let mut cast_skip: Option<usize> = None;
            let base_ok = if to_it == src_it && base_v == x_outer {
                true
            } else if let Some(&ci) = def_idx.get(&base_v)
                && total_uses.get(&base_v).copied().unwrap_or(0) == 1
                && let IrInst::Cast {
                    val,
                    from_ty: IrType::Int(ft),
                    to_ty: IrType::Int(ct),
                    ..
                } = insts[ci]
                && val == x_outer
                && ft == src_it
                && ct == to_it
            {
                cast_skip = Some(ci);
                true
            } else {
                false
            };
            if !base_ok {
                continue;
            }

            // Skip helper comparisons/cast/inner select; emit `ssat`/`usat` at `ii`.
            skip.insert(cmp_o_i);
            skip.insert(cmp_i_i);
            skip.insert(s_inner_i);
            if let Some(ci) = cast_skip {
                skip.insert(ci);
            }
            // Account for the 2 skipped uses of `x_outer` (cmp_o + cmp_i; base_v is replaced by
            // the single `read_val_reg` in `emit_sat_clamp`).
            if let Some(rem) = self.reg.local_rem.get_mut(&x_outer) {
                *rem = rem.saturating_sub(2);
            }
            emit.insert(
                ii,
                SatClampEmit {
                    src: x_outer,
                    src_sz: src_it.byte_size(),
                    src_signed: true,
                    dst: s_out,
                    dst_sz: to_it.byte_size(),
                    mn,
                    width,
                    val_ext,
                },
            );
        }
        (skip, emit)
    }

    pub(super) fn emit_sat_clamp(&mut self, fid: u32, sc: SatClampEmit) {
        let xr = self.read_val_reg("r0", fid, sc.src, sc.src_sz, sc.src_signed);
        let dst_t = self.alloc_dst_reg(sc.dst, sc.dst_sz, "r0");
        let dr = dst_t.reg;
        let _ = writeln!(self.asm, "    {} {dr}, #{}, {xr}", sc.mn, sc.width);
        self.commit_dst_reg(dst_t, fid, sc.dst, sc.dst_sz, sc.val_ext);
    }
}
