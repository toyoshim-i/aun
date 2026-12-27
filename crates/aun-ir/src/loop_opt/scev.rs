//! Width-parameterized Scalar Evolution (SCEV) and canonical loop / induction-variable
//! analysis shared across `aun-ir::loop_opt` (`u8`/`i8`/`u16`/`i16`/`u32`/`i32`, both
//! SSA `Phi` and post-destruction `LocalSlot` forms).

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::cfg::Cfg;
use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, SlotId,
    Terminator, ValueId,
};

/// A canonical single-latch natural loop grouped by header block.
#[derive(Debug, Clone)]
pub struct SingleLatchLoop {
    pub header: BlockId,
    pub latch: BlockId,
    /// Unique outside predecessor entering `header`, if one exists.
    pub preheader: Option<BlockId>,
    pub body: BTreeSet<BlockId>,
}

/// Returns `true` if `val` fits cleanly within the exact representable range of `it`.
pub fn fits_int(val: i64, it: IntType) -> bool {
    let bits = it.bit_width() as u32;
    if it.is_signed() {
        let min = -(1i128 << (bits - 1));
        let max = (1i128 << (bits - 1)) - 1;
        (min..=max).contains(&(val as i128))
    } else {
        let max = (1i128 << bits) - 1;
        (0..=max).contains(&(val as i128))
    }
}

/// Groups natural loops by header and returns all non-entry loops sorted innermost-first
/// `(body.len(), header)`.
pub fn collect_loops_by_header(cfg: &Cfg) -> Vec<(BlockId, Vec<BlockId>, BTreeSet<BlockId>)> {
    let Some(entry_id) = cfg.entry_block() else {
        return Vec::new();
    };
    let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
    for lp in cfg.natural_loops() {
        let entry = by_header
            .entry(lp.header)
            .or_insert_with(|| (Vec::new(), BTreeSet::new()));
        entry.0.push(lp.latch);
        entry.1.extend(&lp.body);
    }
    let mut loops: Vec<(BlockId, Vec<BlockId>, BTreeSet<BlockId>)> = by_header
        .into_iter()
        .filter(|(h, _)| *h != entry_id)
        .map(|(h, (latches, body))| (h, latches, body))
        .collect();
    loops.sort_by_key(|(h, _, body)| (body.len(), *h));
    loops
}

/// Returns all non-entry natural loops with a unique latch, sorted innermost-first
/// `(body.len(), header)`.
pub fn collect_single_latch_loops(cfg: &Cfg) -> Vec<SingleLatchLoop> {
    collect_loops_by_header(cfg)
        .into_iter()
        .filter_map(|(header, latches, body)| {
            if latches.len() != 1 {
                return None;
            }
            let outside_preds: Vec<BlockId> = cfg
                .preds(header)
                .iter()
                .copied()
                .filter(|p| !body.contains(p))
                .collect();
            let preheader = (outside_preds.len() == 1).then_some(outside_preds[0]);
            Some(SingleLatchLoop {
                header,
                latch: latches[0],
                preheader,
                body,
            })
        })
        .collect()
}

/// Returns the innermost unprocessed single-latch loop in `cfg`, if any.
pub fn next_unprocessed_single_latch_loop(
    cfg: &Cfg,
    processed: &HashSet<BlockId>,
) -> Option<SingleLatchLoop> {
    collect_single_latch_loops(cfg)
        .into_iter()
        .find(|lp| !processed.contains(&lp.header))
}

/// Precomputed per-function SSA/constant/use/block-index facts shared across loop passes.
pub struct FnLoopFacts {
    pub bb_idx: HashMap<BlockId, usize>,
    pub consts: HashMap<ValueId, i64>,
    pub def_bb: HashMap<ValueId, BlockId>,
    pub val_uses: HashMap<ValueId, usize>,
}

impl FnLoopFacts {
    /// Scans `func` once in $O(I)$ to index blocks, integer constants, def blocks, and uses.
    pub fn collect(func: &IrFunction) -> Self {
        let mut bb_idx = HashMap::with_capacity(func.blocks.len());
        let mut consts = HashMap::new();
        let mut def_bb = HashMap::new();
        let mut val_uses = HashMap::new();
        for (i, bb) in func.blocks.iter().enumerate() {
            bb_idx.insert(bb.id, i);
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_bb.insert(d, bb.id);
                }
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
            }
            bb.term
                .for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
        }
        Self {
            bb_idx,
            consts,
            def_bb,
            val_uses,
        }
    }

    /// Collects all `LocalSlot`s written by `StoreLocal` anywhere inside `body`.
    pub fn body_slot_stores(&self, func: &IrFunction, body: &BTreeSet<BlockId>) -> HashSet<SlotId> {
        let mut stores = HashSet::new();
        for &bid in body {
            if let Some(&bi) = self.bb_idx.get(&bid) {
                for inst in &func.blocks[bi].insts {
                    if let IrInst::StoreLocal { slot, .. } = inst {
                        stores.insert(*slot);
                    }
                }
            }
        }
        stores
    }
}

/// Returns `true` if any value in `defs` is read by an instruction or terminator outside `block_id`.
pub fn defs_used_outside_block(
    func: &IrFunction,
    block_id: BlockId,
    defs: &HashSet<ValueId>,
) -> bool {
    if defs.is_empty() {
        return false;
    }
    func.blocks.iter().any(|bb| {
        if bb.id == block_id {
            return false;
        }
        let mut hit = false;
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if defs.contains(&v) {
                    hit = true;
                }
            });
            if hit {
                return true;
            }
        }
        bb.term.for_each_use(|v| {
            if defs.contains(&v) {
                hit = true;
            }
        });
        hit
    })
}

/// Matches a constant upper-bound exit comparison (`lhs < C`, `lhs <= C`, or negated `>=`/`>`)
/// feeding `cond` in `insts`, returning `(lhs_val, exclusive_bound)`.
pub fn match_const_excl_bound(
    insts: &[IrInst],
    cond: ValueId,
    then_in: bool,
    consts: &HashMap<ValueId, i64>,
) -> Option<(ValueId, i64)> {
    insts.iter().find_map(|inst| {
        let IrInst::BinOp {
            dst, op, lhs, rhs, ..
        } = inst
        else {
            return None;
        };
        if *dst != cond {
            return None;
        }
        let bound_c = *consts.get(rhs)?;
        match (op, then_in) {
            (IrBinOp::Lt, true) | (IrBinOp::Ge, false) => Some((*lhs, bound_c)),
            (IrBinOp::Le, true) | (IrBinOp::Gt, false) => Some((*lhs, bound_c.checked_add(1)?)),
            _ => None,
        }
    })
}

/// Result of [`trace_affine_step_chain`]: `(net_step, arith_mode, visited_inst_locs)`.
pub type AffineStepChain = (i64, ArithMode, Vec<(usize, ValueId)>);

/// Traces a 1..=16 step constant `Add`/`Sub` chain inside `body` (in blocks dominating `latch`,
/// skipping any blocks in `excluded_blocks`) from `start_val` to `end_val`, returning
/// `(net_step, arith_mode, visited_inst_locs)`.
#[allow(clippy::too_many_arguments)]
pub fn trace_affine_step_chain(
    blocks: &[BasicBlock],
    cfg: &Cfg,
    body: &BTreeSet<BlockId>,
    latch: BlockId,
    bb_idx: &HashMap<BlockId, usize>,
    consts: &HashMap<ValueId, i64>,
    start_val: ValueId,
    end_val: ValueId,
    excluded_blocks: Option<&HashSet<BlockId>>,
    require_wrapping: bool,
    is_release: bool,
) -> Option<AffineStepChain> {
    let mut cur = end_val;
    let mut total: i64 = 0;
    let mut mode_out = ArithMode::Wrapping;
    let mut chain: Vec<(usize, ValueId)> = Vec::new();
    for _ in 0..16 {
        if cur == start_val {
            return (!chain.is_empty()).then_some((total, mode_out, chain));
        }
        let step = body.iter().find_map(|&b_id| {
            let bi = *bb_idx.get(&b_id)?;
            if excluded_blocks.is_some_and(|ex| ex.contains(&b_id)) || !cfg.dominates(b_id, latch) {
                return None;
            }
            blocks[bi].insts.iter().find_map(|inst| {
                let IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    lhs,
                    rhs,
                    ..
                } = inst
                else {
                    return None;
                };
                if *dst != cur || !matches!(op, IrBinOp::Add | IrBinOp::Sub) {
                    return None;
                }
                if require_wrapping && *mode != ArithMode::Wrapping && !is_release {
                    return None;
                }
                let (prev, delta) = if let Some(&c) = consts.get(rhs) {
                    (
                        *lhs,
                        if *op == IrBinOp::Add {
                            c
                        } else {
                            c.checked_neg()?
                        },
                    )
                } else if *op == IrBinOp::Add
                    && let Some(&c) = consts.get(lhs)
                {
                    (*rhs, c)
                } else {
                    return None;
                };
                Some((bi, *dst, prev, delta, *mode))
            })
        })?;
        let (bi, dst, prev, delta, mode) = step;
        if chain.iter().any(|&(_, d)| d == dst) {
            return None;
        }
        total = total.checked_add(delta)?;
        if mode != ArithMode::Wrapping {
            mode_out = mode;
        }
        chain.push((bi, dst));
        cur = prev;
    }
    None
}

/// Backing storage of a canonical induction variable (SSA `Phi` or post-destruction `LocalSlot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IvStorage {
    Phi(ValueId),
    Slot(SlotId),
}

/// Initial value entering a loop header for a [`ScevAddRec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScevStart {
    Const(i64),
    Value(ValueId),
    Unknown,
}

/// Width-parameterized affine recurrence `{start, +, step}` over an integer type `ty`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScevAddRec {
    pub storage: IvStorage,
    pub ty: IntType,
    pub start: ScevStart,
    pub step: i64,
    pub backedge_val: ValueId,
}

/// Normalized top-tested header exit comparison for a single-latch loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopTestedGuard {
    pub cond: ValueId,
    /// Normalized comparison that holds while the loop *continues* (`Lt`, `Le`, `Gt`, `Ge`, `Ne`).
    pub continue_op: IrBinOp,
    pub ty: IntType,
    pub iv_val: ValueId,
    pub bound_val: ValueId,
    pub body_entry: BlockId,
    pub exit_bb: BlockId,
    pub inverted: bool,
}

fn invert_cmp_op(op: IrBinOp) -> Option<IrBinOp> {
    match op {
        IrBinOp::Lt => Some(IrBinOp::Ge),
        IrBinOp::Le => Some(IrBinOp::Gt),
        IrBinOp::Gt => Some(IrBinOp::Le),
        IrBinOp::Ge => Some(IrBinOp::Lt),
        IrBinOp::Eq => Some(IrBinOp::Ne),
        IrBinOp::Ne => Some(IrBinOp::Eq),
        _ => None,
    }
}

/// Matches a normalized top-tested header exit comparison (`Branch` at `lp.header` entering
/// `lp.body` on one arm and exiting on the other) for any integer width (`u8`..`i32`).
pub fn match_top_tested_guard(
    func: &IrFunction,
    lp: &SingleLatchLoop,
    bb_idx: &HashMap<BlockId, usize>,
) -> Option<TopTestedGuard> {
    let h_bi = *bb_idx.get(&lp.header)?;
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = func.blocks[h_bi].term
    else {
        return None;
    };
    let then_in = lp.body.contains(&then_bb);
    let else_in = lp.body.contains(&else_bb);
    if then_in == else_in {
        return None;
    }
    let (body_entry, exit_bb, inverted) = if then_in {
        (then_bb, else_bb, false)
    } else {
        (else_bb, then_bb, true)
    };
    func.blocks[h_bi].insts.iter().find_map(|inst| {
        let IrInst::BinOp {
            dst,
            op,
            ty: IrType::Int(it),
            lhs,
            rhs,
            ..
        } = inst
        else {
            return None;
        };
        if *dst != cond {
            return None;
        }
        let continue_op = if inverted { invert_cmp_op(*op)? } else { *op };
        if !matches!(
            continue_op,
            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge | IrBinOp::Ne
        ) {
            return None;
        }
        Some(TopTestedGuard {
            cond,
            continue_op,
            ty: *it,
            iv_val: *lhs,
            bound_val: *rhs,
            body_entry,
            exit_bb,
            inverted,
        })
    })
}

/// Analyzes an SSA header `Phi` (`phi_dst`) as a width-parameterized affine recurrence
/// `{start, +, step}` across any integer width (`u8`..`i32`).
pub fn analyze_phi_add_rec(
    func: &IrFunction,
    cfg: &Cfg,
    lp: &SingleLatchLoop,
    phi_dst: ValueId,
    facts: &FnLoopFacts,
    is_release: bool,
) -> Option<ScevAddRec> {
    let preheader = lp.preheader?;
    let h_bi = *facts.bb_idx.get(&lp.header)?;
    let (ty, init_v, next_v) = func.blocks[h_bi].insts.iter().find_map(|inst| {
        let IrInst::Phi {
            dst,
            ty: IrType::Int(it),
            incoming,
        } = inst
        else {
            return None;
        };
        if *dst != phi_dst || incoming.len() != 2 {
            return None;
        }
        let init_v = incoming.iter().find(|(p, _)| *p == preheader)?.1;
        let next_v = incoming.iter().find(|(p, _)| *p == lp.latch)?.1;
        Some((*it, init_v, next_v))
    })?;
    let (step, _, _) = trace_affine_step_chain(
        &func.blocks,
        cfg,
        &lp.body,
        lp.latch,
        &facts.bb_idx,
        &facts.consts,
        phi_dst,
        next_v,
        None,
        false,
        is_release,
    )?;
    let start = match facts.consts.get(&init_v).copied() {
        Some(c) if fits_int(c, ty) => ScevStart::Const(c),
        _ => ScevStart::Value(init_v),
    };
    Some(ScevAddRec {
        storage: IvStorage::Phi(phi_dst),
        ty,
        start,
        step,
        backedge_val: next_v,
    })
}

/// Analyzes a post-destruction `LocalSlot` induction variable as a width-parameterized affine
/// recurrence `{start, +, step}` across any integer width (`u8`..`i32`).
pub fn analyze_slot_add_rec(
    func: &IrFunction,
    cfg: &Cfg,
    lp: &SingleLatchLoop,
    slot: SlotId,
    facts: &FnLoopFacts,
    is_release: bool,
) -> Option<ScevAddRec> {
    let preheader = lp.preheader?;
    let h_bi = *facts.bb_idx.get(&lp.header)?;
    let escaped = func.escaped_locals();
    if (slot as usize) < escaped.len() && escaped[slot as usize] {
        return None;
    }
    let ty = func.locals.iter().find_map(|l| {
        if l.id == slot
            && let IrType::Int(it) = l.ty
        {
            Some(it)
        } else {
            None
        }
    })?;

    // Find the unique in-body store to `slot` dominating `lp.latch`.
    let mut stores: Vec<(BlockId, ValueId)> = Vec::new();
    for &bid in &lp.body {
        let Some(&bi) = facts.bb_idx.get(&bid) else {
            continue;
        };
        for inst in &func.blocks[bi].insts {
            if let IrInst::StoreLocal { slot: s, val, .. } = inst
                && *s == slot
            {
                stores.push((bid, *val));
            }
        }
    }
    if stores.len() != 1 {
        return None;
    }
    let (store_bb, next_v) = stores[0];
    if !cfg.dominates(store_bb, lp.latch) {
        return None;
    }

    // Match the step from either a `LoadLocal(slot)` in `store_bb` or in `lp.header`.
    let store_bi = *facts.bb_idx.get(&store_bb)?;
    let candidate_loads: Vec<ValueId> = func.blocks[store_bi]
        .insts
        .iter()
        .chain(func.blocks[h_bi].insts.iter())
        .filter_map(|inst| match inst {
            IrInst::LoadLocal { dst, slot: s, .. } if *s == slot => Some(*dst),
            _ => None,
        })
        .collect();
    let step = candidate_loads.into_iter().find_map(|load_v| {
        trace_affine_step_chain(
            &func.blocks,
            cfg,
            &lp.body,
            lp.latch,
            &facts.bb_idx,
            &facts.consts,
            load_v,
            next_v,
            None,
            false,
            is_release,
        )
        .map(|(s, _, _)| s)
    })?;

    let start = match super::iv_reduce::find_loop_iv_init(func, cfg, preheader, slot, &facts.consts)
    {
        Some(c) if fits_int(c, ty) => ScevStart::Const(c),
        _ => ScevStart::Unknown,
    };
    Some(ScevAddRec {
        storage: IvStorage::Slot(slot),
        ty,
        start,
        step,
        backedge_val: next_v,
    })
}

/// Computes the exact non-wrapping constant trip count for an affine recurrence `iv` tested by
/// `iv <continue_op> bound` at loop entry. Returns `None` if `start` is non-constant, `step == 0`,
/// or the recurrence could wrap around `iv.ty`'s range.
pub fn constant_trip_count(iv: &ScevAddRec, continue_op: IrBinOp, bound: i64) -> Option<u64> {
    let ScevStart::Const(start) = iv.start else {
        return None;
    };
    if iv.step == 0 || !fits_int(start, iv.ty) || !fits_int(bound, iv.ty) {
        return None;
    }
    let s = i128::from(start);
    let b = i128::from(bound);
    let step = i128::from(iv.step);

    let trips = match continue_op {
        IrBinOp::Lt if step > 0 => {
            if s >= b {
                0
            } else {
                (b - s + step - 1) / step
            }
        }
        IrBinOp::Le if step > 0 => {
            if s > b {
                0
            } else {
                (b - s) / step + 1
            }
        }
        IrBinOp::Gt if step < 0 => {
            let dec = -step;
            if s <= b { 0 } else { (s - b + dec - 1) / dec }
        }
        IrBinOp::Ge if step < 0 => {
            let dec = -step;
            if s < b { 0 } else { (s - b) / dec + 1 }
        }
        IrBinOp::Ne => {
            let diff = b - s;
            if diff == 0 {
                0
            } else if (diff > 0 && step > 0) || (diff < 0 && step < 0) {
                if diff % step != 0 {
                    return None;
                }
                diff / step
            } else {
                return None;
            }
        }
        _ => return None,
    };

    // Ensure the exit value `start + step * trips` does not overflow `iv.ty`.
    let exit_val = s.checked_add(step.checked_mul(trips)?)?;
    let exit_i64 = i64::try_from(exit_val).ok()?;
    if !fits_int(exit_i64, iv.ty) {
        return None;
    }
    u64::try_from(trips).ok()
}

/// Computes the exact closed-form exit value `start + step * trip_count` when it fits cleanly
/// inside `iv.ty` without wrapping.
pub fn compute_exit_value(iv: &ScevAddRec, trip_count: u64) -> Option<i64> {
    let ScevStart::Const(start) = iv.start else {
        return None;
    };
    let end =
        i128::from(start).checked_add(i128::from(iv.step).checked_mul(i128::from(trip_count))?)?;
    let end_i64 = i64::try_from(end).ok()?;
    fits_int(end_i64, iv.ty).then_some(end_i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArithMode, BasicBlock, LocalSlot};

    fn make_counted_phi_loop(
        it: IntType,
        start: i64,
        step: i64,
        bound: i64,
        op: IrBinOp,
    ) -> IrFunction {
        let ty = IrType::Int(it);
        IrFunction {
            id: 0,
            name: "phi_loop".into(),
            ret_ty: ty.clone(),
            next_val: 7,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: ty.clone(),
                            val: start,
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: ty.clone(),
                            val: bound,
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: ty.clone(),
                            val: step.abs(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 3,
                            ty: ty.clone(),
                            incoming: vec![(0, 0), (2, 5)],
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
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
                    insts: vec![IrInst::BinOp {
                        dst: 5,
                        op: if step >= 0 {
                            IrBinOp::Add
                        } else {
                            IrBinOp::Sub
                        },
                        mode: ArithMode::Wrapping,
                        ty,
                        lhs: 3,
                        rhs: 2,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(3)),
                },
            ],
            ..IrFunction::default()
        }
    }

    fn make_counted_slot_loop(
        it: IntType,
        start: i64,
        step: i64,
        bound: i64,
        op: IrBinOp,
    ) -> IrFunction {
        let ty = IrType::Int(it);
        IrFunction {
            id: 0,
            name: "slot_loop".into(),
            ret_ty: ty.clone(),
            locals: vec![LocalSlot::new(0, "i".into(), ty.clone(), true)],
            next_val: 8,
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: ty.clone(),
                            val: start,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 0,
                            ty: ty.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: ty.clone(),
                            val: bound,
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: ty.clone(),
                            val: step.abs(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 3,
                            slot: 0,
                            ty: ty.clone(),
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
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
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 0,
                            ty: ty.clone(),
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: if step >= 0 {
                                IrBinOp::Add
                            } else {
                                IrBinOp::Sub
                            },
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: 5,
                            rhs: 2,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 6,
                            ty: ty.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 7,
                        slot: 0,
                        ty,
                    }],
                    term: Terminator::Return(Some(7)),
                },
            ],
            ..IrFunction::default()
        }
    }

    #[test]
    fn scev_analyzes_phi_and_slot_ivs_across_all_integer_widths() {
        let cases = [
            (IntType::U8, 0, 1, 10, IrBinOp::Lt, Some(10), Some(10)),
            (IntType::U8, 10, -1, 0, IrBinOp::Ne, Some(10), Some(0)),
            (IntType::I8, -10, 2, 10, IrBinOp::Lt, Some(10), Some(10)),
            (IntType::U16, 4, 2, 100, IrBinOp::Lt, Some(48), Some(100)),
            (IntType::U32, 0, 2, 64, IrBinOp::Lt, Some(32), Some(64)),
            (IntType::I32, 100, -5, 0, IrBinOp::Gt, Some(20), Some(0)),
            // Wrapping u8 `0..=255` with step +1 would exit at 256 (overflows u8) -> rejected!
            (IntType::U8, 0, 1, 255, IrBinOp::Le, None, None),
        ];

        for (it, start, step, bound, op, exp_trips, exp_exit) in cases {
            for func in [
                make_counted_phi_loop(it, start, step, bound, op),
                make_counted_slot_loop(it, start, step, bound, op),
            ] {
                let cfg = Cfg::build(&func);
                let loops = collect_single_latch_loops(&cfg);
                assert_eq!(loops.len(), 1);
                let lp = &loops[0];
                let facts = FnLoopFacts::collect(&func);
                let guard = match_top_tested_guard(&func, lp, &facts.bb_idx).expect("guard");
                assert_eq!(guard.ty, it);
                let iv = if func.name == "phi_loop" {
                    analyze_phi_add_rec(&func, &cfg, lp, guard.iv_val, &facts, true)
                        .expect("phi iv")
                } else {
                    analyze_slot_add_rec(&func, &cfg, lp, 0, &facts, true).expect("slot iv")
                };
                assert_eq!(iv.ty, it);
                assert_eq!(iv.step, step);
                assert_eq!(iv.start, ScevStart::Const(start));
                let trips = constant_trip_count(&iv, guard.continue_op, bound);
                assert_eq!(
                    trips,
                    exp_trips,
                    "case {:?} fn {}",
                    (it, start, step, bound, op),
                    func.name
                );
                if let Some(t) = trips {
                    assert_eq!(compute_exit_value(&iv, t), exp_exit);
                }
            }
        }
    }
}
