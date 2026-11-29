//! Value Range Propagation (VRP) over SSA `aun-ir`.
//!
//! Computes conservative `[lo, hi]` integer intervals per SSA value in RPO,
//! refines intervals along single-predecessor conditional branch edges in a
//! top-down dominator-tree walk, and applies size-neutral/reducing rewrites:
//! - folds comparisons whose truth value is determined by operand intervals,
//! - eliminates redundant bitmasks (`x & (2^k - 1)`) and remainders (`x % k`),
//! - narrows `Checked` / `Saturating` arithmetic to `Wrapping` when no overflow
//!   can occur within the operand intervals,
//! - folds `Cast(..., Bool)` when the input is known zero or strictly non-zero.

use crate::cfg::Cfg;
use crate::opt::apply_val_remap;
use crate::{
    ArithMode, BlockId, IrBinOp, IrFunction, IrInst, IrType, IrUnOp, Terminator, ValueId,
};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Interval {
    lo: i64,
    hi: i64,
}

impl Interval {
    fn const_val(v: i64) -> Self {
        Self { lo: v, hi: v }
    }

    fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        (lo <= hi).then_some(Self { lo, hi })
    }
}

fn type_bounds(ty: &IrType) -> Option<Interval> {
    match ty {
        IrType::Int(it) => Some(Interval {
            lo: it.min_i64(),
            hi: it.max_i64(),
        }),
        IrType::Bool => Some(Interval { lo: 0, hi: 1 }),
        _ => None,
    }
}

fn invert_cmp(op: IrBinOp) -> Option<IrBinOp> {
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

fn eval_cmp_interval(op: IrBinOp, l: Interval, r: Interval) -> Option<bool> {
    match op {
        IrBinOp::Lt => {
            if l.hi < r.lo {
                Some(true)
            } else if l.lo >= r.hi {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Le => {
            if l.hi <= r.lo {
                Some(true)
            } else if l.lo > r.hi {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Gt => {
            if l.lo > r.hi {
                Some(true)
            } else if l.hi <= r.lo {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Ge => {
            if l.lo >= r.hi {
                Some(true)
            } else if l.hi < r.lo {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Eq => {
            if l.lo == l.hi && r.lo == r.hi && l.lo == r.lo {
                Some(true)
            } else if l.hi < r.lo || r.hi < l.lo {
                Some(false)
            } else {
                None
            }
        }
        IrBinOp::Ne => {
            if l.hi < r.lo || r.hi < l.lo {
                Some(true)
            } else if l.lo == l.hi && r.lo == r.hi && l.lo == r.lo {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn arith_raw_bounds(op: IrBinOp, l: Interval, r: Interval) -> Option<(i128, i128)> {
    let (l0, l1) = (l.lo as i128, l.hi as i128);
    let (r0, r1) = (r.lo as i128, r.hi as i128);
    match op {
        IrBinOp::Add => Some((l0 + r0, l1 + r1)),
        IrBinOp::Sub => Some((l0 - r1, l1 - r0)),
        IrBinOp::Mul => {
            let prods = [l0 * r0, l0 * r1, l1 * r0, l1 * r1];
            Some((*prods.iter().min()?, *prods.iter().max()?))
        }
        _ => None,
    }
}

fn eval_inst_interval(inst: &IrInst, env: &HashMap<ValueId, Interval>) -> Option<Interval> {
    let get = |v: ValueId| env.get(&v).copied();
    match inst {
        IrInst::ConstInt { val, .. } => Some(Interval::const_val(*val)),
        IrInst::ConstBool { val, .. } => Some(Interval::const_val(i64::from(*val))),
        IrInst::Cast {
            from_ty,
            to_ty,
            val,
            ..
        } => {
            if matches!(from_ty, IrType::Fixed { .. } | IrType::Ref { .. }) {
                return type_bounds(to_ty);
            }
            let tb = type_bounds(to_ty)?;
            let Some(iv) = get(*val) else {
                return Some(tb);
            };
            if *to_ty == IrType::Bool {
                if iv.lo == 0 && iv.hi == 0 {
                    Some(Interval::const_val(0))
                } else if iv.lo > 0 || iv.hi < 0 {
                    Some(Interval::const_val(1))
                } else {
                    Some(tb)
                }
            } else if iv.lo >= tb.lo && iv.hi <= tb.hi {
                Some(iv)
            } else {
                Some(tb)
            }
        }
        IrInst::UnOp {
            op, mode, ty, val, ..
        } => {
            let tb = type_bounds(ty)?;
            let iv = get(*val).unwrap_or(tb);
            match op {
                IrUnOp::Not if *ty == IrType::Bool => Some(Interval {
                    lo: (1 - iv.hi).clamp(0, 1),
                    hi: (1 - iv.lo).clamp(0, 1),
                }),
                IrUnOp::Neg => {
                    let raw_lo = -(iv.hi as i128);
                    let raw_hi = -(iv.lo as i128);
                    match mode {
                        ArithMode::Saturating => Some(Interval {
                            lo: raw_lo.clamp(tb.lo as i128, tb.hi as i128) as i64,
                            hi: raw_hi.clamp(tb.lo as i128, tb.hi as i128) as i64,
                        }),
                        ArithMode::Wrapping | ArithMode::Checked => {
                            if raw_lo >= tb.lo as i128 && raw_hi <= tb.hi as i128 {
                                Some(Interval {
                                    lo: raw_lo as i64,
                                    hi: raw_hi as i64,
                                })
                            } else {
                                Some(tb)
                            }
                        }
                    }
                }
                _ => Some(tb),
            }
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            if let Some(b) = match (get(*lhs), get(*rhs)) {
                (Some(l), Some(r)) => eval_cmp_interval(*op, l, r),
                _ => None,
            } {
                return Some(Interval::const_val(i64::from(b)));
            }
            if matches!(
                op,
                IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge | IrBinOp::Eq | IrBinOp::Ne
            ) {
                return Some(Interval { lo: 0, hi: 1 });
            }
            let tb = type_bounds(ty)?;
            let (Some(l), Some(r)) = (get(*lhs), get(*rhs)) else {
                return Some(tb);
            };
            match op {
                IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul => {
                    let (raw_lo, raw_hi) = arith_raw_bounds(*op, l, r)?;
                    match mode {
                        ArithMode::Saturating => Some(Interval {
                            lo: raw_lo.clamp(tb.lo as i128, tb.hi as i128) as i64,
                            hi: raw_hi.clamp(tb.lo as i128, tb.hi as i128) as i64,
                        }),
                        ArithMode::Wrapping | ArithMode::Checked => {
                            if raw_lo >= tb.lo as i128 && raw_hi <= tb.hi as i128 {
                                Some(Interval {
                                    lo: raw_lo as i64,
                                    hi: raw_hi as i64,
                                })
                            } else {
                                Some(tb)
                            }
                        }
                    }
                }
                IrBinOp::Div if l.lo >= 0 && r.lo > 0 => Some(Interval {
                    lo: l.lo / r.hi,
                    hi: l.hi / r.lo,
                }),
                IrBinOp::Rem if l.lo >= 0 && r.lo > 0 => Some(Interval {
                    lo: 0,
                    hi: l.hi.min(r.hi - 1),
                }),
                IrBinOp::BitAnd => {
                    if l.lo >= 0 && r.lo >= 0 {
                        Some(Interval {
                            lo: 0,
                            hi: l.hi.min(r.hi),
                        })
                    } else if r.lo == r.hi && r.lo >= 0 {
                        Some(Interval { lo: 0, hi: r.lo })
                    } else if l.lo == l.hi && l.lo >= 0 {
                        Some(Interval { lo: 0, hi: l.lo })
                    } else {
                        Some(tb)
                    }
                }
                IrBinOp::Shr if l.lo >= 0 && r.lo == r.hi && r.lo >= 0 => {
                    let bw = match ty {
                        IrType::Int(it) => it.bit_width() as i64,
                        _ => 64,
                    };
                    if r.lo < bw {
                        Some(Interval {
                            lo: l.lo >> r.lo,
                            hi: l.hi >> r.lo,
                        })
                    } else {
                        Some(tb)
                    }
                }
                IrBinOp::Shl if l.lo >= 0 && r.lo == r.hi && r.lo >= 0 => {
                    let bw = match ty {
                        IrType::Int(it) => it.bit_width() as i64,
                        _ => 64,
                    };
                    if r.lo < bw {
                        let s_lo = (l.lo as i128) << r.lo;
                        let s_hi = (l.hi as i128) << r.lo;
                        if s_lo >= tb.lo as i128 && s_hi <= tb.hi as i128 {
                            Some(Interval {
                                lo: s_lo as i64,
                                hi: s_hi as i64,
                            })
                        } else {
                            Some(tb)
                        }
                    } else {
                        Some(tb)
                    }
                }
                _ => Some(tb),
            }
        }
        other => other.dst().and_then(|_| None),
    }
}

fn refine_cmp(
    op: IrBinOp,
    lhs: ValueId,
    rhs: ValueId,
    env: &mut HashMap<ValueId, Interval>,
) {
    let Some(l) = env.get(&lhs).copied() else {
        return;
    };
    let Some(r) = env.get(&rhs).copied() else {
        return;
    };
    let (new_l, new_r) = match op {
        IrBinOp::Lt => (
            r.hi.checked_sub(1).and_then(|hi| l.intersect(Interval { lo: l.lo, hi })),
            l.lo.checked_add(1).and_then(|lo| r.intersect(Interval { lo, hi: r.hi })),
        ),
        IrBinOp::Le => (
            l.intersect(Interval { lo: l.lo, hi: r.hi }),
            r.intersect(Interval { lo: l.lo, hi: r.hi }),
        ),
        IrBinOp::Gt => (
            r.lo.checked_add(1).and_then(|lo| l.intersect(Interval { lo, hi: l.hi })),
            l.hi.checked_sub(1).and_then(|hi| r.intersect(Interval { lo: r.lo, hi })),
        ),
        IrBinOp::Ge => (
            l.intersect(Interval { lo: r.lo, hi: l.hi }),
            r.intersect(Interval { lo: r.lo, hi: r.hi }),
        ),
        IrBinOp::Eq => {
            let inter = l.intersect(r);
            (inter, inter)
        }
        IrBinOp::Ne => {
            let nl = if r.lo == r.hi {
                if l.lo == r.lo && l.lo < l.hi {
                    Some(Interval { lo: l.lo + 1, hi: l.hi })
                } else if l.hi == r.lo && l.lo < l.hi {
                    Some(Interval { lo: l.lo, hi: l.hi - 1 })
                } else {
                    Some(l)
                }
            } else {
                Some(l)
            };
            let nr = if l.lo == l.hi {
                if r.lo == l.lo && r.lo < r.hi {
                    Some(Interval { lo: r.lo + 1, hi: r.hi })
                } else if r.hi == l.lo && r.lo < r.hi {
                    Some(Interval { lo: r.lo, hi: r.hi - 1 })
                } else {
                    Some(r)
                }
            } else {
                Some(r)
            };
            (nl, nr)
        }
        _ => (Some(l), Some(r)),
    };
    if let Some(nl) = new_l {
        env.insert(lhs, nl);
    }
    if let Some(nr) = new_r {
        env.insert(rhs, nr);
    }
}

fn is_low_bits_mask(m: i64) -> bool {
    m >= 0 && ((m as u64).checked_add(1)).is_some_and(|p| p.is_power_of_two())
}

fn inst_result_type(inst: &IrInst) -> Option<IrType> {
    match inst {
        IrInst::ConstBool { .. } => Some(IrType::Bool),
        IrInst::BinOp { op, ty, .. } => {
            if matches!(
                op,
                IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge | IrBinOp::Eq | IrBinOp::Ne
            ) {
                Some(IrType::Bool)
            } else {
                Some(ty.clone())
            }
        }
        IrInst::ConstInt { ty, .. }
        | IrInst::LoadLocal { ty, .. }
        | IrInst::LoadPtr { ty, .. }
        | IrInst::UnOp { ty, .. }
        | IrInst::Phi { ty, .. } => Some(ty.clone()),
        IrInst::Cast { to_ty, .. } => Some(to_ty.clone()),
        _ => None,
    }
}

/// Runs Value Range Propagation on an SSA [`IrFunction`].
pub fn vrp(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let bb_idx_by_id: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    // 1. Function-wide RPO fixpoint to compute base intervals for all SSA values (including Phis).
    let mut base_env: HashMap<ValueId, Interval> = HashMap::new();
    for iter in 0..8 {
        let mut changed = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                let Some(dst) = inst.dst() else {
                    continue;
                };
                let next_iv = match inst {
                    IrInst::Phi { ty, incoming, .. } => {
                        let tb = type_bounds(ty);
                        let mut acc: Option<Interval> = None;
                        let mut missing = false;
                        for &(pred_id, v) in incoming {
                            if !cfg.is_reachable(pred_id) {
                                continue;
                            }
                            if let Some(&iv) = base_env.get(&v) {
                                acc = Some(match acc {
                                    Some(a) => a.join(iv),
                                    None => iv,
                                });
                            } else {
                                missing = true;
                            }
                        }
                        if iter >= 4 && missing {
                            tb
                        } else {
                            acc.or(tb)
                        }
                    }
                    _ => eval_inst_interval(inst, &base_env)
                        .or_else(|| inst_result_type(inst).and_then(|t| type_bounds(&t))),
                };
                if let Some(iv) = next_iv {
                    let widened = if iter >= 4
                        && let Some(prev) = base_env.get(&dst)
                        && let Some(tb) = inst_result_type(inst).and_then(|t| type_bounds(&t))
                    {
                        if iv != *prev {
                            Interval {
                                lo: if iv.lo < prev.lo { tb.lo } else { iv.lo },
                                hi: if iv.hi > prev.hi { tb.hi } else { iv.hi },
                            }
                        } else {
                            iv
                        }
                    } else {
                        iv
                    };
                    if base_env.get(&dst) != Some(&widened) {
                        base_env.insert(dst, widened);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Record branch condition definitions for edge narrowing during top-down dominator walk.
    let mut cmp_defs: HashMap<ValueId, (IrBinOp, ValueId, ValueId)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::BinOp {
                dst,
                op,
                lhs,
                rhs,
                ..
            } = inst
                && invert_cmp(*op).is_some()
            {
                cmp_defs.insert(*dst, (*op, *lhs, *rhs));
            }
        }
    }

    // 2. Top-down dominator-tree walk with edge narrowing + local rewrites.
    let mut changed = false;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    let Some(entry_id) = cfg.entry_block() else {
        return false;
    };

    #[allow(clippy::too_many_arguments)]
    fn walk_dom(
        bb_id: BlockId,
        func: &mut IrFunction,
        cfg: &Cfg,
        bb_idx_by_id: &HashMap<BlockId, usize>,
        cmp_defs: &HashMap<ValueId, (IrBinOp, ValueId, ValueId)>,
        env: &mut HashMap<ValueId, Interval>,
        remap: &mut HashMap<ValueId, ValueId>,
        changed: &mut bool,
    ) {
        let Some(&bi) = bb_idx_by_id.get(&bb_id) else {
            return;
        };
        let bb = &mut func.blocks[bi];
        let mut drop = vec![false; bb.insts.len()];

        for (ii, inst) in bb.insts.iter_mut().enumerate() {
            if !matches!(inst, IrInst::Phi { .. })
                && let Some(dst) = inst.dst()
                && let Some(iv) = eval_inst_interval(inst, env)
            {
                env.insert(dst, iv);
            }

            match inst {
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    if invert_cmp(*op).is_some()
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && let Some(b) = eval_cmp_interval(*op, l, r)
                    {
                        let d = *dst;
                        *inst = IrInst::ConstBool { dst: d, val: b };
                        env.insert(d, Interval::const_val(i64::from(b)));
                        *changed = true;
                        continue;
                    }
                    if *op == IrBinOp::BitAnd
                        && let IrType::Int(_) = ty
                    {
                        let elim = if let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs)) {
                            if l.lo >= 0 && r.lo == r.hi && is_low_bits_mask(r.lo) && l.hi <= r.lo {
                                Some(*lhs)
                            } else if r.lo >= 0
                                && l.lo == l.hi
                                && is_low_bits_mask(l.lo)
                                && r.hi <= l.lo
                            {
                                Some(*rhs)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(keep) = elim {
                            remap.insert(*dst, keep);
                            drop[ii] = true;
                            *changed = true;
                            continue;
                        }
                    }
                    if *op == IrBinOp::Rem
                        && let IrType::Int(_) = ty
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && l.lo >= 0
                        && r.lo == r.hi
                        && r.lo > 0
                        && l.hi < r.lo
                    {
                        remap.insert(*dst, *lhs);
                        drop[ii] = true;
                        *changed = true;
                        continue;
                    }
                    if matches!(op, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul)
                        && matches!(mode, ArithMode::Checked | ArithMode::Saturating)
                        && let IrType::Int(it) = ty
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && let Some((raw_lo, raw_hi)) = arith_raw_bounds(*op, l, r)
                        && raw_lo >= it.min_i64() as i128
                        && raw_hi <= it.max_i64() as i128
                    {
                        *mode = ArithMode::Wrapping;
                        *changed = true;
                    }
                }
                IrInst::UnOp {
                    op: IrUnOp::Neg,
                    mode,
                    ty: IrType::Int(it),
                    val,
                    ..
                } if matches!(mode, ArithMode::Checked | ArithMode::Saturating) => {
                    if let Some(&iv) = env.get(val) {
                        let raw_lo = -(iv.hi as i128);
                        let raw_hi = -(iv.lo as i128);
                        if raw_lo >= it.min_i64() as i128 && raw_hi <= it.max_i64() as i128 {
                            *mode = ArithMode::Wrapping;
                            *changed = true;
                        }
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty,
                    to_ty: IrType::Bool,
                    val,
                } if !matches!(from_ty, IrType::Fixed { .. } | IrType::Bool) => {
                    if let Some(&iv) = env.get(val) {
                        let d = *dst;
                        if iv.lo == 0 && iv.hi == 0 {
                            *inst = IrInst::ConstBool { dst: d, val: false };
                            env.insert(d, Interval::const_val(0));
                            *changed = true;
                        } else if iv.lo > 0 || iv.hi < 0 {
                            *inst = IrInst::ConstBool { dst: d, val: true };
                            env.insert(d, Interval::const_val(1));
                            *changed = true;
                        }
                    }
                }
                _ => {}
            }
        }

        if drop.iter().any(|&d| d) {
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }

        let term_branch = match bb.term {
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } if then_bb != else_bb => Some((cond, then_bb, else_bb)),
            _ => None,
        };

        let children: Vec<BlockId> = cfg.dom_children(bb_id).to_vec();
        for child_id in children {
            let mut child_env = env.clone();
            if let Some((cond, then_bb, else_bb)) = term_branch
                && cfg.reachable_preds(child_id).len() == 1
                && (child_id == then_bb || child_id == else_bb)
            {
                let is_then = child_id == then_bb;
                child_env.insert(cond, Interval::const_val(i64::from(is_then)));
                if let Some(&(op, lhs, rhs)) = cmp_defs.get(&cond) {
                    let eff_op = if is_then {
                        Some(op)
                    } else {
                        invert_cmp(op)
                    };
                    if let Some(eop) = eff_op {
                        refine_cmp(eop, lhs, rhs, &mut child_env);
                    }
                }
            }
            walk_dom(
                child_id,
                func,
                cfg,
                bb_idx_by_id,
                cmp_defs,
                &mut child_env,
                remap,
                changed,
            );
        }
    }

    walk_dom(
        entry_id,
        func,
        &cfg,
        &bb_idx_by_id,
        &cmp_defs,
        &mut base_env,
        &mut remap,
        &mut changed,
    );

    if !remap.is_empty() {
        apply_val_remap(func, &remap);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IntType, LocalSlot};

    #[test]
    fn vrp_narrows_along_branch_and_eliminates_redundant_cmp_and_mask() {
        let u8t = IrType::Int(IntType::U8);
        let mut func = IrFunction {
            id: 0,
            name: "vrp_branch".into(),
            is_pub: false,
            inline_hint: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            ret_ty: u8t.clone(),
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
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 16,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 1,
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
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u8t.clone(),
                            val: 32,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 3,
                            site_id: 2,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u8t.clone(),
                            val: 15,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::BitAnd,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 5,
                            site_id: 3,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Saturating,
                            ty: u8t.clone(),
                            lhs: 6,
                            rhs: 1,
                            site_id: 4,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 3,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::ConstInt {
                        dst: 8,
                        ty: u8t.clone(),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(8)),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(7)),
                },
            ],
            next_val: 9,
        };

        assert!(vrp(&mut func));
        assert!(func.blocks[1].insts.iter().any(|i| matches!(
            i,
            IrInst::ConstBool { dst: 4, val: true }
        )));
        assert!(!func.blocks[1].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp { op: IrBinOp::BitAnd, .. }
        )));
        assert!(func.blocks[1].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                dst: 7,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ..
            }
        )));
    }
}
