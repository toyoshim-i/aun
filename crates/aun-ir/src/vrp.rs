//! Value Range Propagation (VRP) over SSA `aun-ir`.
//!
//! Computes conservative `[lo, hi]` integer intervals per block in RPO with
//! edge-level refinement along conditional branches (including join `Phi`s),
//! and applies size-neutral/reducing rewrites:
//! - folds comparisons whose truth value is determined by operand intervals,
//! - eliminates redundant bitmasks (`x & (2^k - 1)`) and remainders (`x % k`),
//! - narrows `Checked` / `Saturating` arithmetic to `Wrapping` when no overflow
//!   can occur within the operand intervals,
//! - folds `Cast(..., Bool)` when the input is known zero or strictly non-zero.

use crate::cfg::Cfg;
use crate::opt::apply_val_remap;
use crate::{
    ArithMode, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, IrUnOp, Terminator, ValueId,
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
        IrType::Int(it) | IrType::Enum { repr: it, .. } => Some(Interval {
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
        IrInst::BitCount {
            op,
            src_ty,
            val,
            non_zero,
            ..
        } => {
            let bits = i64::from(src_ty.bit_width());
            let nz = *non_zero || get(*val).is_some_and(|iv| iv.lo > 0 || iv.hi < 0);
            if let Some(iv) = get(*val)
                && iv.lo == iv.hi
            {
                let res = i64::from(crate::bitcount::eval_bitcount(*op, *src_ty, iv.lo));
                return Some(Interval::const_val(res));
            }
            match op {
                crate::BitCountOp::Ctz | crate::BitCountOp::Clz => Some(Interval {
                    lo: 0,
                    hi: bits - i64::from(nz),
                }),
                crate::BitCountOp::Popcnt => Some(Interval {
                    lo: i64::from(nz),
                    hi: bits,
                }),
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
            let l = get(*lhs).unwrap_or(tb);
            let r = get(*rhs).unwrap_or(tb);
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
                IrBinOp::Shr if r.lo == r.hi && r.lo >= 0 => {
                    let bw = match ty {
                        IrType::Int(it) => it.bit_width() as i64,
                        _ => 64,
                    };
                    if r.lo < bw && (l.lo >= 0 || matches!(ty, IrType::Int(it) if it.is_signed())) {
                        Some(Interval {
                            lo: l.lo >> r.lo,
                            hi: l.hi >> r.lo,
                        })
                    } else {
                        Some(tb)
                    }
                }
                IrBinOp::Shl if r.lo == r.hi && r.lo >= 0 => {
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
        _ => None,
    }
}

fn refine_cmp(op: IrBinOp, lhs: ValueId, rhs: ValueId, env: &mut HashMap<ValueId, Interval>) {
    let Some(l) = env.get(&lhs).copied() else {
        return;
    };
    let Some(r) = env.get(&rhs).copied() else {
        return;
    };
    let (new_l, new_r) = match op {
        IrBinOp::Lt => (
            r.hi.checked_sub(1)
                .and_then(|hi| l.intersect(Interval { lo: l.lo, hi })),
            l.lo.checked_add(1)
                .and_then(|lo| r.intersect(Interval { lo, hi: r.hi })),
        ),
        IrBinOp::Le => (
            l.intersect(Interval { lo: l.lo, hi: r.hi }),
            r.intersect(Interval { lo: l.lo, hi: r.hi }),
        ),
        IrBinOp::Gt => (
            r.lo.checked_add(1)
                .and_then(|lo| l.intersect(Interval { lo, hi: l.hi })),
            l.hi.checked_sub(1)
                .and_then(|hi| r.intersect(Interval { lo: r.lo, hi })),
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
                    Some(Interval {
                        lo: l.lo + 1,
                        hi: l.hi,
                    })
                } else if l.hi == r.lo && l.lo < l.hi {
                    Some(Interval {
                        lo: l.lo,
                        hi: l.hi - 1,
                    })
                } else {
                    Some(l)
                }
            } else {
                Some(l)
            };
            let nr = if l.lo == l.hi {
                if r.lo == l.lo && r.lo < r.hi {
                    Some(Interval {
                        lo: r.lo + 1,
                        hi: r.hi,
                    })
                } else if r.hi == l.lo && r.lo < r.hi {
                    Some(Interval {
                        lo: r.lo,
                        hi: r.hi - 1,
                    })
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

fn apply_edge_refinement(
    term: &Terminator,
    succ_id: BlockId,
    cmp_defs: &HashMap<ValueId, (IrBinOp, ValueId, ValueId)>,
    env: &mut HashMap<ValueId, Interval>,
) {
    if let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = term
        && then_bb != else_bb
        && (succ_id == *then_bb || succ_id == *else_bb)
    {
        let is_then = succ_id == *then_bb;
        env.insert(*cond, Interval::const_val(i64::from(is_then)));
        if let Some(&(op, lhs, rhs)) = cmp_defs.get(cond) {
            let eff_op = if is_then { Some(op) } else { invert_cmp(op) };
            if let Some(eop) = eff_op {
                refine_cmp(eop, lhs, rhs, env);
            }
        }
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
    vrp_with_assertions(func, false)
}

fn refine_after_assert(
    inst: &IrInst,
    enabled: bool,
    cmp_defs: &HashMap<ValueId, (IrBinOp, ValueId, ValueId)>,
    env: &mut HashMap<ValueId, Interval>,
) {
    if enabled && let IrInst::Assert { cond, .. } = inst {
        // The assertion itself still executes with its original condition.
        // Only the continuation can rely on it succeeding.
        if env.get(cond) == Some(&Interval::const_val(0)) {
            return;
        }
        if let Some(&(op, lhs, rhs)) = cmp_defs.get(cond) {
            refine_cmp(op, lhs, rhs, env);
        }
        env.insert(*cond, Interval::const_val(1));
    }
}

/// Like [`vrp`], allowing assertion facts when the caller guarantees the checks
/// will execute. Never enable this merely because an `Assert` exists in MIR:
/// some backends strip these instructions in release builds.
pub fn vrp_with_assertions(func: &mut IrFunction, assertions_enabled: bool) -> bool {
    vrp_with_options(func, assertions_enabled, false)
}

/// [`vrp_with_assertions`] plus target-gated rewrites (see
/// [`crate::opt::OptConfig::fold_narrow_mul_shr16`]).
pub fn vrp_with_options(
    func: &mut IrFunction,
    assertions_enabled: bool,
    fold_narrow_mul_shr16: bool,
) -> bool {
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

    let mut cmp_defs: HashMap<ValueId, (IrBinOp, ValueId, ValueId)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::BinOp {
                dst, op, lhs, rhs, ..
            } = inst
                && invert_cmp(*op).is_some()
            {
                cmp_defs.insert(*dst, (*op, *lhs, *rhs));
            }
        }
    }

    // 1. Edge-aware RPO fixpoint to compute per-block entry and exit environments.
    let n = func.blocks.len();
    let mut block_in_env: Vec<HashMap<ValueId, Interval>> = vec![HashMap::new(); n];
    let mut block_out_env: Vec<HashMap<ValueId, Interval>> = vec![HashMap::new(); n];
    let mut visited_block = vec![false; n];

    let mut converged = false;
    for iter in 0..16 {
        let mut changed = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            let preds = cfg.reachable_preds(bb.id);

            let mut pred_edges: HashMap<BlockId, HashMap<ValueId, Interval>> = HashMap::new();
            let mut in_env: HashMap<ValueId, Interval> = HashMap::new();
            let mut first_pred = true;

            for pred_id in preds {
                let Some(&pbi) = bb_idx_by_id.get(&pred_id) else {
                    continue;
                };
                if !visited_block[pbi] {
                    continue;
                }
                let mut e_env = block_out_env[pbi].clone();
                apply_edge_refinement(&func.blocks[pbi].term, bb.id, &cmp_defs, &mut e_env);
                if first_pred {
                    in_env = e_env.clone();
                    first_pred = false;
                } else {
                    in_env.retain(|k, v| {
                        if let Some(&ov) = e_env.get(k) {
                            *v = v.join(ov);
                            true
                        } else {
                            false
                        }
                    });
                }
                pred_edges.insert(pred_id, e_env);
            }

            // Evaluate Phis using edge-refined predecessor environments.
            for inst in &bb.insts {
                let IrInst::Phi { dst, ty, incoming } = inst else {
                    break;
                };
                let tb = type_bounds(ty);
                let mut acc: Option<Interval> = None;
                let mut saw_unknown = false;
                let mut saw_unvisited_pred = false;
                for &(pred_id, v) in incoming {
                    if !cfg.is_reachable(pred_id) {
                        continue;
                    }
                    if let Some(p_env) = pred_edges.get(&pred_id) {
                        if let Some(&iv) = p_env.get(&v) {
                            acc = Some(match acc {
                                Some(a) => a.join(iv),
                                None => iv,
                            });
                        } else {
                            // Visited predecessor carries no interval for `v` (TOP, e.g. Call/ExternCall).
                            // Do not ignore it or the Phi would inherit only the other arms' intervals (#153).
                            saw_unknown = true;
                        }
                    } else {
                        saw_unvisited_pred = true;
                    }
                }
                let next_iv = if saw_unknown || (iter >= 4 && saw_unvisited_pred) {
                    tb
                } else {
                    acc.or(tb)
                };
                if let Some(iv) = next_iv {
                    let widened = if iter >= 4
                        && let Some(&prev) = block_in_env[bi].get(dst)
                        && let Some(b) = tb
                        && iv != prev
                    {
                        Interval {
                            lo: if iv.lo < prev.lo { b.lo } else { iv.lo },
                            hi: if iv.hi > prev.hi { b.hi } else { iv.hi },
                        }
                    } else {
                        iv
                    };
                    in_env.insert(*dst, widened);
                }
            }

            let mut cur_env = in_env.clone();
            for inst in &bb.insts {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                refine_after_assert(inst, assertions_enabled, &cmp_defs, &mut cur_env);
                let Some(dst) = inst.dst() else {
                    continue;
                };
                if let Some(iv) = eval_inst_interval(inst, &cur_env)
                    .or_else(|| inst_result_type(inst).and_then(|t| type_bounds(&t)))
                {
                    let widened = if iter >= 4
                        && let Some(&prev) = block_out_env[bi].get(&dst)
                        && let Some(b) = inst_result_type(inst).and_then(|t| type_bounds(&t))
                        && iv != prev
                    {
                        Interval {
                            lo: if iv.lo < prev.lo { b.lo } else { iv.lo },
                            hi: if iv.hi > prev.hi { b.hi } else { iv.hi },
                        }
                    } else {
                        iv
                    };
                    cur_env.insert(dst, widened);
                }
            }

            if !visited_block[bi] || in_env != block_in_env[bi] || cur_env != block_out_env[bi] {
                block_in_env[bi] = in_env;
                block_out_env[bi] = cur_env;
                visited_block[bi] = true;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return false;
    }

    // 2. Rewrite pass using the converged per-block entry intervals.
    let mut changed = false;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();

    // Track `u8 -> u16` casts, small `u16` constants, `u16` `BitOr` operands (so we do not
    // break Z80 `u16` bit-pack `BitOr` chains), and `Phi` cycle values (so `osr` and
    // `loop_opt` can narrow entire `u16` induction-variable loops cleanly) (#96).
    let mut u8_origin: HashMap<ValueId, ValueId> = HashMap::new();
    let mut u16_const: HashMap<ValueId, i64> = HashMap::new();
    let mut used_in_u16_bitor: std::collections::HashSet<ValueId> =
        std::collections::HashSet::new();
    let mut phi_vals: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::Phi { dst, incoming, .. } => {
                    phi_vals.insert(*dst);
                    for &(_, v) in incoming {
                        phi_vals.insert(v);
                    }
                }
                IrInst::Cast {
                    dst,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                    val,
                } => {
                    u8_origin.insert(*dst, *val);
                }
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(IntType::U16),
                    val,
                } if (0..=255).contains(val) => {
                    u16_const.insert(*dst, *val);
                }
                IrInst::BinOp {
                    op: IrBinOp::BitOr,
                    ty: IrType::Int(IntType::U16),
                    lhs,
                    rhs,
                    ..
                } => {
                    used_in_u16_bitor.insert(*lhs);
                    used_in_u16_bitor.insert(*rhs);
                }
                _ => {}
            }
        }
    }

    // `(a *% b) >> 16` candidates: single-use wrapping `i32` multiplies and `i32` values
    // sign-extended from a narrow (<= 16-bit) integer.
    let mut mul_defs: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
    let mut narrow16: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    if fold_narrow_mul_shr16 {
        for bb in &func.blocks {
            for inst in &bb.insts {
                inst.for_each_use(|v| *use_counts.entry(v).or_default() += 1);
                match inst {
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Mul,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(IntType::I32),
                        lhs,
                        rhs,
                        ..
                    } => {
                        mul_defs.insert(*dst, (*lhs, *rhs));
                    }
                    IrInst::Cast {
                        dst,
                        from_ty: IrType::Int(IntType::I16 | IntType::I8 | IntType::U8),
                        to_ty: IrType::Int(IntType::I32),
                        ..
                    } => {
                        narrow16.insert(*dst);
                    }
                    _ => {}
                }
            }
            bb.term.for_each_use(|v| {
                *use_counts.entry(v).or_default() += 1;
            });
        }
    }

    let mut next_val = func.next_val;
    let u8_ty = IrType::Int(IntType::U8);
    let u16_ty = IrType::Int(IntType::U16);
    // Maps non-overflowing `dst = x << k1` SSA values -> `(x, k1, int_type)` so a
    // subsequent `dst >> k2` folds to `x >> (k2 - k1)`, `x`, or `x << (k1 - k2)`.
    let mut shl_defs: HashMap<ValueId, (ValueId, i64, IntType)> = HashMap::new();
    let mut val_def_bb: HashMap<ValueId, BlockId> = HashMap::new();
    let bb_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                val_def_bb.insert(d, bb.id);
            }
        }
    }

    for &bi in cfg.rpo_indices() {
        let cur_bb_id = func.blocks[bi].id;
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut env = std::mem::take(&mut block_in_env[bi]);

        for mut inst in old_insts {
            refine_after_assert(&inst, assertions_enabled, &cmp_defs, &mut env);
            if !matches!(inst, IrInst::Phi { .. })
                && let Some(dst) = inst.dst()
                && let Some(iv) = eval_inst_interval(&inst, &env)
                    .or_else(|| inst_result_type(&inst).and_then(|t| type_bounds(&t)))
            {
                env.insert(dst, iv);
            }

            let mut dropped = false;
            let mut extra_insts: Vec<IrInst> = Vec::new();
            match &mut inst {
                IrInst::Phi { dst, incoming, .. } if incoming.len() >= 2 => {
                    // If every incoming edge `(pred, v_i)` either equals a single dominating
                    // candidate `cand` OR is proven equal to `cand` on edge `pred -> cur_bb_id`
                    // (e.g., `if x < 4 { x } else { 4 }` when `x` is already proven in `[0, 4]`,
                    // #353), then the Phi collapses directly to `cand`.
                    let mut folded_to: Option<ValueId> = None;
                    for &(_, cand) in incoming.iter() {
                        let Some(&def_b) = val_def_bb.get(&cand) else {
                            continue;
                        };
                        if !cfg.dominates(def_b, cur_bb_id) {
                            continue;
                        }
                        let all_match = incoming.iter().all(|&(pred, v_i)| {
                            if v_i == cand {
                                return true;
                            }
                            let Some(&pbi) = bb_idx.get(&pred) else {
                                return false;
                            };
                            let mut edge_env = block_out_env[pbi].clone();
                            apply_edge_refinement(
                                &func.blocks[pbi].term,
                                cur_bb_id,
                                &cmp_defs,
                                &mut edge_env,
                            );
                            if let (Some(&cv), Some(&vv)) =
                                (edge_env.get(&cand), edge_env.get(&v_i))
                                && cv.lo == cv.hi
                                && vv.lo == vv.hi
                                && cv.lo == vv.lo
                            {
                                true
                            } else {
                                false
                            }
                        });
                        if all_match {
                            folded_to = Some(cand);
                            break;
                        }
                    }
                    if let Some(cand) = folded_to {
                        remap.insert(*dst, cand);
                        dropped = true;
                        changed = true;
                    }
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    site_id,
                } => {
                    // `(a *% b) >> 16` with `a` or `b` sign-extended from <= 16 bits and the
                    // exact product proven to fit in `i32`: identical to the exact
                    // `fixed<i32, 16>` multiply, which the target lowers to a 32x16
                    // multiply-high (`smulwb`).
                    if fold_narrow_mul_shr16
                        && *op == IrBinOp::Shr
                        && *ty == IrType::Int(IntType::I32)
                        && env.get(rhs) == Some(&Interval::const_val(16))
                        && use_counts.get(lhs).copied() == Some(1)
                        && let Some(&(a, b)) = mul_defs.get(lhs)
                        && (narrow16.contains(&a) || narrow16.contains(&b))
                        && let (Some(&ia), Some(&ib)) = (env.get(&a), env.get(&b))
                        && [ia.lo * ib.lo, ia.lo * ib.hi, ia.hi * ib.lo, ia.hi * ib.hi]
                            .iter()
                            .all(|p| (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(p))
                    {
                        let (d, sid) = (*dst, *site_id);
                        inst = IrInst::BinOp {
                            dst: d,
                            op: IrBinOp::Mul,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Fixed {
                                base: IntType::I32,
                                frac_bits: 16,
                            },
                            lhs: a,
                            rhs: b,
                            site_id: sid,
                        };
                        changed = true;
                        new_insts.push(inst);
                        continue;
                    }
                    if invert_cmp(*op).is_some()
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && let Some(b) = eval_cmp_interval(*op, l, r)
                    {
                        let d = *dst;
                        inst = IrInst::ConstBool { dst: d, val: b };
                        env.insert(d, Interval::const_val(i64::from(b)));
                        changed = true;
                        new_insts.push(inst);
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
                            dropped = true;
                            changed = true;
                        }
                    }
                    if !dropped
                        && *op == IrBinOp::Rem
                        && let IrType::Int(_) = ty
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && l.lo >= 0
                        && r.lo == r.hi
                        && r.lo > 0
                        && l.hi < r.lo
                    {
                        remap.insert(*dst, *lhs);
                        dropped = true;
                        changed = true;
                    }
                    // #538: Signed Div/Rem with VRP-proven `lhs >= 0 && rhs > 0` is bit-identical
                    // to the same-width unsigned Div/Rem, enabling unsigned shift/mask (for powers
                    // of 2) and shorter unsigned Granlund-Montgomery multiply-high sequences.
                    if !dropped
                        && matches!(op, IrBinOp::Div | IrBinOp::Rem)
                        && let IrType::Int(it) = *ty
                        && it.is_signed()
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && l.lo >= 0
                        && r.lo > 0
                    {
                        let u_it = match it {
                            IntType::I8 => IntType::U8,
                            IntType::I16 => IntType::U16,
                            IntType::I32 => IntType::U32,
                            _ => unreachable!(),
                        };
                        let s_ty = IrType::Int(it);
                        let u_ty = IrType::Int(u_it);
                        let ul = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::Cast {
                            dst: ul,
                            val: *lhs,
                            from_ty: s_ty.clone(),
                            to_ty: u_ty.clone(),
                        });
                        env.insert(ul, l);
                        let ur = next_val;
                        next_val += 1;
                        if r.lo == r.hi {
                            new_insts.push(IrInst::ConstInt {
                                dst: ur,
                                ty: u_ty.clone(),
                                val: r.lo,
                            });
                        } else {
                            new_insts.push(IrInst::Cast {
                                dst: ur,
                                val: *rhs,
                                from_ty: s_ty.clone(),
                                to_ty: u_ty.clone(),
                            });
                        }
                        env.insert(ur, r);
                        let orig_dst = *dst;
                        let ud = next_val;
                        next_val += 1;
                        if let Some(&div_iv) = env.get(&orig_dst) {
                            env.insert(ud, div_iv);
                        }
                        *dst = ud;
                        *ty = u_ty.clone();
                        *lhs = ul;
                        *rhs = ur;
                        extra_insts.push(IrInst::Cast {
                            dst: orig_dst,
                            val: ud,
                            from_ty: u_ty,
                            to_ty: s_ty,
                        });
                        changed = true;
                    }
                    if !dropped
                        && *op == IrBinOp::Shl
                        && let IrType::Int(it) = *ty
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                    {
                        // #970: When `x ∈ [0, 1]`, `1 << x == x +% 1` for every integer width
                        // (1<<0 == 1, 1<<1 == 2), avoiding a variable shift loop (`inc a` on Z80).
                        if l.lo == 1 && l.hi == 1 && r.lo >= 0 && r.hi <= 1 && r.lo < r.hi {
                            *op = IrBinOp::Add;
                            *mode = ArithMode::Wrapping;
                            std::mem::swap(lhs, rhs);
                            changed = true;
                        } else if r.lo == r.hi && r.lo >= 0 && r.lo < it.bit_width() as i64 {
                            let s_lo = (l.lo as i128) << r.lo;
                            let s_hi = (l.hi as i128) << r.lo;
                            if s_lo >= it.min_i64() as i128 && s_hi <= it.max_i64() as i128 {
                                shl_defs.insert(*dst, (*lhs, r.lo, it));
                            }
                        }
                    }
                    if !dropped
                        && *op == IrBinOp::Shr
                        && let IrType::Int(it) = *ty
                        && let Some(&(orig_x, k1, shl_it)) = shl_defs.get(lhs)
                        && shl_it == it
                        && let Some(&r) = env.get(rhs)
                        && r.lo == r.hi
                        && r.lo >= 0
                        && r.lo < it.bit_width() as i64
                    {
                        let k2 = r.lo;
                        if k2 == k1 {
                            remap.insert(*dst, orig_x);
                            dropped = true;
                            changed = true;
                        } else {
                            let shift_amt = (k2 - k1).abs();
                            let nv = next_val;
                            next_val += 1;
                            new_insts.push(IrInst::ConstInt {
                                dst: nv,
                                ty: IrType::Int(it),
                                val: shift_amt,
                            });
                            env.insert(nv, Interval::const_val(shift_amt));
                            *lhs = orig_x;
                            *rhs = nv;
                            if k1 > k2 {
                                *op = IrBinOp::Shl;
                                *mode = ArithMode::Wrapping;
                            }
                            changed = true;
                        }
                    }
                    if !dropped
                        && matches!(op, IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul)
                        && matches!(mode, ArithMode::Checked | ArithMode::Saturating)
                        && let IrType::Int(it) = ty
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && let Some((raw_lo, raw_hi)) = arith_raw_bounds(*op, l, r)
                        && raw_lo >= it.min_i64() as i128
                        && raw_hi <= it.max_i64() as i128
                    {
                        *mode = ArithMode::Wrapping;
                        changed = true;
                    }
                    // #589: Downgrade proven-safe `Shl`/`Shr` (`0 <= rhs < bit_width`) from
                    // `Checked` to `Wrapping` so `is_pure()` / `dce()` can eliminate dead shifts
                    // (such as the original `x << k1` after `(x << k1) >> k2` folds to `x >> (k2 - k1)`).
                    if !dropped
                        && matches!(op, IrBinOp::Shl | IrBinOp::Shr)
                        && *mode == ArithMode::Checked
                        && let IrType::Int(it) = ty
                        && let Some(&r) = env.get(rhs)
                        && r.lo >= 0
                        && r.hi < it.bit_width() as i64
                    {
                        *mode = ArithMode::Wrapping;
                        changed = true;
                    }
                    // #793: When VRP proves both operands of a signed comparison are non-negative,
                    // signed and unsigned order are identical — lower to unsigned compare so
                    // backends (e.g. Z80) avoid signed overflow fix-up stubs (`jp pe, _cmp_ovf_`).
                    if !dropped
                        && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                        && let IrType::Int(it) = ty
                        && let Some(unsigned_it) = match it {
                            IntType::I8 => Some(IntType::U8),
                            IntType::I16 => Some(IntType::U16),
                            IntType::I32 => Some(IntType::U32),
                            _ => None,
                        }
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && l.lo >= 0
                        && r.lo >= 0
                    {
                        *ty = IrType::Int(unsigned_it);
                        changed = true;
                    }
                    // General 16->8-bit VRP narrowing (#96): when both operands of a `u16` op
                    // are proven in `[0, 255]`, lower comparisons and in-range arithmetic/div/rem
                    // to native `u8` instructions.
                    if !dropped
                        && *ty == u16_ty
                        && !phi_vals.contains(dst)
                        && !phi_vals.contains(lhs)
                        && !phi_vals.contains(rhs)
                        && let (Some(&l), Some(&r)) = (env.get(lhs), env.get(rhs))
                        && l.lo >= 0
                        && l.hi <= 255
                        && r.lo >= 0
                        && r.hi <= 255
                    {
                        let mut narrow_op = |v: ValueId, out: &mut Vec<IrInst>| -> ValueId {
                            if let Some(&orig) = u8_origin.get(&v) {
                                orig
                            } else if let Some(&c) = u16_const.get(&v) {
                                let nv = next_val;
                                next_val += 1;
                                out.push(IrInst::ConstInt {
                                    dst: nv,
                                    ty: u8_ty.clone(),
                                    val: c,
                                });
                                nv
                            } else {
                                let nv = next_val;
                                next_val += 1;
                                out.push(IrInst::Cast {
                                    dst: nv,
                                    val: v,
                                    from_ty: u16_ty.clone(),
                                    to_ty: u8_ty.clone(),
                                });
                                nv
                            }
                        };

                        if invert_cmp(*op).is_some() {
                            let nl = narrow_op(*lhs, &mut new_insts);
                            let nr = narrow_op(*rhs, &mut new_insts);
                            *ty = u8_ty.clone();
                            *lhs = nl;
                            *rhs = nr;
                            changed = true;
                        } else {
                            let is_cheap_u8 = |v: ValueId| {
                                u8_origin.contains_key(&v) || u16_const.contains_key(&v)
                            };
                            let result_fits_u8 = match *op {
                                IrBinOp::Add | IrBinOp::Sub | IrBinOp::Mul => {
                                    arith_raw_bounds(*op, l, r)
                                        .is_some_and(|(lo, hi)| lo >= 0 && hi <= 255)
                                }
                                IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => true,
                                IrBinOp::Shr => r.lo >= 0 && r.hi <= 7,
                                IrBinOp::Shl => {
                                    r.lo >= 0
                                        && r.hi <= 7
                                        && ((l.hi as i128) << (r.hi as u32)) <= 255
                                }
                                IrBinOp::Div | IrBinOp::Rem => r.lo >= 1,
                                _ => false,
                            };
                            let worth_narrowing = !used_in_u16_bitor.contains(dst)
                                && (matches!(*op, IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem)
                                    || is_cheap_u8(*lhs)
                                    || is_cheap_u8(*rhs));
                            if result_fits_u8 && worth_narrowing {
                                let orig_dst = *dst;
                                let orig_op = *op;
                                let orig_site = *site_id;
                                let nl = narrow_op(*lhs, &mut new_insts);
                                let nr = narrow_op(*rhs, &mut new_insts);
                                let narrow_dst = next_val;
                                next_val += 1;
                                inst = IrInst::BinOp {
                                    dst: narrow_dst,
                                    op: orig_op,
                                    mode: ArithMode::Wrapping,
                                    ty: u8_ty.clone(),
                                    lhs: nl,
                                    rhs: nr,
                                    site_id: orig_site,
                                };
                                extra_insts.push(IrInst::Cast {
                                    dst: orig_dst,
                                    val: narrow_dst,
                                    from_ty: u8_ty.clone(),
                                    to_ty: u16_ty.clone(),
                                });
                                u8_origin.insert(orig_dst, narrow_dst);
                                changed = true;
                            }
                        }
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
                            changed = true;
                        }
                    }
                }
                IrInst::BitCount {
                    dst,
                    op,
                    src_ty,
                    val,
                    non_zero,
                } => {
                    if let Some(&iv) = env.get(val) {
                        if iv.lo == iv.hi {
                            let d = *dst;
                            let res =
                                i64::from(crate::bitcount::eval_bitcount(*op, *src_ty, iv.lo));
                            inst = IrInst::ConstInt {
                                dst: d,
                                ty: IrType::Int(IntType::U8),
                                val: res,
                            };
                            env.insert(d, Interval::const_val(res));
                            changed = true;
                        } else if !*non_zero && (iv.lo > 0 || iv.hi < 0) {
                            *non_zero = true;
                            changed = true;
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
                            inst = IrInst::ConstBool { dst: d, val: false };
                            env.insert(d, Interval::const_val(0));
                            changed = true;
                        } else if iv.lo > 0 || iv.hi < 0 {
                            inst = IrInst::ConstBool { dst: d, val: true };
                            env.insert(d, Interval::const_val(1));
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
            if !dropped {
                new_insts.push(inst);
                new_insts.extend(extra_insts);
            }
        }

        func.blocks[bi].insts = new_insts;
    }
    func.next_val = next_val;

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
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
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
            ..Default::default()
        };

        assert!(vrp(&mut func));
        assert!(
            func.blocks[1]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstBool { dst: 4, val: true }))
        );
        assert!(!func.blocks[1].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ..
            }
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

    #[test]
    fn vrp_propagates_clamped_phi_bounds_and_removes_redundant_mask() {
        let u16t = IrType::Int(IntType::U16);
        let mut func = IrFunction {
            id: 0,
            name: "vrp_clamp_phi".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "tp".into(), u16t.clone(), false)],
            ret_ty: u16t.clone(),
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
                            ty: u16t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u16t.clone(),
                            val: 4095,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Gt,
                            mode: ArithMode::Checked,
                            ty: u16t.clone(),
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
                    insts: vec![],
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::Phi {
                            dst: 3,
                            ty: u16t.clone(),
                            incoming: vec![(0, 0), (1, 1)],
                        },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u16t.clone(),
                            val: 8,
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Shr,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: 3,
                            rhs: 4,
                            site_id: 2,
                        },
                        IrInst::ConstInt {
                            dst: 6,
                            ty: u16t.clone(),
                            val: 15,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::BitAnd,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: 5,
                            rhs: 6,
                            site_id: 3,
                        },
                    ],
                    term: Terminator::Return(Some(7)),
                },
            ],
            next_val: 8,
            ..Default::default()
        };

        assert!(vrp(&mut func));
        assert!(!func.blocks[2].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::BitAnd,
                ..
            }
        )));
    }

    #[test]
    fn vrp_narrows_u16_add_and_cmp_in_u8_range() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        // ((tl & 127) as u16) + ((atten & 127) as u16) > 127u16  --> both Add and Gt become u8!
        let mut func = IrFunction {
            id: 0,
            name: "tl_atten".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "tl".into(), u8t.clone(), false),
                LocalSlot::new(1, "atten".into(), u8t.clone(), false),
            ],
            ret_ty: IrType::Bool,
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
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 127,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 2,
                        site_id: 1,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 2,
                    },
                    IrInst::Cast {
                        dst: 5,
                        val: 3,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                    },
                    IrInst::Cast {
                        dst: 6,
                        val: 4,
                        from_ty: u8t.clone(),
                        to_ty: u16t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 5,
                        rhs: 6,
                        site_id: 3,
                    },
                    IrInst::ConstInt {
                        dst: 8,
                        ty: u16t.clone(),
                        val: 127,
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Gt,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 7,
                        rhs: 8,
                        site_id: 4,
                    },
                ],
                term: Terminator::Return(Some(9)),
            }],
            next_val: 10,
            ..Default::default()
        };

        assert!(vrp(&mut func));
        assert!(func.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Add,
                ty: IrType::Int(IntType::U8),
                ..
            }
        )));
        assert!(func.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                op: IrBinOp::Gt,
                ty: IrType::Int(IntType::U8),
                ..
            }
        )));
    }

    fn make_i16_shift_pair_fn(k1: i64, k2: i64) -> IrFunction {
        let i16t = IrType::Int(IntType::I16);
        let i32t = IrType::Int(IntType::I32);
        IrFunction {
            id: 0,
            name: "shift_pair".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), i16t.clone(), false)],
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
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: i16t.clone(),
                    },
                    IrInst::Cast {
                        dst: 1,
                        val: 0,
                        from_ty: i16t,
                        to_ty: i32t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: i32t.clone(),
                        val: k1,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Shl,
                        mode: ArithMode::Wrapping,
                        ty: i32t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: i32t.clone(),
                        val: k2,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::Shr,
                        mode: ArithMode::Wrapping,
                        ty: i32t,
                        lhs: 3,
                        rhs: 4,
                        site_id: 1,
                    },
                ],
                term: Terminator::Return(Some(5)),
            }],
            next_val: 6,
            ..Default::default()
        }
    }

    #[test]
    fn vrp_folds_non_overflowing_signed_shift_pair() {
        // (i32(x: i16) << 8) >> 12 -> i32(x) >> 4
        let mut f_shr = make_i16_shift_pair_fn(8, 12);
        assert!(vrp(&mut f_shr));
        assert!(f_shr.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                dst: 5,
                op: IrBinOp::Shr,
                lhs: 1,
                ..
            }
        )));
        assert!(
            f_shr.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 4, .. }))
        );

        // (i32(x: i16) << 8) >> 8 -> i32(x)
        let mut f_eq = make_i16_shift_pair_fn(8, 8);
        assert!(vrp(&mut f_eq));
        assert!(matches!(f_eq.blocks[0].term, Terminator::Return(Some(1))));

        // (i32(x: i16) << 8) >> 3 -> i32(x) << 5
        let mut f_shl = make_i16_shift_pair_fn(8, 3);
        assert!(vrp(&mut f_shl));
        assert!(f_shl.blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                dst: 5,
                op: IrBinOp::Shl,
                lhs: 1,
                ..
            }
        )));
        assert!(
            f_shl.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 5, .. }))
        );

        // (i32(x: i16) << 20) >> 24 overflows i32, so it must NOT fold.
        let mut f_ovf = make_i16_shift_pair_fn(20, 24);
        assert!(!vrp(&mut f_ovf));
    }

    #[test]
    fn issue970_vrp_folds_one_shl_01_and_skips_wider_ranges() {
        let u8t = IrType::Int(IntType::U8);
        let make_shift = |hi: i64| IrFunction {
            id: 0,
            name: "shl01".into(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
            ret_ty: u8t.clone(),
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
                            val: hi,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Le,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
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
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Shl,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 3,
                            rhs: 0,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(4)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(5)),
                },
            ],
            next_val: 6,
            ..Default::default()
        };

        let mut f01 = make_shift(1);
        assert!(vrp(&mut f01));
        assert!(f01.blocks[1].insts.iter().any(|i| matches!(
            i,
            IrInst::BinOp {
                dst: 4,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                lhs: 0,
                rhs: 3,
                ..
            }
        )));

        let mut f02 = make_shift(2);
        assert!(!vrp(&mut f02));
    }
}
