//! Target-independent MIR CFG dense `u8` switch / jump-table discovery.
use crate::*;
use std::collections::{HashMap, HashSet};

/// A detected dense `u8` equality-chain switch rooted at `head_bb` that can be
/// lowered directly into an O(1) jump table by any backend.
#[derive(Debug, Clone)]
pub struct DenseU8Switch {
    pub head_bb: BlockId,
    /// Index of the head block's `Eq`/`Ne` compare instruction feeding `Terminator::Branch`.
    pub cond_idx: usize,
    /// The `u8` scrutinee SSA value tested across all arms.
    pub scrutinee_val: ValueId,
    /// Minimum matched case value (`targets[v - min_v]` is the arm target).
    pub min_v: u8,
    /// Fallthrough / default target for out-of-range or sparse-hole cases.
    pub default_bb: BlockId,
    /// Dense target table of length `max_v - min_v + 1`.
    pub targets: Vec<BlockId>,
    /// Intermediate comparison blocks absorbed into the jump table (can be skipped in codegen).
    pub absorbed_blocks: Vec<BlockId>,
}

/// Scans `func` in `order` for dense `u8` `Eq`/`Ne` branch chains meeting the
/// given density criteria (`dedup.len() >= min_arms`, `span <= max_span`,
/// `dedup.len() * 2 >= span`).
///
/// Backends pass:
/// - `is_side_effect`: whether an instruction between `cond_idx` and block end has side effects.
/// - `scrutinee_preserved`: whether `scrutinee_val` remains live/unclobbered through `bb.insts[cond_idx + 1..]`.
/// - `const_ok_in_chain`: whether a `ConstInt`/`ConstBool` inside an absorbed chain block is safe to elide.
#[allow(clippy::too_many_arguments)]
pub fn detect_dense_u8_switches(
    program: &IrProgram,
    func: &IrFunction,
    order: &[usize],
    const_vals: &HashMap<ValueId, i64>,
    use_counts: &HashMap<ValueId, u32>,
    pred_counts: &HashMap<BlockId, usize>,
    bid_to_idx: &HashMap<BlockId, usize>,
    min_arms: usize,
    max_span: usize,
    is_side_effect: impl Fn(&IrInst) -> bool,
    scrutinee_preserved: impl Fn(BlockId, usize, ValueId) -> bool,
    const_ok_in_chain: impl Fn(ValueId) -> bool,
) -> Vec<DenseU8Switch> {
    let mut val_load_slot: HashMap<ValueId, SlotId> = HashMap::new();
    let mut val_store_slot: HashMap<ValueId, SlotId> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    val_load_slot.insert(*dst, *slot);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    val_store_slot.insert(*val, *slot);
                }
                _ => {}
            }
        }
    }

    let mut out = Vec::new();
    let mut skip_blocks: HashSet<BlockId> = HashSet::new();

    for &bb_idx in order {
        let bb0 = &func.blocks[bb_idx];
        if skip_blocks.contains(&bb0.id) {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb0.term
        else {
            continue;
        };
        if use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            continue;
        }
        let mut cond_idx = None;
        let mut clean = true;
        for i in (0..bb0.insts.len()).rev() {
            if bb0.insts[i].dst() == Some(cond) {
                cond_idx = Some(i);
                break;
            }
            if is_side_effect(&bb0.insts[i]) {
                clean = false;
                break;
            }
        }
        let Some(ci0) = cond_idx else { continue };
        if !clean {
            continue;
        }
        let IrInst::BinOp {
            op: op0 @ (IrBinOp::Eq | IrBinOp::Ne),
            lhs: lhs0,
            rhs: rhs0,
            ty: ty0,
            ..
        } = &bb0.insts[ci0]
        else {
            continue;
        };
        if program.type_size(ty0) != 1 {
            continue;
        }
        let Some((scrut_val, k0)) = (match (const_vals.get(lhs0), const_vals.get(rhs0)) {
            (None, Some(&c)) if (0..=255).contains(&c) => Some((*lhs0, c as u8)),
            (Some(&c), None) if (0..=255).contains(&c) => Some((*rhs0, c as u8)),
            _ => None,
        }) else {
            continue;
        };
        if !scrutinee_preserved(bb0.id, ci0, scrut_val) {
            continue;
        }
        let scrut_slot = val_load_slot
            .get(&scrut_val)
            .or_else(|| val_store_slot.get(&scrut_val))
            .copied();
        let (arm0, mut cur_next) = if *op0 == IrBinOp::Eq {
            (then_bb, else_bb)
        } else {
            (else_bb, then_bb)
        };
        let mut arms: Vec<(u8, BlockId)> = vec![(k0, arm0)];
        let mut absorbed: Vec<BlockId> = Vec::new();
        let mut visited: HashSet<BlockId> = HashSet::new();
        visited.insert(bb0.id);

        while pred_counts.get(&cur_next).copied().unwrap_or(0) == 1
            && !visited.contains(&cur_next)
            && let Some(&cidx) = bid_to_idx.get(&cur_next)
        {
            let cbb = &func.blocks[cidx];
            let Terminator::Branch {
                cond: c_cond,
                then_bb: c_then,
                else_bb: c_else,
            } = cbb.term
            else {
                break;
            };
            if use_counts.get(&c_cond).copied().unwrap_or(0) != 1 {
                break;
            }
            let mut c_cmp: Option<(IrBinOp, ValueId, ValueId)> = None;
            let mut c_ok = true;
            for inst in &cbb.insts {
                match inst {
                    IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                        if !const_ok_in_chain(*dst) {
                            c_ok = false;
                            break;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if scrut_slot != Some(*slot)
                            || use_counts.get(dst).copied().unwrap_or(0) != 1
                        {
                            c_ok = false;
                            break;
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: op @ (IrBinOp::Eq | IrBinOp::Ne),
                        lhs,
                        rhs,
                        ty,
                        ..
                    } if *dst == c_cond && program.type_size(ty) == 1 => {
                        c_cmp = Some((*op, *lhs, *rhs));
                    }
                    _ => {
                        c_ok = false;
                        break;
                    }
                }
            }
            let Some((cop, clhs, crhs)) = c_cmp else {
                break;
            };
            if !c_ok {
                break;
            }
            let Some((c_scrut, ck)) = (match (const_vals.get(&clhs), const_vals.get(&crhs)) {
                (None, Some(&c)) if (0..=255).contains(&c) => Some((clhs, c as u8)),
                (Some(&c), None) if (0..=255).contains(&c) => Some((crhs, c as u8)),
                _ => None,
            }) else {
                break;
            };
            let same_scrut = c_scrut == scrut_val
                || (scrut_slot.is_some() && val_load_slot.get(&c_scrut).copied() == scrut_slot);
            if !same_scrut {
                break;
            }
            let (c_arm, next_after) = if cop == IrBinOp::Eq {
                (c_then, c_else)
            } else {
                (c_else, c_then)
            };
            visited.insert(cur_next);
            absorbed.push(cur_next);
            arms.push((ck, c_arm));
            cur_next = next_after;
        }

        let mut dedup: Vec<(u8, BlockId)> = Vec::new();
        let mut seen_vals = [false; 256];
        for (v, arm) in arms {
            if !seen_vals[v as usize] {
                seen_vals[v as usize] = true;
                dedup.push((v, arm));
            }
        }
        if dedup.len() >= min_arms {
            let min_v = dedup.iter().map(|&(v, _)| v).min().unwrap();
            let max_v = dedup.iter().map(|&(v, _)| v).max().unwrap();
            let span = (max_v as usize - min_v as usize) + 1;
            if span <= max_span && dedup.len() * 2 >= span {
                let mut targets = vec![cur_next; span];
                for (v, arm) in dedup {
                    targets[(v - min_v) as usize] = arm;
                }
                for &b_id in &absorbed {
                    skip_blocks.insert(b_id);
                }
                out.push(DenseU8Switch {
                    head_bb: bb0.id,
                    cond_idx: ci0,
                    scrutinee_val: scrut_val,
                    min_v,
                    default_bb: cur_next,
                    targets,
                    absorbed_blocks: absorbed,
                });
            }
        }
    }

    out
}
