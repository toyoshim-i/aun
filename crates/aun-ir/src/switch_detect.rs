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

        while arms.len() < 256
            && !skip_blocks.contains(&cur_next)
            && pred_counts.get(&cur_next).copied().unwrap_or(0) == 1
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
        // Keep the longest profitable prefix. An outlying suffix is still
        // evaluated in source order on a miss, and may form its own table.
        let (mut lo, mut hi) = (u8::MAX, u8::MIN);
        let mut best = None;
        for (pos, (v, arm)) in arms.into_iter().enumerate() {
            if !seen_vals[v as usize] {
                seen_vals[v as usize] = true;
                dedup.push((v, arm));
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let span = usize::from(hi - lo) + 1;
            if dedup.len() >= min_arms && span <= max_span && dedup.len() * 2 >= span {
                best = Some((pos, dedup.len(), lo, span));
            }
        }
        if let Some((pos, count, min_v, span)) = best {
            if let Some(&suffix) = absorbed.get(pos) {
                cur_next = suffix;
                absorbed.truncate(pos);
                dedup.truncate(count);
            }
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

    out
}

/// Portable fallback lowering: rewrites every [`Terminator::Switch`] in `func` into a chain of
/// `BinOp::Eq` + `Terminator::Branch` blocks, preserving SSA `Phi` incoming predecessor edges.
pub fn lower_switches_in_fn(func: &mut IrFunction) -> bool {
    let has_switch = func
        .blocks
        .iter()
        .any(|bb| matches!(bb.term, Terminator::Switch(_)));
    if !has_switch {
        return false;
    }

    let mut next_bb_id = func.blocks.iter().map(|b| b.id).max().map_or(0, |m| m + 1);
    let mut new_blocks: Vec<BasicBlock> = Vec::new();
    // Tracks predecessor remaps `(old_pred, succ) -> new_pred` when a Switch case or default
    // is emitted from a freshly created test block instead of the original Switch block.
    let mut phi_remaps: Vec<(BlockId, BlockId, BlockId)> = Vec::new();

    for bb in &mut func.blocks {
        let Terminator::Switch(_) = bb.term else {
            continue;
        };
        let orig_bb_id = bb.id;
        let Terminator::Switch(sw) = std::mem::replace(&mut bb.term, Terminator::Unreachable)
        else {
            unreachable!()
        };

        if sw.cases.is_empty() {
            bb.term = Terminator::Goto(sw.default_bb);
            continue;
        }

        let mut cur_bb_id = orig_bb_id;
        let num_cases = sw.cases.len();
        for (idx, &(case_val, case_bb)) in sw.cases.iter().enumerate() {
            let is_last = idx + 1 == num_cases;
            let else_bb = if is_last {
                sw.default_bb
            } else {
                let id = next_bb_id;
                next_bb_id += 1;
                id
            };

            let c_val = func.next_val;
            func.next_val += 1;
            let cmp_val = func.next_val;
            func.next_val += 1;

            let insts = vec![
                IrInst::ConstInt {
                    dst: c_val,
                    ty: sw.ty.clone(),
                    val: case_val,
                },
                IrInst::BinOp {
                    dst: cmp_val,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: sw.ty.clone(),
                    lhs: sw.discr,
                    rhs: c_val,
                    site_id: 0,
                },
            ];
            let term = Terminator::Branch {
                cond: cmp_val,
                then_bb: case_bb,
                else_bb,
            };

            if cur_bb_id == orig_bb_id {
                bb.insts.extend(insts);
                bb.term = term;
            } else {
                phi_remaps.push((orig_bb_id, case_bb, cur_bb_id));
                if is_last {
                    phi_remaps.push((orig_bb_id, sw.default_bb, cur_bb_id));
                }
                new_blocks.push(BasicBlock {
                    id: cur_bb_id,
                    insts,
                    term,
                });
            }
            cur_bb_id = else_bb;
        }
    }

    func.blocks.extend(new_blocks);

    // Update Phi incoming predecessor edges when multiple cases of a Switch target the same
    // successor block or when the last case/default moved to a newly synthesized test block.
    if !phi_remaps.is_empty() {
        let mut by_succ: HashMap<(BlockId, BlockId), Vec<BlockId>> = HashMap::new();
        for (old_pred, succ, new_pred) in phi_remaps {
            by_succ.entry((old_pred, succ)).or_default().push(new_pred);
        }
        // Precompute which `(old_pred, succ)` edges still exist on the original switch heads.
        let mut orig_edges: HashSet<(BlockId, BlockId)> = HashSet::new();
        for b in &func.blocks {
            b.term.for_each_succ(|s| {
                orig_edges.insert((b.id, s));
            });
        }
        for bb in &mut func.blocks {
            let succ_id = bb.id;
            for inst in &mut bb.insts {
                let IrInst::Phi { incoming, .. } = inst else {
                    break;
                };
                let mut rebuilt = Vec::with_capacity(incoming.len());
                for &(pred, val) in incoming.iter() {
                    if let Some(new_preds) = by_succ.get(&(pred, succ_id)) {
                        if orig_edges.contains(&(pred, succ_id))
                            && !rebuilt.iter().any(|&(p, _)| p == pred)
                        {
                            rebuilt.push((pred, val));
                        }
                        for &np in new_preds {
                            if !rebuilt.iter().any(|&(p, _)| p == np) {
                                rebuilt.push((np, val));
                            }
                        }
                    } else {
                        rebuilt.push((pred, val));
                    }
                }
                *incoming = rebuilt;
            }
        }
    }

    true
}

/// Lowers all [`Terminator::Switch`] terminators across `program` into portable branch chains.
pub fn lower_switches_to_branches(program: &mut IrProgram) -> bool {
    let mut changed = false;
    for func in &mut program.functions {
        changed |= lower_switches_in_fn(func);
    }
    changed
}

/// Promotes dense `u8` equality branch chains in `program` into [`Terminator::Switch`].
pub fn promote_dense_u8_switches(
    program: &mut IrProgram,
    min_arms: usize,
    max_span: usize,
) -> usize {
    let mut promoted_total = 0usize;
    for fi in 0..program.functions.len() {
        let f = &program.functions[fi];
        if f.blocks.len() < min_arms + 1 {
            continue;
        }
        // Visit blocks in Reverse Postorder so switch heads are always discovered
        // before any dominated chain comparison blocks.
        let cfg = crate::cfg::Cfg::build(f);
        let order = cfg.rpo_indices();
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut use_counts: HashMap<ValueId, u32> = HashMap::new();
        let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
        let mut bid_to_idx: HashMap<BlockId, usize> = HashMap::new();
        for (bi, bb) in f.blocks.iter().enumerate() {
            bid_to_idx.insert(bb.id, bi);
            for inst in &bb.insts {
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    const_vals.insert(*dst, *val);
                }
                inst.for_each_use(|v| *use_counts.entry(v).or_default() += 1);
            }
            bb.term
                .for_each_use(|v| *use_counts.entry(v).or_default() += 1);
            bb.term
                .for_each_succ(|s| *pred_counts.entry(s).or_default() += 1);
        }

        let switches = detect_dense_u8_switches(
            program,
            f,
            order,
            &const_vals,
            &use_counts,
            &pred_counts,
            &bid_to_idx,
            min_arms,
            max_span,
            |inst| !matches!(inst, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }),
            |_, _, _| true,
            // Allow GVN-shared constants in absorbed chain blocks; any constant
            // still referenced outside the absorbed comparisons is hoisted into
            // `head_bb` (which strictly dominates every absorbed block).
            |_| true,
        );
        if switches.is_empty() {
            continue;
        }

        let f = &mut program.functions[fi];
        let mut absorbed_all: HashSet<BlockId> = HashSet::new();
        for sw in switches {
            let absorbed_set: HashSet<BlockId> = sw.absorbed_blocks.iter().copied().collect();
            // Skip promotion if any target block has a Phi whose incoming values differ between
            // `head_bb` and absorbed intermediate blocks.
            let mut phi_safe = true;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    let IrInst::Phi { incoming, .. } = inst else {
                        break;
                    };
                    let mut vals_from_chain: Vec<ValueId> = Vec::new();
                    for &(p, v) in incoming {
                        if p == sw.head_bb || absorbed_set.contains(&p) {
                            vals_from_chain.push(v);
                        }
                    }
                    if vals_from_chain.len() > 1 && vals_from_chain.windows(2).any(|w| w[0] != w[1])
                    {
                        phi_safe = false;
                        break;
                    }
                }
                if !phi_safe {
                    break;
                }
            }
            if !phi_safe {
                continue;
            }

            let Some(&head_idx) = bid_to_idx.get(&sw.head_bb) else {
                continue;
            };

            // Hoist any `ConstInt`/`ConstBool` from absorbed blocks that may still be
            // referenced by switch arms or downstream blocks (e.g. GVN-deduplicated constants).
            let mut hoisted_consts: Vec<IrInst> = Vec::new();
            for &abs_id in &sw.absorbed_blocks {
                let Some(&abs_idx) = bid_to_idx.get(&abs_id) else {
                    continue;
                };
                let abs_bb = &f.blocks[abs_idx];
                let Terminator::Branch { cond: c_cond, .. } = abs_bb.term else {
                    continue;
                };
                let mut cmp_operands: (Option<ValueId>, Option<ValueId>) = (None, None);
                for inst in &abs_bb.insts {
                    if let IrInst::BinOp { dst, lhs, rhs, .. } = inst
                        && *dst == c_cond
                    {
                        cmp_operands = (Some(*lhs), Some(*rhs));
                        break;
                    }
                }
                for inst in &abs_bb.insts {
                    if let IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } = inst {
                        let uses = use_counts.get(dst).copied().unwrap_or(0);
                        let sole_cmp_use = uses == 1
                            && (cmp_operands.0 == Some(*dst) || cmp_operands.1 == Some(*dst));
                        if uses > 0 && !sole_cmp_use {
                            hoisted_consts.push(inst.clone());
                        }
                    }
                }
            }

            // Preserve the exact 1-byte scrutinee type and drop the head block's dead
            // comparison (plus its single-use constant operand, if defined in `head_bb`).
            let (switch_ty, dead_head_const) = match &f.blocks[head_idx].insts[sw.cond_idx] {
                IrInst::BinOp { ty, lhs, rhs, .. } => {
                    let k_val = if *lhs == sw.scrutinee_val { *rhs } else { *lhs };
                    let dead_k =
                        (use_counts.get(&k_val).copied().unwrap_or(0) == 1).then_some(k_val);
                    (ty.clone(), dead_k)
                }
                _ => (IrType::Int(IntType::U8), None),
            };
            f.blocks[head_idx].insts.remove(sw.cond_idx);
            if let Some(dk) = dead_head_const {
                f.blocks[head_idx].insts.retain(|inst| {
                    !(matches!(inst, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                        && inst.dst() == Some(dk))
                });
            }
            f.blocks[head_idx].insts.extend(hoisted_consts);

            let mut cases: Vec<(i64, BlockId)> = Vec::new();
            for (off, &tgt) in sw.targets.iter().enumerate() {
                if tgt != sw.default_bb {
                    cases.push((i64::from(sw.min_v) + off as i64, tgt));
                }
            }
            f.blocks[head_idx].term = Terminator::Switch(Box::new(SwitchTerm {
                discr: sw.scrutinee_val,
                ty: switch_ty,
                cases,
                default_bb: sw.default_bb,
            }));

            // Rewrite Phi predecessors from absorbed blocks to `sw.head_bb`.
            for bb in &mut f.blocks {
                for inst in &mut bb.insts {
                    let IrInst::Phi { incoming, .. } = inst else {
                        break;
                    };
                    let mut rebuilt: Vec<(BlockId, ValueId)> = Vec::with_capacity(incoming.len());
                    for &(p, v) in incoming.iter() {
                        let mapped = if absorbed_set.contains(&p) {
                            sw.head_bb
                        } else {
                            p
                        };
                        if !rebuilt.iter().any(|&(ep, _)| ep == mapped) {
                            rebuilt.push((mapped, v));
                        }
                    }
                    *incoming = rebuilt;
                }
            }
            absorbed_all.extend(absorbed_set);
            promoted_total += 1;
        }

        if !absorbed_all.is_empty() {
            f.blocks.retain(|b| !absorbed_all.contains(&b.id));
        }
    }
    promoted_total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;

    #[test]
    fn switch_promote_and_portable_lower_roundtrip_verifies_cleanly() {
        let u8t = IrType::Int(IntType::U8);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "dispatch".into(),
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
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 10,
                        else_bb: 1,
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
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 3,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 11,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u8t.clone(),
                            val: 2,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 12,
                        else_bb: 13,
                    },
                },
                BasicBlock {
                    id: 10,
                    insts: vec![IrInst::ConstInt {
                        dst: 10,
                        ty: u8t.clone(),
                        val: 10,
                    }],
                    term: Terminator::Goto(20),
                },
                BasicBlock {
                    id: 11,
                    insts: vec![IrInst::ConstInt {
                        dst: 11,
                        ty: u8t.clone(),
                        val: 20,
                    }],
                    term: Terminator::Goto(20),
                },
                BasicBlock {
                    id: 12,
                    insts: vec![IrInst::ConstInt {
                        dst: 12,
                        ty: u8t.clone(),
                        val: 30,
                    }],
                    term: Terminator::Goto(20),
                },
                BasicBlock {
                    id: 13,
                    insts: vec![IrInst::ConstInt {
                        dst: 13,
                        ty: u8t.clone(),
                        val: 99,
                    }],
                    term: Terminator::Goto(20),
                },
                BasicBlock {
                    id: 20,
                    insts: vec![IrInst::Phi {
                        dst: 20,
                        ty: u8t,
                        incoming: vec![(10, 10), (11, 11), (12, 12), (13, 13)],
                    }],
                    term: Terminator::Return(Some(20)),
                },
            ],
            next_val: 21,
            ..IrFunction::default()
        });

        // A sparse suffix stays reachable via the dense prefix's default.
        let mut sparse = prog.clone();
        if let IrInst::ConstInt { val, .. } = &mut sparse.functions[0].blocks[2].insts[0] {
            *val = 200;
        }
        assert_eq!(promote_dense_u8_switches(&mut sparse, 2, 16), 1);
        assert!(
            matches!(&sparse.functions[0].blocks[0].term,Terminator::Switch(sw) if sw.default_bb==2 && sw.cases.len()==2)
        );
        verify_program(&sparse).unwrap();

        assert_eq!(promote_dense_u8_switches(&mut prog, 3, 16), 1);
        assert!(matches!(
            prog.functions[0].blocks[0].term,
            Terminator::Switch(_)
        ));
        verify_program(&prog).expect("promoted Switch must verify");

        assert!(lower_switches_to_branches(&mut prog));
        assert!(
            !prog.functions[0]
                .blocks
                .iter()
                .any(|b| matches!(b.term, Terminator::Switch(_)))
        );
        verify_program(&prog).expect("lowered Switch branch chain must verify");
    }

    #[test]
    fn promote_dense_u8_switches_hoists_gvn_shared_constants_into_head_bb() {
        let u8t = IrType::Int(IntType::U8);
        let mut prog = IrProgram::default();
        prog.functions.push(IrFunction {
            id: 0,
            name: "gvn_switch".into(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "op".into(), u8t.clone(), false)],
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
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 10,
                        else_bb: 1,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        // Simulates GVN sharing `v3 = ConstInt(1)` between bb1's Eq and arm bb11!
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 3,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 11,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u8t.clone(),
                            val: 2,
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 12,
                        else_bb: 13,
                    },
                },
                BasicBlock {
                    id: 10,
                    insts: vec![IrInst::ConstInt {
                        dst: 10,
                        ty: u8t.clone(),
                        val: 40,
                    }],
                    term: Terminator::Return(Some(10)),
                },
                BasicBlock {
                    id: 11,
                    insts: vec![IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 3, // references v3 defined in absorbed bb1!
                        site_id: 0,
                    }],
                    term: Terminator::Return(Some(11)),
                },
                BasicBlock {
                    id: 12,
                    insts: vec![IrInst::ConstInt {
                        dst: 12,
                        ty: u8t.clone(),
                        val: 60,
                    }],
                    term: Terminator::Return(Some(12)),
                },
                BasicBlock {
                    id: 13,
                    insts: vec![IrInst::ConstInt {
                        dst: 13,
                        ty: u8t,
                        val: 99,
                    }],
                    term: Terminator::Return(Some(13)),
                },
            ],
            next_val: 14,
            ..IrFunction::default()
        });

        assert_eq!(promote_dense_u8_switches(&mut prog, 3, 16), 1);
        assert!(matches!(
            prog.functions[0].blocks[0].term,
            Terminator::Switch(_)
        ));
        // v3 must have been hoisted into bb0 so bb11's use still dominates & verifies.
        assert!(
            prog.functions[0].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { dst: 3, val: 1, .. }))
        );
        verify_program(&prog).expect("Switch with hoisted GVN constant must verify");
    }
}
