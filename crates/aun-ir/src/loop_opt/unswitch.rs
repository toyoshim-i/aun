//! Loop unswitching for `#[hot]` functions: a branch inside an innermost loop on a condition
//! computed outside the loop is hoisted in front of the loop, and the loop is duplicated so each
//! copy runs only one arm (#521).

use crate::cfg::Cfg;
use crate::licm::ensure_loop_preheader;
use crate::{
    BasicBlock, BlockId, BranchHint, IrBinOp, IrFunction, IrInst, IrUnOp, Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Largest loop (in instructions, all blocks) duplicated by single-branch unswitching.
const MAX_LOOP_INSTS: usize = 128;

/// Largest `#[hot]` loop specialized once via a conjunctive guard over multiple invariant flags (#520).
const MAX_CONJUNCTIVE_LOOP_INSTS: usize = 256;

fn clonable(inst: &IrInst) -> bool {
    !matches!(
        inst,
        IrInst::InlineAsm { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
    )
}

struct Candidate {
    header: BlockId,
    body: BTreeSet<BlockId>,
    /// Single-branch unswitching splits into both `then` and `else` copies (`branches.len() == 1`,
    /// `conjunctive == false`). Conjunctive unswitching specializes one fast-path copy for all
    /// `(branch_bb, cond, then_bb, else_bb, prefer_then)` while leaving the original loop as
    /// fallback (`conjunctive == true`).
    branches: Vec<(BlockId, ValueId, BlockId, BlockId, bool)>,
    conjunctive: bool,
}

/// Harvests programmer-annotated `likely`/`unlikely` truth polarities from blocks outside `body`
/// (including short-circuit `&&` chains sharing a common failure target, #520).
fn collect_likely_polarities(
    func: &IrFunction,
    cfg: &Cfg,
    idx: &HashMap<BlockId, usize>,
    body: &BTreeSet<BlockId>,
) -> HashMap<ValueId, bool> {
    let mut defs: HashMap<ValueId, &IrInst> = HashMap::new();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                defs.insert(d, inst);
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
        }
    }
    let mut out: HashMap<ValueId, bool> = HashMap::new();
    let mut queue: Vec<(ValueId, bool)> = Vec::new();

    for (&bid, &hint) in &func.branch_hints {
        if body.contains(&bid) {
            continue;
        }
        let Some(&bi) = idx.get(&bid) else { continue };
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[bi].term
        else {
            continue;
        };
        let want_then = matches!(hint, BranchHint::Likely);
        queue.push((cond, want_then));
        let fail_target = if want_then { else_bb } else { then_bb };
        // Walk backward along a single-predecessor short-circuit chain sharing `fail_target`.
        let mut cur = bid;
        for _ in 0..16 {
            let preds = cfg.preds(cur);
            if preds.len() != 1 || body.contains(&preds[0]) {
                break;
            }
            let pred = preds[0];
            let Some(&pi) = idx.get(&pred) else { break };
            let Terminator::Branch {
                cond: pc,
                then_bb: pt,
                else_bb: pe,
            } = func.blocks[pi].term
            else {
                break;
            };
            if pt == cur && pe == fail_target {
                queue.push((pc, true));
                cur = pred;
            } else if pe == cur && pt == fail_target {
                queue.push((pc, false));
                cur = pred;
            } else {
                break;
            }
        }
    }

    while let Some((v, want)) = queue.pop() {
        if out.contains_key(&v) {
            continue;
        }
        out.insert(v, want);
        match defs.get(&v).copied() {
            Some(IrInst::UnOp {
                op: IrUnOp::Not,
                val,
                ..
            }) => queue.push((*val, !want)),
            Some(IrInst::BinOp {
                op: IrBinOp::Eq,
                lhs,
                rhs,
                ..
            }) => {
                if consts.get(rhs) == Some(&0) {
                    queue.push((*lhs, !want));
                } else if consts.get(lhs) == Some(&0) {
                    queue.push((*rhs, !want));
                }
            }
            Some(IrInst::BinOp {
                op: IrBinOp::Ne,
                lhs,
                rhs,
                ..
            }) => {
                if consts.get(rhs) == Some(&0) {
                    queue.push((*lhs, want));
                } else if consts.get(lhs) == Some(&0) {
                    queue.push((*rhs, want));
                }
            }
            Some(IrInst::BinOp {
                op: IrBinOp::BitAnd,
                lhs,
                rhs,
                ..
            }) if want => {
                queue.push((*lhs, true));
                queue.push((*rhs, true));
            }
            Some(IrInst::BinOp {
                op: IrBinOp::BitOr,
                lhs,
                rhs,
                ..
            }) if !want => {
                queue.push((*lhs, false));
                queue.push((*rhs, false));
            }
            _ => {}
        }
    }
    out
}

/// Scores an arm of an invariant branch `(side_effects, inst_count)` over its exclusive
/// dominated blocks in `body`; lower is preferred for hot-path specialization.
fn arm_side_effect_score(
    func: &IrFunction,
    cfg: &Cfg,
    idx: &HashMap<BlockId, usize>,
    body: &BTreeSet<BlockId>,
    arm_bb: BlockId,
) -> (usize, usize) {
    let mut effects = 0usize;
    let mut insts = 0usize;
    for &b in body {
        if !cfg.dominates(arm_bb, b) {
            continue;
        }
        let bb = &func.blocks[idx[&b]];
        insts += bb.insts.len();
        for inst in &bb.insts {
            if matches!(
                inst,
                IrInst::StorePtr { .. }
                    | IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
            ) {
                effects += 1;
            }
        }
    }
    (effects, insts)
}

fn find_candidate(
    func: &IrFunction,
    cfg: &Cfg,
    conjunctive_done: &HashSet<BlockId>,
) -> Option<Candidate> {
    let entry = cfg.entry_block()?;
    let mut by_header: HashMap<BlockId, (usize, BTreeSet<BlockId>)> = HashMap::new();
    for nl in cfg.natural_loops() {
        let e = by_header.entry(nl.header).or_default();
        e.0 += 1;
        e.1.extend(&nl.body);
    }
    let headers: HashSet<BlockId> = by_header.keys().copied().collect();
    let idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_block.insert(d, bb.id);
            }
        }
    }
    let mut loops: Vec<(BlockId, BTreeSet<BlockId>)> = by_header
        .into_iter()
        .filter(|(h, (_, body))| *h != entry && body.iter().all(|b| b == h || !headers.contains(b)))
        .map(|(h, (_, body))| (h, body))
        .collect();
    loops.sort_by_key(|(h, _)| *h);

    'loops: for (header, body) in loops {
        let mut n_insts = 0usize;
        for &b in &body {
            let bb = &func.blocks[*idx.get(&b)?];
            n_insts += bb.insts.len();
            if !bb.insts.iter().all(clonable) {
                continue 'loops;
            }
        }
        if n_insts > MAX_CONJUNCTIVE_LOOP_INSTS {
            continue;
        }
        let in_body = |v: ValueId| def_block.get(&v).is_some_and(|b| body.contains(b));
        // Values defined in the loop may only leave it through Phis of exit blocks whose
        // incoming edge comes from the loop; those get a matching edge from the copy.
        for bb in &func.blocks {
            if body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    if incoming
                        .iter()
                        .any(|&(p, v)| in_body(v) && !body.contains(&p))
                    {
                        continue 'loops;
                    }
                } else {
                    let mut esc = false;
                    inst.for_each_use(|u| esc |= in_body(u));
                    if esc {
                        continue 'loops;
                    }
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if in_body(v) => {
                    continue 'loops;
                }
                _ => {}
            }
        }
        let mut inv_branches: Vec<(BlockId, ValueId, BlockId, BlockId)> = Vec::new();
        for &b in &body {
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = func.blocks[idx[&b]].term
            else {
                continue;
            };
            if then_bb == else_bb
                || !body.contains(&then_bb)
                || !body.contains(&else_bb)
                || in_body(cond)
            {
                continue;
            }
            inv_branches.push((b, cond, then_bb, else_bb));
        }
        if inv_branches.is_empty() {
            continue;
        }
        let unique_conds: HashSet<ValueId> = inv_branches.iter().map(|&(_, c, _, _)| c).collect();
        if unique_conds.len() == 1 && n_insts <= MAX_LOOP_INSTS {
            let (branch_bb, cond, then_bb, else_bb) = inv_branches[0];
            return Some(Candidate {
                header,
                body,
                branches: vec![(branch_bb, cond, then_bb, else_bb, true)],
                conjunctive: false,
            });
        }
        // Hot loop with >= 2 distinct invariant flags (`<= 256` insts): specialize once with a
        // conjunctive guard over all loop-invariant branches to avoid 2^k code explosion (#520).
        if unique_conds.len() < 2 || conjunctive_done.contains(&header) {
            continue;
        }
        let likely = collect_likely_polarities(func, cfg, &idx, &body);
        let mut pref_by_cond: HashMap<ValueId, bool> = HashMap::new();
        for &(_, cond, then_bb, else_bb) in &inv_branches {
            pref_by_cond.entry(cond).or_insert_with(|| {
                if let Some(&want) = likely.get(&cond) {
                    return want;
                }
                let then_sc = arm_side_effect_score(func, cfg, &idx, &body, then_bb);
                let else_sc = arm_side_effect_score(func, cfg, &idx, &body, else_bb);
                then_sc <= else_sc
            });
        }
        let branches = inv_branches
            .into_iter()
            .map(|(b, c, t, e)| (b, c, t, e, pref_by_cond[&c]))
            .collect();
        return Some(Candidate {
            header,
            body,
            branches,
            conjunctive: true,
        });
    }
    None
}

/// Unswitches one loop-invariant branch out of an innermost loop of a `#[hot]` function.
/// Returns whether the function changed.
pub fn unswitch_hot_invariant_loop_branches(func: &mut IrFunction) -> bool {
    let mut done = HashSet::new();
    unswitch_hot_invariant_loop_branches_tracking(func, &mut done)
}

/// Same as [`unswitch_hot_invariant_loop_branches`], tracking fallback loop headers that
/// already received conjunctive specialization in `conjunctive_done`.
pub fn unswitch_hot_invariant_loop_branches_tracking(
    func: &mut IrFunction,
    conjunctive_done: &mut HashSet<BlockId>,
) -> bool {
    if !func.is_hot || func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let Some(cand) = find_candidate(func, &cfg, conjunctive_done) else {
        return false;
    };
    if cand.conjunctive {
        conjunctive_done.insert(cand.header);
    }
    let Some(pre) = ensure_loop_preheader(func, &cfg, cand.header, &cand.body) else {
        return false;
    };
    let idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    if !matches!(func.blocks[idx[&pre]].term, Terminator::Goto(t) if t == cand.header) {
        return false;
    }

    let mut next_block = func.blocks.iter().map(|b| b.id).max().map_or(0, |m| m + 1);
    let bmap: HashMap<BlockId, BlockId> = cand
        .body
        .iter()
        .map(|&b| {
            let nb = next_block;
            next_block += 1;
            (b, nb)
        })
        .collect();
    let mut vmap: HashMap<ValueId, ValueId> = HashMap::new();
    for &b in &cand.body {
        for inst in &func.blocks[idx[&b]].insts {
            if let Some(d) = inst.dst() {
                vmap.insert(d, func.next_val);
                func.next_val += 1;
            }
        }
    }
    let rv = |v: ValueId| vmap.get(&v).copied().unwrap_or(v);
    let rb = |b: BlockId| bmap.get(&b).copied().unwrap_or(b);

    let mut clones = Vec::with_capacity(cand.body.len());
    for &b in &cand.body {
        let mut bb = func.blocks[idx[&b]].clone();
        bb.id = bmap[&b];
        for inst in &mut bb.insts {
            if let Some(d) = inst.dst_mut() {
                *d = rv(*d);
            }
            inst.for_each_use_mut(|u| *u = rv(*u));
            if let IrInst::Phi { incoming, .. } = inst {
                for (p, _) in incoming.iter_mut() {
                    *p = rb(*p);
                }
            }
        }
        bb.term = match bb.term {
            Terminator::Goto(t) => Terminator::Goto(rb(t)),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => Terminator::Branch {
                cond: rv(cond),
                then_bb: rb(then_bb),
                else_bb: rb(else_bb),
            },
            Terminator::Return(v) => Terminator::Return(v.map(rv)),
            Terminator::Unreachable => Terminator::Unreachable,
        };
        clones.push(bb);
    }

    // Exit-block Phis gain the copy's edges.
    for bb in &mut func.blocks {
        if cand.body.contains(&bb.id) {
            continue;
        }
        for inst in &mut bb.insts {
            let IrInst::Phi { incoming, .. } = inst else {
                break;
            };
            let extra: Vec<(BlockId, ValueId)> = incoming
                .iter()
                .filter(|(p, _)| cand.body.contains(p))
                .map(|&(p, v)| (rb(p), rv(v)))
                .collect();
            incoming.extend(extra);
        }
    }
    for (&old, &new) in &bmap {
        if let Some(&n) = func.loop_bounds.get(&old) {
            func.loop_bounds.insert(new, n);
        }
        if let Some(&h) = func.branch_hints.get(&old) {
            func.branch_hints.insert(new, h);
        }
    }

    if !cand.conjunctive {
        let (branch_bb, cond, then_bb, else_bb, _) = cand.branches[0];
        // The original loop runs the `then` arm, the copy the `else` arm.
        func.blocks[idx[&branch_bb]].term = Terminator::Goto(then_bb);
        let clone_branch = bmap[&branch_bb];
        for bb in &mut clones {
            if bb.id == clone_branch {
                bb.term = Terminator::Goto(rb(else_bb));
            }
        }
        func.blocks[idx[&pre]].term = Terminator::Branch {
            cond,
            then_bb: cand.header,
            else_bb: bmap[&cand.header],
        };
        func.blocks.extend(clones);
    } else {
        // Conjunctive specialization: fold all invariant branches in the specialized clone and
        // emit a short-circuit guard chain `pre -> check_1 -> ... -> spec_header` with any
        // mismatch routed through `orig_pre -> cand.header` (preserving single preheaders).
        let fold_map: HashMap<BlockId, BlockId> = cand
            .branches
            .iter()
            .map(|&(b, _, t, e, pref)| (bmap[&b], rb(if pref { t } else { e })))
            .collect();
        for bb in &mut clones {
            if let Some(&target) = fold_map.get(&bb.id) {
                bb.term = Terminator::Goto(target);
            }
        }
        let mut unique_guards: Vec<(ValueId, bool)> = Vec::new();
        let mut seen_conds: HashSet<ValueId> = HashSet::new();
        for &(_, cond, _, _, pref) in &cand.branches {
            if seen_conds.insert(cond) {
                unique_guards.push((cond, pref));
            }
        }
        let orig_pre_id = next_block;
        next_block += 1;
        let mut check_ids = vec![pre];
        for _ in 1..unique_guards.len() {
            check_ids.push(next_block);
            next_block += 1;
        }
        let spec_pre_id = *check_ids.last().unwrap();
        let spec_header = bmap[&cand.header];

        // Update Phi incoming preheader labels on both the fallback header and specialized header.
        for inst in &mut func.blocks[idx[&cand.header]].insts {
            if let IrInst::Phi { incoming, .. } = inst {
                for (p, _) in incoming.iter_mut() {
                    if *p == pre {
                        *p = orig_pre_id;
                    }
                }
            }
        }
        for bb in &mut clones {
            if bb.id == spec_header {
                for inst in &mut bb.insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for (p, _) in incoming.iter_mut() {
                            if *p == pre {
                                *p = spec_pre_id;
                            }
                        }
                    }
                }
            }
        }

        let mut guard_blocks: Vec<BasicBlock> = Vec::with_capacity(unique_guards.len());
        guard_blocks.push(BasicBlock {
            id: orig_pre_id,
            insts: Vec::new(),
            term: Terminator::Goto(cand.header),
        });
        for (i, &(cond, pref)) in unique_guards.iter().enumerate() {
            let next_ok = if i + 1 == unique_guards.len() {
                spec_header
            } else {
                check_ids[i + 1]
            };
            let term = if pref {
                Terminator::Branch {
                    cond,
                    then_bb: next_ok,
                    else_bb: orig_pre_id,
                }
            } else {
                Terminator::Branch {
                    cond,
                    then_bb: orig_pre_id,
                    else_bb: next_ok,
                }
            };
            if i == 0 {
                func.blocks[idx[&pre]].term = term;
            } else {
                guard_blocks.push(BasicBlock {
                    id: check_ids[i],
                    insts: Vec::new(),
                    term,
                });
            }
        }
        func.blocks.extend(guard_blocks);
        func.blocks.extend(clones);
    }
    // Drops the arms that became unreachable and trims their Phi edges.
    let _ = crate::sccp::sccp(func);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;
    use crate::{ArithMode, IntType, IrProgram, IrType, LocalSlot};

    #[test]
    fn conjunctive_unswitch_specializes_multi_flag_hot_loop_once() {
        let u32t = IrType::Int(IntType::U32);
        let boolt = IrType::Bool;
        // Loop with two invariant flags (`flag_a`, `flag_b`) inside a hot function.
        // Entry has a `Likely` hint on `flag_a`, and `flag_b`'s `then` arm has fewer side effects
        // (no `StorePtr`), so conjunctive unswitch specializes `(flag_a = true, flag_b = true)`.
        let mut func = IrFunction {
            id: 0,
            name: "hot_multi".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: true,
            branch_hints: HashMap::from([(0, BranchHint::Likely)]),
            param_count: 3,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "flag_a".into(),
                    ty: boolt.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "flag_b".into(),
                    ty: boolt.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 2,
                    name: "out".into(),
                    ty: u32t.clone(),
                    mutable: false,
                },
            ],
            ret_ty: u32t.clone(),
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
                            ty: boolt.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: boolt,
                        },
                        IrInst::LoadLocal {
                            dst: 2,
                            slot: 2,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u32t.clone(),
                            val: 1,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u32t.clone(),
                            val: 8,
                        },
                        IrInst::ConstInt {
                            dst: 6,
                            ty: u32t.clone(),
                            val: 2,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 0,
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
                    insts: vec![],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::Phi {
                            dst: 10,
                            ty: u32t.clone(),
                            incoming: vec![(2, 3), (8, 17)],
                        },
                        IrInst::Phi {
                            dst: 11,
                            ty: u32t.clone(),
                            incoming: vec![(2, 3), (8, 16)],
                        },
                        IrInst::BinOp {
                            dst: 12,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Checked,
                            ty: u32t.clone(),
                            lhs: 10,
                            rhs: 5,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 12,
                        then_bb: 4,
                        else_bb: 9,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 5,
                        else_bb: 6,
                    },
                },
                BasicBlock {
                    id: 5,
                    insts: vec![IrInst::BinOp {
                        dst: 13,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 11,
                        rhs: 4,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(7),
                },
                BasicBlock {
                    id: 6,
                    insts: vec![IrInst::BinOp {
                        dst: 14,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 11,
                        rhs: 6,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(7),
                },
                BasicBlock {
                    id: 7,
                    insts: vec![IrInst::Phi {
                        dst: 15,
                        ty: u32t.clone(),
                        incoming: vec![(5, 13), (6, 14)],
                    }],
                    term: Terminator::Branch {
                        cond: 1,
                        then_bb: 8,
                        else_bb: 10,
                    },
                },
                BasicBlock {
                    id: 10,
                    insts: vec![IrInst::StorePtr {
                        addr: 2,
                        val: 15,
                        ty: u32t.clone(),
                        volatile: false,
                    }],
                    term: Terminator::Goto(8),
                },
                BasicBlock {
                    id: 8,
                    insts: vec![
                        IrInst::Phi {
                            dst: 16,
                            ty: u32t.clone(),
                            incoming: vec![(7, 15), (10, 15)],
                        },
                        IrInst::BinOp {
                            dst: 17,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 10,
                            rhs: 4,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 9,
                    insts: vec![IrInst::Phi {
                        dst: 18,
                        ty: u32t,
                        incoming: vec![(3, 11)],
                    }],
                    term: Terminator::Return(Some(18)),
                },
            ],
            next_val: 19,
        };
        let mut done = HashSet::new();
        assert!(unswitch_hot_invariant_loop_branches_tracking(
            &mut func, &mut done
        ));
        assert!(done.contains(&3));
        // Second call must not re-unswitch the fallback loop or the already-folded specialized loop.
        assert!(!unswitch_hot_invariant_loop_branches_tracking(
            &mut func, &mut done
        ));
        let prog = IrProgram {
            functions: vec![func],
            ..Default::default()
        };
        verify_program(&prog).expect("conjunctive unswitch must preserve valid SSA");
    }
}
