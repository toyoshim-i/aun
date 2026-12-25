//! Loop unswitching for `#[hot]` functions: a branch inside an innermost loop on a condition
//! computed outside the loop is hoisted in front of the loop, and the loop is duplicated so each
//! copy runs only one arm (#521).

use crate::cfg::Cfg;
use crate::licm::ensure_loop_preheader;
use crate::{
    BasicBlock, BlockId, BranchHint, IrBinOp, IrFunction, IrInst, IrType, IrUnOp, SlotId,
    Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Largest loop (in instructions, all blocks) duplicated by single-branch unswitching.
const MAX_LOOP_INSTS: usize = 128;

/// Largest `#[hot]` loop specialized once via a conjunctive guard over multiple invariant flags (#520).
const MAX_CONJUNCTIVE_LOOP_INSTS: usize = 256;

/// Largest loop (in instructions, all blocks) duplicated by single-branch unswitching
/// in non-`#[hot]` functions (e.g. small blit/dispatch loops under `OptGoal::Speed`, #697).
const MAX_NON_HOT_LOOP_INSTS: usize = 96;

fn clonable(inst: &IrInst) -> bool {
    !matches!(
        inst,
        IrInst::InlineAsm { .. } | IrInst::StateDispatch { .. } | IrInst::StateTransition { .. }
    )
}

fn inst_result_ty(inst: &IrInst) -> Option<IrType> {
    match inst {
        IrInst::Phi { ty, .. }
        | IrInst::ConstInt { ty, .. }
        | IrInst::UnOp { ty, .. }
        | IrInst::LoadLocal { ty, .. }
        | IrInst::LoadPtr { ty, .. }
        | IrInst::Select { ty, .. } => Some(ty.clone()),
        IrInst::BinOp { op, ty, .. } => Some(
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) {
                IrType::Bool
            } else {
                ty.clone()
            },
        ),
        IrInst::Cast { to_ty, .. } => Some(to_ty.clone()),
        IrInst::ConstBool { .. } => Some(IrType::Bool),
        IrInst::FixedInt { base, .. } => Some(IrType::Int(*base)),
        _ => None,
    }
}

struct LcssaExit {
    exit_bb: BlockId,
    exit_preds: Vec<BlockId>,
    escaped: Vec<(ValueId, IrType)>,
}

struct Candidate {
    header: BlockId,
    body: BTreeSet<BlockId>,
    /// Single-flag 2-way unswitching splits into both `then` and `else` copies (`conjunctive == false`)
    /// for `split_cond`, folding every `Branch` and `Select` on `split_cond`. Conjunctive unswitching
    /// specializes one fast-path copy for all `(branch_bb, cond, then_bb, else_bb, prefer_then)` while
    /// leaving the original loop as fallback (`conjunctive == true`).
    split_cond: Option<ValueId>,
    /// When `split_cond` is a loop-invariant `LoadLocal` inside `body` (e.g. on targets with
    /// `rematerialize_local_loads`), holds `(slot, ty)` so the preheader can load it once (#697).
    split_cond_load: Option<(SlotId, IrType)>,
    branches: Vec<(BlockId, ValueId, BlockId, BlockId, bool)>,
    conjunctive: bool,
    /// Dedicated single exit block and loop-defined values escaping directly outside `body`
    /// that require LCSSA Phis on unswitching (#537).
    lcssa_exit: Option<LcssaExit>,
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
    compact: bool,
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
    let escaped_locals = func.escaped_locals();
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    let mut def_ty: HashMap<ValueId, IrType> = HashMap::new();
    let mut def_load_local: HashMap<ValueId, (SlotId, IrType)> = HashMap::new();
    let mut const_bools: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_block.insert(d, bb.id);
                if let Some(ty) = inst_result_ty(inst) {
                    def_ty.insert(d, ty);
                }
            }
            if let IrInst::LoadLocal { dst, slot, ty } = inst {
                def_load_local.insert(*dst, (*slot, ty.clone()));
            }
            if let IrInst::ConstBool { dst, .. } = inst {
                const_bools.insert(*dst);
            }
        }
    }
    let mut loops: Vec<(BlockId, BTreeSet<BlockId>)> = by_header
        .into_iter()
        .filter(|(h, (_, body))| *h != entry && body.iter().all(|b| b == h || !headers.contains(b)))
        .map(|(h, (_, body))| (h, body))
        .collect();
    loops.sort_by_key(|(h, _)| *h);

    'loops: for (header, mut body) in loops {
        if conjunctive_done.contains(&header) {
            continue;
        }
        // Clone dedicated empty exit edges with the loop. Otherwise a Phi
        // reached through a split edge looks like a direct escaping use.
        let exits: BTreeSet<_> = body
            .iter()
            .flat_map(|&b| cfg.succs(b).iter().copied())
            .filter(|b| !body.contains(b))
            .collect();
        for &edge in &exits {
            let bb = &func.blocks[idx[&edge]];
            if bb.insts.is_empty()
                && matches!(bb.term, Terminator::Goto(join) if join != edge && exits.contains(&join))
                && cfg.preds(edge).iter().all(|p| body.contains(p))
            {
                body.insert(edge);
            }
        }
        let mut n_insts = 0usize;
        for &b in &body {
            let bb = &func.blocks[*idx.get(&b)?];
            n_insts += bb.insts.len();
            // Calls beyond four argument registers duplicate stack setup (#918).
            if compact && bb.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { args, .. } | IrInst::ExternCall { args, .. } if args.len() > 4
                )
            }) {
                continue 'loops;
            }
            if !bb.insts.iter().all(clonable) {
                continue 'loops;
            }
        }
        if n_insts > MAX_CONJUNCTIVE_LOOP_INSTS {
            continue;
        }
        let in_body = |v: ValueId| def_block.get(&v).is_some_and(|b| body.contains(b));
        // Collect loop-defined values used directly outside `body` (not via an exit-block Phi
        // incoming from `body`). When `body` has a single dedicated exit block, we synthesize
        // LCSSA Phis in that exit block so loops returning/storing final Phis can unswitch (#537).
        let mut escaped_vals: BTreeSet<ValueId> = BTreeSet::new();
        for bb in &func.blocks {
            if body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for &(p, v) in incoming {
                        if in_body(v) && !body.contains(&p) {
                            escaped_vals.insert(v);
                        }
                    }
                } else {
                    inst.for_each_use(|u| {
                        if in_body(u) {
                            escaped_vals.insert(u);
                        }
                    });
                }
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if in_body(v) => {
                    escaped_vals.insert(v);
                }
                _ => {}
            }
        }
        let lcssa_exit = if escaped_vals.is_empty() {
            None
        } else {
            let mut exit_bbs: BTreeSet<BlockId> = BTreeSet::new();
            let mut exit_preds: BTreeSet<BlockId> = BTreeSet::new();
            for &b in &body {
                for &s in cfg.succs(b) {
                    if !body.contains(&s) {
                        exit_bbs.insert(s);
                        exit_preds.insert(b);
                    }
                }
            }
            if exit_bbs.len() != 1 {
                continue 'loops;
            }
            let exit_bb = *exit_bbs.iter().next().unwrap();
            let reachable_exit_preds = cfg.reachable_preds(exit_bb);
            if reachable_exit_preds.is_empty()
                || !reachable_exit_preds.iter().all(|p| body.contains(p))
            {
                continue 'loops;
            }
            let mut typed = Vec::with_capacity(escaped_vals.len());
            for v in escaped_vals {
                let Some(ty) = def_ty.get(&v).cloned() else {
                    continue 'loops;
                };
                typed.push((v, ty));
            }
            let mut preds_vec: Vec<BlockId> = exit_preds.into_iter().collect();
            preds_vec.sort_unstable();
            Some(LcssaExit {
                exit_bb,
                exit_preds: preds_vec,
                escaped: typed,
            })
        };
        let mut body_stored_slots: HashSet<SlotId> = HashSet::new();
        for &b in &body {
            for inst in &func.blocks[idx[&b]].insts {
                if let IrInst::StoreLocal { slot, .. } = inst {
                    body_stored_slots.insert(*slot);
                }
            }
        }
        let inv_load_slot = |v: ValueId| -> Option<(SlotId, IrType)> {
            let (slot, ty) = def_load_local.get(&v)?;
            if (*slot as usize) < escaped_locals.len()
                && !escaped_locals[*slot as usize]
                && !body_stored_slots.contains(slot)
                && *ty == IrType::Bool
            {
                Some((*slot, ty.clone()))
            } else {
                None
            }
        };
        let mut inv_branches: Vec<(BlockId, ValueId, BlockId, BlockId)> = Vec::new();
        let mut uses_by_cond: HashMap<ValueId, usize> = HashMap::new();
        let mut branches_by_cond: HashMap<ValueId, usize> = HashMap::new();
        for &b in &body {
            let bb = &func.blocks[idx[&b]];
            for inst in &bb.insts {
                if let IrInst::Select { cond, .. } = inst
                    && !in_body(*cond)
                    && !const_bools.contains(cond)
                {
                    *uses_by_cond.entry(*cond).or_default() += 1;
                }
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = bb.term
            else {
                continue;
            };
            let cond_is_inv = !in_body(cond) || inv_load_slot(cond).is_some();
            if then_bb == else_bb
                || !body.contains(&then_bb)
                || !body.contains(&else_bb)
                || !cond_is_inv
                || const_bools.contains(&cond)
            {
                continue;
            }
            inv_branches.push((b, cond, then_bb, else_bb));
            *uses_by_cond.entry(cond).or_default() += 1;
            *branches_by_cond.entry(cond).or_default() += 1;
        }
        if uses_by_cond.is_empty() {
            continue;
        }
        let mut unique_conds: Vec<ValueId> = uses_by_cond.keys().copied().collect();
        unique_conds.sort_unstable();
        let likely = collect_likely_polarities(func, cfg, &idx, &body);

        // Single invariant flag: 2-way split when the loop fits `MAX_LOOP_INSTS`, or up to
        // `MAX_CONJUNCTIVE_LOOP_INSTS` when the flag is tested multiple times (e.g. 4 inlined
        // taps), because folding every `Branch`/`Select` on it shrinks both copies (#537).
        if unique_conds.len() == 1 {
            let cond = unique_conds[0];
            let has_branch = branches_by_cond.get(&cond).copied().unwrap_or(0) > 0;
            let count = uses_by_cond[&cond];
            let has_bank_ops = body.iter().any(|b| {
                func.blocks[idx[b]]
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::BankEnter { .. }))
            });
            let single_ok = if func.is_hot {
                (has_branch && n_insts <= MAX_LOOP_INSTS)
                    || (count >= 2 && n_insts <= MAX_CONJUNCTIVE_LOOP_INSTS)
            } else {
                has_branch && has_bank_ops && n_insts <= MAX_NON_HOT_LOOP_INSTS
            };
            if single_ok {
                let split_cond_load = if in_body(cond) {
                    inv_load_slot(cond)
                } else {
                    None
                };
                let branches = inv_branches
                    .into_iter()
                    .filter(|&(_, c, _, _)| c == cond)
                    .map(|(b, c, t, e)| (b, c, t, e, true))
                    .collect();
                return Some(Candidate {
                    header,
                    body,
                    split_cond: Some(cond),
                    split_cond_load,
                    branches,
                    conjunctive: false,
                    lcssa_exit,
                });
            }
            continue;
        }
        if !func.is_hot {
            continue;
        }
        // Only outside-defined conditions are eligible for 2-flag / conjunctive unswitching.
        if unique_conds.iter().any(|&c| in_body(c)) {
            continue;
        }

        // Spend at most two levels of splitting on unhinted flags. Repeated
        // tests take priority over one-off conditions such as early exits.
        let repeated = uses_by_cond.values().filter(|&&n| n >= 2).count();
        if (1..=2).contains(&repeated) && likely.is_empty() {
            let best_cond = *unique_conds
                .iter()
                .filter(|&&c| uses_by_cond[&c] >= 2)
                .max_by_key(|&&c| {
                    (
                        branches_by_cond.get(&c).copied().unwrap_or(0),
                        uses_by_cond[&c],
                        std::cmp::Reverse(c),
                    )
                })
                .unwrap();
            let branches = inv_branches
                .into_iter()
                .filter(|&(_, c, _, _)| c == best_cond)
                .map(|(b, c, t, e)| (b, c, t, e, true))
                .collect();
            return Some(Candidate {
                header,
                body,
                split_cond: Some(best_cond),
                split_cond_load: None,
                branches,
                conjunctive: false,
                lcssa_exit,
            });
        }

        // Hot loop with >= 2 distinct invariant branch flags (`<= 256` insts): specialize once
        // with a conjunctive guard over all loop-invariant branches to avoid 2^k code growth (#520).
        let unique_branch_conds: HashSet<ValueId> =
            inv_branches.iter().map(|&(_, c, _, _)| c).collect();
        if unique_branch_conds.len() < 2 {
            continue;
        }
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
            split_cond: None,
            split_cond_load: None,
            branches,
            conjunctive: true,
            lcssa_exit,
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
    unswitch_with_policy(func, false, conjunctive_done, &mut HashSet::new())
}

pub(crate) fn unswitch_with_policy(
    func: &mut IrFunction,
    compact: bool,
    conjunctive_done: &mut HashSet<BlockId>,
    split_once: &mut HashSet<BlockId>,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let Some(cand) = find_candidate(func, &cfg, compact, conjunctive_done) else {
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
    // Carry the split depth to both descendants, independently of the
    // number of optimization iterations and the order of loop discovery.
    if !cand.conjunctive {
        let clone = bmap[&cand.header];
        if split_once.insert(cand.header) {
            split_once.insert(clone);
        } else {
            conjunctive_done.extend([cand.header, clone]);
        }
    }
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
    // Synthesize LCSSA Phis in the dedicated exit block for directly escaping loop values (#537).
    if let Some(LcssaExit {
        exit_bb,
        exit_preds,
        escaped,
    }) = cand.lcssa_exit
    {
        let mut lcssa_map: HashMap<ValueId, ValueId> = HashMap::with_capacity(escaped.len());
        let mut new_phis: Vec<IrInst> = Vec::with_capacity(escaped.len());
        for (v, ty) in escaped {
            let dst = func.next_val;
            func.next_val += 1;
            let mut incoming: Vec<(BlockId, ValueId)> = Vec::with_capacity(exit_preds.len() * 2);
            for &p in &exit_preds {
                incoming.push((p, v));
                incoming.push((rb(p), rv(v)));
            }
            new_phis.push(IrInst::Phi { dst, ty, incoming });
            lcssa_map.insert(v, dst);
        }
        for bb in &mut func.blocks {
            if cand.body.contains(&bb.id) {
                continue;
            }
            for inst in &mut bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (p, v) in incoming.iter_mut() {
                        if !cand.body.contains(p)
                            && let Some(&nv) = lcssa_map.get(v)
                        {
                            *v = nv;
                        }
                    }
                } else {
                    inst.for_each_use_mut(|u| {
                        if let Some(&nv) = lcssa_map.get(u) {
                            *u = nv;
                        }
                    });
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = &mut bb.term
                && let Some(&nv) = lcssa_map.get(v)
            {
                *v = nv;
            }
        }
        let ei = idx[&exit_bb];
        func.blocks[ei].insts.splice(0..0, new_phis);
    }
    for (&old, &new) in &bmap {
        if let Some(&n) = func.loop_bounds.get(&old) {
            func.loop_bounds.insert(new, n);
        }
        if let Some(&h) = func.branch_hints.get(&old) {
            func.branch_hints.insert(new, h);
        }
        if let Some(&pct) = func.unroll_hints.get(&old) {
            func.unroll_hints.insert(new, pct);
        }
    }

    if !cand.conjunctive {
        let cond = cand.split_cond.unwrap();
        // Dedicated preheaders for both copies define `ConstBool(true)` / `ConstBool(false)` so
        // every `Branch`, `Select`, and derived expression on `cond` folds in SCCP (#537), while
        // preserving single Goto preheaders for a second unswitch pass and per-loop regalloc.
        let then_pre_id = next_block;
        next_block += 1;
        let else_pre_id = next_block;
        let c_true = func.next_val;
        func.next_val += 1;
        let c_false = func.next_val;
        func.next_val += 1;
        let clone_header = bmap[&cand.header];

        for &b in &cand.body {
            let bb = &mut func.blocks[idx[&b]];
            for inst in &mut bb.insts {
                if b == cand.header
                    && let IrInst::Phi { incoming, .. } = inst
                {
                    for (p, v) in incoming.iter_mut() {
                        if *p == pre {
                            *p = then_pre_id;
                        }
                        if *v == cond {
                            *v = c_true;
                        }
                    }
                    continue;
                }
                inst.for_each_use_mut(|u| {
                    if *u == cond {
                        *u = c_true;
                    }
                });
            }
            if let Terminator::Branch { cond: c, .. } | Terminator::Return(Some(c)) = &mut bb.term
                && *c == cond
            {
                *c = c_true;
            }
        }
        let clone_cond = rv(cond);
        for bb in &mut clones {
            for inst in &mut bb.insts {
                if bb.id == clone_header
                    && let IrInst::Phi { incoming, .. } = inst
                {
                    for (p, v) in incoming.iter_mut() {
                        if *p == pre {
                            *p = else_pre_id;
                        }
                        if *v == clone_cond {
                            *v = c_false;
                        }
                    }
                    continue;
                }
                inst.for_each_use_mut(|u| {
                    if *u == clone_cond {
                        *u = c_false;
                    }
                });
            }
            if let Terminator::Branch { cond: c, .. } | Terminator::Return(Some(c)) = &mut bb.term
                && *c == clone_cond
            {
                *c = c_false;
            }
        }
        // Fold all invariant branches on `cond` immediately in both copies.
        let clone_fold: HashMap<BlockId, BlockId> = cand
            .branches
            .iter()
            .map(|&(b, _, _, e, _)| (bmap[&b], rb(e)))
            .collect();
        for &(branch_bb, _, then_bb, _, _) in &cand.branches {
            func.blocks[idx[&branch_bb]].term = Terminator::Goto(then_bb);
        }
        for bb in &mut clones {
            if let Some(&target) = clone_fold.get(&bb.id) {
                bb.term = Terminator::Goto(target);
            }
        }

        let pre_cond = if let Some((slot, ty)) = cand.split_cond_load {
            let v = func.next_val;
            func.next_val += 1;
            func.blocks[idx[&pre]]
                .insts
                .push(IrInst::LoadLocal { dst: v, slot, ty });
            v
        } else {
            cond
        };
        func.blocks[idx[&pre]].term = Terminator::Branch {
            cond: pre_cond,
            then_bb: then_pre_id,
            else_bb: else_pre_id,
        };
        func.blocks.push(BasicBlock {
            id: then_pre_id,
            insts: vec![IrInst::ConstBool {
                dst: c_true,
                val: true,
            }],
            term: Terminator::Goto(cand.header),
        });
        func.blocks.push(BasicBlock {
            id: else_pre_id,
            insts: vec![IrInst::ConstBool {
                dst: c_false,
                val: false,
            }],
            term: Terminator::Goto(clone_header),
        });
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
    // Fold `Select(ConstBool(v), t, f)` immediately so specialized loops drop dead select arms
    // (and don't re-trigger unswitching on the newly constant condition, #537).
    fold_const_bool_selects(func);
    true
}

fn fold_const_bool_selects(func: &mut IrFunction) {
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
        }
    }
    if const_bools.is_empty() {
        return;
    }
    let mut repl: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        bb.insts.retain(|inst| {
            if let IrInst::Select {
                dst,
                cond,
                true_val,
                false_val,
                ..
            } = inst
                && let Some(&b) = const_bools.get(cond)
            {
                repl.insert(*dst, if b { *true_val } else { *false_val });
                false
            } else {
                true
            }
        });
    }
    if repl.is_empty() {
        return;
    }
    let resolve = |mut v: ValueId| -> ValueId {
        for _ in 0..16 {
            if let Some(&next) = repl.get(&v) {
                v = next;
            } else {
                break;
            }
        }
        v
    };
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            inst.for_each_use_mut(|u| *u = resolve(*u));
        }
        match &mut bb.term {
            Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) => {
                *cond = resolve(*cond);
            }
            _ => {}
        }
    }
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
            unroll_hints: Default::default(),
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

    #[test]
    fn issue537_two_flag_select_and_branch_unswitch_with_lcssa_exit() {
        let u32t = IrType::Int(IntType::U32);
        let boolt = IrType::Bool;
        // Unhinted hot loop testing `flag_a` (2 Selects) and `flag_b` (2 Branches) and
        // returning the loop-header Phi `acc` directly in the exit block (no LCSSA Phi).
        let mut func = IrFunction {
            id: 0,
            name: "hot_two_flag_lcssa".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: true,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 2,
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
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u32t.clone(),
                            val: 1,
                        },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u32t.clone(),
                            val: 32,
                        },
                        IrInst::ConstInt {
                            dst: 5,
                            ty: u32t.clone(),
                            val: 7,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 6,
                            ty: u32t.clone(),
                            incoming: vec![(0, 2), (6, 14)],
                        },
                        IrInst::Phi {
                            dst: 7,
                            ty: u32t.clone(),
                            incoming: vec![(0, 2), (6, 13)],
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 6,
                            rhs: 4,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 8,
                        then_bb: 2,
                        else_bb: 7,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::Select {
                            dst: 9,
                            cond: 0,
                            true_val: 5,
                            false_val: 3,
                            ty: u32t.clone(),
                        },
                        IrInst::Select {
                            dst: 10,
                            cond: 0,
                            true_val: 9,
                            false_val: 5,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 1,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 7,
                        rhs: 10,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::BinOp {
                        dst: 12,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u32t.clone(),
                        lhs: 7,
                        rhs: 10,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![IrInst::Phi {
                        dst: 13,
                        ty: u32t.clone(),
                        incoming: vec![(3, 11), (4, 12)],
                    }],
                    term: Terminator::Branch {
                        cond: 1,
                        then_bb: 6,
                        else_bb: 6,
                    },
                },
                BasicBlock {
                    id: 6,
                    insts: vec![IrInst::BinOp {
                        dst: 14,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u32t,
                        lhs: 6,
                        rhs: 3,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 7,
                    insts: vec![],
                    // Directly uses loop-header Phi `7` with no pre-existing LCSSA Phi!
                    term: Terminator::Return(Some(7)),
                },
            ],
            next_val: 15,
        };
        let mut done = HashSet::new();
        let mut splits = 0usize;
        while unswitch_hot_invariant_loop_branches_tracking(&mut func, &mut done) {
            splits += 1;
            assert!(splits <= 4);
        }
        assert_eq!(
            splits, 3,
            "expected 1 + 2 = 3 splits -> 4 specialized loops"
        );
        let cfg = Cfg::build(&func);
        assert_eq!(
            cfg.natural_loops().len(),
            4,
            "expected 4 specialized natural loops"
        );
        // Zero `Select` instructions should remain after SCCP folded all 4 variants.
        assert!(
            !func
                .blocks
                .iter()
                .any(|b| b.insts.iter().any(|i| matches!(i, IrInst::Select { .. }))),
            "expected all invariant Selects folded across all 4 variants"
        );
        let prog = IrProgram {
            functions: vec![func],
            ..Default::default()
        };
        verify_program(&prog).expect("2-flag LCSSA unswitch must preserve valid SSA");
    }
}
