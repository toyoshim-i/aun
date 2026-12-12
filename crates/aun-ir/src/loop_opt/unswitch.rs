//! Loop unswitching for `#[hot]` functions: a branch inside an innermost loop on a condition
//! computed outside the loop is hoisted in front of the loop, and the loop is duplicated so each
//! copy runs only one arm (#521).

use crate::cfg::Cfg;
use crate::licm::ensure_loop_preheader;
use crate::{BlockId, IrFunction, IrInst, Terminator, ValueId};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Largest loop (in instructions, all blocks) that is duplicated.
const MAX_LOOP_INSTS: usize = 96;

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
    branch_bb: BlockId,
    cond: ValueId,
    then_bb: BlockId,
    else_bb: BlockId,
}

fn find_candidate(func: &IrFunction, cfg: &Cfg) -> Option<Candidate> {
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
        if n_insts > MAX_LOOP_INSTS {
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
            return Some(Candidate {
                header,
                body,
                branch_bb: b,
                cond,
                then_bb,
                else_bb,
            });
        }
    }
    None
}

/// Unswitches one loop-invariant branch out of an innermost loop of a `#[hot]` function.
/// Returns whether the function changed.
pub fn unswitch_hot_invariant_loop_branches(func: &mut IrFunction) -> bool {
    if !func.is_hot || func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let Some(cand) = find_candidate(func, &cfg) else {
        return false;
    };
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

    // The original loop runs the `then` arm, the copy the `else` arm.
    func.blocks[idx[&cand.branch_bb]].term = Terminator::Goto(cand.then_bb);
    let clone_branch = bmap[&cand.branch_bb];
    for bb in &mut clones {
        if bb.id == clone_branch {
            bb.term = Terminator::Goto(rb(cand.else_bb));
        }
    }
    func.blocks[idx[&pre]].term = Terminator::Branch {
        cond: cand.cond,
        then_bb: cand.header,
        else_bb: bmap[&cand.header],
    };
    func.blocks.extend(clones);
    // Drops the arms that became unreachable and trims their Phi edges.
    let _ = crate::sccp::sccp(func);
    true
}
