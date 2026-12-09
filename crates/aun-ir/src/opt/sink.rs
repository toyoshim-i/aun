//! MIR code sinking & single-use branch-condition sinking (#313, #315).
//!
//! 1. **Cross-BB code sinking (`#315`)**: moves pure, non-trapping definitions whose uses
//!    are all dominated by a strictly-dominated block `target_bb` with
//!    `loop_depth[target_bb] <= loop_depth[def_bb]` down into `target_bb` (right after any
//!    leading `Phi`s). Iterating in reverse instruction order sinks entire pure expression
//!    chains (e.g. `let data = ((bus >> 16) & 0xFF) as u8;` or `let mreq_n = (bus & MASK) == 0;`)
//!    out of hot paths into the single branch that consumes them.
//! 2. **Same-BB branch-condition sinking (`#313`)**: moves a single-use pure comparison
//!    feeding `Terminator::Branch { cond }` (and its single-use `BitAnd` operand, if any)
//!    to the end of the block so backend branch fusion (`detect_fused_cmp_branch` + ARM `tst`)
//!    emits `tst rX, #MASK; beq/bne` without materializing a boolean register.

use crate::{ArithMode, BlockId, IrBinOp, IrFunction, IrInst, Terminator, ValueId};
use std::collections::{HashMap, HashSet, VecDeque};

fn is_pure_sinkable(inst: &IrInst) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::IndexAddr { .. }
        | IrInst::UnOp { .. }
        | IrInst::Cast { .. } => true,
        IrInst::BinOp { op, mode, .. } => match op {
            IrBinOp::Div | IrBinOp::Rem => false,
            IrBinOp::BitAnd
            | IrBinOp::BitOr
            | IrBinOp::BitXor
            | IrBinOp::Shl
            | IrBinOp::Shr
            | IrBinOp::Eq
            | IrBinOp::Ne
            | IrBinOp::Lt
            | IrBinOp::Le
            | IrBinOp::Gt
            | IrBinOp::Ge => true,
            _ => matches!(mode, ArithMode::Wrapping | ArithMode::Saturating),
        },
        _ => false,
    }
}

fn is_pure_cmp(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::BinOp {
            op: IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge,
            ..
        }
    )
}

/// Computes immediate dominators (`idom[bi]`, `usize::MAX` for unreachable, `0` for entry)
/// and natural loop nesting depths (`loop_depth[bi]`) for `func`.
fn compute_dom_and_loop_depth(func: &IrFunction) -> (Vec<usize>, Vec<u32>) {
    let n = func.blocks.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in func.blocks.iter().enumerate() {
        match blk.term {
            Terminator::Goto(t) => {
                if let Some(&ti) = id_to_idx.get(&t) {
                    succs[bi].push(ti);
                    preds[ti].push(bi);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if let Some(&ti) = id_to_idx.get(&then_bb) {
                    succs[bi].push(ti);
                    preds[ti].push(bi);
                }
                if let Some(&ei) = id_to_idx.get(&else_bb)
                    && ei != succs[bi].first().copied().unwrap_or(usize::MAX)
                {
                    succs[bi].push(ei);
                    preds[ei].push(bi);
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    // Compute RPO order from entry block 0.
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, next_si)) = stack.pop() {
        if next_si < succs[u].len() {
            stack.push((u, next_si + 1));
            let v = succs[u][next_si];
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u);
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let mut rpo_num = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_num[b] = pos;
    }

    // Cooper-Harvey-Kennedy iterative dominator algorithm.
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a];
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b];
            }
        }
        a
    };
    loop {
        let mut changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        intersect(p, new_idom, &idom)
                    };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Compute natural loop depths from back-edges `u -> h` where `h` dominates `u`.
    let dominates = |a: usize, mut b: usize| -> bool {
        if idom[a] == usize::MAX || idom[b] == usize::MAX {
            return false;
        }
        while b != a && b != 0 {
            b = idom[b];
        }
        b == a
    };
    let mut loop_depth = vec![0u32; n];
    let mut loop_headers: HashMap<usize, HashSet<usize>> = HashMap::new();
    for (u, u_succs) in succs.iter().enumerate() {
        if idom[u] == usize::MAX {
            continue;
        }
        for &h in u_succs {
            if dominates(h, u) {
                let body = loop_headers.entry(h).or_default();
                body.insert(h);
                if body.insert(u) {
                    let mut q = VecDeque::new();
                    q.push_back(u);
                    while let Some(cur) = q.pop_front() {
                        for &p in &preds[cur] {
                            if idom[p] != usize::MAX && body.insert(p) {
                                q.push_back(p);
                            }
                        }
                    }
                }
            }
        }
    }
    for body in loop_headers.values() {
        for &b in body {
            loop_depth[b] += 1;
        }
    }

    (idom, loop_depth)
}

fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a >= idom.len() || b >= idom.len() || idom[a] == usize::MAX || idom[b] == usize::MAX {
        return false;
    }
    while b != a && b != 0 {
        b = idom[b];
    }
    b == a
}

fn dom_depth(idom: &[usize], mut b: usize) -> usize {
    let mut d = 0;
    while b != 0 && idom[b] != usize::MAX {
        b = idom[b];
        d += 1;
    }
    d
}

fn lca_dom(idom: &[usize], mut a: usize, mut b: usize) -> usize {
    let mut da = dom_depth(idom, a);
    let mut db = dom_depth(idom, b);
    while da > db {
        a = idom[a];
        da -= 1;
    }
    while db > da {
        b = idom[b];
        db -= 1;
    }
    while a != b {
        a = idom[a];
        b = idom[b];
    }
    a
}

/// Runs optional cross-BB code sinking (#315) followed by same-BB branch-condition sinking (#313).
/// Cross-BB sinking is enabled on register-allocating targets (`!cfg.demote_cross_block_ssa`)
/// where sinking frees callee-saved registers without expanding Uchiguri RAM live ranges.
pub(super) fn sink_pure_defs(func: &mut IrFunction, sink_cross_bb: bool) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;

    // Phase A: Cross-BB code sinking (only meaningful when there are multiple blocks).
    if sink_cross_bb && func.blocks.len() >= 2 {
        let (idom, loop_depth) = compute_dom_and_loop_depth(func);
        let id_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        for _ in 0..6 {
            let mut val_use_bbs: HashMap<ValueId, Vec<usize>> = HashMap::new();
            for (bi, blk) in func.blocks.iter().enumerate() {
                if idom[bi] == usize::MAX {
                    continue;
                }
                for inst in &blk.insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for &(pred_id, v) in incoming {
                            if let Some(&pi) = id_to_idx.get(&pred_id)
                                && idom[pi] != usize::MAX
                            {
                                val_use_bbs.entry(v).or_default().push(pi);
                            }
                        }
                    } else {
                        inst.for_each_use(|v| {
                            val_use_bbs.entry(v).or_default().push(bi);
                        });
                    }
                }
                match blk.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        val_use_bbs.entry(v).or_default().push(bi);
                    }
                    _ => {}
                }
            }

            let mut round_changed = false;
            let n_blocks = func.blocks.len();
            for bi in 0..n_blocks {
                if idom[bi] == usize::MAX {
                    continue;
                }
                let mut ii = func.blocks[bi].insts.len();
                while ii > 0 {
                    ii -= 1;
                    let inst = &func.blocks[bi].insts[ii];
                    if matches!(inst, IrInst::Phi { .. }) || !is_pure_sinkable(inst) {
                        continue;
                    }
                    let Some(dst) = inst.dst() else { continue };
                    let Some(use_bbs) = val_use_bbs.get(&dst) else {
                        continue;
                    };
                    if use_bbs.is_empty() {
                        continue;
                    }
                    let mut target = use_bbs[0];
                    for &ub in use_bbs.iter().skip(1) {
                        target = lca_dom(&idom, target, ub);
                    }
                    if target == bi
                        || !dominates(&idom, bi, target)
                        || loop_depth[target] > loop_depth[bi]
                    {
                        continue;
                    }
                    let moved = func.blocks[bi].insts.remove(ii);
                    let insert_pos = func.blocks[target]
                        .insts
                        .iter()
                        .take_while(|i| matches!(i, IrInst::Phi { .. }))
                        .count();
                    func.blocks[target].insts.insert(insert_pos, moved);
                    round_changed = true;
                    any_changed = true;
                }
            }
            if !round_changed {
                break;
            }
        }
    }

    // Phase B: Same-BB single-use branch-condition sinking (#313).
    // Move single-use `Cmp` (and its single-use `BitAnd` operand, if any) to the end of the
    // block right before `Terminator::Branch` so `detect_fused_cmp_branch` + ARM `tst` triggers.
    let mut total_uses: HashMap<ValueId, usize> = HashMap::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            inst.for_each_use(|v| *total_uses.entry(v).or_default() += 1);
        }
        match blk.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *total_uses.entry(v).or_default() += 1;
            }
            _ => {}
        }
    }
    for blk in &mut func.blocks {
        let Terminator::Branch { cond, .. } = blk.term else {
            continue;
        };
        if total_uses.get(&cond).copied() != Some(1) {
            continue;
        }
        let Some(cmp_idx) = blk
            .insts
            .iter()
            .position(|inst| inst.dst() == Some(cond) && is_pure_cmp(inst))
        else {
            continue;
        };
        let (lhs, rhs) = match blk.insts[cmp_idx] {
            IrInst::BinOp { lhs, rhs, .. } => (lhs, rhs),
            _ => continue,
        };
        if cmp_idx + 1 < blk.insts.len() {
            let cmp_inst = blk.insts.remove(cmp_idx);
            blk.insts.push(cmp_inst);
            any_changed = true;
        }
        // Also sink a single-use `BitAnd` feeding `Cmp(BitAnd(x, mask), 0)` right before `Cmp`.
        let cmp_pos = blk.insts.len() - 1;
        for op_v in [lhs, rhs] {
            if total_uses.get(&op_v).copied() == Some(1)
                && let Some(and_idx) = blk.insts[..cmp_pos].iter().position(|inst| {
                    matches!(
                        inst,
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::BitAnd,
                            ..
                        } if *dst == op_v
                    )
                })
                && and_idx + 1 < cmp_pos
            {
                let and_inst = blk.insts.remove(and_idx);
                let new_cmp_pos = blk.insts.len() - 1;
                blk.insts.insert(new_cmp_pos, and_inst);
                any_changed = true;
                break;
            }
        }
    }

    any_changed
}
