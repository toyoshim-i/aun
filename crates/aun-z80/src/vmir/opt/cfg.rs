//! Cross-block CFG algebraic optimizations on pre-allocation VMIR.

use super::*;

/// Finds the first `Mov8(a_in, r_err); Alu8(Sub, Some(a_out), a_in, dy_op)` in `bb` before any
/// write to `r_err`/`dy_op` or call/volatile barrier, returning `(mov_idx, sub_idx, a_out)`.
fn find_branch_sub_reuse(
    bb: &VmirBlock,
    r_err: VReg,
    dy_op: VOp8,
    uses: &[u32],
) -> Option<(usize, usize, VReg)> {
    let dy_vreg = match dy_op {
        VOp8::VReg(v) => Some(v),
        VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => None,
        VOp8::Ind { .. } => return None,
    };
    let mut in_volatile = 0usize;
    let mut pending_mov: Option<(usize, VReg)> = None;
    for (ii, inst) in bb.insts.iter().enumerate() {
        match inst {
            VmirInst::VolatileBegin => {
                in_volatile += 1;
                pending_mov = None;
                continue;
            }
            VmirInst::VolatileEnd => {
                in_volatile = in_volatile.saturating_sub(1);
                pending_mov = None;
                continue;
            }
            _ if in_volatile > 0 => continue,
            _ => {}
        }
        if let VmirInst::Mov8 { dst, src } = *inst
            && src == r_err
            && dst != r_err
            && uses[dst.0 as usize] == 1
        {
            pending_mov = Some((ii, dst));
            continue;
        }
        if let VmirInst::Alu8 {
            op: AluOp8::Sub,
            dst: Some(a_out),
            lhs,
            rhs,
        } = *inst
            && let Some((mov_idx, a_in)) = pending_mov
            && lhs == a_in
            && rhs == dy_op
        {
            return Some((mov_idx, ii, a_out));
        }
        if matches!(
            inst,
            VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
        ) {
            return None;
        }
        let mut kills_operands = false;
        inst.for_each_def(|d| {
            if d == r_err || dy_vreg == Some(d) || pending_mov.is_some_and(|(_, a_in)| d == a_in) {
                kills_operands = true;
            }
        });
        if kills_operands {
            return None;
        }
    }
    None
}

/// Folds `cp dy; jr c/nc, L_lt` when both single-predecessor successors recompute `err -% dy`
/// into a single `sub dy; ld v_diff, a; jr c/nc, L_lt`, reusing both the borrow flag (`C`) and
/// the wrapped difference across both arms (`if err < dy { err = (err -% dy) +% dx } else { err = err -% dy }`).
///
/// Runs before register allocation so both main-bank and shadow-bank functions benefit identically,
/// and leaves `r_err` intact whenever it remains live on another path (`v_diff` coalesces into
/// `r_err` automatically when `r_err` is dead after the subtract).
pub(super) fn fold_cmp_sub_carry_branch(func: &mut VmirFunction) {
    let nb = func.blocks.len();
    if nb < 3 {
        return;
    }
    let vcfg = super::super::liveness::VmirCfg::build(func);
    let (uses, _) = compute_vreg_use_def_counts(func);

    struct Match {
        bi: usize,
        cp_idx: usize,
        a_cmp: VReg,
        dy_op: VOp8,
        lt_bi: usize,
        lt_mov_idx: usize,
        lt_sub_idx: usize,
        lt_in: VReg,
        lt_out: VReg,
        lt_neg: bool,
        ge_bi: usize,
        ge_mov_idx: usize,
        ge_sub_idx: usize,
        ge_out: VReg,
    }

    let mut matches: Vec<Match> = Vec::new();
    for bi in 0..nb {
        let VmirTerm::CondJump {
            cond: cond @ (Cond::C | Cond::NC),
            then_bb,
            else_bb,
        } = func.blocks[bi].term
        else {
            continue;
        };
        let (lt_id, ge_id) = if cond == Cond::C {
            (then_bb, else_bb)
        } else {
            (else_bb, then_bb)
        };
        let (Some(&lt_bi), Some(&ge_bi)) = (vcfg.block_idx.get(&lt_id), vcfg.block_idx.get(&ge_id))
        else {
            continue;
        };
        if lt_bi == bi || ge_bi == bi || lt_bi == ge_bi {
            continue;
        }
        if vcfg.preds[lt_bi].len() != 1
            || vcfg.preds[lt_bi][0] != bi
            || vcfg.preds[ge_bi].len() != 1
            || vcfg.preds[ge_bi][0] != bi
        {
            continue;
        }
        let bb = &func.blocks[bi];
        let Some(cp_idx) = bb.insts.len().checked_sub(1) else {
            continue;
        };
        let VmirInst::Alu8 {
            op: AluOp8::Cp,
            dst: None,
            lhs: a_cmp,
            rhs: dy_op,
        } = bb.insts[cp_idx]
        else {
            continue;
        };
        if uses[a_cmp.0 as usize] != 1 {
            continue;
        }
        if matches!(dy_op, VOp8::Ind { .. }) || dy_op == VOp8::VReg(a_cmp) {
            continue;
        }
        // Find the `Mov8 { dst: a_cmp, src: r_err }` feeding `Cp` without an intervening write.
        let mut r_err = None;
        for j in (0..cp_idx).rev() {
            match bb.insts[j] {
                VmirInst::Mov8 { dst, src } if dst == a_cmp && src != a_cmp => {
                    r_err = Some(src);
                    break;
                }
                VmirInst::Const8 { dst, .. }
                | VmirInst::ConstHi8 { dst, .. }
                | VmirInst::Const16 { dst, .. }
                    if dst != a_cmp && dy_op != VOp8::VReg(dst) => {}
                _ => break,
            }
        }
        let Some(r_err) = r_err else {
            continue;
        };
        if dy_op == VOp8::VReg(r_err) {
            continue;
        }
        // The smaller-operand arm may also subtract the other way round (`|err - dy|`).
        let lt = &func.blocks[lt_bi];
        let (found, lt_neg) = match (find_branch_sub_reuse(lt, r_err, dy_op, &uses), dy_op) {
            (None, VOp8::VReg(dy)) => (
                find_branch_sub_reuse(lt, dy, VOp8::VReg(r_err), &uses),
                true,
            ),
            (same_way, _) => (same_way, false),
        };
        let Some((lt_mov_idx, lt_sub_idx, lt_out)) = found else {
            continue;
        };
        let VmirInst::Mov8 { dst: lt_in, .. } = lt.insts[lt_mov_idx] else {
            continue;
        };
        let Some((ge_mov_idx, ge_sub_idx, ge_out)) =
            find_branch_sub_reuse(&func.blocks[ge_bi], r_err, dy_op, &uses)
        else {
            continue;
        };
        matches.push(Match {
            bi,
            cp_idx,
            a_cmp,
            dy_op,
            lt_bi,
            lt_mov_idx,
            lt_sub_idx,
            lt_in,
            lt_out,
            lt_neg,
            ge_bi,
            ge_mov_idx,
            ge_sub_idx,
            ge_out,
        });
    }

    for m in matches {
        let a_diff = func.new_vreg(RegClass::Acc8);
        let v_diff = func.new_vreg(RegClass::Gpr8);
        func.blocks[m.bi].insts[m.cp_idx] = VmirInst::Alu8 {
            op: AluOp8::Sub,
            dst: Some(a_diff),
            lhs: m.a_cmp,
            rhs: m.dy_op,
        };
        func.blocks[m.bi].insts.push(VmirInst::Mov8 {
            dst: v_diff,
            src: a_diff,
        });

        func.blocks[m.lt_bi].insts[m.lt_sub_idx] = if m.lt_neg {
            func.blocks[m.lt_bi].insts[m.lt_mov_idx] = VmirInst::Mov8 {
                dst: m.lt_in,
                src: v_diff,
            };
            VmirInst::Neg {
                dst: m.lt_out,
                src: m.lt_in,
            }
        } else {
            VmirInst::Mov8 {
                dst: m.lt_out,
                src: v_diff,
            }
        };
        if !m.lt_neg {
            func.blocks[m.lt_bi].insts.remove(m.lt_mov_idx);
        }

        func.blocks[m.ge_bi].insts[m.ge_sub_idx] = VmirInst::Mov8 {
            dst: m.ge_out,
            src: v_diff,
        };
        func.blocks[m.ge_bi].insts.remove(m.ge_mov_idx);
    }
}

/// Runs an arm that only loads constants above its branch, `x = a; if c { x = b }`, when the
/// other arm does not need the old values. The branch then skips straight to the join.
pub(super) fn hoist_const_arm(func: &mut VmirFunction) {
    const MAX_CONSTS: usize = 2;
    let vcfg = super::super::liveness::VmirCfg::build(func);
    let live = super::super::liveness::VmirLiveness::compute(func, &vcfg);
    let mut moved = vec![false; func.blocks.len()];
    for bi in 0..func.blocks.len() {
        let VmirTerm::CondJump {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[bi].term
        else {
            continue;
        };
        for (arm, other) in [(then_bb, else_bb), (else_bb, then_bb)] {
            let (Some(&ai), Some(&oi)) = (vcfg.block_idx.get(&arm), vcfg.block_idx.get(&other))
            else {
                continue;
            };
            if ai == oi || ai == bi || oi == bi || moved[oi] || vcfg.preds[ai].len() != 1 {
                continue;
            }
            let VmirTerm::Jump(join) = func.blocks[ai].term else {
                continue;
            };
            let insts = &func.blocks[ai].insts;
            // `x = y` in the other arm coalesces to nothing, which only works while the constant
            // is not already in `x`.
            let other_copies = |x: VReg| {
                func.blocks[oi].insts.iter().any(|i| {
                    matches!(*i, VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src }
                        if dst == x && !live.live_out[oi].contains(src.0 as usize))
                })
            };
            let consts_only = (1..=MAX_CONSTS).contains(&insts.len())
                && insts.iter().all(|i| match i {
                    VmirInst::Const8 { dst, .. }
                    | VmirInst::ConstHi8 { dst, .. }
                    | VmirInst::Const16 { dst, .. } => {
                        !live.live_in[oi].contains(dst.0 as usize) && !other_copies(*dst)
                    }
                    _ => false,
                });
            // A loop preheader has nothing to rejoin; moving it only splits up the loop body.
            let rejoins = vcfg.block_idx.get(&join).is_some_and(|&ji| {
                vcfg.preds[ji]
                    .iter()
                    .any(|&p| p != ai && !dominates_bb(&vcfg, ji, p))
            });
            if !consts_only || join == arm || !rejoins {
                continue;
            }
            let insts = std::mem::take(&mut func.blocks[ai].insts);
            func.blocks[bi].insts.extend(insts);
            func.blocks[bi].term = if arm == then_bb {
                VmirTerm::CondJump {
                    cond,
                    then_bb: join,
                    else_bb,
                }
            } else {
                VmirTerm::CondJump {
                    cond,
                    then_bb,
                    else_bb: join,
                }
            };
            moved[ai] = true;
            break;
        }
    }
}

/// Gives a value the variable it ends up in before the branch, when one arm of `q = p` and
/// `.. p ..; q = p + 1` or `q = constant` does nothing but the copy. The other arm then works on
/// `q` itself, and the copying arm disappears.
pub(super) fn name_join_variable_early(func: &mut VmirFunction) {
    let vcfg = super::super::liveness::VmirCfg::build(func);
    let live = super::super::liveness::VmirLiveness::compute(func, &vcfg);
    let mut touched = vec![false; func.blocks.len()];
    for bi in 0..func.blocks.len() {
        let VmirTerm::CondJump {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[bi].term
        else {
            continue;
        };
        for (arm, other) in [(then_bb, else_bb), (else_bb, then_bb)] {
            let (Some(&ai), Some(&oi)) = (vcfg.block_idx.get(&arm), vcfg.block_idx.get(&other))
            else {
                continue;
            };
            let single = |i: usize| i != bi && vcfg.preds[i].len() == 1;
            if ai == oi || !single(ai) || !single(oi) || touched[ai] || touched[oi] {
                continue;
            }
            let (VmirTerm::Jump(join), VmirTerm::Jump(j2)) =
                (&func.blocks[ai].term, &func.blocks[oi].term)
            else {
                continue;
            };
            let (join, rejoins) = (*join, join == j2);
            let (q, p) = match func.blocks[ai].insts[..] {
                [VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src }] => (dst, src),
                _ => continue,
            };
            let class = |v: VReg| func.vregs[v.0 as usize].class;
            let constant = matches!(func.blocks[oi].insts[..],
                [VmirInst::Const8 { dst, .. } | VmirInst::Const16 { dst, .. }] if dst == q);
            if !rejoins
                || (class(q) != class(p) && !(constant && is_acc_class_opt(class(p))))
                || live.live_out[ai].contains(p.0 as usize)
                || live.live_out[oi].contains(p.0 as usize)
                || live.live_in[oi].contains(q.0 as usize)
                || !(constant || ends_in_variable(&func.blocks[oi].insts, p, q))
            {
                continue;
            }
            let repl = HashMap::from([(p, q)]);
            for inst in &mut func.blocks[oi].insts {
                rewrite_vreg_uses_in_inst(inst, &repl);
            }
            let copy = func.blocks[ai].insts.remove(0);
            func.blocks[bi].insts.push(copy);
            func.blocks[bi].term = VmirTerm::CondJump {
                cond,
                then_bb: if arm == then_bb { join } else { then_bb },
                else_bb: if arm == else_bb { join } else { else_bb },
            };
            (touched[ai], touched[oi]) = (true, true);
            break;
        }
    }
}

/// `true` when `insts` step `p` in place after its other reads and then set `q`, with no call in
/// between that `q` would have to survive although `p` did not.
fn ends_in_variable(insts: &[VmirInst], p: VReg, q: VReg) -> bool {
    let (mut set, mut stepped) = (false, false);
    for inst in insts {
        let (mut uses_p, mut uses_q, mut defs_p, mut defs_q) = (false, false, false, false);
        inst.for_each_use(|v| {
            uses_p |= v == p;
            uses_q |= v == q;
        });
        inst.for_each_def(|v| {
            defs_p |= v == p;
            defs_q |= v == q;
        });
        if defs_p || (set && uses_p) || (!set && uses_q) {
            return false;
        }
        if uses_p {
            stepped = matches!(
                inst,
                VmirInst::Inc8 { .. }
                    | VmirInst::Dec8 { .. }
                    | VmirInst::Inc16 { .. }
                    | VmirInst::Dec16 { .. }
            );
        } else if !set
            && stepped
            && !defs_q
            && matches!(
                inst,
                VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
            )
        {
            return false;
        }
        set |= defs_q;
    }
    set && stepped
}

/// Joins every block to the only block that jumps to it, so the passes that work on one block see
/// the whole straight line.
pub(super) fn merge_straight_lines(func: &mut VmirFunction) {
    let n = func.blocks.len();
    let index: HashMap<VBlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut entries = vec![0usize; n];
    entries[0] = 1;
    for bb in &func.blocks {
        bb.term.for_each_succ(|s| {
            if let Some(&i) = index.get(&s) {
                entries[i] += 1;
            }
        });
    }
    let mut gone = vec![false; n];
    for a in 0..n {
        if gone[a] {
            continue;
        }
        while let VmirTerm::Jump(next) = func.blocks[a].term
            && let Some(&b) = index.get(&next)
            && b != a
            && entries[b] == 1
            && func.blocks[b].label.is_none()
        {
            gone[b] = true;
            let tail = std::mem::take(&mut func.blocks[b].insts);
            let term = std::mem::replace(&mut func.blocks[b].term, VmirTerm::Unreachable);
            let id = func.blocks[a].id;
            func.blocks[a].insts.extend(tail);
            func.blocks[a].term = term;
            if let Some(hot) = func.hot_successors.remove(&next) {
                func.hot_successors.insert(id, hot);
            }
        }
    }
    let mut at = 0;
    func.blocks.retain(|_| {
        at += 1;
        !gone[at - 1]
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_lines_merge_up_to_joins() {
        let mut f = VmirFunction::new(0, "line", "line");
        let v = f.new_vreg(RegClass::Any8);
        let block = |id, term| VmirBlock {
            id: VBlockId(id),
            label: None,
            insts: vec![VmirInst::Const8 {
                dst: v,
                val: id as u8,
            }],
            term,
        };
        let to = |id| VmirTerm::Jump(VBlockId(id));
        // 0 -> 3 -> 1 -> 2 -> 1: the loop header keeps its own block.
        f.blocks = vec![
            block(0, to(3)),
            block(1, to(2)),
            block(2, to(1)),
            block(3, to(1)),
        ];
        merge_straight_lines(&mut f);
        let shape: Vec<_> = f
            .blocks
            .iter()
            .map(|b| (b.id.0, b.insts.len(), b.term.clone()))
            .collect();
        assert_eq!(shape, [(0, 2, to(1)), (1, 2, to(1))]);
    }
}
