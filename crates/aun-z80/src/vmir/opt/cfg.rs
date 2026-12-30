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
        VOp8::Imm(_) => None,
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
        lt_out: VReg,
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
                VmirInst::Const8 { dst, .. } | VmirInst::Const16 { dst, .. }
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
        let Some((lt_mov_idx, lt_sub_idx, lt_out)) =
            find_branch_sub_reuse(&func.blocks[lt_bi], r_err, dy_op, &uses)
        else {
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
            lt_out,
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

        func.blocks[m.lt_bi].insts[m.lt_sub_idx] = VmirInst::Mov8 {
            dst: m.lt_out,
            src: v_diff,
        };
        func.blocks[m.lt_bi].insts.remove(m.lt_mov_idx);

        func.blocks[m.ge_bi].insts[m.ge_sub_idx] = VmirInst::Mov8 {
            dst: m.ge_out,
            src: v_diff,
        };
        func.blocks[m.ge_bi].insts.remove(m.ge_mov_idx);
    }
}
