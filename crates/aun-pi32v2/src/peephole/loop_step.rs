//! Loop-step, shift-into-load, unsigned-to-signed load, scratch-copy, post-increment,
//! and DJNZ countdown folding on typed [`Pi32Inst`] with $O(1)$ [`aun_ir::lir_opt::LabelIndex`].

use super::{is_reg_dead_after, post_inc};
use crate::lir::{AluRhs, BinOp, CmpOp, CmpRhs, CompoundOp, Gpr, MemAddr, MemWidth, Pi32Inst};

/// Folds 3/4-instruction scratch register steps, `rX += -1; if (rX != 0) goto L`,
/// shift-into-indexed-load, unsigned load + signed ext, scratch copy forwarding,
/// and post-increment pointer steps.
pub(super) fn loop_and_step(insts: &mut Vec<Pi32Inst>) {
    let mut step_out: Vec<Pi32Inst> = Vec::with_capacity(insts.len());
    let mut i = 0usize;
    while i < insts.len() {
        // #479: 4-insn narrow counter step:
        //   `rT = rX; rT += imm; rC = rT.b0/l (u); rX = rC` -> `rX += imm; rX = rX.b0/l (u)`
        if i + 3 < insts.len()
            && let Pi32Inst::Mov { dst: rt, src: rx } = insts[i]
            && rt != rx
            && rt.is_scratch()
            && let Some((rt2, imm)) = insts[i + 1].as_reg_add_imm()
            && rt2 == rt
            && let Pi32Inst::Ext {
                dst: rc,
                src: ext_src,
                width: w,
                signed: false,
            } = insts[i + 2]
            && rc.is_scratch()
            && rc != rx
            && ext_src == rt
            && let Pi32Inst::Mov { dst: rx2, src: rc2 } = insts[i + 3]
            && rx2 == rx
            && rc2 == rc
            && is_reg_dead_after(&insts[i + 4..], rt)
            && (rc == rt || is_reg_dead_after(&insts[i + 4..], rc))
        {
            step_out.push(Pi32Inst::Compound {
                dst: rx,
                op: CompoundOp::Add,
                rhs: AluRhs::Imm(imm),
            });
            step_out.push(Pi32Inst::Ext {
                dst: rx,
                src: rx,
                width: w,
                signed: false,
            });
            i += 4;
            continue;
        }
        // #479: 3-insn narrow counter step:
        //   `rT = rX; rT += imm; rX = rT.b0/l (u)` -> `rX += imm; rX = rX.b0/l (u)`
        if i + 2 < insts.len()
            && let Pi32Inst::Mov { dst: rt, src: rx } = insts[i]
            && rt != rx
            && rt.is_scratch()
            && let Some((rt2, imm)) = insts[i + 1].as_reg_add_imm()
            && rt2 == rt
            && let Pi32Inst::Ext {
                dst: rx2,
                src: ext_src,
                width: w,
                signed: false,
            } = insts[i + 2]
            && rx2 == rx
            && ext_src == rt
            && is_reg_dead_after(&insts[i + 3..], rt)
        {
            step_out.push(Pi32Inst::Compound {
                dst: rx,
                op: CompoundOp::Add,
                rhs: AluRhs::Imm(imm),
            });
            step_out.push(Pi32Inst::Ext {
                dst: rx,
                src: rx,
                width: w,
                signed: false,
            });
            i += 3;
            continue;
        }
        // #481 / #488: `rT = rX; rT += imm; <independent>; rX = rT` -> `<independent>; rX += imm`
        if i + 2 < insts.len()
            && let Pi32Inst::Mov { dst: rt, src: rx } = insts[i]
            && rt != rx
            && rt.is_scratch()
            && let Some((rt2, imm)) = insts[i + 1].as_reg_add_imm()
            && rt2 == rt
        {
            let max_k = (i + 12).min(insts.len());
            let mut matched_k: Option<usize> = None;
            for (k, inst_k) in insts.iter().enumerate().take(max_k).skip(i + 2) {
                if let Pi32Inst::Mov { dst: rx2, src: rt3 } = *inst_k
                    && rx2 == rx
                    && rt3 == rt
                    && is_reg_dead_after(&insts[k + 1..], rt)
                {
                    matched_k = Some(k);
                    break;
                }
                if inst_k.is_trivia()
                    || inst_k.is_control()
                    || inst_k.mentions_reg(rt)
                    || inst_k.mentions_reg(rx)
                {
                    break;
                }
            }
            if let Some(k) = matched_k {
                step_out.extend(insts[i + 2..k].iter().cloned());
                step_out.push(Pi32Inst::Compound {
                    dst: rx,
                    op: CompoundOp::Add,
                    rhs: AluRhs::Imm(imm),
                });
                i = k + 1;
                continue;
            }
        }
        step_out.push(insts[i].clone());
        i += 1;
    }

    // Second sweep: DJNZ, shift-into-load, unsigned-load+sext, ext-before-store, scratch copy.
    let mut out: Vec<Pi32Inst> = Vec::with_capacity(step_out.len());
    let mut j = 0usize;
    while j < step_out.len() {
        // `rX += -1; if (rX != 0) goto L` -> `if (--rX != 0) goto L`
        if j + 1 < step_out.len()
            && let Some((rx, -1)) = step_out[j].as_reg_add_imm()
            && let Pi32Inst::CondGoto {
                signed: false,
                lhs,
                op: CmpOp::Ne,
                rhs: CmpRhs::Imm(0),
                ref target,
            } = step_out[j + 1]
            && lhs == rx
        {
            out.push(Pi32Inst::DjnzGoto {
                reg: rx,
                target: target.clone(),
            });
            j += 2;
            continue;
        }
        // `rI = rS << 1; rI = h[rB+rI] (s)/(u)` -> `rI = h[rB+rS<<1] (s)/(u)`
        // `rI = rS << 2; rI = [rB+rI]` -> `rI = [rB+rS<<2]`
        if j + 1 < step_out.len()
            && let Pi32Inst::BinAlu {
                dst: ri,
                lhs: src,
                op: BinOp::Shl,
                rhs: AluRhs::Imm(sh @ (1 | 2)),
            } = step_out[j]
            && let Pi32Inst::Load {
                dst: ld_dst,
                width,
                signed,
                addr:
                    MemAddr::BaseReg {
                        base,
                        idx,
                        shift: 0,
                    },
            } = step_out[j + 1]
            && ld_dst == ri
            && idx == ri
            && base != ri
            && ((sh == 1 && width == MemWidth::Half && signed.is_some())
                || (sh == 2 && width == MemWidth::Word && signed.is_none()))
        {
            out.push(Pi32Inst::Load {
                dst: ri,
                width,
                signed,
                addr: MemAddr::BaseReg {
                    base,
                    idx: src,
                    shift: sh as u8,
                },
            });
            j += 2;
            continue;
        }
        // #474: `rD = b/h[...] (u); rD = rD.b0/l (s)` -> `rD = b/h[...] (s)`
        if j + 1 < step_out.len()
            && let Pi32Inst::Load {
                dst: rd,
                width,
                signed: Some(false),
                addr,
            } = step_out[j]
            && matches!(width, MemWidth::Byte | MemWidth::Half)
            && let Pi32Inst::Ext {
                dst: ed,
                src: es,
                width: ew,
                signed: true,
            } = step_out[j + 1]
            && ed == rd
            && es == rd
            && ew == width
        {
            out.push(Pi32Inst::Load {
                dst: rd,
                width,
                signed: Some(true),
                addr,
            });
            j += 2;
            continue;
        }
        // #479 / #917: `rT = rS.b0/l (u)/(s); b/h[...] = rT` -> `b/h[...] = rS`
        if j + 1 < step_out.len()
            && let Pi32Inst::Ext {
                dst: rt,
                src: rs,
                width: ext_w,
                ..
            } = step_out[j]
            && matches!(ext_w, MemWidth::Byte | MemWidth::Half)
            && let Pi32Inst::Store { width, addr, src } = step_out[j + 1]
            && width == ext_w
            && src == rt
            && (addr.reads_mask() & rt.mask()) == 0
            && is_reg_dead_after(&step_out[j + 2..], rt)
        {
            out.push(Pi32Inst::Store {
                width,
                addr,
                src: rs,
            });
            j += 2;
            continue;
        }
        // #455: Fold `rT = rS; <use rT>` when `rT` is scratch (`r0..r3`) and dead after next.
        if j + 1 < step_out.len()
            && let Pi32Inst::Mov { dst: rt, src: rs } = step_out[j]
            && rt.is_scratch()
            && rt != rs
            && let Some(folded) =
                try_fold_scratch_copy_into_next(rt, rs, &step_out[j + 1], &step_out[j + 2..])
        {
            if let Some(inst) = folded {
                out.push(inst);
            }
            j += 2;
            continue;
        }
        out.push(step_out[j].clone());
        j += 1;
    }

    // Third sweep (#481 / #499): copy-through-increment + post-increment folding.
    post_inc::fold_copy_through_increment(&mut out);
    let mut final_out: Vec<Pi32Inst> = Vec::with_capacity(out.len());
    for inst in out {
        if let Some((rp, step @ (1 | 2 | 4))) = inst.as_reg_add_imm()
            && post_inc::try_fold_post_inc(&mut final_out, rp, step as u8)
        {
            continue;
        }
        final_out.push(inst);
    }

    *insts = final_out;
}

/// #455: Folds `rT = rS; <next>` into `<next with rT reads replaced by rS>`.
fn try_fold_scratch_copy_into_next(
    rt: Gpr,
    rs: Gpr,
    next: &Pi32Inst,
    rest: &[Pi32Inst],
) -> Option<Option<Pi32Inst>> {
    if next.is_trivia() || next.is_control() || matches!(next, Pi32Inst::Raw(_)) {
        return None;
    }
    match next {
        // 1. `r1_r0 = rA * rB (s)/(u)` (Set only)
        Pi32Inst::WideMul {
            hi: Gpr::R1,
            lo: Gpr::R0,
            lhs,
            rhs,
            signed,
            acc: crate::lir::WideMulAcc::Set,
        } => {
            if *lhs != rt && *rhs != rt {
                return None;
            }
            if !matches!(rt, Gpr::R0 | Gpr::R1) && !is_reg_dead_after(rest, rt) {
                return None;
            }
            Some(Some(Pi32Inst::WideMul {
                hi: Gpr::R1,
                lo: Gpr::R0,
                lhs: if *lhs == rt { rs } else { *lhs },
                rhs: if *rhs == rt { rs } else { *rhs },
                signed: *signed,
                acc: crate::lir::WideMulAcc::Set,
            }))
        }
        // 2. Compound assignment `rD op= rT` where `rD != rT` and `rT` is dead after.
        Pi32Inst::Compound {
            dst,
            op:
                op @ (CompoundOp::Add
                | CompoundOp::Sub
                | CompoundOp::And
                | CompoundOp::Or
                | CompoundOp::Xor),
            rhs: AluRhs::Reg(r),
        } if *dst != rt && *r == rt && is_reg_dead_after(rest, rt) => {
            Some(Some(Pi32Inst::Compound {
                dst: *dst,
                op: *op,
                rhs: AluRhs::Reg(rs),
            }))
        }
        // 3a. GPR-destination instructions: `Mov`, `Ext`, `BinAlu`, `Unary`, `Load`
        Pi32Inst::Mov { dst, .. }
        | Pi32Inst::Ext { dst, .. }
        | Pi32Inst::BinAlu { dst, .. }
        | Pi32Inst::Unary { dst, .. }
        | Pi32Inst::Load { dst, .. } => {
            if !next.reads_reg(rt) {
                return None;
            }
            // `rD = smin(rD, rS)` / `smax` requires 1st arg == dst; don't rewrite dst's 1st arg.
            if let Pi32Inst::BinAlu {
                op: BinOp::Smin | BinOp::Smax,
                ..
            } = next
                && *dst == rt
            {
                return None;
            }
            if *dst != rt && !is_reg_dead_after(rest, rt) {
                return None;
            }
            let mut updated = next.clone();
            updated.rename_reads(rt, rs);
            if let Pi32Inst::Mov { dst: d, src: s } = updated
                && d == s
            {
                return Some(None);
            }
            Some(Some(updated))
        }
        // 3b. Memory store: `[addr] = rV`
        Pi32Inst::Store { .. } => {
            if !next.reads_reg(rt)
                || next.post_inc_base() == Some(rt)
                || !is_reg_dead_after(rest, rt)
            {
                return None;
            }
            let mut updated = next.clone();
            updated.rename_reads(rt, rs);
            Some(Some(updated))
        }
        _ => None,
    }
}

/// #496: Converts rotated unused-counter loops:
///   `rIdx = 0; .L_hdr: if (rIdx >= rEnd) goto .L_exit; .L_body: ... rIdx += 1; if (rIdx < rEnd) goto .L_body`
/// into 1-instruction DJNZ countdown loops (`if (--rIdx != 0) goto .L_body`).
/// Uses $O(1)$ [`aun_ir::lir_opt::LabelIndex`] instead of linear label scans.
pub(super) fn djnz_loops(insts: &mut Vec<Pi32Inst>) {
    let mut h = 0usize;
    while h + 5 < insts.len() {
        let Some(hdr_lbl) = insts[h].local_label() else {
            h += 1;
            continue;
        };
        if !hdr_lbl.starts_with(".L_") {
            h += 1;
            continue;
        }
        let Pi32Inst::CondGoto {
            signed: false,
            lhs: r_idx,
            op: CmpOp::Ge,
            rhs: CmpRhs::Reg(r_end),
            target: ref exit_lbl,
        } = insts[h + 1]
        else {
            h += 1;
            continue;
        };
        if r_idx == r_end {
            h += 1;
            continue;
        }
        let Some(body_lbl) = insts[h + 2].local_label().filter(|l| l.starts_with(".L_")) else {
            h += 1;
            continue;
        };
        let exit_lbl = exit_lbl.clone();
        let body_lbl = body_lbl.to_string();

        // Scan single-BB body up to `rIdx += 1` + `if (rIdx < rEnd) goto .L_body`.
        let mut l_opt: Option<usize> = None;
        let mut body_clean = true;
        for (k, inst) in insts.iter().enumerate().skip(h + 3) {
            if let Pi32Inst::CondGoto {
                signed: false,
                lhs,
                op: CmpOp::Lt,
                rhs: CmpRhs::Reg(rhs),
                target,
            } = inst
                && *lhs == r_idx
                && *rhs == r_end
                && target == &body_lbl
            {
                l_opt = Some(k);
                break;
            }
            if matches!(
                inst,
                Pi32Inst::Label { .. }
                    | Pi32Inst::Call(_)
                    | Pi32Inst::CallInd(_)
                    | Pi32Inst::Goto(_)
                    | Pi32Inst::CondGoto { .. }
                    | Pi32Inst::DjnzGoto { .. }
                    | Pi32Inst::PredBegin { .. }
                    | Pi32Inst::Rts
            ) {
                body_clean = false;
                break;
            }
            if inst.as_reg_add_imm() == Some((r_idx, 1))
                && matches!(
                    insts.get(k + 1),
                    Some(Pi32Inst::CondGoto {
                        signed: false,
                        lhs,
                        op: CmpOp::Lt,
                        rhs: CmpRhs::Reg(rhs),
                        target,
                    }) if *lhs == r_idx && *rhs == r_end && target == &body_lbl
                )
            {
                continue;
            }
            if inst.mentions_reg(r_idx) || inst.mentions_reg(r_end) {
                body_clean = false;
                break;
            }
        }
        let Some(l) = l_opt else {
            h += 1;
            continue;
        };
        if !body_clean || l < h + 4 || insts[l - 1].as_reg_add_imm() != Some((r_idx, 1)) {
            h += 1;
            continue;
        }
        // $O(1)$ label index lookup for `exit_lbl`.
        let labels = aun_ir::lir_opt::LabelIndex::build(insts, Pi32Inst::label_name);
        let r_idx_dead = labels
            .get(&exit_lbl)
            .is_some_and(|ei| is_reg_dead_after(&insts[ei + 1..], r_idx));
        if !r_idx_dead {
            h += 1;
            continue;
        }

        // Find `rIdx = 0` in preheader.
        let mut zero_idx: Option<usize> = None;
        for p in (h.saturating_sub(8)..h).rev() {
            if matches!(insts[p], Pi32Inst::LoadImm { dst, imm: 0 } if dst == r_idx) {
                zero_idx = Some(p);
                break;
            }
            if matches!(
                insts[p],
                Pi32Inst::Label { .. }
                    | Pi32Inst::Call(_)
                    | Pi32Inst::CallInd(_)
                    | Pi32Inst::Goto(_)
                    | Pi32Inst::CondGoto { .. }
                    | Pi32Inst::DjnzGoto { .. }
                    | Pi32Inst::PredBegin { .. }
            ) || insts[p].mentions_reg(r_idx)
                || insts[p].mentions_reg(r_end)
            {
                break;
            }
        }
        let Some(zi) = zero_idx else {
            h += 1;
            continue;
        };

        insts[zi] = Pi32Inst::Mov {
            dst: r_idx,
            src: r_end,
        };
        insts[h + 1] = Pi32Inst::CondGoto {
            signed: false,
            lhs: r_idx,
            op: CmpOp::Eq,
            rhs: CmpRhs::Imm(0),
            target: exit_lbl,
        };
        insts[l] = Pi32Inst::DjnzGoto {
            reg: r_idx,
            target: body_lbl,
        };
        insts.remove(l - 1);
        h += 1;
    }
}
