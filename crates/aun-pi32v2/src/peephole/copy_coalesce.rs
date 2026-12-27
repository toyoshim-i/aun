//! #509 / #537: Folds `rT = <expr>; ...; rD = rT` into `rD = <expr>; ...` on typed
//! [`Pi32Inst`] when `rT` dies at the copy and `rD` is untouched in between.

use super::is_reg_dead_after;
use crate::lir::{AluRhs, BinOp, Gpr, MemAddr, Pi32Inst};

/// Returns `true` if `inst` defines `rt` with a form whose destination can be freely
/// retargeted to any other GPR `rd` (`Mov`, `LoadImm`, `LoadSym(__aun_ro_*)`, non-post-inc
/// scalar `Load`, or 3-operand ALU/shift/mul within immediate range).
fn is_retargetable_def(inst: &Pi32Inst, rt: Gpr) -> bool {
    match inst {
        Pi32Inst::Mov { dst, .. } => *dst == rt,
        Pi32Inst::LoadImm { dst, imm } => *dst == rt && u32::try_from(*imm).is_ok(),
        Pi32Inst::LoadSym { dst, sym } => *dst == rt && sym.starts_with("__aun_ro_"),
        Pi32Inst::Load { dst, addr, .. } => *dst == rt && !matches!(addr, MemAddr::PostInc { .. }),
        Pi32Inst::BinAlu { dst, op, rhs, .. } if *dst == rt => match (op, rhs) {
            (BinOp::Add, AluRhs::Reg(_)) => true,
            (BinOp::Add, AluRhs::Imm(n)) => (0..=4095).contains(n),
            (BinOp::Sub | BinOp::And | BinOp::Or | BinOp::Xor, AluRhs::Reg(_)) => true,
            (BinOp::Mul, AluRhs::Reg(_)) => true,
            (BinOp::Mul, AluRhs::Imm(n)) => (0..=127).contains(n),
            (BinOp::Shl | BinOp::ShrU | BinOp::ShrS, AluRhs::Imm(n)) => (0..=255).contains(n),
            _ => false,
        },
        _ => false,
    }
}

/// Retargets the destination of a `is_retargetable_def` instruction from `rt` to `rd`.
/// Returns `None` if the result becomes a redundant self-move `rd = rd`.
fn retarget_def_dst(inst: &Pi32Inst, rd: Gpr) -> Option<Pi32Inst> {
    match inst {
        Pi32Inst::Mov { src, .. } => {
            if *src == rd {
                None
            } else {
                Some(Pi32Inst::Mov { dst: rd, src: *src })
            }
        }
        Pi32Inst::LoadImm { imm, .. } => Some(Pi32Inst::LoadImm { dst: rd, imm: *imm }),
        Pi32Inst::LoadSym { sym, .. } => Some(Pi32Inst::LoadSym {
            dst: rd,
            sym: sym.clone(),
        }),
        Pi32Inst::Load {
            width,
            signed,
            addr,
            ..
        } => Some(Pi32Inst::Load {
            dst: rd,
            width: *width,
            signed: *signed,
            addr: *addr,
        }),
        Pi32Inst::BinAlu { lhs, op, rhs, .. } => Some(Pi32Inst::BinAlu {
            dst: rd,
            lhs: *lhs,
            op: *op,
            rhs: *rhs,
        }),
        _ => None,
    }
}

pub(super) fn coalesce_copy_into_def(insts: &mut Vec<Pi32Inst>) {
    let mut deleted = vec![false; insts.len()];
    let mut changed = false;

    let mut pred_depth = 0usize;
    for c in 0..insts.len() {
        if deleted[c] {
            continue;
        }
        if matches!(insts[c], Pi32Inst::PredBegin { .. }) {
            pred_depth += 1;
            continue;
        }
        if matches!(insts[c], Pi32Inst::PredEnd) {
            pred_depth = pred_depth.saturating_sub(1);
            continue;
        }
        if pred_depth > 0 {
            continue;
        }
        let Pi32Inst::Mov { dst: rd, src: rt } = insts[c] else {
            continue;
        };
        if rd == rt || rd == Gpr::R15 || rt == Gpr::R15 {
            continue;
        }
        if !is_reg_dead_after(&insts[c + 1..], rt) {
            continue;
        }

        // Walk back to `rt`'s unconditional def in the same basic block.
        let mut depth = 0i32;
        let mut reads = Vec::new();
        let mut def = None;
        for d in (0..c).rev() {
            if deleted[d] || insts[d].is_trivia() {
                continue;
            }
            let u = &insts[d];
            if matches!(
                u,
                Pi32Inst::Label { .. }
                    | Pi32Inst::Goto(_)
                    | Pi32Inst::Call(_)
                    | Pi32Inst::CallInd(_)
                    | Pi32Inst::Rts
                    | Pi32Inst::Push(_)
                    | Pi32Inst::Pop(_)
                    | Pi32Inst::CondGoto { .. }
                    | Pi32Inst::DjnzGoto { .. }
                    | Pi32Inst::Barrier(_)
            ) {
                break;
            }
            if matches!(u, Pi32Inst::PredEnd) {
                depth += 1;
                continue;
            }
            if matches!(u, Pi32Inst::PredBegin { .. }) {
                depth -= 1;
                if u.mentions_reg(rd) {
                    break;
                }
                if u.mentions_reg(rt) {
                    reads.push(d);
                }
                continue;
            }
            if u.writes_reg(rt) {
                if depth == 0 && is_retargetable_def(u, rt) {
                    def = Some(d);
                }
                break;
            }
            if u.mentions_reg(rd) {
                break;
            }
            if u.mentions_reg(rt) {
                if matches!(u, Pi32Inst::WideMul { .. } | Pi32Inst::WideShift { .. }) {
                    break;
                }
                reads.push(d);
            }
        }
        let Some(d) = def else {
            continue;
        };
        match retarget_def_dst(&insts[d], rd) {
            Some(new_def) => insts[d] = new_def,
            None => deleted[d] = true,
        }
        for r in reads {
            insts[r].rename_reads(rt, rd);
        }
        deleted[c] = true;
        changed = true;
    }

    if !changed {
        return;
    }
    let mut out = Vec::with_capacity(insts.len());
    for (idx, inst) in insts.drain(..).enumerate() {
        if !deleted[idx] {
            out.push(inst);
        }
    }
    *insts = out;
}

#[cfg(test)]
mod tests {
    use super::coalesce_copy_into_def;
    use crate::lir::{parse_stream, render_stream};

    fn run(asm: &str) -> String {
        let mut insts = parse_stream(asm);
        coalesce_copy_into_def(&mut insts);
        render_stream(&insts, asm.ends_with('\n'))
    }

    #[test]
    fn issue509_latch_copies_write_loop_carried_registers_directly() {
        let asm = "\
.L_f52_bb2:
\th[r5++=2] = r3
\tr3 = r7 + r9
\tr2 = 0
\tif (r3 < r9) {
\t\tr2 = 1
\t}
\tr11 = r6 + r8
\tr2 = r11 + r2
\tr6 = r2
\tr7 = r3
\tif (r5 < r10) goto .L_f52_bb2
.L_f52_bb4:
\trts
";
        let out = run(asm);
        assert!(out.contains("\tr7 = r7 + r9\n"), "{out}");
        assert!(out.contains("if (r7 < r9) {"), "{out}");
        assert!(out.contains("\tr6 = r11 + r2\n"), "{out}");
        assert!(
            !out.contains("r6 = r2\n") && !out.contains("r7 = r3\n"),
            "{out}"
        );
    }

    #[test]
    fn issue509_keeps_copy_when_destination_is_read_in_between() {
        let asm = "\
.L_f0_bb2:
\tr3 = r7 + r9
\tr2 = 0
\tif (r3 < r7) {
\t\tr2 = 1
\t}
\tr7 = r3
\tif (r5 < r10) goto .L_f0_bb2
.L_f0_bb4:
\trts
";
        assert_eq!(run(asm), asm);
    }
}
