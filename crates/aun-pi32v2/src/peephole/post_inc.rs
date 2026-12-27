//! Helpers that widen the #481 post-increment fold (#499, #520) on typed [`Pi32Inst`],
//! using $O(1)$ [`aun_ir::lir_opt::LabelIndex`] lookups instead of linear scans.

use crate::lir::{AluRhs, CompoundOp, Gpr, MemAddr, MemWidth, PackKind, Pi32Inst};
use aun_ir::lir_opt::LabelIndex;
use std::collections::{HashMap, HashSet};

/// #520: After copy coalescing, the pointer used for a store may already be in the
/// register used to advance a private cursor slot `[r15+off]`.
pub(super) fn fold_private_cursors(
    insts: &mut Vec<Pi32Inst>,
    slots: &HashMap<String, HashSet<u32>>,
) {
    let mut out = Vec::with_capacity(insts.len());
    let mut private: Option<&HashSet<u32>> = None;
    let mut i = 0usize;
    while i < insts.len() {
        if let Some(name) = insts[i].fn_label() {
            private = slots.get(name);
        }
        if let Some((dst, MemWidth::Word, None, off)) = insts[i].r15_imm_load()
            && dst != Gpr::R15
            && private.is_some_and(|set| set.contains(&off))
            && i + 1 < insts.len()
            && let Some((base, step @ (1 | 2 | 4))) = insts[i + 1].as_reg_add_imm()
            && base == dst
            && cursor_still_live(&out, dst, off)
            && try_fold_post_inc(&mut out, dst, step as u8)
        {
            i += 2;
            continue;
        }
        out.push(insts[i].clone());
        i += 1;
    }
    *insts = out;
}

/// Look back through a plain store via the cursor and independent ALU instructions only.
/// Reject post-increment, packets, and unknown writes.
fn cursor_still_live(prev: &[Pi32Inst], reg: Gpr, off: u32) -> bool {
    let mut stored = false;
    for inst in prev.iter().rev().take(5) {
        if inst.r15_imm_load() == Some((reg, MemWidth::Word, None, off)) {
            return stored;
        }
        if let Pi32Inst::Store {
            addr: MemAddr::BaseOff { base, off: 0 },
            ..
        } = *inst
            && base == reg
        {
            stored = true;
            continue;
        }
        if !matches!(
            inst.classify_packable(),
            Some((PackKind::Alu, _, writes)) if (writes & (reg.mask() | Gpr::R15.mask())) == 0
        ) {
            break;
        }
    }
    false
}

/// Returns `true` when every path starting at `insts[start]` writes `reg` before reading it.
/// Labels fall through; local `goto` / `if (...) goto` targets are followed via $O(1)$
/// [`LabelIndex`] up to `depth` times.
fn written_before_read(
    insts: &[Pi32Inst],
    labels: &LabelIndex<'_>,
    start: usize,
    reg: Gpr,
    depth: u8,
) -> bool {
    for (k, inst) in insts.iter().enumerate().skip(start).take(16) {
        if inst.is_trivia() {
            continue;
        }
        if inst.local_label().is_some_and(|l| l.starts_with(".L_")) {
            continue;
        }
        if inst.is_return() {
            return reg != Gpr::R0;
        }
        if let Pi32Inst::Goto(tgt) = inst {
            return depth > 0
                && tgt.starts_with(".L_")
                && labels
                    .get(tgt)
                    .is_some_and(|p| written_before_read(insts, labels, p + 1, reg, depth - 1));
        }
        if let Pi32Inst::CondGoto { target, .. } = inst {
            return depth > 0
                && !inst.reads_reg(reg)
                && target.starts_with(".L_")
                && labels
                    .get(target)
                    .is_some_and(|p| written_before_read(insts, labels, p + 1, reg, depth - 1))
                && written_before_read(insts, labels, k + 1, reg, depth - 1);
        }
        if inst.is_control() || matches!(inst, Pi32Inst::Raw(_)) {
            return false;
        }
        if inst.reads_reg(reg) {
            return false;
        }
        if inst.writes_reg(reg) {
            return true;
        }
    }
    false
}

/// Rewrites `rT = rP; rT += k; <insns not touching rP/rT>; rP = rT` into `rP += k` when `rT` is
/// dead afterwards, exposing the increment to [`try_fold_post_inc`].
pub(super) fn fold_copy_through_increment(insts: &mut Vec<Pi32Inst>) {
    let mut a = 0usize;
    while a + 2 < insts.len() {
        let Pi32Inst::Mov { dst: rt, src: rp } = insts[a] else {
            a += 1;
            continue;
        };
        let Some((r_inc, k)) = insts[a + 1].as_reg_add_imm() else {
            a += 1;
            continue;
        };
        if rt == rp || r_inc != rt || rp == Gpr::R15 {
            a += 1;
            continue;
        }
        let mut b = a + 2;
        let mut found = None;
        while b < insts.len() && b < a + 12 {
            if matches!(insts[b], Pi32Inst::Mov { dst, src } if dst == rp && src == rt) {
                found = Some(b);
                break;
            }
            if insts[b].is_control() || insts[b].mentions_reg(rp) || insts[b].mentions_reg(rt) {
                break;
            }
            b += 1;
        }
        if let Some(b) = found {
            let dead = {
                let labels = LabelIndex::build(insts, Pi32Inst::label_name);
                written_before_read(insts, &labels, b + 1, rt, 3)
            };
            if dead {
                insts[a + 1] = Pi32Inst::Compound {
                    dst: rp,
                    op: CompoundOp::Add,
                    rhs: AluRhs::Imm(k),
                };
                insts.remove(b);
                insts.remove(a);
                continue;
            }
        }
        a += 1;
    }
}

/// Folds a preceding `[rP+0]` / `h[rP+0]` / `b[rP+0]` load or store with a trailing
/// `rP += step` (`step` matching the access width `1|2|4`) into `[rP++=step]` when `rP` is
/// untouched in between (stepping over predicated blocks that do not mention `rP`, #499).
pub(super) fn try_fold_post_inc(prev: &mut [Pi32Inst], rp: Gpr, step: u8) -> bool {
    let mut idx = prev.len();
    while idx > 0 {
        idx -= 1;
        if prev[idx].is_trivia() {
            continue;
        }
        if matches!(prev[idx], Pi32Inst::PredEnd) {
            match skip_pred_block_back(prev, idx, rp) {
                Some(open) => {
                    idx = open;
                    continue;
                }
                None => return false,
            }
        }
        if prev[idx].is_control() {
            return false;
        }
        match &mut prev[idx] {
            Pi32Inst::Load {
                dst, width, addr, ..
            } if matches!(*addr, MemAddr::BaseOff { base, off: 0 } if base == rp) => {
                if width.bytes() == step && *dst != rp {
                    *addr = MemAddr::PostInc { base: rp, step };
                    return true;
                }
                return false;
            }
            Pi32Inst::Store { width, addr, src } if matches!(*addr, MemAddr::BaseOff { base, off: 0 } if base == rp) =>
            {
                if width.bytes() == step && *src != rp {
                    *addr = MemAddr::PostInc { base: rp, step };
                    return true;
                }
                return false;
            }
            _ => {}
        }
        if prev[idx].mentions_reg(rp) {
            return false;
        }
    }
    false
}

/// Backward scan helper: `prev[close]` is `PredEnd` (`}`) closing a predicated block.
/// Returns the index of the opening `PredBegin` when no line of the block mentions `rp`.
fn skip_pred_block_back(prev: &[Pi32Inst], close: usize, rp: Gpr) -> Option<usize> {
    let mut i = close;
    while i > 0 {
        i -= 1;
        if prev[i].mentions_reg(rp) {
            return None;
        }
        if matches!(prev[i], Pi32Inst::PredBegin { .. }) {
            return Some(i);
        }
        if prev[i].is_control() {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{parse_stream, render_stream};

    #[test]
    fn issue499_folds_copy_through_increment_past_predicated_block_into_post_inc() {
        let asm = "\
.L_f52:
.L_f52_bb1:
\tif (r5 >= r10) goto .L_f52_bb3
.L_f52_bb2:
\tr11 = h[r4+0] (s)
\tr3 = r11 + r12
\th[r5+0] = r3
\tr3 = r7 + r9
\tr2 = 0
\tif (r3 < r7) {
\t\tr2 = 1
\t}
\tr11 = r6 + r8
\tr2 = r11 + r2
\tr11 = r5
\tr11 += 2
\tr6 = r2
\tr7 = r3
\tr5 = r11
\tgoto .L_f52_bb1
.L_f52_bb3:
\trts
";
        let out = crate::peephole::peephole_pi32v2(asm, &HashMap::new());
        assert!(
            out.contains("h[r5++=2] = r3"),
            "#499: expected post-increment:\n{out}"
        );
        assert!(
            !out.contains("r5 = r11"),
            "#499: expected copy removed:\n{out}"
        );
    }

    #[test]
    fn issue499_keeps_copy_when_temp_is_live_after() {
        let asm = "\
.L_f1:
\th[r5+0] = r3
\tr11 = r5
\tr11 += 2
\tr5 = r11
\tr0 = r11
\trts
";
        let out = crate::peephole::peephole_pi32v2(asm, &HashMap::new());
        assert!(
            out.contains("r11 += 2") || out.contains("r11 = r5 + 2"),
            "{out}"
        );
    }

    #[test]
    fn issue520_cursor_reload_requires_an_unchanged_base() {
        let check = |op: &str| {
            let prev = vec![
                Pi32Inst::parse_line("r3 = [r15+220]"),
                Pi32Inst::parse_line(op),
                Pi32Inst::parse_line("h[r3+0] = r5"),
            ];
            cursor_still_live(&prev, Gpr(3), 220)
        };
        assert!(check("r6 += 1"));
        for barrier in [
            "r3 += 1",
            "r15 += 1",
            "call f",
            "h[r3++=2] = r5",
            "[r15+220] = r5",
            ".Lexit:",
        ] {
            assert!(!check(barrier));
        }
    }

    #[test]
    fn issue520_fold_only_private_output_cursors() {
        let asm = "emit:\n\tr3 = [r15+220]\n\tr12 += 1\n\th[r3+0] = r5\n\tr3 = [r15+220]\n\tr3 += 2\n\t[r15+220] = r3\n";
        let mut no_slots = parse_stream(asm);
        fold_private_cursors(&mut no_slots, &HashMap::new());
        assert_eq!(render_stream(&no_slots, true), asm);

        let slots = HashMap::from([("emit".into(), HashSet::from([220]))]);
        let mut with_slots = parse_stream(asm);
        fold_private_cursors(&mut with_slots, &slots);
        let folded = render_stream(&with_slots, true);
        assert_eq!(folded.matches("r3 = [r15+220]").count(), 1);
        assert!(folded.contains("h[r3++=2] = r5"), "{folded}");
    }
}
