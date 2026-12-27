//! #501 / #510 / #521: Keeps a per-iteration constant or invariant private slot reload
//! of a single-block loop (or repeated multiplier within a block) in `r14` on typed [`Pi32Inst`].

use crate::lir::{AluRhs, BinOp, CmpRhs, Gpr, MemAddr, MemWidth, Pi32Inst};
use std::collections::{HashMap, HashSet};

/// What a candidate def puts in `r14`: an immediate or a private-slot reload.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Inv {
    Const(u32),
    Slot {
        width: MemWidth,
        signed: Option<bool>,
        off: u32,
    },
}

impl Inv {
    fn to_r14_load(&self) -> Pi32Inst {
        match *self {
            Self::Const(c) => Pi32Inst::LoadImm {
                dst: Gpr::R14,
                imm: i64::from(c),
            },
            Self::Slot { width, signed, off } => Pi32Inst::Load {
                dst: Gpr::R14,
                width,
                signed,
                addr: MemAddr::BaseOff {
                    base: Gpr::R15,
                    off: off as i32,
                },
            },
        }
    }
}

/// Byte range `(off, width)` of an `r15`-relative store or RMW, `Some(None)` if the offset
/// is unknown (`[r15+rI]`), or `None` if `inst` does not store through `r15`.
fn r15_store_range(inst: &Pi32Inst) -> Option<Option<(u32, u32)>> {
    let (width, addr) = match *inst {
        Pi32Inst::Store { width, addr, .. } | Pi32Inst::MemRmw { width, addr, .. } => (width, addr),
        _ => return None,
    };
    match addr {
        MemAddr::BaseOff {
            base: Gpr::R15,
            off,
        } if off >= 0 => Some(Some((off as u32, u32::from(width.bytes())))),
        MemAddr::BaseOff { base: Gpr::R15, .. }
        | MemAddr::BaseReg { base: Gpr::R15, .. }
        | MemAddr::PostInc { base: Gpr::R15, .. } => Some(None),
        _ => None,
    }
}

/// A read of `reg` that can name `r14` instead: `smin`/`smax`, a register-register ALU op,
/// or a compare-and-branch. Returns `None` if `inst` reads `reg` in any other form.
fn reads_replaceable(inst: &Pi32Inst, reg: Gpr) -> Option<bool> {
    if !inst.mentions_reg(reg) {
        return Some(false);
    }
    // A pure redefinition `rX = <rhs without rX>` reads nothing.
    if !inst.reads_reg(reg) && inst.writes_reg(reg) {
        return Some(false);
    }
    match *inst {
        Pi32Inst::CondGoto { lhs, rhs, .. } => {
            let matches_op = lhs == reg || rhs == CmpRhs::Reg(reg);
            matches_op.then_some(true)
        }
        Pi32Inst::BinAlu {
            dst,
            lhs,
            op,
            rhs: AluRhs::Reg(r),
        } if dst != reg => {
            let op_ok = matches!(
                op,
                BinOp::Add
                    | BinOp::Sub
                    | BinOp::And
                    | BinOp::Or
                    | BinOp::Xor
                    | BinOp::Mul
                    | BinOp::Smin
                    | BinOp::Smax
            );
            (op_ok && (lhs == reg || r == reg)).then_some(true)
        }
        _ => None,
    }
}

/// #521: After instruction selection, a call-free block may have a free `r14` even when
/// earlier allocation reserved it for memory ops. Cache a repeatedly spilled multiplier.
fn cache_multiplier(block: &mut Vec<Pi32Inst>, private: &HashSet<u32>) {
    if private.is_empty()
        || block.len() > 256
        || block.iter().any(|inst| {
            inst.mentions_reg(Gpr::R14)
                || matches!(
                    inst,
                    Pi32Inst::Packet(_, _)
                        | Pi32Inst::PredBegin { .. }
                        | Pi32Inst::PredEnd
                        | Pi32Inst::Call(_)
                        | Pi32Inst::CallInd(_)
                        | Pi32Inst::CondGoto { .. }
                        | Pi32Inst::DjnzGoto { .. }
                        | Pi32Inst::Rts
                )
        })
    {
        return;
    }

    for start in 0..block.len() {
        let Some((MemWidth::Word, off, src)) = block[start].r15_imm_store() else {
            continue;
        };
        if !private.contains(&off) {
            continue;
        }
        let mut hits: Vec<(usize, Gpr)> = Vec::new();
        for i in start + 1..block.len().saturating_sub(1) {
            if matches!(block[i], Pi32Inst::Goto(_))
                || r15_store_range(&block[i])
                    .is_some_and(|range| range.is_none_or(|(s, w)| s < off + 4 && off < s + w))
            {
                break;
            }
            let Some((reg, MemWidth::Word, None, o)) = block[i].r15_imm_load() else {
                continue;
            };
            if o != off || reg == Gpr::R14 || reg == Gpr::R15 {
                continue;
            }
            let mul = &block[i + 1];
            let is_mul = matches!(mul, Pi32Inst::BinAlu { op: BinOp::Mul, .. });
            if !is_mul || reads_replaceable(mul, reg) != Some(true) {
                continue;
            }
            // Only erase a reload when its destination dies before any other read.
            if !mul.writes_reg(reg)
                && !block[i + 2..]
                    .iter()
                    .find(|x| x.mentions_reg(reg) || matches!(x, Pi32Inst::Goto(_)))
                    .is_some_and(|x| x.writes_reg(reg) && !x.reads_reg(reg))
            {
                continue;
            }
            hits.push((i, reg));
        }
        if hits.len() < 2 {
            continue;
        }
        let mut drop = vec![false; block.len()];
        for (i, reg) in hits {
            drop[i] = true;
            block[i + 1].rename_reads(reg, Gpr::R14);
        }
        let mut rebuilt = Vec::with_capacity(block.len() + 1);
        for (idx, inst) in block.drain(..).enumerate() {
            if drop[idx] {
                continue;
            }
            rebuilt.push(inst);
            if idx == start {
                rebuilt.push(Pi32Inst::Mov { dst: Gpr::R14, src });
            }
        }
        *block = rebuilt;
        break;
    }
}

pub(super) fn loop_const_r14(
    insts: &mut Vec<Pi32Inst>,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) {
    let empty = HashSet::new();

    // First, run `#521` intra-block multiplier caching on each `.L_f*` block.
    let mut i = 0usize;
    let mut cur_fn: Option<String> = None;
    while i < insts.len() {
        if let Some(name) = insts[i].fn_label() {
            cur_fn = Some(name.to_string());
        }
        if insts[i]
            .local_label()
            .is_some_and(|l| l.starts_with(".L_f"))
            && let Some(ref fname) = cur_fn
            && let Some(private) = fn_ssa_offs.get(fname)
        {
            let body_start = i + 1;
            let body_len = insts[body_start..]
                .iter()
                .take_while(|x| x.label_name().is_none())
                .count();
            let mut slice: Vec<Pi32Inst> = insts[body_start..body_start + body_len].to_vec();
            let orig_len = slice.len();
            cache_multiplier(&mut slice, private);
            if slice.len() != orig_len || slice != insts[body_start..body_start + body_len] {
                let new_len = slice.len();
                insts.splice(body_start..body_start + body_len, slice);
                i = body_start + new_len;
                continue;
            }
        }
        i += 1;
    }

    // Track enclosing function label for every line index.
    let mut fn_of: Vec<Option<String>> = Vec::with_capacity(insts.len());
    let mut cur_fn_name: Option<String> = None;
    for inst in insts.iter() {
        if let Some(name) = inst.fn_label() {
            cur_fn_name = Some(name.to_string());
        }
        fn_of.push(cur_fn_name.clone());
    }

    let mut inserts: Vec<(usize, Pi32Inst)> = Vec::new();
    let mut deleted = vec![false; insts.len()];

    let mut h = 0usize;
    while h < insts.len() {
        let Some(lbl) = insts[h]
            .local_label()
            .filter(|l| l.starts_with(".L_"))
            .map(str::to_string)
        else {
            h += 1;
            continue;
        };

        // Single-block body ending in a backedge to `lbl`; side exits to other labels are fine.
        let mut e = None;
        let mut ok = true;
        for (idx, inst) in insts.iter().enumerate().skip(h + 1) {
            if inst.is_trivia() {
                continue;
            }
            if matches!(
                inst,
                Pi32Inst::Label { .. }
                    | Pi32Inst::PredBegin { .. }
                    | Pi32Inst::PredEnd
                    | Pi32Inst::Rts
            ) {
                ok = false;
                break;
            }
            let backedge_target = match inst {
                Pi32Inst::Goto(t)
                | Pi32Inst::CondGoto { target: t, .. }
                | Pi32Inst::DjnzGoto { target: t, .. } => Some(t.as_str()),
                _ => None,
            };
            if backedge_target == Some(lbl.as_str()) {
                e = Some(idx);
                break;
            }
            if matches!(
                inst,
                Pi32Inst::Goto(_) | Pi32Inst::Call(_) | Pi32Inst::CallInd(_)
            ) || inst.mentions_reg(Gpr::R14)
            {
                ok = false;
                break;
            }
        }
        let Some(e) = e.filter(|_| ok) else {
            h += 1;
            continue;
        };
        if insts[e].mentions_reg(Gpr::R14) {
            h = e + 1;
            continue;
        }

        // Entered only by falling into `lbl` (no other jump targeting `lbl`).
        let other_refs = insts.iter().enumerate().any(|(idx, inst)| {
            idx != e
                && matches!(
                    inst,
                    Pi32Inst::Goto(t)
                        | Pi32Inst::CondGoto { target: t, .. }
                        | Pi32Inst::DjnzGoto { target: t, .. }
                    if t == &lbl
                )
        });
        let falls_in = insts[..h]
            .iter()
            .rev()
            .find(|inst| !inst.is_trivia())
            .is_some_and(|inst| !(matches!(inst, Pi32Inst::Goto(_)) || inst.is_return()));
        if other_refs || !falls_in {
            h = e + 1;
            continue;
        }

        let private = fn_of[h]
            .as_deref()
            .and_then(|name| fn_ssa_offs.get(name))
            .unwrap_or(&empty);
        let mut stored: Option<Vec<(u32, u32)>> = Some(Vec::new());
        for inst in &insts[h + 1..=e] {
            match r15_store_range(inst) {
                Some(Some(r)) => {
                    if let Some(v) = stored.as_mut() {
                        v.push(r);
                    }
                }
                Some(None) => stored = None,
                None => {}
            }
        }
        let slot_invariant = |off: u32, w: u32| {
            private.contains(&off)
                && stored
                    .as_ref()
                    .is_some_and(|v| v.iter().all(|&(so, sw)| so + sw <= off || off + w <= so))
        };

        let mut cands: Vec<(usize, Inv, Gpr, Vec<usize>)> = Vec::new();
        for d in (h + 1)..e {
            let (rx, inv) = match insts[d] {
                Pi32Inst::LoadImm { dst, imm }
                    if dst != Gpr::R14 && dst != Gpr::R15 && u32::try_from(imm).is_ok() =>
                {
                    (dst, Inv::Const(imm as u32))
                }
                _ => match insts[d].r15_imm_load() {
                    Some((dst, width, signed, off))
                        if dst != Gpr::R14
                            && dst != Gpr::R15
                            && slot_invariant(off, u32::from(width.bytes())) =>
                    {
                        (dst, Inv::Slot { width, signed, off })
                    }
                    _ => continue,
                },
            };
            let mut uses = Vec::new();
            let mut redefined = false;
            let mut blocked = false;
            for (j, inst_j) in insts.iter().enumerate().take(e + 1).skip(d + 1) {
                match reads_replaceable(inst_j, rx) {
                    Some(true) => uses.push(j),
                    Some(false) => {}
                    None => {
                        blocked = true;
                        break;
                    }
                }
                if inst_j.writes_reg(rx) {
                    redefined = true;
                    break;
                }
                if let Pi32Inst::CondGoto { target, .. } = inst_j
                    && !target.starts_with(".L_f")
                {
                    blocked = true;
                    break;
                }
            }
            let dead_at_latch = !blocked && lbl.starts_with(".L_f") && rx.is_scratch();
            if (redefined || dead_at_latch) && !uses.is_empty() {
                cands.push((d, inv, rx, uses));
            }
        }

        let best = cands
            .iter()
            .map(|(_, inv, _, _)| inv)
            .max_by_key(|&inv| {
                let n = cands.iter().filter(|x| &x.1 == inv).count();
                match inv {
                    Inv::Slot { .. } => (n, 1, 0),
                    Inv::Const(c) => (n, 0, (*c as i32).unsigned_abs()),
                }
            })
            .cloned();
        if let Some(inv) = best {
            for (d, cv, rx, uses) in &cands {
                if *cv != inv {
                    continue;
                }
                for &j in uses {
                    insts[j].rename_reads(*rx, Gpr::R14);
                }
                deleted[*d] = true;
            }
            inserts.push((h, inv.to_r14_load()));
        }
        h = e + 1;
    }

    if inserts.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(insts.len() + inserts.len());
    let mut k = 0usize;
    for (idx, inst) in insts.drain(..).enumerate() {
        if k < inserts.len() && inserts[k].0 == idx {
            out.push(inserts[k].1.clone());
            k += 1;
        }
        if !deleted[idx] {
            out.push(inst);
        }
    }
    *insts = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{parse_stream, render_stream};

    fn run(asm: &str, private: &HashMap<String, HashSet<u32>>) -> String {
        let mut insts = parse_stream(asm);
        loop_const_r14(&mut insts, private);
        render_stream(&insts, asm.ends_with('\n'))
    }

    #[test]
    fn issue510_keeps_clamp_constant_in_r14() {
        let asm = "\
__aun_fn_50_svf:
.L_f50_bb4:
\tif (r7 >= r10) goto .L_f50_bb3
.L_f50_bb5:
\tr3 = h[r7+0] (s)
\tr1_r0 = r0 * r1 (s)
\tr2 = r12 << 1
\tr11 = r2 - r4
\tr11 = smin(r11, r13)
\tr1 = 3221225472
\tr11 = smax(r11, r1)
\tr12 = r2 - r5
\tr12 = smin(r12, r13)
\tr12 = smax(r12, r1)
\tr3 = r3 >>> 8
\tr1 = 32767
\tr3 = smin(r3, r1)
\tr1 = 4294934528
\tr3 = smax(r3, r1)
\th[r7++=2] = r3
\tif (r7 < r10) goto .L_f50_bb5
\tgoto .L_f50_bb3
.L_f50_bb3:
\trts
";
        let out = run(asm, &HashMap::new());
        assert!(
            out.contains("\tr14 = 3221225472\n.L_f50_bb5:"),
            "expected r14 preload before the loop:\n{out}"
        );
        assert!(!out.contains("r1 = 3221225472"), "{out}");
        assert!(
            out.contains("r11 = smax(r11, r14)") && out.contains("r12 = smax(r12, r14)"),
            "{out}"
        );
        assert!(out.contains("r1 = 4294934528"), "{out}");
    }

    #[test]
    fn issue510_skips_loops_that_touch_r14() {
        let asm = "\
.L_f0_bb1:
\tif (r7 >= r10) goto .L_f0_bb3
.L_f0_bb2:
\tr1 = 3221225472
\tr11 = smax(r11, r1)
\tr14 = r15 + r1
\tr1 = 5
\tif (r7 < r10) goto .L_f0_bb2
.L_f0_bb3:
\trts
";
        assert_eq!(run(asm, &HashMap::new()), asm);
    }

    #[test]
    fn issue501_keeps_invariant_private_slot_reload_in_r14() {
        let asm = "\
__aun_fn_7_mix:
\tr4 = 0
.L_f7_bb19:
\tr3 = h[r6+0] (s)
\tr1 = [r15+348]
\tr2 = r3 * r1
\t[r9+0] += r2
\tr1 = 128
\tr10 = r9 + r1
\tr3 = h[r6+2] (s)
\tr1 = [r15+348]
\tr3 = r3 * r1
\t[r10+4] += r3
\tr4 += 2
\tr1 = [r15+368]
\tif (r4 < r1) goto .L_f7_bb19
\trts
";
        let mut private = HashMap::new();
        private.insert("__aun_fn_7_mix".to_string(), HashSet::from([348u32, 368]));
        let out = run(asm, &private);
        assert!(
            out.contains("\tr14 = [r15+348]\n.L_f7_bb19:"),
            "expected the p_gs reload hoisted into r14:\n{out}"
        );
        assert!(!out.contains("r1 = [r15+348]"), "{out}");
        assert!(
            out.contains("r2 = r3 * r14") && out.contains("r3 = r3 * r14"),
            "{out}"
        );

        let other = run(asm, &HashMap::new());
        assert!(other.contains("r1 = [r15+348]"), "{other}");

        let stored = asm.replace("\tr4 += 2\n", "\tr4 += 2\n\th[r15+350] = r4\n");
        let out = run(&stored, &private);
        assert!(out.contains("r1 = [r15+348]"), "{out}");
    }

    #[test]
    fn issue501_hoists_slot_reload_alive_to_djnz_latch() {
        let asm = "\
__aun_fn_52_mix:
\tif (r4 == 0) goto .L_f52_bb59
.L_f52_bb19:
\tr3 = h[r6+0] (s)
\tr1 = [r15+356]
\tr3 = r3 * r1
\t[r10+0] += r3
\tr3 = h[r6+2] (s)
\tr1 = [r15+356]
\tr3 = r3 * r1
\t[r10+4] += r3
\tr6 += 4
\tr10 += 8
\tif (--r4 != 0) goto .L_f52_bb19
.L_f52_bb59:
\trts
";
        let mut private = HashMap::new();
        private.insert("__aun_fn_52_mix".to_string(), HashSet::from([356u32]));
        let out = run(asm, &private);
        assert!(
            out.contains("\tr14 = [r15+356]\n.L_f52_bb19:"),
            "expected slot reload hoisted into r14 before DJNZ loop:\n{out}"
        );
        assert!(!out.contains("r1 = [r15+356]"), "{out}");
        assert_eq!(out.matches("r3 = r3 * r14").count(), 2, "{out}");
    }

    #[test]
    fn issue521_cache_private_multiplier_only_until_clobber() {
        let body = [
            "[r15+364] = r0",
            "r1 = [r15+364]",
            "r2 = r11 * r1",
            "r1 = 128",
            "r1 = [r15+364]",
            "r2 = r12 * r1",
            "r1 = 4",
        ];
        let run_case = |barrier: &str| {
            let mut lines: Vec<Pi32Inst> = body.iter().map(|s| Pi32Inst::parse_line(s)).collect();
            lines[3] = Pi32Inst::parse_line(barrier);
            cache_multiplier(&mut lines, &HashSet::from([364]));
            render_stream(&lines, false)
        };
        assert_eq!(run_case("r1 = 128").matches("* r14").count(), 2);
        for barrier in [
            "call f",
            "r14 = 2",
            "h[r15+366] = r1",
            "r1 = r1 + 1",
            "if (r0 == 0) goto .L",
        ] {
            assert!(!run_case(barrier).contains("* r14"));
        }
    }
}
