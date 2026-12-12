//! #510: keeps a per-iteration constant of a single-block loop in `r14`.
//!
//! The function-wide planner (#497 / #500) only hands out `r4..=r13`. It cannot use `r14`
//! because codegen may take `r14` as an instruction scratch (large offsets, shared indexed
//! loads, wide compares). Once the code is emitted, it is known exactly whether a loop body
//! touches `r14`. `r14` is never live across a block label: intra-block temps and codegen
//! scratch uses are block-local. So a loop body that never mentions `r14` can keep one
//! constant in it, loaded once before the loop.
//!
//! #501: a reload of a function-private `[r15+off]` slot (spilled SSA value or non-address-taken
//! local) that the loop never stores is just as invariant, and each one also costs a memory
//! access. Such slots cannot alias pointer stores, so only `r15`-relative stores can change them.

use std::collections::{HashMap, HashSet};

use super::{
    is_gpr, line_mentions_reg, parse_r15_imm_subword, parse_r15_imm_subword_rhs_ext,
    parse_r15_imm_word, replace_reg_token,
};

const DELETED: &str = "\u{0}deleted";

/// `rX = <u32 immediate>`.
fn parse_const_def(t: &str) -> Option<(&str, u32)> {
    let (lhs, rhs) = t.split_once(" = ")?;
    let lhs = lhs.trim();
    if !is_gpr(lhs) || lhs == "r14" || lhs == "r15" {
        return None;
    }
    rhs.trim().parse::<u32>().ok().map(|c| (lhs, c))
}

/// `rX = [r15+off]` / `rX = h[r15+off] (s)` / `rX = b[r15+off] (u)`: `(rX, rhs, off, width)`.
fn parse_slot_load(t: &str) -> Option<(&str, &str, u32, u32)> {
    let (lhs, rhs) = t.split_once(" = ")?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    if !is_gpr(lhs) || lhs == "r14" || lhs == "r15" {
        return None;
    }
    if let Some(off) = parse_r15_imm_word(rhs) {
        return Some((lhs, rhs, off, 4));
    }
    let (w, off, _) = parse_r15_imm_subword_rhs_ext(rhs)?;
    Some((lhs, rhs, off, u32::from(w)))
}

/// Byte range `(off, width)` of an `r15`-relative store, `Some(None)` for one whose offset is
/// unknown, `None` if `t` does not store through `r15`.
fn r15_store_range(t: &str) -> Option<Option<(u32, u32)>> {
    let (lhs, _) = t.split_once(" = ").or_else(|| t.split_once(" += "))?;
    let lhs = lhs.trim();
    if !lhs.contains("[r15") {
        return None;
    }
    if let Some(off) = parse_r15_imm_word(lhs) {
        return Some(Some((off, 4)));
    }
    Some(parse_r15_imm_subword(lhs).map(|(w, off)| (off, u32::from(w))))
}

/// Whether `t` writes `reg` (plain `rX = ...`, a compound `rX op= ...`, or the `r1_r0` pair).
fn writes_reg(t: &str, reg: &str) -> bool {
    if t.starts_with("r1_r0") {
        return reg == "r0" || reg == "r1";
    }
    t.split_whitespace().next() == Some(reg)
}

/// A read of `reg` that can name `r14` instead: `smin`/`smax`, a register-register ALU op, or
/// a compare-and-branch. Returns `None` if `t` reads `reg` in any other form.
fn reads_replaceable(t: &str, reg: &str) -> Option<bool> {
    if !line_mentions_reg(t, reg) {
        return Some(false);
    }
    // A pure redefinition `rX = <expr without rX>` reads nothing.
    if let Some((lhs, rhs)) = t.split_once(" = ")
        && lhs.trim() == reg
        && !line_mentions_reg(rhs, reg)
    {
        return Some(false);
    }
    if t.starts_with("r1_r0") || t.contains('[') {
        return None;
    }
    if let Some(cond) = t
        .strip_prefix("if (")
        .or_else(|| t.strip_prefix("ifs ("))
        .and_then(|r| r.split_once(") goto "))
        .map(|(c, _)| c)
    {
        let parts: Vec<&str> = cond.split_whitespace().collect();
        return (parts.len() == 3 && (parts[0] == reg || parts[2] == reg)).then_some(true);
    }
    let (lhs, rhs) = t.split_once(" = ")?;
    if lhs.trim() == reg {
        // `rX = f(rX, ...)` reads and redefines; the caller treats it as an end of range.
        return None;
    }
    let rhs = rhs.trim();
    if let Some(args) = rhs
        .strip_prefix("smin(")
        .or_else(|| rhs.strip_prefix("smax("))
        .and_then(|r| r.strip_suffix(')'))
    {
        return args.split(',').map(str::trim).all(is_gpr).then_some(true);
    }
    let parts: Vec<&str> = rhs.split_whitespace().collect();
    (parts.len() == 3
        && matches!(parts[1], "+" | "-" | "&" | "|" | "^" | "*")
        && is_gpr(parts[0])
        && is_gpr(parts[2]))
    .then_some(true)
}

/// What a candidate def puts in `r14`: an immediate or a private-slot reload.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Inv {
    Const(u32),
    Slot(String),
}

// #521: after instruction selection, a call-free block may have a free r14
// even when earlier allocation had to reserve it for memory operations.
// Cache a repeatedly spilled multiplier until the block's next label.
fn cache_multiplier(lines: &mut [String], private: &HashSet<u32>) {
    if private.is_empty()
        || lines.len() > 256
        || lines.iter().any(|l| {
            let t = l.trim();
            t.contains("r14")
                || t.contains('#')
                || t.contains('{')
                || t.contains('}')
                || t.starts_with("call")
                || t.starts_with("if")
                || t.contains("rts")
        })
    {
        return;
    }
    for start in 0..lines.len() {
        let Some((lhs, src)) = lines[start].trim().split_once(" = ") else {
            continue;
        };
        let Some(off) = parse_r15_imm_word(lhs) else {
            continue;
        };
        if !private.contains(&off) || !is_gpr(src) {
            continue;
        }
        let mut hits = vec![];
        for i in start + 1..lines.len().saturating_sub(1) {
            let t = lines[i].trim();
            if t.starts_with("goto")
                || r15_store_range(t)
                    .is_some_and(|range| range.is_none_or(|(s, w)| s < off + 4 && off < s + w))
            {
                break;
            }
            let Some((reg, _, o, 4)) = parse_slot_load(t) else {
                continue;
            };
            if o != off {
                continue;
            }
            let mul = lines[i + 1].trim();
            if !mul.contains(" * ") || reads_replaceable(mul, reg) != Some(true) {
                continue;
            }
            // Only erase a reload when its destination dies before any other read.
            if !writes_reg(mul, reg)
                && !lines[i + 2..]
                    .iter()
                    .map(|l| l.trim())
                    .find(|l| line_mentions_reg(l, reg) || l.starts_with("goto"))
                    .is_some_and(|l| {
                        l.split_once(" = ")
                            .is_some_and(|(dst, rhs)| dst == reg && !line_mentions_reg(rhs, reg))
                    })
            {
                continue;
            }
            hits.push((i, reg.to_string()));
        }
        if hits.len() < 2 {
            continue;
        }
        let src = src.to_string();
        for (i, reg) in hits {
            lines[i].clear();
            lines[i + 1] = replace_reg_token(&lines[i + 1], &reg, "r14");
        }
        lines[start].push_str(&format!("\n\tr14 = {src}"));
        break;
    }
}
pub(super) fn peephole_loop_const_r14(
    asm: &str,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut inserts: Vec<(usize, String)> = Vec::new();
    // Enclosing function label of each line.
    let mut fn_of: Vec<Option<usize>> = Vec::with_capacity(lines.len());
    let mut cur_fn = None;
    for (i, line) in lines.iter().enumerate() {
        if !line.starts_with('\t')
            && !line.starts_with(' ')
            && line
                .trim()
                .strip_suffix(':')
                .is_some_and(|l| !l.starts_with('.'))
        {
            cur_fn = Some(i);
        }
        fn_of.push(cur_fn);
    }
    let empty = HashSet::new();

    for h in 0..lines.len() {
        if !lines[h].starts_with(".L_f") || !lines[h].ends_with(':') {
            continue;
        }
        let Some(fi) = fn_of[h] else { continue };
        let Some(private) = fn_ssa_offs.get(lines[fi].trim_end_matches(':')) else {
            continue;
        };
        let len = lines[h + 1..]
            .iter()
            .take_while(|l| !l.trim_end().ends_with(':'))
            .count();
        cache_multiplier(&mut lines[h + 1..h + 1 + len], private);
    }
    let mut h = 0;
    while h < lines.len() {
        let Some(lbl) = lines[h]
            .trim()
            .strip_suffix(':')
            .filter(|l| l.starts_with(".L_"))
            .map(str::to_string)
        else {
            h += 1;
            continue;
        };
        let goto_l = format!("goto {lbl}");
        // Single-block body ending in the back edge; side exits to other labels are fine.
        let mut e = None;
        let mut ok = true;
        for (i, line) in lines.iter().enumerate().skip(h + 1) {
            let t = line.trim();
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            if t.ends_with(':') || t.ends_with('{') || t == "}" || t == "rts" {
                ok = false;
                break;
            }
            if t.ends_with(&goto_l) {
                e = Some(i);
                break;
            }
            if t.starts_with("goto ") || t.starts_with("call ") || line_mentions_reg(t, "r14") {
                ok = false;
                break;
            }
        }
        let Some(e) = e.filter(|_| ok) else {
            h += 1;
            continue;
        };
        if line_mentions_reg(lines[e].trim(), "r14") {
            h = e + 1;
            continue;
        }
        // Entered only by falling into `lbl` (no other jump to it).
        let other_refs = lines
            .iter()
            .enumerate()
            .any(|(i, l)| i != e && l.trim().ends_with(&goto_l));
        let falls_in = lines[..h]
            .iter()
            .rev()
            .map(|l| l.trim())
            .find(|t| !t.is_empty() && !t.starts_with(';'))
            .is_some_and(|t| !(t.starts_with("goto ") || t == "rts" || t.starts_with("{pc")));
        if other_refs || !falls_in {
            h = e + 1;
            continue;
        }

        let private = fn_of[h]
            .and_then(|fi| fn_ssa_offs.get(lines[fi].trim().trim_end_matches(':')))
            .unwrap_or(&empty);
        // `r15`-relative byte ranges the body stores; `None` once any store offset is unknown.
        let mut stored: Option<Vec<(u32, u32)>> = Some(Vec::new());
        for line in &lines[h + 1..=e] {
            match r15_store_range(line.trim()) {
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

        // Constant defs and invariant slot reloads whose every read until the next
        // redefinition can use `r14`.
        let mut cands: Vec<(usize, Inv, String, Vec<usize>)> = Vec::new();
        for d in (h + 1)..e {
            let t = lines[d].trim();
            let (rx, inv) = if let Some((rx, c)) = parse_const_def(t) {
                (rx, Inv::Const(c))
            } else if let Some((rx, rhs, off, w)) = parse_slot_load(t)
                && slot_invariant(off, w)
            {
                (rx, Inv::Slot(rhs.to_string()))
            } else {
                continue;
            };
            let mut uses = Vec::new();
            let mut redefined = false;
            let mut blocked = false;
            for (j, line) in lines.iter().enumerate().take(e + 1).skip(d + 1) {
                let t = line.trim();
                match reads_replaceable(t, rx) {
                    Some(true) => uses.push(j),
                    Some(false) => {}
                    None => {
                        blocked = true;
                        break;
                    }
                }
                if writes_reg(t, rx) {
                    redefined = true;
                    break;
                }
                if (t.starts_with("if ") || t.starts_with("ifs ")) && !t.contains(" goto .L_f") {
                    blocked = true;
                    break;
                }
            }
            // Scratch registers (`r0..r3`) are never live across generated `.L_f*` BB boundaries,
            // so reaching the loop backedge without an unreplaceable read proves `rx` is dead.
            let dead_at_latch =
                !blocked && lbl.starts_with(".L_f") && matches!(rx, "r0" | "r1" | "r2" | "r3");
            if (redefined || dead_at_latch) && !uses.is_empty() {
                cands.push((d, inv, rx.to_string(), uses));
            }
        }
        // Most defs removed first; on a tie a reload (it also saves a memory access), then the
        // widest constant.
        let best = cands
            .iter()
            .map(|(_, inv, _, _)| inv)
            .max_by_key(|&inv| {
                let n = cands.iter().filter(|x| &x.1 == inv).count();
                match inv {
                    Inv::Slot(_) => (n, 1, 0),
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
                    lines[j] = replace_reg_token(&lines[j], rx, "r14");
                }
                lines[*d] = DELETED.to_string();
            }
            let src = match inv {
                Inv::Const(c) => c.to_string(),
                Inv::Slot(rhs) => rhs,
            };
            inserts.push((h, format!("\tr14 = {src}")));
        }
        h = e + 1;
    }

    if inserts.is_empty() {
        return asm.to_string();
    }
    let mut out: Vec<String> = Vec::with_capacity(lines.len() + inserts.len());
    let mut k = 0;
    for (i, line) in lines.into_iter().enumerate() {
        if k < inserts.len() && inserts[k].0 == i {
            out.push(inserts[k].1.clone());
            k += 1;
        }
        if line != DELETED {
            out.push(line);
        }
    }
    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use super::peephole_loop_const_r14;

    fn no_private() -> HashMap<String, HashSet<u32>> {
        HashMap::new()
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
        let out = peephole_loop_const_r14(asm, &no_private());
        assert!(
            out.contains("\tr14 = 3221225472\n.L_f50_bb5:"),
            "expected r14 preload before the loop:\n{out}"
        );
        assert!(!out.contains("r1 = 3221225472"), "{out}");
        assert!(
            out.contains("r11 = smax(r11, r14)") && out.contains("r12 = smax(r12, r14)"),
            "{out}"
        );
        // `r1 = 4294934528` is never redefined in the body, so it stays.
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
        assert_eq!(peephole_loop_const_r14(asm, &no_private()), asm);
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
        let out = peephole_loop_const_r14(asm, &private);
        assert!(
            out.contains("\tr14 = [r15+348]\n.L_f7_bb19:"),
            "expected the p_gs reload hoisted into r14:\n{out}"
        );
        assert!(!out.contains("r1 = [r15+348]"), "{out}");
        assert!(
            out.contains("r2 = r3 * r14") && out.contains("r3 = r3 * r14"),
            "{out}"
        );

        // Not a private slot (could be a global a pointer store reaches): left alone.
        let other = peephole_loop_const_r14(asm, &no_private());
        assert!(other.contains("r1 = [r15+348]"), "{other}");

        // The body stores the slot: not invariant.
        let stored = asm.replace("\tr4 += 2\n", "\tr4 += 2\n\th[r15+350] = r4\n");
        let out = peephole_loop_const_r14(&stored, &private);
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
        let out = peephole_loop_const_r14(asm, &private);
        assert!(
            out.contains("\tr14 = [r15+356]\n.L_f52_bb19:"),
            "expected slot reload hoisted into r14 before DJNZ loop:\n{out}"
        );
        assert!(!out.contains("r1 = [r15+356]"), "{out}");
        assert_eq!(out.matches("r3 = r3 * r14").count(), 2, "{out}");
    }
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
    let run = |barrier: &str| {
        let mut lines = body.map(String::from);
        lines[3] = barrier.into();
        cache_multiplier(&mut lines, &HashSet::from([364]));
        lines.join("\n")
    };
    assert_eq!(run("r1 = 128").matches("* r14").count(), 2);
    for barrier in [
        "call f",
        "r14 = 2",
        "h[r15+366] = r1",
        "r1 = r1 + 1",
        "if (r0 == 0) goto .L",
    ] {
        assert!(!run(barrier).contains("* r14"));
    }
}
