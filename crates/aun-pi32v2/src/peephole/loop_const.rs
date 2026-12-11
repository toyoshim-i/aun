//! #510: keeps a per-iteration constant of a single-block loop in `r14`.
//!
//! The function-wide planner (#497 / #500) only hands out `r4..=r13`. It cannot use `r14`
//! because codegen may take `r14` as an instruction scratch (large offsets, shared indexed
//! loads, wide compares). Once the code is emitted, it is known exactly whether a loop body
//! touches `r14`. `r14` is never live across a block label: intra-block temps and codegen
//! scratch uses are block-local. So a loop body that never mentions `r14` can keep one
//! constant in it, loaded once before the loop.

use super::{is_gpr, line_mentions_reg, replace_reg_token};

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
        && matches!(parts[1], "+" | "-" | "&" | "|" | "^")
        && is_gpr(parts[0])
        && is_gpr(parts[2]))
    .then_some(true)
}

pub(super) fn peephole_loop_const_r14(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut inserts: Vec<(usize, String)> = Vec::new();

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

        // Constant defs whose every read until the next redefinition can use `r14`.
        let mut cands: Vec<(usize, u32, String, Vec<usize>)> = Vec::new();
        for d in (h + 1)..e {
            let Some((rx, c)) = parse_const_def(lines[d].trim()) else {
                continue;
            };
            let mut uses = Vec::new();
            let mut redefined = false;
            for (j, line) in lines.iter().enumerate().take(e + 1).skip(d + 1) {
                let t = line.trim();
                match reads_replaceable(t, rx) {
                    Some(true) => uses.push(j),
                    Some(false) => {}
                    None => break,
                }
                if writes_reg(t, rx) {
                    redefined = true;
                    break;
                }
            }
            if redefined && !uses.is_empty() {
                cands.push((d, c, rx.to_string(), uses));
            }
        }
        let best = cands.iter().map(|&(_, c, _, _)| c).max_by_key(|&c| {
            let n = cands.iter().filter(|x| x.1 == c).count();
            (n, (c as i32).unsigned_abs())
        });
        if let Some(c) = best {
            for (d, cv, rx, uses) in &cands {
                if *cv != c {
                    continue;
                }
                for &j in uses {
                    lines[j] = replace_reg_token(&lines[j], rx, "r14");
                }
                lines[*d] = DELETED.to_string();
            }
            inserts.push((h, format!("\tr14 = {c}")));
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
    use super::peephole_loop_const_r14;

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
        let out = peephole_loop_const_r14(asm);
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
        assert_eq!(peephole_loop_const_r14(asm), asm);
    }
}
