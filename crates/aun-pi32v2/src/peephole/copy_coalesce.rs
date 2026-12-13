//! #509: folds `rT = <expr>; ...; rD = rT` into `rD = <expr>; ...` when `rT` dies at the copy.
//!
//! Loop-carried values are computed into a temp and then copied into their home register at the
//! latch (`r2 = r11 + r2; r6 = r2`). When `rD` is neither read nor written between the def and
//! the copy, the def can write `rD` directly. Reads of `rT` in between are renamed to `rD`.

use super::{is_gpr, is_reg_dead_after, line_mentions_reg, replace_reg_token};

const DELETED: &str = "\u{0}deleted";

/// `rT = <rhs>` whose destination can be any GPR: a move, an immediate, a 3-operand ALU op,
/// a shift/mul/add by an immediate, or a non-post-increment scalar load (#509, #537).
fn retargetable_def<'a>(t: &'a str, rt: &str) -> Option<&'a str> {
    let (lhs, rhs) = t.split_once(" = ")?;
    if lhs.trim() != rt {
        return None;
    }
    let rhs = rhs.trim();
    if is_gpr(rhs) || rhs.parse::<u32>().is_ok() || rhs.starts_with("__aun_ro_") {
        return Some(rhs);
    }
    if (rhs.starts_with('[') || rhs.starts_with("h[") || rhs.starts_with("b["))
        && !rhs.contains("++")
    {
        return Some(rhs);
    }
    let parts: Vec<&str> = rhs.split_whitespace().collect();
    let ok = parts.len() == 3
        && is_gpr(parts[0])
        && match parts[1] {
            "+" => is_gpr(parts[2]) || parts[2].parse::<u32>().is_ok_and(|n| n <= 4095),
            "-" | "&" | "|" | "^" => is_gpr(parts[2]),
            "*" => is_gpr(parts[2]) || parts[2].parse::<u8>().is_ok_and(|n| n <= 127),
            "<<" | ">>" | ">>>" => parts[2].parse::<u8>().is_ok(),
            _ => false,
        };
    ok.then_some(rhs)
}

fn writes_reg(t: &str, reg: &str) -> bool {
    if t.starts_with("r1_r0") {
        return reg == "r0" || reg == "r1";
    }
    t.split_whitespace().next() == Some(reg) || t.contains(&format!("{reg}++"))
}

pub(super) fn peephole_coalesce_copy_into_def(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut changed = false;

    let mut pred_depth = 0usize;
    for c in 0..lines.len() {
        let t = lines[c].trim();
        if (t.starts_with("if ") || t.starts_with("ifs ")) && t.ends_with('{') {
            pred_depth += 1;
            continue;
        }
        if t == "}" {
            pred_depth = pred_depth.saturating_sub(1);
            continue;
        }
        if pred_depth > 0 {
            continue;
        }
        let Some((rd, rt)) = t
            .split_once(" = ")
            .map(|(l, r)| (l.trim().to_string(), r.trim().to_string()))
        else {
            continue;
        };
        if !is_gpr(&rd) || !is_gpr(&rt) || rd == rt || rd == "r15" || rt == "r15" {
            continue;
        }
        if !is_reg_dead_after(&lines[c + 1..], &rt) {
            continue;
        }
        // Walk back to `rT`'s unconditional def in the same block.
        let mut depth = 0i32;
        let mut reads = Vec::new();
        let mut def = None;
        for d in (0..c).rev() {
            let u = lines[d].trim();
            if u.is_empty() || u.starts_with(';') || u == DELETED {
                continue;
            }
            if u.ends_with(':')
                || u.starts_with("goto ")
                || u.starts_with("call ")
                || u == "rts"
                // Register-range push/pop (`{rets, r13-r4}`) names its registers implicitly.
                || u.contains("[--sp]")
                || u.contains("[sp++]")
                || ((u.starts_with("if ") || u.starts_with("ifs ")) && u.contains(" goto "))
            {
                break;
            }
            if u == "}" {
                depth += 1;
                continue;
            }
            if u.ends_with('{') {
                depth -= 1;
                if line_mentions_reg(u, &rd) {
                    break;
                }
                if line_mentions_reg(u, &rt) {
                    reads.push(d);
                }
                continue;
            }
            // The def may read `rD` (it executes before `rD` is overwritten).
            if writes_reg(u, &rt) {
                if depth == 0 && retargetable_def(u, &rt).is_some() {
                    def = Some(d);
                }
                break;
            }
            if line_mentions_reg(u, &rd) {
                break;
            }
            if line_mentions_reg(u, &rt) {
                if u.starts_with("r1_r0") {
                    break;
                }
                reads.push(d);
            }
        }
        let Some(d) = def else {
            continue;
        };
        let rhs = retargetable_def(lines[d].trim(), &rt).unwrap().to_string();
        lines[d] = if rhs == rd {
            DELETED.to_string()
        } else {
            format!("\t{rd} = {rhs}")
        };
        for &r in &reads {
            lines[r] = replace_reg_token(&lines[r], &rt, &rd);
        }
        lines[c] = DELETED.to_string();
        changed = true;
    }

    if !changed {
        return asm.to_string();
    }
    let mut res = lines
        .into_iter()
        .filter(|l| l != DELETED)
        .collect::<Vec<_>>()
        .join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

#[cfg(test)]
mod tests {
    use super::peephole_coalesce_copy_into_def;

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
        let out = peephole_coalesce_copy_into_def(asm);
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
        assert_eq!(peephole_coalesce_copy_into_def(asm), asm);
    }
}
