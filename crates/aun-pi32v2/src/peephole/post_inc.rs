//! Helpers that widen the #481 post-increment fold (#499).

use super::{is_gpr, line_mentions_reg, parse_reg_add_imm, parse_reg_mov};

// #520: after copy coalescing, the pointer used for the store may
// already be in the register used to advance the private cursor.
pub(super) fn fold_private_cursors(
    asm: &str,
    slots: &super::HashMap<String, super::HashSet<u32>>,
) -> String {
    let mut lines = asm.lines().peekable();
    let mut out = Vec::new();
    let mut private = None;
    while let Some(line) = lines.next() {
        let t = line.trim();
        if let Some(name) = t.strip_suffix(':')
            && !name.starts_with('.')
        {
            private = slots.get(name);
        }
        if let Some((dst, rhs)) = t.split_once(" = ")
            && let Some(reg) = super::parse_gpr_idx(dst)
            && reg != 15
            && let Some(off) = super::parse_r15_imm_word(rhs)
            && private.is_some_and(|set| set.contains(&off))
            && let Some((base, step @ (1 | 2 | 4))) =
                lines.peek().and_then(|l| parse_reg_add_imm(l.trim()))
            && dst == base
            && cursor_still_live(&out, t, reg)
            && super::try_fold_post_inc(&mut out, dst, step as u8)
        {
            lines.next();
            continue;
        }
        out.push(line.to_owned());
    }
    let mut result = out.join("\n");
    if asm.ends_with('\n') {
        result.push('\n');
    }
    result
}

// Look back through a plain store via the cursor and independent ALU
// instructions only. Reject post-increment, packets and unknown writes.
fn cursor_still_live(lines: &[String], reload: &str, reg: usize) -> bool {
    let mut stored = false;
    for line in lines.iter().rev().take(5) {
        let t = line.trim();
        if t == reload {
            return stored;
        }
        if let Some((lhs, rhs)) = t.split_once(" = ")
            && super::is_gpr(rhs)
            && let Some((base, 0)) = super::parse_pack_mem_store(lhs)
            && base == 1 << reg
        {
            stored = true;
            continue;
        }
        if !matches!(super::classify_packable(t), Some((super::PackKind::Alu, _, writes)) if writes & ((1 << reg) | (1 << 15)) == 0)
        {
            break;
        }
    }
    false
}

fn is_control(t: &str) -> bool {
    t.ends_with(':')
        || t.starts_with('.')
        || t.starts_with("call ")
        || t.starts_with("goto ")
        || t.starts_with("if ")
        || t.starts_with("ifs ")
        || t.starts_with('{')
        || t.starts_with('}')
        || t == "rts"
        || t.starts_with("[--sp]")
}

fn label_pos(lines: &[String], lbl: &str) -> Option<usize> {
    let want = format!("{}:", lbl.trim());
    lines.iter().position(|l| l.trim() == want)
}

/// Returns `true` when every path starting at `lines[start]` writes `reg` before reading it.
/// Labels fall through; local `goto` / `if (...) goto` targets are followed up to `depth` times.
fn written_before_read(lines: &[String], start: usize, reg: &str, depth: u8) -> bool {
    for (k, raw) in lines.iter().enumerate().skip(start).take(16) {
        let t = raw.trim();
        if t.is_empty() || t.starts_with(';') || (t.ends_with(':') && t.starts_with(".L_")) {
            continue;
        }
        if t == "rts" || t.starts_with("{pc") {
            return reg != "r0";
        }
        if let Some(tgt) = t.strip_prefix("goto ") {
            return depth > 0
                && tgt.starts_with(".L_")
                && label_pos(lines, tgt)
                    .is_some_and(|p| written_before_read(lines, p + 1, reg, depth - 1));
        }
        if (t.starts_with("if ") || t.starts_with("ifs ")) && !t.ends_with('{') {
            let Some((cond, tgt)) = t.rsplit_once(" goto ") else {
                return false;
            };
            return depth > 0
                && !line_mentions_reg(cond, reg)
                && tgt.starts_with(".L_")
                && label_pos(lines, tgt)
                    .is_some_and(|p| written_before_read(lines, p + 1, reg, depth - 1))
                && written_before_read(lines, k + 1, reg, depth - 1);
        }
        if is_control(t) {
            return false;
        }
        let Some((lhs, rhs)) = t.split_once(" = ") else {
            if line_mentions_reg(t, reg) {
                return false;
            }
            continue;
        };
        if line_mentions_reg(rhs, reg) {
            return false;
        }
        if lhs.trim() == reg {
            return true;
        }
        if line_mentions_reg(lhs, reg) {
            return false;
        }
    }
    false
}

/// Rewrites `rT = rP; rT += k; <insns not touching rP/rT>; rP = rT` into `rP += k` when `rT` is
/// dead afterwards, exposing the increment to the post-increment fold.
pub(super) fn fold_copy_through_increment(lines: &mut Vec<String>) {
    let mut a = 0usize;
    while a + 2 < lines.len() {
        let Some((rt, rp)) =
            parse_reg_mov(lines[a].trim()).map(|(d, s)| (d.to_string(), s.to_string()))
        else {
            a += 1;
            continue;
        };
        let Some((r_inc, k)) = parse_reg_add_imm(lines[a + 1].trim()) else {
            a += 1;
            continue;
        };
        if rt == rp || r_inc != rt || !is_gpr(&rp) || rp == "r15" {
            a += 1;
            continue;
        }
        let mut b = a + 2;
        let mut found = None;
        while b < lines.len() && b < a + 12 {
            let t = lines[b].trim();
            if parse_reg_mov(t) == Some((rp.as_str(), rt.as_str())) {
                found = Some(b);
                break;
            }
            if is_control(t) || line_mentions_reg(t, &rp) || line_mentions_reg(t, &rt) {
                break;
            }
            b += 1;
        }
        if let Some(b) = found
            && written_before_read(lines, b + 1, &rt, 3)
        {
            lines[a + 1] = format!("\t{rp} += {k}");
            lines.remove(b);
            lines.remove(a);
            continue;
        }
        a += 1;
    }
}

/// Backward scan helper: `prev[close]` is `}` closing a predicated `if (...) {` block. Returns
/// the index of the opening line when no line of the block mentions `rp`.
pub(super) fn skip_pred_block_back(prev: &[String], close: usize, rp: &str) -> Option<usize> {
    let mut i = close;
    while i > 0 {
        i -= 1;
        let t = prev[i].trim();
        if t.starts_with('}') || t.contains("else") || t.ends_with(':') {
            return None;
        }
        if line_mentions_reg(t, rp) {
            return None;
        }
        if t.ends_with('{') {
            return (t.starts_with("if ") || t.starts_with("ifs ")).then_some(i);
        }
        if is_control(t) {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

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
}

#[test]
fn issue520_cursor_reload_requires_an_unchanged_base() {
    let reload = "r3 = [r15+220]";
    let check = |op: &str| {
        cursor_still_live(
            &[reload.into(), op.into(), "h[r3+0] = r5".into()],
            reload,
            3,
        )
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
    let asm = "emit:\n r3 = [r15+220]\n r12 += 1\n h[r3+0] = r5\n r3 = [r15+220]\n r3 += 2\n [r15+220] = r3\n";
    assert_eq!(fold_private_cursors(asm, &Default::default()), asm);
    let slots = super::HashMap::from([("emit".into(), super::HashSet::from([220]))]);
    let folded = fold_private_cursors(asm, &slots);
    assert_eq!(folded.matches("r3 = [r15+220]").count(), 1);
    assert!(folded.contains("h[r3++=2] = r5"), "{folded}");
}
