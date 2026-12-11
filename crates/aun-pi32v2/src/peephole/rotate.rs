//! #481 / #501: top-tested loop rotation.

use super::{invert_cmp_op, parse_if_cmp_goto};

/// #481: Rotates top-tested loops:
///   `.L_hdr: if (rA op rB) goto .L_exit; .L_body: ...; goto .L_hdr`
/// into entry-guarded bottom-tested loops where `goto .L_hdr` becomes
/// `if (rA inv_op rB) goto .L_body` (+ `goto .L_exit` if not falling through).
pub(super) fn peephole_rotate_loops(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut out = lines.clone();
    let mut replacements: Vec<(usize, Vec<String>)> = Vec::new();

    for h in 0..lines.len().saturating_sub(3) {
        let Some(hdr_lbl) = lines[h].trim().strip_suffix(':') else {
            continue;
        };
        if !hdr_lbl.starts_with(".L_") {
            continue;
        }
        // #501: up to two straight-line header instructions (e.g. a spilled bound reload
        // `r1 = [r15+off]`) are duplicated in front of the bottom test.
        let mut c = h + 1;
        while c < lines.len() && c <= h + 2 && is_plain_hdr_inst(lines[c].trim()) {
            c += 1;
        }
        let Some((kw, lhs, op, rhs, exit_lbl)) =
            lines.get(c).and_then(|l| parse_if_cmp_goto(l.trim()))
        else {
            continue;
        };
        let Some(body_lbl) = lines.get(c + 1).and_then(|l| l.trim().strip_suffix(':')) else {
            continue;
        };
        if !body_lbl.starts_with(".L_") {
            continue;
        }
        let hdr_prefix = &lines[h + 1..c];
        let inv_op = invert_cmp_op(op);
        let target_goto = format!("goto {hdr_lbl}");

        let mut latches = Vec::new();
        for (l, line) in lines.iter().enumerate().skip(c + 2) {
            let lt = line.trim();
            if !lt.starts_with('.') && lt.ends_with(':') {
                break; // Next function
            }
            if lt == target_goto {
                latches.push(l);
            }
        }
        // Duplicating a header prefix only pays off for a single back edge (code size).
        if !hdr_prefix.is_empty() && latches.len() != 1 {
            continue;
        }
        for l in latches {
            {
                let falls_through_to_exit =
                    lines.get(l + 1).and_then(|s| s.trim().strip_suffix(':')) == Some(exit_lbl);
                let mut rep = hdr_prefix.to_vec();
                rep.push(format!("\t{kw} ({lhs} {inv_op} {rhs}) goto {body_lbl}"));
                if !falls_through_to_exit {
                    rep.push(format!("\tgoto {exit_lbl}"));
                }
                replacements.push((l, rep));
            }
        }
    }

    if replacements.is_empty() {
        return asm.to_string();
    }
    replacements.sort_unstable_by_key(|(idx, _)| *idx);
    replacements.dedup_by_key(|(idx, _)| *idx);

    let mut final_lines: Vec<String> = Vec::with_capacity(out.len() + replacements.len());
    let mut rep_idx = 0;
    for (idx, line) in out.drain(..).enumerate() {
        if rep_idx < replacements.len() && replacements[rep_idx].0 == idx {
            final_lines.extend(replacements[rep_idx].1.iter().cloned());
            rep_idx += 1;
        } else {
            final_lines.push(line);
        }
    }
    let mut res = final_lines.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// A header instruction that can be duplicated at the loop latch: no label, branch,
/// call, return, predicated block, or directive.
fn is_plain_hdr_inst(t: &str) -> bool {
    !t.is_empty()
        && !t.ends_with(':')
        && !t.starts_with('.')
        && !t.starts_with("if")
        && !t.contains("goto")
        && !t.contains("call")
        && !t.starts_with("rets")
        && !t.starts_with("ret")
        && !t.contains('{')
        && t != "}"
}
