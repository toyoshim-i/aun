//! Z80 size & branch peepholes (#306, #307).
//!
//! - Direct branch on BCD equality/inequality compare (`#306`): eliminates boolean `0/1`
//!   materialization (`xor a; jr done; diff: ld a, 1; done: or a; jr nz, tgt`) when the
//!   result is immediately consumed by a zero/non-zero branch.

use super::buffer::LineBuffer;
use crate::lir::LirLine;

fn is_trimmed_inst(line: &str, expected: &str) -> bool {
    line.trim().eq_ignore_ascii_case(expected)
}

fn parse_cond_jump(line: &str) -> Option<(&str, &str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "jr" | "jp") {
        return None;
    }
    let (cc, tgt) = rest.split_once(',')?;
    let cc = cc.trim();
    let tgt = tgt.trim();
    if matches!(cc, "z" | "nz" | "c" | "nc") && !tgt.is_empty() {
        Some((mn, cc, tgt))
    } else {
        None
    }
}

fn parse_uncond_jump(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "jr" | "jp") || rest.contains(',') {
        return None;
    }
    let tgt = rest.trim();
    if !tgt.is_empty() {
        Some((mn, tgt))
    } else {
        None
    }
}

fn parse_label(line: &str) -> Option<&str> {
    let t = line.trim();
    if t.ends_with(':') && !t.ends_with("::") && !t.contains(' ') {
        Some(&t[..t.len() - 1])
    } else {
        None
    }
}

/// Collapses BCD equality/inequality compare tails that materialize `0/1` into `A` and
/// immediately test `or a; jr/jp nz|z, target` into a direct branch from the compare loop (#306).
pub(super) fn optimize_bcd_direct_branch(lines: &LineBuffer) -> (LineBuffer, bool) {
    let raw: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    let n = raw.len();
    if n < 7 {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }

    let mut out = raw.clone();
    let mut changed = false;
    let mut i = 0usize;
    while i + 6 < n {
        // Match the 7-line BCD eq/ne materialization + branch tail:
        //   [i+0]: `xor a`           OR `ld a, 0x01` / `ld a, #0x01`
        //   [i+1]: `jr/jp <done>`
        //   [i+2]: `<diff>:`
        //   [i+3]: `ld a, 0x01`      OR `xor a`
        //   [i+4]: `<done>:`
        //   [i+5]: `or a`
        //   [i+6]: `jr/jp nz|z, <tgt>`
        let is_ne_pat = is_trimmed_inst(&out[i], "xor a")
            && (is_trimmed_inst(&out[i + 3], "ld a, 0x01")
                || is_trimmed_inst(&out[i + 3], "ld a, #0x01")
                || is_trimmed_inst(&out[i + 3], "ld a, 1")
                || is_trimmed_inst(&out[i + 3], "ld a, #1"));
        let is_eq_pat = (is_trimmed_inst(&out[i], "ld a, 0x01")
            || is_trimmed_inst(&out[i], "ld a, #0x01")
            || is_trimmed_inst(&out[i], "ld a, 1")
            || is_trimmed_inst(&out[i], "ld a, #1"))
            && is_trimmed_inst(&out[i + 3], "xor a");

        if !(is_ne_pat || is_eq_pat) {
            i += 1;
            continue;
        }
        let Some((_, done_jmp)) = parse_uncond_jump(&out[i + 1]) else {
            i += 1;
            continue;
        };
        let Some(diff_lbl) = parse_label(&out[i + 2]) else {
            i += 1;
            continue;
        };
        let Some(done_lbl) = parse_label(&out[i + 4]) else {
            i += 1;
            continue;
        };
        if done_jmp != done_lbl
            || !diff_lbl.contains("_bcd_cmp_diff_")
            || !done_lbl.contains("_bcd_cmp_done_")
            || !is_trimmed_inst(&out[i + 5], "or a")
        {
            i += 1;
            continue;
        }
        let Some((br_mn, br_cc, tgt)) = parse_cond_jump(&out[i + 6]) else {
            i += 1;
            continue;
        };
        if !matches!(br_cc, "z" | "nz") {
            i += 1;
            continue;
        }

        let diff_lbl_s = diff_lbl.to_string();
        let done_lbl_s = done_lbl.to_string();
        let br_mn_s = br_mn.to_string();
        let tgt_s = tgt.to_string();

        // Determine whether mismatch (`diff`) jumps to `tgt` or falls through:
        // - Ne (`diff` sets A=1): `nz` => diff jumps to `tgt`; `z` => equal jumps to `tgt`.
        // - Eq (`diff` sets A=0): `z`  => diff jumps to `tgt`; `nz` => equal jumps to `tgt`.
        let diff_jumps_to_tgt = (is_ne_pat && br_cc == "nz") || (is_eq_pat && br_cc == "z");

        // Find all `jr nz, <diff>` / `jp nz, <diff>` in the preceding ~24 lines.
        let scan_start = i.saturating_sub(24);
        let mut diff_refs = Vec::new();
        for (idx, line) in out.iter().enumerate().take(i).skip(scan_start) {
            if let Some((jmn, jcc, jtgt)) = parse_cond_jump(line)
                && jcc == "nz"
                && jtgt == diff_lbl_s
            {
                diff_refs.push((idx, jmn.to_string()));
            }
        }
        if diff_refs.is_empty() {
            i += 1;
            continue;
        }

        // Ensure `diff_lbl` and `done_lbl` are not referenced anywhere else.
        let other_refs = out.iter().enumerate().any(|(idx, line)| {
            if idx == i + 1
                || idx == i + 2
                || idx == i + 4
                || diff_refs.iter().any(|&(r, _)| r == idx)
            {
                return false;
            }
            line.contains(&diff_lbl_s) || line.contains(&done_lbl_s)
        });
        if other_refs {
            i += 1;
            continue;
        }

        if diff_jumps_to_tgt {
            // Mismatch jumps directly to `tgt`; equal falls through!
            for (idx, _) in diff_refs {
                out[idx] = format!("    {br_mn_s} nz, {tgt_s}");
            }
            for slot in &mut out[i..=i + 6] {
                slot.clear();
            }
        } else {
            // Equal jumps to `tgt`; mismatch jumps to `done_lbl` (fallthrough).
            for (idx, jmn) in diff_refs {
                out[idx] = format!("    {jmn} nz, {done_lbl_s}");
            }
            out[i] = format!("    {br_mn_s} {tgt_s}");
            out[i + 1].clear();
            out[i + 2].clear();
            out[i + 3].clear();
            // keep out[i + 4] (`<done>:`)
            out[i + 5].clear();
            out[i + 6].clear();
        }
        changed = true;
        i += 7;
    }

    if !changed {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }
    let filtered: Vec<String> = out.into_iter().filter(|l| !l.is_empty()).collect();
    (
        LineBuffer::from(LirLine::parse_legacy_lines(&filtered)),
        true,
    )
}

#[cfg(test)]
mod tests {
    use crate::peephole::optimize_asm;

    #[test]
    fn issue306_branches_directly_on_bcd_equality_compare() {
        let asm = "\
tvram_update:
tvram_update_bcd_cmp_lp_2:
    ld a, (de)
    cp (hl)
    jr nz, tvram_update_bcd_cmp_diff_0
    dec hl
    dec de
    djnz tvram_update_bcd_cmp_lp_2
    xor a
    jr tvram_update_bcd_cmp_done_1
tvram_update_bcd_cmp_diff_0:
    ld a, 0x01
tvram_update_bcd_cmp_done_1:
    or a
    jr nz, tvram_update_bb1
    ret
tvram_update_bb1:
    ld a, 0x05
    ret
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("jr nz, tvram_update_bb1")
                && !opt.contains("tvram_update_bcd_cmp_diff_0")
                && !opt.contains("or a"),
            "issue #306: expected direct branch on BCD mismatch without 0/1 materialization:\n{opt}"
        );
    }
}
