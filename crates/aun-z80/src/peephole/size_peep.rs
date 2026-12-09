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

fn is_gpr8(s: &str) -> bool {
    matches!(s, "b" | "c" | "d" | "e" | "h" | "l")
}

fn parse_u8_imm(s: &str) -> Option<(u8, bool)> {
    let t = s.trim();
    let (has_hash, body) = match t.strip_prefix('#') {
        Some(b) => (true, b.trim()),
        None => (false, t),
    };
    let val = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()?
    } else if body.bytes().all(|b| b.is_ascii_digit()) && !body.is_empty() {
        body.parse::<u16>().ok()?
    } else {
        return None;
    };
    if val <= 0xFF {
        Some((val as u8, has_hash))
    } else {
        None
    }
}

fn parse_ld_pair(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("ld ")?;
    let (dst, src) = rest.split_once(',')?;
    Some((dst.trim(), src.trim()))
}

fn pair_for_reg(r: &str) -> &'static str {
    match r {
        "b" | "c" => "bc",
        "d" | "e" => "de",
        "h" | "l" => "hl",
        _ => "",
    }
}

/// Conservatively checks whether 8-bit register `reg` (`"a"` or `"b".."l"`) is
/// definitely overwritten before any read starting at `start_idx` in the current block.
fn is_reg8_dead_forward(lines: &[String], start_idx: usize, reg: &str) -> bool {
    let pair = pair_for_reg(reg);
    let mut j = start_idx;
    let limit = (start_idx + 12).min(lines.len());
    while j < limit {
        let t = lines[j].trim();
        if t.is_empty() || t.starts_with(';') {
            j += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            return false;
        }
        if reg == "a" && is_trimmed_inst(t, "xor a") {
            return true;
        }
        if let Some((dst, src)) = parse_ld_pair(t) {
            let src_reads = src == reg
                || (!pair.is_empty() && (src == pair || src == format!("({pair})")))
                || src.contains(&format!("({reg})"));
            if src_reads {
                return false;
            }
            if dst == reg || (!pair.is_empty() && dst == pair) {
                return true;
            }
            if !pair.is_empty() && dst == format!("({pair})") {
                return false;
            }
            j += 1;
            continue;
        }
        if let Some((mn, rest)) = t.split_once(' ') {
            if matches!(mn, "jr" | "jp" | "djnz" | "call" | "rst") {
                return false;
            }
            if matches!(mn, "pop") && !pair.is_empty() && rest.trim() == pair {
                return true;
            }
            if matches!(mn, "pop") && reg == "a" && rest.trim() == "af" {
                return true;
            }
            if matches!(mn, "inc" | "dec") {
                let op = rest.trim();
                if op == reg || (!pair.is_empty() && op == pair) {
                    return false;
                }
                j += 1;
                continue;
            }
        }
        return false;
    }
    false
}

fn find_label_idx(lines: &[String], lbl: &str) -> Option<usize> {
    lines.iter().position(|l| parse_label(l) == Some(lbl))
}

/// Applies the three Z80 size peepholes from #307:
/// 1. Commutable `==`/`!=` comparison via temporary register (`-2 B`, `-8 T`).
/// 2. Adjacent 8-bit immediate loads to register pairs (`ld bc/de/hl, imm16`, `-1 B`, `-4 T`).
/// 3. `A`-targeted ternary `u8` immediate select (`-1 B`, `-4 T`).
pub(super) fn optimize_z80_size_peepholes(lines: &LineBuffer) -> (LineBuffer, bool) {
    let mut out: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    let n = out.len();
    let mut changed = false;
    let mut i = 0usize;

    while i < n {
        if out[i].is_empty() {
            i += 1;
            continue;
        }

        // Pattern 1: Commutable `==`/`!=` comparison via temporary register (#307).
        if i + 4 < n
            && let Some(("a", mem_src)) = parse_ld_pair(&out[i])
            && mem_src.starts_with('(')
            && mem_src.ends_with(')')
            && let Some((tmp, "a")) = parse_ld_pair(&out[i + 1])
            && is_gpr8(tmp)
            && let Some(("a", r2)) = parse_ld_pair(&out[i + 2])
            && is_gpr8(r2)
            && r2 != tmp
            && out[i + 3].trim() == format!("cp {tmp}")
            && let Some((_, cc, tgt)) = parse_cond_jump(&out[i + 4])
            && matches!(cc, "z" | "nz")
        {
            let tmp_s = tmp.to_string();
            let r2_s = r2.to_string();
            let tgt_s = tgt.to_string();
            let tgt_idx = find_label_idx(&out, &tgt_s);
            let tmp_dead = is_reg8_dead_forward(&out, i + 5, &tmp_s)
                && tgt_idx.is_some_and(|ti| is_reg8_dead_forward(&out, ti + 1, &tmp_s));
            let a_dead = is_reg8_dead_forward(&out, i + 5, "a")
                && tgt_idx.is_some_and(|ti| is_reg8_dead_forward(&out, ti + 1, "a"));
            if tmp_dead && a_dead {
                out[i + 1].clear();
                out[i + 2].clear();
                out[i + 3] = format!("    cp {r2_s}");
                changed = true;
                i += 5;
                continue;
            }
        }

        // Pattern 2: Adjacent 8-bit immediate loads to register pairs (#307).
        if i + 1 < n
            && let Some((r1, imm1_s)) = parse_ld_pair(&out[i])
            && let Some((r2, imm2_s)) = parse_ld_pair(&out[i + 1])
            && let Some((v1, h1)) = parse_u8_imm(imm1_s)
            && let Some((v2, h2)) = parse_u8_imm(imm2_s)
        {
            let pair_val: Option<(&str, u16)> = match (r1, r2) {
                ("c", "b") => Some(("bc", (u16::from(v2) << 8) | u16::from(v1))),
                ("b", "c") => Some(("bc", (u16::from(v1) << 8) | u16::from(v2))),
                ("e", "d") => Some(("de", (u16::from(v2) << 8) | u16::from(v1))),
                ("d", "e") => Some(("de", (u16::from(v1) << 8) | u16::from(v2))),
                ("l", "h") => Some(("hl", (u16::from(v2) << 8) | u16::from(v1))),
                ("h", "l") => Some(("hl", (u16::from(v1) << 8) | u16::from(v2))),
                _ => None,
            };
            if let Some((pair, val)) = pair_val {
                let prefix = if h1 || h2 { "#" } else { "" };
                out[i] = format!("    ld {pair}, {prefix}0x{val:04X}");
                out[i + 1].clear();
                changed = true;
                i += 2;
                continue;
            }
        }

        // Pattern 3: Ternary u8 immediate select into non-A register followed by `ld a, r` (#307).
        if i + 4 < n
            && let Some((r1, imm1_s)) = parse_ld_pair(&out[i])
            && is_gpr8(r1)
            && parse_u8_imm(imm1_s).is_some()
            && let Some((_, _, lbl_jmp)) = parse_cond_jump(&out[i + 1])
            && let Some((r2, imm2_s)) = parse_ld_pair(&out[i + 2])
            && r2 == r1
            && parse_u8_imm(imm2_s).is_some()
            && let Some(lbl_def) = parse_label(&out[i + 3])
            && lbl_def == lbl_jmp
            && let Some(("a", r3)) = parse_ld_pair(&out[i + 4])
            && r3 == r1
        {
            let r_s = r1.to_string();
            let lbl_s = lbl_def.to_string();
            let imm1_owned = imm1_s.to_string();
            let imm2_owned = imm2_s.to_string();
            let other_lbl_refs = out
                .iter()
                .enumerate()
                .any(|(idx, line)| idx != i + 1 && idx != i + 3 && line.contains(&lbl_s));
            if !other_lbl_refs && is_reg8_dead_forward(&out, i + 5, &r_s) {
                out[i] = format!("    ld a, {imm1_owned}");
                out[i + 2] = format!("    ld a, {imm2_owned}");
                out[i + 4].clear();
                changed = true;
                i += 5;
                continue;
            }
        }

        i += 1;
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

    #[test]
    fn issue307_commutable_cp_pair_imm16_and_a_targeted_ternary() {
        let asm = "\
tvram_update:
    ld a, (__aun_ram + 421)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb168
    ld d, 0x00
    ld a, 0x01
    ret
tvram_update_bb168:
    ld d, 0x00
    ld c, 0x3D
    ld b, 0xC8
    ld a, 0x00
    ld e, 0x2B
    jr nc, tvram_update_bb73
    ld e, 0x20
tvram_update_bb73:
    ld a, e
    ld (__aun_ram + 382), a
    ld e, 0x00
    ret
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("ld a, (__aun_ram + 421)\n    cp c\n    jr z, tvram_update_bb168")
                || opt.contains(
                    "ld a, (__aun_ram + 421)\n        cp c\n        jr z, tvram_update_bb168"
                ),
            "issue #307(1): expected commutable cp without temporary ld d, a:\n{opt}"
        );
        assert!(
            opt.contains("ld bc, 0xC83D"),
            "issue #307(2): expected combined ld bc, 0xC83D:\n{opt}"
        );
        assert!(
            opt.contains("ld a, 0x2B") && opt.contains("ld a, 0x20") && !opt.contains("ld a, e"),
            "issue #307(3): expected A-targeted ternary select without ld a, e:\n{opt}"
        );
    }
}
