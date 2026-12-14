//! Z80 size & branch peepholes (#306, #307).
//!
//! - Direct branch on BCD equality/inequality compare (`#306`): eliminates boolean `0/1`
//!   materialization (`xor a; jr done; diff: ld a, 1; done: or a; jr nz, tgt`) when the
//!   result is immediately consumed by a zero/non-zero branch.

use super::buffer::LineBuffer;
use crate::lir::LirLine;

pub(super) fn is_trimmed_inst(line: &str, expected: &str) -> bool {
    line.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case(expected)
}

pub(super) fn parse_cond_jump(line: &str) -> Option<(&str, &str, &str)> {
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

pub(super) fn parse_uncond_jump(line: &str) -> Option<(&str, &str)> {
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

pub(super) fn parse_label(line: &str) -> Option<&str> {
    let t = line.trim();
    if t.ends_with(':') && !t.ends_with("::") && !t.contains(' ') {
        Some(&t[..t.len() - 1])
    } else {
        None
    }
}

pub(super) const DELETED_LINE: &str = "\0";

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
                *slot = DELETED_LINE.to_string();
            }
        } else {
            // Equal jumps to `tgt`; mismatch jumps to `done_lbl` (fallthrough).
            for (idx, jmn) in diff_refs {
                out[idx] = format!("    {jmn} nz, {done_lbl_s}");
            }
            out[i] = format!("    {br_mn_s} {tgt_s}");
            out[i + 1] = DELETED_LINE.to_string();
            out[i + 2] = DELETED_LINE.to_string();
            out[i + 3] = DELETED_LINE.to_string();
            // keep out[i + 4] (`<done>:`)
            out[i + 5] = DELETED_LINE.to_string();
            out[i + 6] = DELETED_LINE.to_string();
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
    let filtered: Vec<String> = out.into_iter().filter(|l| l != DELETED_LINE).collect();
    (
        LineBuffer::from(LirLine::parse_legacy_lines(&filtered)),
        true,
    )
}

pub(super) fn is_gpr8(s: &str) -> bool {
    matches!(s, "b" | "c" | "d" | "e" | "h" | "l")
}

pub(super) fn parse_u8_imm(s: &str) -> Option<(u8, bool)> {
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

pub(super) fn parse_ld_pair(line: &str) -> Option<(&str, &str)> {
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
/// definitely overwritten before any read starting at `start_idx`.
pub(super) fn is_reg8_dead_forward(lines: &[String], start_idx: usize, reg: &str) -> bool {
    let mut visited = std::collections::HashSet::new();
    is_reg8_dead_forward_rec(lines, start_idx, reg, 0, &mut visited, true, false)
}

/// Stricter variant that does NOT assume unannotated `ret` kills `b`/`c` (safe for dead-move
/// elimination in functions with IPRA or inline-asm blocks).
fn is_reg8_dead_forward_strict(lines: &[String], start_idx: usize, reg: &str) -> bool {
    let mut visited = std::collections::HashSet::new();
    is_reg8_dead_forward_rec(lines, start_idx, reg, 0, &mut visited, false, false)
}

fn is_reg8_dead_forward_rec(
    lines: &[String],
    start_idx: usize,
    reg: &str,
    depth: u8,
    visited: &mut std::collections::HashSet<usize>,
    allow_unannotated_bc_ret: bool,
    in_callee: bool,
) -> bool {
    if depth > 12 {
        return false;
    }
    let pair = pair_for_reg(reg);
    let pair_mem = if pair.is_empty() {
        String::new()
    } else {
        format!("({pair})")
    };
    let mut j = start_idx;
    let mut steps = 0usize;
    while j < lines.len() && steps < 64 {
        if !visited.insert(j) {
            return true;
        }
        let raw_line = lines[j].trim();
        if raw_line.contains("@aun:asm_begin") {
            return false;
        }
        if raw_line.is_empty() || raw_line.starts_with(';') {
            j += 1;
            continue;
        }
        let (t, comment) = match raw_line.split_once(';') {
            Some((a, b)) => (a.trim(), b),
            None => (raw_line, ""),
        };
        if t.is_empty() {
            j += 1;
            continue;
        }
        // Labels are fallthrough no-ops (#340.3); directives stop scanning.
        if t.ends_with(':') {
            j += 1;
            continue;
        }
        if t.starts_with('.') {
            return false;
        }
        steps += 1;
        if is_trimmed_inst(t, "xor a") {
            if reg == "a" {
                return true;
            }
            j += 1;
            continue;
        }
        if is_trimmed_inst(t, "or a")
            || is_trimmed_inst(t, "and a")
            || is_trimmed_inst(t, "cpl")
            || is_trimmed_inst(t, "neg")
            || is_trimmed_inst(t, "daa")
            || is_trimmed_inst(t, "rla")
            || is_trimmed_inst(t, "rra")
            || is_trimmed_inst(t, "rlca")
            || is_trimmed_inst(t, "rrca")
        {
            if reg == "a" {
                return false;
            }
            j += 1;
            continue;
        }
        if is_trimmed_inst(t, "scf") || is_trimmed_inst(t, "ccf") || is_trimmed_inst(t, "nop") {
            j += 1;
            continue;
        }
        if is_trimmed_inst(t, "ret") {
            // Inside a local callee scanned via `call`, returning without overwriting `reg`
            // means the callee preserves `reg` for the caller — it is NOT dead!
            if in_callee {
                return false;
            }
            if let Some(live_regs) = parse_annot_reg_list(comment, "@live=") {
                return !live_regs.contains(&reg);
            }
            // Z80 ABI returns u8 in A, u16 in HL, u32 in DE:HL; B and C are never return regs
            // in standard ABI, unless IPRA/inline-asm preserves them.
            return allow_unannotated_bc_ret && matches!(reg, "b" | "c");
        }
        if let Some(("ret", cc)) = t.split_once(' ')
            && matches!(cc.trim(), "z" | "nz" | "c" | "nc" | "po" | "pe" | "p" | "m")
        {
            // Conditional return: `reg` must be dead both on the taken return edge and on
            // the fallthrough path (#571, #576).
            if in_callee {
                return false;
            }
            let dead_on_ret = if let Some(live_regs) = parse_annot_reg_list(comment, "@live=") {
                !live_regs.contains(&reg)
            } else {
                allow_unannotated_bc_ret && matches!(reg, "b" | "c")
            };
            if !dead_on_ret {
                return false;
            }
            j += 1;
            continue;
        }
        if is_trimmed_inst(t, "ex de, hl") {
            if matches!(reg, "d" | "e" | "h" | "l") {
                return false;
            }
            j += 1;
            continue;
        }
        if is_trimmed_inst(t, "ex (sp), hl") {
            if matches!(reg, "h" | "l") {
                return false;
            }
            j += 1;
            continue;
        }
        if is_trimmed_inst(t, "ldir") || is_trimmed_inst(t, "lddr") {
            if reg != "a" {
                return false;
            }
            j += 1;
            continue;
        }
        if let Some((dst, src)) = parse_ld_pair(t) {
            let src_reads = src == reg
                || (!pair.is_empty() && (src == pair || src == pair_mem))
                || src.contains(&format!("({reg})"));
            if src_reads {
                return false;
            }
            if dst == reg || (!pair.is_empty() && dst == pair) {
                return true;
            }
            if !pair.is_empty() && dst == pair_mem {
                return false;
            }
            j += 1;
            continue;
        }
        if let Some((_, tgt)) = parse_uncond_jump(t) {
            // Tail call with explicit `@uses=` and `@live=` annotations carries the caller's
            // own live-out mask: consult it before jumping into a local callee whose IPRA
            // `@live=` mask may preserve more registers than the caller does (#571).
            if !in_callee
                && let (Some(uses), Some(live)) = (
                    parse_annot_reg_list(comment, "@uses="),
                    parse_annot_reg_list(comment, "@live="),
                )
            {
                return !uses.contains(&reg) && !live.contains(&reg);
            }
            if let Some(ti) = find_label_idx(lines, tgt) {
                return is_reg8_dead_forward_rec(
                    lines,
                    ti + 1,
                    reg,
                    depth + 1,
                    visited,
                    allow_unannotated_bc_ret,
                    in_callee,
                );
            }
            return false;
        }
        if let Some((_, _, tgt)) = parse_cond_jump(t) {
            return is_reg8_dead_forward_rec(
                lines,
                j + 1,
                reg,
                depth + 1,
                visited,
                allow_unannotated_bc_ret,
                in_callee,
            ) && find_label_idx(lines, tgt).is_some_and(|ti| {
                is_reg8_dead_forward_rec(
                    lines,
                    ti + 1,
                    reg,
                    depth + 1,
                    visited,
                    allow_unannotated_bc_ret,
                    in_callee,
                )
            });
        }
        if let Some((mn, rest)) = t.split_once(' ') {
            let op = rest.trim();
            if mn == "call" && !op.contains(',') {
                if let Some(uses) = parse_annot_reg_list(comment, "@uses=") {
                    if uses.contains(&reg) {
                        return false;
                    }
                    // Callee does not read `reg`. Whether it clobbers or preserves `reg` (IPRA),
                    // `reg` is dead here if either the local callee overwrites it or it is dead
                    // after the call (#395).
                    if find_label_idx(lines, op).is_some_and(|ti| {
                        let mut callee_visited = std::collections::HashSet::new();
                        is_reg8_dead_forward_rec(
                            lines,
                            ti + 1,
                            reg,
                            depth + 1,
                            &mut callee_visited,
                            allow_unannotated_bc_ret,
                            true,
                        )
                    }) {
                        return true;
                    }
                    j += 1;
                    continue;
                }
                // Local module callee (#340.2): if the callee immediately overwrites `reg`
                // before reading it, `reg` is dead at the call site.
                return find_label_idx(lines, op).is_some_and(|ti| {
                    is_reg8_dead_forward_rec(
                        lines,
                        ti + 1,
                        reg,
                        depth + 1,
                        visited,
                        allow_unannotated_bc_ret,
                        true,
                    )
                });
            }
            if matches!(mn, "djnz" | "call" | "rst") {
                return false;
            }
            if mn == "pop" {
                if (!pair.is_empty() && op == pair) || (reg == "a" && op == "af") {
                    return true;
                }
                j += 1;
                continue;
            }
            if mn == "push" {
                if (!pair.is_empty() && op == pair) || (reg == "a" && op == "af") {
                    return false;
                }
                j += 1;
                continue;
            }
            if matches!(
                mn,
                "inc" | "dec" | "sla" | "sra" | "srl" | "rl" | "rr" | "rlc" | "rrc"
            ) {
                if op == reg || (!pair.is_empty() && (op == pair || op == pair_mem)) {
                    return false;
                }
                j += 1;
                continue;
            }
            if matches!(mn, "cp" | "and" | "or" | "xor" | "sub") {
                if reg == "a" || op == reg || (!pair.is_empty() && op == pair_mem) {
                    return false;
                }
                j += 1;
                continue;
            }
            if matches!(mn, "add" | "adc" | "sbc")
                && let Some((lhs, rhs)) = op.split_once(',')
            {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if lhs == "a" {
                    if reg == "a" || rhs == reg || (!pair.is_empty() && rhs == pair_mem) {
                        return false;
                    }
                    j += 1;
                    continue;
                }
                if lhs == "hl" {
                    if matches!(reg, "h" | "l") || (!pair.is_empty() && rhs == pair) {
                        return false;
                    }
                    j += 1;
                    continue;
                }
                if matches!(lhs, "ix" | "iy") {
                    if !pair.is_empty() && rhs == pair {
                        return false;
                    }
                    j += 1;
                    continue;
                }
            }
            if matches!(mn, "bit" | "set" | "res")
                && let Some((_, target)) = op.split_once(',')
            {
                let target = target.trim();
                if target == reg || (!pair.is_empty() && target == pair_mem) {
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

fn parse_annot_reg_list<'a>(comment: &'a str, key: &str) -> Option<Vec<&'a str>> {
    let idx = comment.find(key)?;
    let rest = &comment[idx + key.len()..];
    let token = rest.split_whitespace().next().unwrap_or("");
    if token.is_empty() || token == "-" {
        return Some(Vec::new());
    }
    Some(token.split(',').filter(|s| !s.is_empty()).collect())
}

pub(super) fn is_hl_dead_forward(lines: &[String], start_idx: usize) -> bool {
    is_reg8_dead_forward(lines, start_idx, "h") && is_reg8_dead_forward(lines, start_idx, "l")
}

/// Parses a static direct memory operand `(0xFE68)` or `(__aun_ram + 888)` or `(_sym)`,
/// returning `(base_sym, offset, is_pure_hex)` where `base_sym` is empty for pure numeric addresses.
fn parse_static_addr_mem(s: &str) -> Option<(String, u16, bool)> {
    let t = s.trim();
    let inner = t.strip_prefix('(')?.strip_suffix(')')?.trim();
    if inner.is_empty()
        || matches!(inner, "hl" | "de" | "bc" | "sp" | "ix" | "iy")
        || inner.starts_with("ix")
        || inner.starts_with("iy")
    {
        return None;
    }
    if let Some(hex) = inner
        .strip_prefix("0x")
        .or_else(|| inner.strip_prefix("0X"))
    {
        let v = u16::from_str_radix(hex, 16).ok()?;
        return Some((String::new(), v, true));
    }
    if inner.bytes().all(|b| b.is_ascii_digit()) {
        let v = inner.parse::<u16>().ok()?;
        return Some((String::new(), v, false));
    }
    if let Some((sym, off_s)) = inner.split_once('+') {
        let sym = sym.trim();
        let off_s = off_s.trim();
        let off = if let Some(hex) = off_s
            .strip_prefix("0x")
            .or_else(|| off_s.strip_prefix("0X"))
        {
            u16::from_str_radix(hex, 16).ok()?
        } else {
            off_s.parse::<u16>().ok()?
        };
        if !sym.is_empty() && !sym.contains(' ') {
            return Some((sym.to_string(), off, false));
        }
        return None;
    }
    if !inner.contains(' ') && !inner.contains('-') {
        return Some((inner.to_string(), 0, false));
    }
    None
}

/// Parses `ld a, imm8` (or `xor a` -> `0`, returning `(val, has_hash, is_xor)`).
fn parse_load_a_imm8(line: &str) -> Option<(u8, bool, bool)> {
    if is_trimmed_inst(line, "xor a") {
        return Some((0, false, true));
    }
    let (dst, src) = parse_ld_pair(line)?;
    if dst != "a" {
        return None;
    }
    let (v, h) = parse_u8_imm(src)?;
    Some((v, h, false))
}

/// Parses an 8-bit ALU instruction whose sole register operand is `r` in `{b,c,d,e,h,l}`:
/// returns `(prefix_before_reg, reg)` (e.g. `("add a, ", "d")` or `("cp ", "d")`).
fn parse_alu_reg8(line: &str) -> Option<(&'static str, &str)> {
    let t = line.trim();
    for (prefix, mn_prefix) in [
        ("add a, ", "add a, "),
        ("adc a, ", "adc a, "),
        ("sbc a, ", "sbc a, "),
        ("sub ", "sub "),
        ("and ", "and "),
        ("or ", "or "),
        ("xor ", "xor "),
        ("cp ", "cp "),
    ] {
        if let Some(rest) = t.strip_prefix(prefix) {
            let r = rest.trim();
            if is_gpr8(r) {
                return Some((mn_prefix, r));
            }
        }
    }
    None
}

/// Returns `true` if starting at `start_idx`, flags are only consumed by `jr/jp z|nz`
/// (never carry/parity/overflow) after optional flag-preserving `ld` instructions (#325.4).
fn next_flag_consumer_is_z_only(lines: &[String], start_idx: usize) -> bool {
    let limit = (start_idx + 8).min(lines.len());
    for line in lines.iter().take(limit).skip(start_idx) {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') {
            continue;
        }
        if let Some((_, cc, _)) = parse_cond_jump(t) {
            return matches!(cc, "z" | "nz");
        }
        if parse_ld_pair(t).is_some() {
            continue;
        }
        return false;
    }
    false
}

pub(super) fn find_label_idx(lines: &[String], lbl: &str) -> Option<usize> {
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
    let mut in_inline_asm = false;

    while i < n {
        if out[i].contains("@aun:asm_begin") {
            in_inline_asm = true;
            i += 1;
            continue;
        }
        if out[i].contains("@aun:asm_end") {
            in_inline_asm = false;
            i += 1;
            continue;
        }
        if in_inline_asm || out[i].is_empty() || out[i] == DELETED_LINE {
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
                out[i + 1] = DELETED_LINE.to_string();
                out[i + 2] = DELETED_LINE.to_string();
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
                out[i + 1] = DELETED_LINE.to_string();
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
                out[i + 4] = DELETED_LINE.to_string();
                changed = true;
                i += 5;
                continue;
            }
        }

        // Pattern 4 (#322): Coalesce adjacent 8-bit immediate stores to consecutive static
        // addresses (`ld a, lo; ld (m), a; ld a, hi; ld (m+1), a` -> `ld hl, imm16; ld (m), hl`).
        if i + 3 < n
            && let Some((v1, h1, is_xor1)) = parse_load_a_imm8(&out[i])
            && let Some((addr1, "a")) = parse_ld_pair(&out[i + 1])
            && let Some((sym1, off1, _)) = parse_static_addr_mem(addr1)
            && let Some((v2, h2, is_xor2)) = parse_load_a_imm8(&out[i + 2])
            && let Some((addr2, "a")) = parse_ld_pair(&out[i + 3])
            && let Some((sym2, off2, _)) = parse_static_addr_mem(addr2)
            && sym1 == sym2
            && off1.checked_add(1) == Some(off2)
            && (!is_xor1 && !is_xor2
                || out
                    .get(i + 4)
                    .is_some_and(|nx| parse_cond_jump(nx).is_none()))
            && is_hl_dead_forward(&out, i + 4)
            && is_reg8_dead_forward(&out, i + 4, "a")
        {
            let addr1_s = addr1.to_string();
            let val16 = (u16::from(v2) << 8) | u16::from(v1);
            let prefix = if h1 || h2 { "#" } else { "" };
            out[i] = format!("    ld hl, {prefix}0x{val16:04X}");
            out[i + 1] = format!("    ld {addr1_s}, hl");
            out[i + 2] = DELETED_LINE.to_string();
            out[i + 3] = DELETED_LINE.to_string();
            changed = true;
            i += 4;
            continue;
        }

        // Pattern 5 (#323): Lower static 8-bit inc/dec (`ld a, (m); inc/dec a; ld (m), a`)
        // to `ld hl, m; inc/dec (hl)` when `HL` and `A` are dead afterward.
        if i + 2 < n
            && let Some(("a", addr1)) = parse_ld_pair(&out[i])
            && parse_static_addr_mem(addr1).is_some()
            && let Some(op_mn) = if is_trimmed_inst(&out[i + 1], "inc a") {
                Some("inc")
            } else if is_trimmed_inst(&out[i + 1], "dec a") {
                Some("dec")
            } else {
                None
            }
            && let Some((addr2, "a")) = parse_ld_pair(&out[i + 2])
            && addr2 == addr1
            && is_hl_dead_forward(&out, i + 3)
            && is_reg8_dead_forward(&out, i + 3, "a")
        {
            let inner = addr1[1..addr1.len() - 1].trim().to_string();
            out[i] = format!("    ld hl, {inner}");
            out[i + 1] = format!("    {op_mn} (hl)");
            out[i + 2] = DELETED_LINE.to_string();
            changed = true;
            i += 3;
            continue;
        }

        // Pattern 6 (#325.2): Non-destructive `bit b, a` for single-bit `and (1<<b)` followed
        // by a Z/NZ branch and reload of the same static address into `A`.
        if i + 3 < n
            && let Some(("a", addr1)) = parse_ld_pair(&out[i])
            && parse_static_addr_mem(addr1).is_some()
            && let Some(and_rest) = out[i + 1].trim().strip_prefix("and ")
            && let Some((mask, _)) = parse_u8_imm(and_rest)
            && mask.count_ones() == 1
            && let Some((_, cc, tgt)) = parse_cond_jump(&out[i + 2])
            && matches!(cc, "z" | "nz")
            && let Some(("a", addr2)) = parse_ld_pair(&out[i + 3])
            && addr2 == addr1
        {
            let tgt_s = tgt.to_string();
            if find_label_idx(&out, &tgt_s)
                .is_some_and(|ti| is_reg8_dead_forward(&out, ti + 1, "a"))
            {
                let bit = mask.trailing_zeros();
                out[i + 1] = format!("    bit {bit}, a");
                out[i + 3] = DELETED_LINE.to_string();
                changed = true;
                i += 4;
                continue;
            }
        }

        // Pattern 7 (#325.3, #401.3): `ld a, r; ld (hl)|(ix±d)|(iy±d), a` -> `ld (dst), r`
        // for `r in {b,c,d,e}` (and `h,l` when dst is `(ix±d)`/`(iy±d)`) when `A` is dead afterward.
        if i + 1 < n
            && let Some(("a", r)) = parse_ld_pair(&out[i])
            && is_gpr8(r)
            && let Some((mem_dst, "a")) = parse_ld_pair(&out[i + 1])
            && (mem_dst == "(hl)" && matches!(r, "b" | "c" | "d" | "e")
                || ((mem_dst.starts_with("(ix ") || mem_dst.starts_with("(iy "))
                    && mem_dst.ends_with(')')))
            && is_reg8_dead_forward(&out, i + 2, "a")
        {
            let r_s = r.to_string();
            let dst_s = mem_dst.to_string();
            out[i] = format!("    ld {dst_s}, {r_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 7b (#557): `ld a, (hl)|(ix±d)|(iy±d); ld r, a` -> `ld r, (src)`
        // for `r in {b,c,d,e,h,l}` when `A` is dead afterward (-1 B, -4 T).
        if i + 1 < n
            && let Some(("a", mem_src)) = parse_ld_pair(&out[i])
            && (mem_src == "(hl)"
                || ((mem_src.starts_with("(ix ") || mem_src.starts_with("(iy "))
                    && mem_src.ends_with(')')))
            && let Some((r, "a")) = parse_ld_pair(&out[i + 1])
            && is_gpr8(r)
            && is_reg8_dead_forward(&out, i + 2, "a")
        {
            let r_s = r.to_string();
            let src_s = mem_src.to_string();
            out[i] = format!("    ld {r_s}, {src_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 7c (#576): `ld r, (ix±d)|(iy±d)|(hl); ld a, r` -> `ld a, (src)`
        // for `r in {b,c,d,e,h,l}` when `r` is dead afterward (-1 B, -4 T).
        if i + 1 < n
            && let Some((r, mem_src)) = parse_ld_pair(&out[i])
            && is_gpr8(r)
            && (mem_src == "(hl)"
                || ((mem_src.starts_with("(ix ") || mem_src.starts_with("(iy "))
                    && mem_src.ends_with(')')))
            && let Some(("a", r2)) = parse_ld_pair(&out[i + 1])
            && r2 == r
            && is_reg8_dead_forward(&out, i + 2, r)
        {
            let src_s = mem_src.to_string();
            out[i] = format!("    ld a, {src_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 8 (#325.4): Drop redundant `or a` after `inc a` / `dec a` when only Z/NZ
        // is tested afterward.
        if i + 1 < n
            && (is_trimmed_inst(&out[i], "inc a") || is_trimmed_inst(&out[i], "dec a"))
            && is_trimmed_inst(&out[i + 1], "or a")
            && next_flag_consumer_is_z_only(&out, i + 2)
        {
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 9 (#325.5): `ld r1, r2; <alu> r1` -> `<alu> r2` when `r1` is dead afterward.
        if i + 1 < n
            && let Some((r1, r2)) = parse_ld_pair(&out[i])
            && is_gpr8(r1)
            && is_gpr8(r2)
            && r1 != r2
            && let Some((alu_prefix, alu_r)) = parse_alu_reg8(&out[i + 1])
            && alu_r == r1
            && is_reg8_dead_forward(&out, i + 2, r1)
        {
            let r2_s = r2.to_string();
            out[i] = format!("    {alu_prefix}{r2_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 9b (#397.3): `ld r1, r2; ld a, (mem); <alu> r1` -> `ld a, (mem); <alu> r2`
        // when `r1` is dead afterward.
        if i + 2 < n
            && let Some((r1, r2)) = parse_ld_pair(&out[i])
            && is_gpr8(r1)
            && is_gpr8(r2)
            && r1 != r2
            && let Some(("a", mem_src)) = parse_ld_pair(&out[i + 1])
            && mem_src.starts_with('(')
            && mem_src.ends_with(')')
            && !mem_src.contains(r1)
            && let Some((alu_prefix, alu_r)) = parse_alu_reg8(&out[i + 2])
            && alu_r == r1
            && is_reg8_dead_forward(&out, i + 3, r1)
        {
            let r2_s = r2.to_string();
            out[i] = DELETED_LINE.to_string();
            out[i + 2] = format!("    {alu_prefix}{r2_s}");
            changed = true;
            i += 3;
            continue;
        }

        // Pattern 12 (#396.2): `ld (ram), hl; ld ix, (ram)` -> `ld (ram), hl; push hl; pop ix` (-1 B),
        // and also drop `ld (ram), hl` (-4 B total) when `(ram)` is overwritten in the same block.
        if i + 1 < n
            && let Some((addr1, "hl")) = parse_ld_pair(&out[i])
            && addr1.starts_with("(__aun_ram")
            && let Some(("ix", addr2)) = parse_ld_pair(&out[i + 1])
            && addr2 == addr1
        {
            if is_static_mem_overwritten_in_block(&out, i + 2, addr1) {
                out[i] = "    push hl".to_string();
                out[i + 1] = "    pop ix".to_string();
            } else {
                // Keep `out[i]` (`ld (ram), hl`) intact for global/escaped static soundness,
                // and replace `ld ix, (ram)` (4 B) with `push hl; pop ix` (3 B) if we can't
                // prove `(ram)` is dead. (Handled by emitting two lines at final filter? Skip
                // unless we can overwrite in place — here we only rewrite when dead in block.)
                i += 1;
                continue;
            }
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 13a (#397.1): Dead `ld hl, (mem)` / `ld hl, imm` immediately overwritten by
        // `ld l, r1; ld h, r2` (or `ld h, r1; ld l, r2`) where neither reads `h`/`l` (-3 B).
        if i + 2 < n
            && let Some(("hl", _)) = parse_ld_pair(&out[i])
            && let Some((d1, s1)) = parse_ld_pair(&out[i + 1])
            && let Some((d2, s2)) = parse_ld_pair(&out[i + 2])
            && ((d1 == "l" && d2 == "h") || (d1 == "h" && d2 == "l"))
            && !matches!(s1, "h" | "l" | "(hl)")
            && !matches!(s2, "h" | "l" | "(hl)")
        {
            out[i] = DELETED_LINE.to_string();
            changed = true;
            i += 1;
            continue;
        }

        // Pattern 13b (#397.3): Dead `ld r, src` where `r` in `{b,c,d,e,h,l}` and `src` is an
        // 8-bit register (`a,b,c,d,e,h,l`), and `r` is strictly dead forward (-1 B).
        if let Some((dst, src)) = parse_ld_pair(&out[i])
            && is_gpr8(dst)
            && (is_gpr8(src) || src == "a")
            && is_reg8_dead_forward_strict(&out, i + 1, dst)
        {
            out[i] = DELETED_LINE.to_string();
            changed = true;
            i += 1;
            continue;
        }

        // Pattern 11 (#393): Eliminate `push af; <body not touching r/sp/cf>; ex (sp), hl; ld r, h; pop hl`
        // for `r in {"b", "d"}` by replacing `push af` with `ld r, a` (and folding preceding
        // `ld a, src` -> `ld r, src` when `a` is dead in body).
        if is_trimmed_inst(&out[i], "push af") {
            let mut match_end: Option<(usize, &str)> = None;
            let mut k = i + 1;
            let mut steps = 0usize;
            while k + 2 < n && steps < 16 {
                if out[k] == DELETED_LINE {
                    k += 1;
                    continue;
                }
                let tk = out[k].split(';').next().unwrap_or("").trim();
                if tk.is_empty() {
                    k += 1;
                    continue;
                }
                if tk == "ex (sp), hl" {
                    // Find next two non-deleted lines: `ld r, h` and `pop hl`.
                    let mut k1 = k + 1;
                    while k1 < n && out[k1] == DELETED_LINE {
                        k1 += 1;
                    }
                    let mut k2 = k1 + 1;
                    while k2 < n && out[k2] == DELETED_LINE {
                        k2 += 1;
                    }
                    if k2 < n
                        && let Some((r, "h")) = parse_ld_pair(&out[k1])
                        && matches!(r, "b" | "d")
                        && is_trimmed_inst(&out[k2], "pop hl")
                    {
                        match_end = Some((k, r));
                    }
                    break;
                }
                // Stop if control flow, stack op, or label intervenes.
                if tk.ends_with(':')
                    || tk.starts_with('.')
                    || tk.starts_with("push ")
                    || tk.starts_with("pop ")
                    || tk.starts_with("call ")
                    || tk.starts_with("jp ")
                    || tk.starts_with("jr ")
                    || tk.starts_with("djnz ")
                    || tk.starts_with("ret")
                    || tk.contains("sp")
                {
                    break;
                }
                steps += 1;
                k += 1;
            }
            if let Some((ex_idx, target_r)) = match_end {
                let target_r_owned = target_r.to_string();
                let pair = if target_r == "b" { "bc" } else { "de" };
                let body_touches_r = (i + 1..ex_idx).any(|m| {
                    if out[m] == DELETED_LINE {
                        return false;
                    }
                    let tm = out[m].split(';').next().unwrap_or("").trim();
                    if tm.is_empty() {
                        return false;
                    }
                    if let Some((lhs, rhs)) = parse_ld_pair(&out[m]) {
                        lhs == target_r
                            || rhs == target_r
                            || lhs == pair
                            || rhs == pair
                            || lhs.contains(pair)
                            || rhs.contains(pair)
                    } else {
                        tm.split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|tok| tok == target_r || tok == pair)
                    }
                });
                if !body_touches_r {
                    let mut k1 = ex_idx + 1;
                    while k1 < n && out[k1] == DELETED_LINE {
                        k1 += 1;
                    }
                    let mut k2 = k1 + 1;
                    while k2 < n && out[k2] == DELETED_LINE {
                        k2 += 1;
                    }
                    out[i] = format!("    ld {target_r_owned}, a");
                    out[ex_idx] = DELETED_LINE.to_string();
                    out[k1] = DELETED_LINE.to_string();
                    out[k2] = DELETED_LINE.to_string();
                    // Fold immediately preceding `ld a, src; ld r, a` -> `ld r, src` when `a` is dead.
                    if i > 0
                        && out[i - 1] != DELETED_LINE
                        && let Some(("a", src)) = parse_ld_pair(&out[i - 1])
                        && (is_gpr8(src)
                            || src == "(hl)"
                            || src.starts_with("(ix")
                            || src.starts_with("(iy")
                            || parse_u8_imm(src).is_some())
                        && is_reg8_dead_forward(&out, i + 1, "a")
                    {
                        let src_s = src.to_string();
                        out[i - 1] = format!("    ld {target_r_owned}, {src_s}");
                        out[i] = DELETED_LINE.to_string();
                    }
                    changed = true;
                    i += 1;
                    continue;
                }
            }
        }

        // Pattern 15 (#403.2): Drop useless `push hl; <1..=8 insns not touching hl/sp/cf>; pop hl` (-2 B).
        if is_trimmed_inst(&out[i], "push hl") {
            let mut pop_idx: Option<usize> = None;
            let mut k = i + 1;
            let mut steps = 0usize;
            while k < n && steps < 8 {
                if out[k] == DELETED_LINE {
                    k += 1;
                    continue;
                }
                let tk = out[k].split(';').next().unwrap_or("").trim();
                if tk.is_empty() {
                    k += 1;
                    continue;
                }
                if tk == "pop hl" {
                    pop_idx = Some(k);
                    break;
                }
                if line_touches_hl_or_barrier(tk)
                    || tk.starts_with("push ")
                    || tk.starts_with("pop ")
                    || tk.contains("sp")
                {
                    break;
                }
                steps += 1;
                k += 1;
            }
            if let Some(pidx) = pop_idx {
                out[i] = DELETED_LINE.to_string();
                out[pidx] = DELETED_LINE.to_string();
                changed = true;
                i += 1;
                continue;
            }
        }

        i += 1;
    }

    // Pattern 10 (#351): Track known numeric constant `HL` across `ld (addr), hl` (and any
    // non-HL-touching instruction) to drop duplicate `ld hl, imm16` (-3 B) and fold ±1 deltas
    // into `inc hl` / `dec hl` (-2 B, flags unaffected).
    let mut known_hl: Option<u16> = None;
    for line in &mut out {
        if line == DELETED_LINE {
            continue;
        }
        let t = line.split(';').next().unwrap_or("").trim();
        if t.is_empty() {
            continue;
        }
        if let Some(("hl", rhs)) = parse_ld_pair(line)
            && !rhs.starts_with('(')
            && let Some(val) = parse_u16_lit(rhs)
        {
            if let Some(prev) = known_hl {
                if val == prev {
                    *line = DELETED_LINE.to_string();
                    changed = true;
                    continue;
                } else if val == prev.wrapping_add(1) {
                    *line = "    inc hl".to_string();
                    known_hl = Some(val);
                    changed = true;
                    continue;
                } else if val == prev.wrapping_sub(1) {
                    *line = "    dec hl".to_string();
                    known_hl = Some(val);
                    changed = true;
                    continue;
                }
            }
            known_hl = Some(val);
            continue;
        }
        // `ld (addr), hl` reads `HL` without modifying it.
        if let Some((lhs, "hl")) = parse_ld_pair(line)
            && lhs.starts_with('(')
            && lhs.ends_with(')')
        {
            continue;
        }
        if line_touches_hl_or_barrier(t) {
            known_hl = None;
        }
    }

    // Pattern 13d (#397.3): Track known-zero 8-bit registers and elide `ld a, r; or z; ld r, a`
    // when `z` is known `0x00`, `a` is dead afterward, and no conditional jump reads flags (-3 B).
    let mut zero_mask: u8 = 0; // bit 0=a, 1=b, 2=c, 3=d, 4=e, 5=h, 6=l
    let reg_bit = |r: &str| -> Option<u8> {
        match r {
            "a" => Some(0),
            "b" => Some(1),
            "c" => Some(2),
            "d" => Some(3),
            "e" => Some(4),
            "h" => Some(5),
            "l" => Some(6),
            _ => None,
        }
    };
    let mut zi = 0usize;
    while zi < n {
        if out[zi] == DELETED_LINE {
            zi += 1;
            continue;
        }
        let tz = out[zi].split(';').next().unwrap_or("").trim();
        if tz.is_empty() {
            zi += 1;
            continue;
        }
        if tz.ends_with(':')
            || tz.starts_with('.')
            || tz.starts_with("call ")
            || tz.starts_with("jp ")
            || tz.starts_with("jr ")
            || tz.starts_with("djnz ")
            || tz.starts_with("ret")
            || tz == "ex de, hl"
            || tz == "ex (sp), hl"
            || tz == "ldir"
            || tz == "lddr"
        {
            zero_mask = 0;
            zi += 1;
            continue;
        }
        if zi + 2 < n
            && out[zi + 1] != DELETED_LINE
            && out[zi + 2] != DELETED_LINE
            && let Some(("a", r1)) = parse_ld_pair(&out[zi])
            && is_gpr8(r1)
            && let Some(zreg) = out[zi + 1]
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .strip_prefix("or ")
                .map(str::trim)
            && let Some(zb) = reg_bit(zreg)
            && (zero_mask & (1 << zb)) != 0
            && let Some((r2, "a")) = parse_ld_pair(&out[zi + 2])
            && r2 == r1
            && is_reg8_dead_forward(&out, zi + 3, "a")
            && out
                .get(zi + 3)
                .is_none_or(|nx| parse_cond_jump(nx).is_none())
        {
            out[zi] = DELETED_LINE.to_string();
            out[zi + 1] = DELETED_LINE.to_string();
            out[zi + 2] = DELETED_LINE.to_string();
            changed = true;
            zi += 3;
            continue;
        }
        if tz == "xor a" {
            zero_mask |= 1 << 0;
        } else if let Some((dst, src)) = parse_ld_pair(&out[zi]) {
            if let Some(db) = reg_bit(dst) {
                if parse_u8_imm(src).is_some_and(|(v, _)| v == 0) {
                    zero_mask |= 1 << db;
                } else if let Some(sb) = reg_bit(src) {
                    if (zero_mask & (1 << sb)) != 0 {
                        zero_mask |= 1 << db;
                    } else {
                        zero_mask &= !(1 << db);
                    }
                } else {
                    zero_mask &= !(1 << db);
                }
            } else if dst == "hl" {
                zero_mask &= !((1 << 5) | (1 << 6));
                if parse_u16_lit(src) == Some(0) {
                    zero_mask |= (1 << 5) | (1 << 6);
                }
            } else if dst == "bc" {
                zero_mask &= !((1 << 1) | (1 << 2));
                if parse_u16_lit(src) == Some(0) {
                    zero_mask |= (1 << 1) | (1 << 2);
                }
            } else if dst == "de" {
                zero_mask &= !((1 << 3) | (1 << 4));
                if parse_u16_lit(src) == Some(0) {
                    zero_mask |= (1 << 3) | (1 << 4);
                }
            }
        } else if tz.starts_with("pop ") {
            zero_mask = 0;
        } else if tz.starts_with("add ")
            || tz.starts_with("adc ")
            || tz.starts_with("sub ")
            || tz.starts_with("sbc ")
            || tz.starts_with("and ")
            || tz.starts_with("or ")
            || tz.starts_with("xor ")
            || tz.starts_with("inc ")
            || tz.starts_with("dec ")
            || tz.starts_with("sla ")
            || tz.starts_with("sra ")
            || tz.starts_with("srl ")
            || tz == "rla"
            || tz == "rra"
            || tz == "rlca"
            || tz == "rrca"
            || tz == "cpl"
            || tz == "neg"
            || tz == "daa"
        {
            if let Some((_, op)) = tz.split_once(' ') {
                let op = op.trim();
                if let Some(b) = reg_bit(op) {
                    zero_mask &= !(1 << b);
                } else if op.starts_with("hl") {
                    zero_mask &= !((1 << 5) | (1 << 6));
                } else if op.starts_with("bc") {
                    zero_mask &= !((1 << 1) | (1 << 2));
                } else if op.starts_with("de") {
                    zero_mask &= !((1 << 3) | (1 << 4));
                } else {
                    zero_mask &= !(1 << 0);
                }
            } else {
                zero_mask &= !(1 << 0);
            }
        } else if tz.starts_with("cp ")
            || tz.starts_with("bit ")
            || tz.starts_with("push ")
            || tz == "scf"
            || tz == "ccf"
            || tz == "nop"
        {
            // Pure flag/stack reads — preserve `zero_mask`.
        } else {
            zero_mask = 0;
        }
        zi += 1;
    }

    // Pattern 14 (#394, #403.1): Reuse `HL` via `inc hl` / `inc l` when consecutive static/fixed
    // or `#[align(256)]` page-aligned base+index calculations compute `base + (idx + k)` and
    // `base + (idx + k + 1)`.
    let mut hl_idx: Option<(String, String, u8, bool)> = None; // (base_key, idx_src, off, is_page_aligned)
    let mut hi = 0usize;
    while hi < n {
        if out[hi] == DELETED_LINE {
            hi += 1;
            continue;
        }
        let th = out[hi].split(';').next().unwrap_or("").trim();
        if th.is_empty() {
            hi += 1;
            continue;
        }
        if let Some(("a", idx_src)) = parse_ld_pair(&out[hi])
            && (is_gpr8(idx_src) || parse_static_addr_mem(idx_src).is_some())
        {
            let mut next_k = hi + 1;
            let mut off = 0u8;
            let mut inc_count = 0u8;
            while next_k < n && out[next_k] != DELETED_LINE && inc_count < 3 {
                let tn = out[next_k].split(';').next().unwrap_or("").trim();
                if tn == "inc a" {
                    off = off.wrapping_add(1);
                    inc_count += 1;
                    next_k += 1;
                } else if inc_count == 0
                    && let Some(imm_s) = tn.strip_prefix("add a,")
                    && let Some((v, _)) = parse_u8_imm(imm_s.trim())
                {
                    off = v;
                    next_k += 1;
                    break;
                } else {
                    break;
                }
            }
            // Variant A (#394): `ld l, a; ld h, 0x00; ld de, <base>; add hl, de` (GPR idx only).
            let seq_end = next_k + 4;
            if is_gpr8(idx_src)
                && seq_end <= n
                && (next_k..seq_end).all(|k| out[k] != DELETED_LINE)
                && parse_ld_pair(&out[next_k]) == Some(("l", "a"))
                && let Some(("h", h_imm)) = parse_ld_pair(&out[next_k + 1])
                && parse_u8_imm(h_imm).is_some_and(|(v, _)| v == 0)
                && let Some(("de", base_expr)) = parse_ld_pair(&out[next_k + 2])
                && !base_expr.starts_with('(')
                && is_trimmed_inst(&out[next_k + 3], "add hl, de")
            {
                let idx_s = idx_src.to_string();
                let base_s = base_expr.to_string();
                if let Some((ref prev_base, ref prev_idx, prev_off, false)) = hl_idx
                    && prev_base == &base_s
                    && prev_idx == &idx_s
                    && prev_off < 255
                    && off == prev_off + 1
                    && is_reg8_dead_forward(&out, seq_end, "a")
                    && is_reg8_dead_forward(&out, seq_end, "d")
                    && is_reg8_dead_forward(&out, seq_end, "e")
                {
                    out[hi] = "    inc hl".to_string();
                    for slot in &mut out[hi + 1..seq_end] {
                        *slot = DELETED_LINE.to_string();
                    }
                    hl_idx = Some((base_s, idx_s, off, false));
                    changed = true;
                    hi = seq_end;
                    continue;
                }
                hl_idx = Some((base_s, idx_s, off, false));
                hi = seq_end;
                continue;
            }
            // Variant B (#403.1, #409.3): `#[align(256)]` page-aligned `ld l, a; [ld h, <HI>]` (`HI != 0`).
            // Also handles the case where `reg_cache` already removed the redundant `ld h, <HI>`
            // when `hl_idx` already tracks the same page.
            let has_explicit_h = next_k + 2 <= n
                && out[next_k] != DELETED_LINE
                && out[next_k + 1] != DELETED_LINE
                && parse_ld_pair(&out[next_k]) == Some(("l", "a"))
                && parse_ld_pair(&out[next_k + 1]).is_some_and(|(lhs, rhs)| {
                    lhs == "h" && parse_u8_imm(rhs).is_some_and(|(v, _)| v != 0)
                });
            let has_implicit_h = !has_explicit_h
                && next_k < n
                && out[next_k] != DELETED_LINE
                && parse_ld_pair(&out[next_k]) == Some(("l", "a"))
                && matches!(hl_idx, Some((_, _, _, true)));
            if has_explicit_h || has_implicit_h {
                let page_end = if has_explicit_h {
                    next_k + 2
                } else {
                    next_k + 1
                };
                let idx_s = idx_src.to_string();
                let base_s = if has_explicit_h {
                    let (_, h_imm) = parse_ld_pair(&out[next_k + 1]).unwrap();
                    format!("PAGE:{h_imm}")
                } else {
                    hl_idx.as_ref().unwrap().0.clone()
                };
                if let Some((ref prev_base, ref prev_idx, prev_off, true)) = hl_idx
                    && prev_base == &base_s
                    && prev_idx == &idx_s
                    && prev_off < 255
                    && off == prev_off + 1
                    && is_reg8_dead_forward(&out, page_end, "a")
                {
                    out[hi] = "    inc l".to_string();
                    for slot in &mut out[hi + 1..page_end] {
                        *slot = DELETED_LINE.to_string();
                    }
                    hl_idx = Some((base_s, idx_s, off, true));
                    changed = true;
                    hi = page_end;
                    continue;
                }
                hl_idx = Some((base_s, idx_s, off, true));
                hi = page_end;
                continue;
            }
        } else if hi + 1 < n
            && out[hi + 1] != DELETED_LINE
            && let Some(("l", idx_reg)) = parse_ld_pair(&out[hi])
            && is_gpr8(idx_reg)
            && idx_reg != "a"
            && let Some(("h", h_imm)) = parse_ld_pair(&out[hi + 1])
            && parse_u8_imm(h_imm).is_some_and(|(v, _)| v != 0)
        {
            hl_idx = Some((format!("PAGE:{h_imm}"), idx_reg.to_string(), 0, true));
            hi += 2;
            continue;
        }
        // Invalidate `hl_idx` if `HL` or `idx_src` is clobbered, or at any control-flow barrier.
        if let Some((ref base_s, ref idx_s, prev_off, is_page)) = hl_idx.clone() {
            if (is_page && th == "inc l") || (!is_page && th == "inc hl") {
                if prev_off < 255 {
                    hl_idx = Some((base_s.clone(), idx_s.clone(), prev_off + 1, is_page));
                } else {
                    hl_idx = None;
                }
                hi += 1;
                continue;
            }
            let kills_hl = line_touches_hl_or_barrier(th)
                && !matches!(
                    parse_ld_pair(&out[hi]),
                    Some(("(hl)", _)) | Some((_, "(hl)"))
                );
            let kills_idx = if idx_s.starts_with('(') {
                parse_ld_pair(&out[hi]).is_some_and(|(lhs, _)| lhs == idx_s)
            } else {
                parse_ld_pair(&out[hi]).is_some_and(|(lhs, _)| lhs == idx_s)
                    || th == format!("inc {idx_s}")
                    || th == format!("dec {idx_s}")
            };
            if kills_hl || kills_idx {
                hl_idx = None;
            }
        }
        hi += 1;
    }

    if !changed {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }
    let filtered: Vec<String> = out.into_iter().filter(|l| l != DELETED_LINE).collect();
    (
        LineBuffer::from(LirLine::parse_legacy_lines(&filtered)),
        true,
    )
}

fn is_static_mem_overwritten_in_block(lines: &[String], start_idx: usize, mem: &str) -> bool {
    let mut j = start_idx;
    let mut steps = 0usize;
    while j < lines.len() && steps < 32 {
        let t = lines[j].split(';').next().unwrap_or("").trim();
        if t.is_empty() || lines[j] == DELETED_LINE {
            j += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            return false;
        }
        steps += 1;
        if let Some((lhs, rhs)) = parse_ld_pair(&lines[j]) {
            if rhs == mem {
                return false;
            }
            if lhs == mem {
                return true;
            }
            j += 1;
            continue;
        }
        if t == "ret" || t.starts_with("call ") || t.starts_with("jp ") || t.starts_with("jr ") {
            return false;
        }
        j += 1;
    }
    false
}

pub(super) fn parse_u16_lit(s: &str) -> Option<u16> {
    let raw = s.trim().strip_prefix('#').unwrap_or(s.trim());
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else if raw.chars().all(|c| c.is_ascii_digit()) && !raw.is_empty() {
        raw.parse::<u16>().ok()
    } else {
        None
    }
}

/// Returns `true` if Z80 instruction line `t` reads or writes `h`, `l`, `hl`, or `(hl)`,
/// or is a control-flow / call / label / directive barrier.
fn line_touches_hl_or_barrier(t: &str) -> bool {
    if t.is_empty() || t.starts_with(';') {
        return false;
    }
    if t.ends_with(':') || t.starts_with('.') {
        return true;
    }
    let (mn, rest) = match t.split_once(' ') {
        Some((m, r)) => (m, r.trim()),
        None => (t, ""),
    };
    if matches!(
        mn,
        "jp" | "jr"
            | "djnz"
            | "call"
            | "rst"
            | "ret"
            | "reti"
            | "retn"
            | "ex"
            | "exx"
            | "ldir"
            | "lddr"
            | "ldi"
            | "ldd"
            | "cpir"
            | "cpdr"
            | "cpi"
            | "cpd"
    ) {
        return true;
    }
    // Check if any register token in `rest` is `h`, `l`, or `hl`.
    rest.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| matches!(tok, "h" | "l" | "hl"))
}

/// Shares an `HL` base pointer (`ld hl, base` + `inc hl`/`dec hl`) across consecutive
/// static 8-bit loads/stores within `±2` bytes of each other in an `HL`-free span when
/// strictly smaller in encoded bytes (#342).
pub(super) fn share_hl_static_base(lines: &LineBuffer) -> (LineBuffer, bool) {
    let raw: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    let n = raw.len();
    if n < 3 {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }

    #[derive(Clone)]
    enum AccessKind {
        LoadA,
        StoreA,
        StoreImm(usize, String), // (ld_imm_idx, imm_str)
    }
    #[derive(Clone)]
    struct Access {
        inst_idx: usize,
        sym: String,
        off: u16,
        raw_inner: String,
        kind: AccessKind,
    }

    let mut inserts_before: std::collections::HashMap<usize, Vec<String>> =
        std::collections::HashMap::new();
    let mut replace_line: std::collections::HashMap<usize, String> =
        std::collections::HashMap::new();
    let mut changed = false;

    let mut pos = 0usize;
    while pos < n {
        // Find maximal `HL`-free / barrier-free span `[span_start .. span_end)`.
        while pos < n && line_touches_hl_or_barrier(raw[pos].trim()) {
            pos += 1;
        }
        let span_start = pos;
        while pos < n && !line_touches_hl_or_barrier(raw[pos].trim()) {
            pos += 1;
        }
        let span_end = pos;
        if span_end <= span_start + 1 {
            continue;
        }

        // Collect static 8-bit accesses in `[span_start .. span_end)`.
        let mut accesses: Vec<Access> = Vec::new();
        let mut k = span_start;
        while k < span_end {
            if let Some(("a", addr)) = parse_ld_pair(&raw[k])
                && let Some((sym, off, _)) = parse_static_addr_mem(addr)
            {
                accesses.push(Access {
                    inst_idx: k,
                    sym,
                    off,
                    raw_inner: addr[1..addr.len() - 1].trim().to_string(),
                    kind: AccessKind::LoadA,
                });
                k += 1;
                continue;
            }
            if k + 1 < span_end
                && let Some(("a", imm_s)) = parse_ld_pair(&raw[k])
                && parse_u8_imm(imm_s).is_some()
                && let Some((addr, "a")) = parse_ld_pair(&raw[k + 1])
                && let Some((sym, off, _)) = parse_static_addr_mem(addr)
                && is_reg8_dead_forward(&raw, k + 2, "a")
            {
                accesses.push(Access {
                    inst_idx: k + 1,
                    sym,
                    off,
                    raw_inner: addr[1..addr.len() - 1].trim().to_string(),
                    kind: AccessKind::StoreImm(k, imm_s.to_string()),
                });
                k += 2;
                continue;
            }
            if let Some((addr, "a")) = parse_ld_pair(&raw[k])
                && let Some((sym, off, _)) = parse_static_addr_mem(addr)
            {
                accesses.push(Access {
                    inst_idx: k,
                    sym,
                    off,
                    raw_inner: addr[1..addr.len() - 1].trim().to_string(),
                    kind: AccessKind::StoreA,
                });
            }
            k += 1;
        }

        // Partition accesses into contiguous runs with same `sym` and `|delta| <= 2`.
        let mut r = 0usize;
        while r < accesses.len() {
            let mut end = r + 1;
            while end < accesses.len()
                && accesses[end].sym == accesses[end - 1].sym
                && (i32::from(accesses[end].off) - i32::from(accesses[end - 1].off)).abs() <= 2
            {
                end += 1;
            }
            let run = &accesses[r..end];
            if run.len() >= 2 {
                let mut orig_bytes = 0usize;
                let mut new_bytes = 3usize; // `ld hl, first`
                for (ri, acc) in run.iter().enumerate() {
                    if ri > 0 {
                        new_bytes += (i32::from(acc.off) - i32::from(run[ri - 1].off))
                            .unsigned_abs() as usize;
                    }
                    match &acc.kind {
                        AccessKind::LoadA | AccessKind::StoreA => {
                            orig_bytes += 3;
                            new_bytes += 1;
                        }
                        AccessKind::StoreImm(_, _) => {
                            orig_bytes += 5;
                            new_bytes += 2;
                        }
                    }
                }
                let last_idx = run.last().unwrap().inst_idx;
                if new_bytes < orig_bytes && is_hl_dead_forward(&raw, last_idx + 1) {
                    let first = &run[0];
                    let first_pos = match first.kind {
                        AccessKind::StoreImm(ld_idx, _) => ld_idx,
                        _ => first.inst_idx,
                    };
                    inserts_before
                        .entry(first_pos)
                        .or_default()
                        .push(format!("    ld hl, {}", first.raw_inner));
                    for (ri, acc) in run.iter().enumerate() {
                        if ri > 0 {
                            let delta = i32::from(acc.off) - i32::from(run[ri - 1].off);
                            let step_inst = if delta > 0 {
                                "    inc hl"
                            } else {
                                "    dec hl"
                            };
                            let target_pos = match acc.kind {
                                AccessKind::StoreImm(ld_idx, _) => ld_idx,
                                _ => acc.inst_idx,
                            };
                            for _ in 0..delta.abs() {
                                inserts_before
                                    .entry(target_pos)
                                    .or_default()
                                    .push(step_inst.to_string());
                            }
                        }
                        match &acc.kind {
                            AccessKind::LoadA => {
                                replace_line.insert(acc.inst_idx, "    ld a, (hl)".to_string());
                            }
                            AccessKind::StoreA => {
                                replace_line.insert(acc.inst_idx, "    ld (hl), a".to_string());
                            }
                            AccessKind::StoreImm(ld_idx, imm) => {
                                replace_line.insert(*ld_idx, DELETED_LINE.to_string());
                                replace_line.insert(acc.inst_idx, format!("    ld (hl), {imm}"));
                            }
                        }
                    }
                    changed = true;
                }
            }
            r = end;
        }
    }

    if !changed {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }

    let mut out = Vec::with_capacity(n + 16);
    for (idx, line) in raw.into_iter().enumerate() {
        if let Some(ins) = inserts_before.remove(&idx) {
            out.extend(ins);
        }
        if let Some(rep) = replace_line.remove(&idx) {
            if rep != DELETED_LINE {
                out.push(rep);
            }
        } else {
            out.push(line);
        }
    }
    // Fold newly exposed `ld a, (hl); ld r, a` -> `ld r, (hl)` and
    // `ld a, r; [inc/dec hl]*; ld (hl), a` -> `[inc/dec hl]*; ld (hl), r` when `A` is dead (#557).
    let out_len = out.len();
    let mut j = 0usize;
    while j < out_len {
        if j + 1 < out_len
            && let Some(("a", "(hl)")) = parse_ld_pair(&out[j])
            && let Some((r, "a")) = parse_ld_pair(&out[j + 1])
            && is_gpr8(r)
            && is_reg8_dead_forward(&out, j + 2, "a")
        {
            let r_s = r.to_string();
            out[j] = format!("    ld {r_s}, (hl)");
            out[j + 1] = DELETED_LINE.to_string();
            j += 2;
            continue;
        }
        if let Some(("a", r)) = parse_ld_pair(&out[j])
            && matches!(r, "b" | "c" | "d" | "e")
        {
            let mut k = j + 1;
            while k < out_len
                && (is_trimmed_inst(&out[k], "inc hl") || is_trimmed_inst(&out[k], "dec hl"))
            {
                k += 1;
            }
            if k < out_len
                && parse_ld_pair(&out[k]) == Some(("(hl)", "a"))
                && is_reg8_dead_forward(&out, k + 1, "a")
            {
                let r_s = r.to_string();
                out[j] = DELETED_LINE.to_string();
                out[k] = format!("    ld (hl), {r_s}");
                j = k + 1;
                continue;
            }
        }
        j += 1;
    }
    out.retain(|l| l != DELETED_LINE);
    (LineBuffer::from(LirLine::parse_legacy_lines(&out)), true)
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

    #[test]
    fn issues322_323_325_z80_size_peepholes() {
        let asm = "\
tvram_update:
    ; #322: adjacent 8-bit imm stores -> ld hl, imm16; ld (addr), hl
    ld a, 0x24
    ld (0xFE68), a
    ld a, 0xE8
    ld (0xFE69), a
    ; #323: static 8-bit dec -> ld hl, m; dec (hl) preserving nz branch
    ld a, (__aun_ram + 891)
    dec a
    ld (__aun_ram + 891), a
    jp nz, tvram_update_bb208
    ; #325.1: commutable cp with ALU/branch in successor blocks
    ld a, (__aun_ram + 415)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb88
    ld a, (__aun_ram + 416)
    and 0x01
    jr nz, tvram_update_bb88
    ld a, (__aun_ram + 416)
    and 0x02
    jr z, tvram_update_bb88
    ld d, 0x00
    ; #325.3: ld a, b; ld (hl), a -> ld (hl), b
    ld hl, (__aun_ram + 948)
    ld a, b
    ld (hl), a
    ; #325.4: dec a; or a -> drop or a before jr z
    ld a, (__aun_ram + 892)
    dec a
    or a
    ld b, a
    ld a, 0x01
    jr z, tvram_update_bb88
    ; #325.5: ld d, e; add a, d -> add a, e
    ld d, e
    add a, d
    ld d, 0x00
    ret
tvram_update_bb208:
    ld hl, 0x0000
    ld a, 0x00
    ret
tvram_update_bb88:
    ld hl, 0x0000
    ld d, 0x00
    ld a, 0x00
    ret
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("ld hl, 0xE824") && opt.contains("ld (0xFE68), hl"),
            "issue #322: expected coalesced 16-bit store ld hl, 0xE824; ld (0xFE68), hl:\n{opt}"
        );
        assert!(
            opt.contains("ld hl, __aun_ram + 891") && opt.contains("dec (hl)"),
            "issue #323: expected ld hl, __aun_ram + 891; dec (hl):\n{opt}"
        );
        assert!(
            opt.contains("ld a, (__aun_ram + 415)\n    cp c\n    jr z, tvram_update_bb88")
                || opt.contains(
                    "ld a, (__aun_ram + 415)\n        cp c\n        jr z, tvram_update_bb88"
                ),
            "issue #325.1: expected commutable cp c without ld d, a:\n{opt}"
        );
        assert!(
            opt.contains("bit 0, a") && opt.matches("ld a, (__aun_ram + 416)").count() == 1,
            "issue #325.2: expected bit 0, a eliminating reload of (__aun_ram + 416):\n{opt}"
        );
        assert!(
            opt.contains("ld (hl), b"),
            "issue #325.3: expected ld (hl), b:\n{opt}"
        );
        assert!(
            !opt.lines().any(|l| l.trim() == "or a"),
            "issue #325.4: expected redundant or a after dec a to be dropped:\n{opt}"
        );
        assert!(
            opt.contains("add a, e") && !opt.lines().any(|l| l.trim() == "ld d, e"),
            "issue #325.5: expected ld d, e; add a, d -> add a, e:\n{opt}"
        );
    }

    #[test]
    fn issues340_342_fallthrough_label_commutable_cp_call_dead_hl_and_hl_sharing() {
        let asm = "\
tvram_update:
    ld a, 0x24
    ld (0xFE68), a
    ld a, 0xE8
    ld (0xFE69), a
    ld a, 0x02
    call helper_clobbers_hl
    ld a, (__aun_ram + 415)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb88
tvram_update_bb87:
    ld d, 0x00
    ld a, (0xF055)
    ld b, a
    ld a, (0xF056)
    add a, b
    ld b, a
    ld a, (0xF057)
    add a, b
    ld b, a
    ld a, (0xF058)
    add a, b
    ld hl, 0x0000
    ret
tvram_update_bb88:
    ld d, 0x00
    ld a, 0x00
    ret
helper_clobbers_hl:
    ld hl, 0x1234
    ret
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("ld hl, 0xE824") && opt.contains("ld (0xFE68), hl"),
            "issue #340.2: expected #322 coalescing across local call that overwrites HL:\n{opt}"
        );
        assert!(
            opt.contains("cp c\n    jr z, tvram_update_bb88")
                || opt.contains("cp c\n        jr z, tvram_update_bb88"),
            "issue #340.3: expected commutable cp across fallthrough label tvram_update_bb87:\n{opt}"
        );
        assert!(
            opt.contains("ld hl, 0xF055")
                && opt.contains("ld a, (hl)")
                && opt.contains("inc hl")
                && !opt.contains("ld a, (0xF056)")
                && !opt.contains("ld a, (0xF057)")
                && !opt.contains("ld a, (0xF058)"),
            "issue #342: expected HL base pointer sharing across 0xF055..0xF058:\n{opt}"
        );
    }

    #[test]
    fn issue347_commutable_cp_fires_across_deep_branch_chain() {
        let asm = "\
tvram_update:
    ld a, (__aun_ram + 415)
    ld d, a
    ld a, c
    cp d
    jr z, tvram_update_bb88
tvram_update_bb87:
    sla c
    ld a, 0x01
    ld de, 0x1000
    ret
tvram_update_bb88:
    ld a, (__aun_ram + 392)
    or a
    jr nz, tvram_update_bb90
    jr z, tvram_update_bb91
tvram_update_bb90:
    or a
    jr nz, tvram_update_bb92
tvram_update_bb91:
    or a
    jr nz, tvram_update_bb92
tvram_update_bb92:
    or a
    jr nz, tvram_update_bb93
tvram_update_bb93:
    ld d, 0x00
    ld a, 0x00
    ret
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("cp c\n    jr z, tvram_update_bb88")
                || opt.contains("cp c\n        jr z, tvram_update_bb88"),
            "issue #347: expected commutable cp across deep branch chain + sla:\n{opt}"
        );
    }

    #[test]
    fn issue351_elides_duplicate_hl_const_and_folds_pm1_to_inc_dec() {
        let asm = "\
tvram_force_redraw:
    ld hl, 0x0001
    ld (__aun_ram + 400), hl
    ld hl, 0x0000
    ld (__aun_ram + 402), hl
    ld hl, 0x0000
    ld (__aun_ram + 404), hl
    ld hl, 0x0001
    ld (__aun_ram + 406), hl
    ld hl, 0x0000
    ld (__aun_ram + 408), hl
    ld hl, 0xFFFF
    ld (__aun_ram + 410), hl
    ret
";
        let opt = optimize_asm(asm);
        assert_eq!(
            opt.matches("ld hl, 0x0000").count(),
            0,
            "issue #351: duplicate/adjacent 0x0000 reloads should fold to dec hl / drop:\n{opt}"
        );
        assert!(
            opt.contains("dec hl") && opt.contains("inc hl"),
            "issue #351: expected inc hl and dec hl for ±1 deltas:\n{opt}"
        );
        assert!(
            !opt.contains("ld hl, 0xFFFF"),
            "issue #351: 0x0000 -> 0xFFFF should fold to dec hl:\n{opt}"
        );
    }

    #[test]
    fn issues393_to_397_z80_peepholes() {
        let asm = "\
hud_test:
    ; #393: stack-saved arg folds to ld b, c
    ld a, c
    push af
    ld a, (__aun_ram + 664)
    ld e, a
    ld a, 0x04
    ld c, 0x3E
    ex (sp), hl
    ld b, h
    pop hl
    call tvram_flush ; @uses=a,e,c,b @live=
    ; #394: adjacent arr[c+3] / arr[c+4] -> inc hl
    ld a, c
    add a, 0x03
    ld l, a
    ld h, 0x00
    ld de, __aun_ram + 348
    add hl, de
    ld (hl), 0x5B
    ld a, c
    add a, 0x04
    ld l, a
    ld h, 0x00
    ld de, __aun_ram + 348
    add hl, de
    ld (hl), 0x5D
    ; #395: static-RAM dec before void call -> ld hl, m; dec (hl)
    ld a, (__aun_ram + 814)
    dec a
    ld (__aun_ram + 814), a
    call tvram_flush ; @uses= @live=
    ; #396.2: ld (ram), hl; ld ix, (ram) -> push hl; pop ix (when ram overwritten in block)
    ld hl, 0x1234
    ld (__aun_ram + 694), hl
    ld ix, (__aun_ram + 694)
    ld (__aun_ram + 694), hl
    ; #397.1: dead ld hl, (mem) before ld l, c; ld h, b
    ld hl, (__aun_ram + 648)
    ld l, c
    ld h, b
    ; #397.3: known-zero OR and dead reg move
    ld e, 0x00
    ld d, e
    ld a, h
    or d
    ld h, a
    ld a, c
    and 0xC0
    ld d, a
    or e
    ld e, a
    ret ; @live=h,l,e
";
        let opt = optimize_asm(asm);
        assert!(
            !opt.contains("ex (sp), hl") && opt.contains("ld b, c"),
            "issue #393: expected ld b, c without push/ex/pop:\n{opt}"
        );
        assert!(
            opt.contains("inc hl") && !opt.contains("add a, 0x04"),
            "issue #394: expected inc hl for adjacent arr[c+4]:\n{opt}"
        );
        assert!(
            opt.contains("dec (hl)"),
            "issue #395: expected ld hl, __aun_ram + 814; dec (hl):\n{opt}"
        );
        assert!(
            opt.contains("push hl")
                && opt.contains("pop ix")
                && !opt.contains("ld ix, (__aun_ram + 694)"),
            "issue #396: expected push hl; pop ix:\n{opt}"
        );
        assert!(
            !opt.contains("ld hl, (__aun_ram + 648)"),
            "issue #397.1: expected dead ld hl, (__aun_ram + 648) removed:\n{opt}"
        );
        assert!(
            !opt.contains("or d") && !opt.contains("ld d, a"),
            "issue #397.3: expected known-zero or d and dead ld d, a removed:\n{opt}"
        );
    }

    #[test]
    fn issues401_and_403_ix_store_page_aligned_inc_l_and_push_pop_hl() {
        let asm = "\
hud_draw_relics_row:
    ; #401.3: ld a, b; ld (ix + 1), a -> ld (ix + 1), b
    ld a, b
    ld (ix + 1), a
    ; #403.1: page-aligned 0xF100 array
    ld a, (__aun_ram + 601)
    ld l, a
    ld h, 0xF1
    ld a, (ix + 0)
    ld (hl), a
    ld a, (__aun_ram + 601)
    inc a
    ld l, a
    ld h, 0xF1
    ld a, (ix + 1)
    ld (hl), a
    ld a, (__aun_ram + 601)
    inc a
    inc a
    ld l, a
    ld h, 0xF1
    ld a, (ix + 2)
    ld (hl), a
    ; #403.2: redundant save/restore around bc/d loads
    push hl
    ld bc, 0x0000
    ld d, 0x00
    pop hl
    ret ; @live=h,l
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("ld (ix + 1), b"),
            "issue #401.3: expected ld (ix + 1), b:\n{opt}"
        );
        assert_eq!(
            opt.matches("inc l").count(),
            2,
            "issue #403.1: expected two `inc l` steps for page-aligned array:\n{opt}"
        );
        assert!(
            !opt.contains("push hl") && !opt.contains("pop hl"),
            "issue #403.2: expected useless push hl / pop hl removed:\n{opt}"
        );
    }

    #[test]
    fn issue557_folds_ld_a_hl_to_ld_r_hl_when_a_dead() {
        let asm = "\
s3_draw_ret_x:
    ld a, (__aun_ram + 557)
    ld d, a
    ld a, (__aun_ram + 556)
    ld e, a
    ld a, (__aun_ram + 555)
    ld b, a
    ld a, (__aun_ram + 558)
    call draw ; @uses=a,b,d,e
    ret ; @live=a

keep_live_a:
    ld hl, __aun_ram + 557
    ld a, (hl)
    ld d, a
    add a, d
    ret ; @live=a
";
        let opt = optimize_asm(asm);
        let fn1: String = opt
            .lines()
            .skip_while(|l| l.trim() != "s3_draw_ret_x:")
            .skip(1)
            .take_while(|l| l.trim() != "keep_live_a:")
            .collect::<Vec<_>>()
            .join("\n");
        let fn2: String = opt
            .lines()
            .skip_while(|l| l.trim() != "keep_live_a:")
            .skip(1)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            fn1.contains("ld d, (hl)") && fn1.contains("ld e, (hl)") && fn1.contains("ld b, (hl)"),
            "issue #557: expected direct ld r, (hl) in s3_draw_ret_x:\n{fn1}"
        );
        assert!(
            !fn1.contains("ld a, (hl)"),
            "issue #557: expected no ld a, (hl) bounce in s3_draw_ret_x:\n{fn1}"
        );
        assert!(
            fn2.contains("ld a, (hl)") && fn2.contains("ld d, a"),
            "issue #557: must preserve ld a, (hl); ld d, a when A is live at ret:\n{fn2}"
        );
    }

    #[test]
    fn issue576_folds_ld_r_ix_ld_a_r_when_r_dead() {
        let asm = "\
fold_dead_c:
    ld c, (ix + 4)
    ld a, c
    cp 0xC5
    ret c ; @live=a
    ld a, 0xC5
    ret ; @live=a

fold_dead_d_iy:
    ld d, (iy + 2)
    ld a, d
    add a, 0x01
    ret ; @live=a

keep_live_c:
    ld c, (ix + 4)
    ld a, c
    add a, c
    ret ; @live=a
";
        let opt = optimize_asm(asm);
        let extract = |name: &str, next: Option<&str>| -> String {
            opt.lines()
                .skip_while(|l| l.trim() != name)
                .skip(1)
                .take_while(|l| next.is_none_or(|n| l.trim() != n))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let fn1 = extract("fold_dead_c:", Some("fold_dead_d_iy:"));
        let fn2 = extract("fold_dead_d_iy:", Some("keep_live_c:"));
        let fn3 = extract("keep_live_c:", None);
        assert!(
            fn1.contains("ld a, (ix + 4)") && !fn1.contains("ld c, (ix + 4)"),
            "issue #576: expected direct ld a, (ix + 4):\n{fn1}"
        );
        assert!(
            fn2.contains("ld a, (iy + 2)") && !fn2.contains("ld d, (iy + 2)"),
            "issue #576: expected direct ld a, (iy + 2):\n{fn2}"
        );
        assert!(
            fn3.contains("ld c, (ix + 4)") && fn3.contains("ld a, c"),
            "issue #576: must keep ld c, (ix + 4); ld a, c when C is live:\n{fn3}"
        );
    }
}
