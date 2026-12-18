//! Extended Z80 size peepholes for #459 and #460:
//! - #459.1a: Fold consecutive `add a, c1; add a, c2` -> `add a, (c1+c2)&0xFF`
//! - #459.1b: Eliminate intra-BB loop-counter spills (`ld a, r; inc/dec a; ld (S), a ... ld a, (S); ld r, a`)
//! - #459.2: Eliminate dead `HL -> BC -> HL` round-trips across `ld a, r; or a; jr cc, L`
//! - #459.3: Replace `0xHH00 + r + k2` recomputation with `inc l` / `dec l` when `HL` already holds `0xHH00 + r + k1`
//! - #460.1: `ld a, (ADDR); inc/dec a; ld (ADDR), a` -> `ld hl, ADDR; inc/dec (hl)` with `@live=`-aware liveness
//! - #460.2: Carry-preserving direct low-word store in `u32 += u32` (`push hl; ... ex de, hl; pop hl; ld (LO), hl; ex de, hl; ld (HI), hl`)
//! - #460.3: Hoist `ld hl, ADDR` across test-and-set + adjacent `ld hl, BASE + N±1` -> `inc/dec hl`
//! - #460.4: Eliminate dead `xor a` across flag-neutral stores/loads + `ld d, h; ld e, l; call F` -> `ex de, hl`

use super::buffer::LineBuffer;
use crate::lir::LirLine;
use std::collections::{HashMap, HashSet};

const DELETED: &str = "\x00";

fn mark_deleted(slot: &mut String) {
    slot.clear();
    slot.push_str(DELETED);
}

/// Applies all #459 and #460 Z80 size peepholes to a Z80 `LineBuffer`.
pub(super) fn optimize_z80_size_peepholes_ext2(
    buf: &LineBuffer,
    multi_fn_ram_syms: Option<&HashSet<String>>,
) -> (LineBuffer, bool) {
    let mut lines: Vec<String> = LirLine::into_legacy_lines(buf.iter().cloned().collect());
    let any_changed = optimize_lines(&mut lines, multi_fn_ram_syms);
    if !any_changed {
        return (LineBuffer::from(buf.to_vec()), false);
    }
    (LineBuffer::from(LirLine::parse_legacy_lines(&lines)), true)
}

/// #504: steps `ld hl, BASE + N` to an adjacent address via `inc hl` / `dec hl`. This hides
/// the address from the RAM-slot passes in the fixed-point loop (dead-store elimination and
/// spill promotion see only direct `(ADDR)` / `ld rr, ADDR` references), so it runs once,
/// after that loop has converged.
pub(super) fn fold_adjacent_hl_sym_addrs_final(buf: &LineBuffer) -> LineBuffer {
    let mut lines: Vec<String> = LirLine::into_legacy_lines(buf.iter().cloned().collect());
    if !fold_adjacent_hl_sym_addr(&mut lines) {
        return LineBuffer::from(buf.to_vec());
    }
    LineBuffer::from(LirLine::parse_legacy_lines(&lines))
}

/// #560: coalesces consecutive `pop rr; <middle>; push rr` save/restore boundaries for `BC`/`DE`
/// across back-to-back calls in the same basic block.
///
/// Removing both `pop rr` and `push rr` keeps the previously pushed value of `rr` on top of the
/// stack across `<middle>` without restoring it into `rr` yet. This is sound when:
/// 1. `<middle>` never reads or writes `rr`, never transfers control, never observes `SP` directly,
///    and keeps `SP` balanced (`sp_depth >= 0` throughout and `0` at `push rr`); and
/// 2. Every sub-register of `rr` is dead immediately after `push rr` (overwritten before any read,
///    with `call` instructions checked against their `@uses=` annotation).
pub(super) fn coalesce_pop_push_pairs(buf: &LineBuffer) -> (LineBuffer, bool) {
    use crate::lir::{ControlFlow, LirInst, LirItem, Reg16, RegSet, StackEffect};

    let mut lines: Vec<LirLine> = buf.to_vec();
    let mut any_changed = false;

    for _ in 0..8 {
        let n = lines.len();
        let mut deleted = vec![false; n];
        let mut pass_changed = false;
        let mut i = 0usize;
        while i < n {
            if deleted[i] || lines[i].inline_asm || lines[i].annotations.barrier {
                i += 1;
                continue;
            }
            // Eliminate adjacent no-op `push rr; pop rr` pairs (e.g. `push af; pop af` left behind
            // after dead-store elimination removes an intervening instruction, #597).
            if lines[i].annotations.region.is_none()
                && let LirItem::Inst(LirInst::Push(r_push)) = lines[i].item
            {
                let mut j = i + 1;
                while j < n {
                    if deleted[j] {
                        j += 1;
                        continue;
                    }
                    if lines[j].inline_asm
                        || lines[j].annotations.barrier
                        || lines[j].annotations.region.is_some()
                    {
                        break;
                    }
                    match lines[j].item {
                        LirItem::Comment(_) | LirItem::Blank => {
                            j += 1;
                        }
                        LirItem::Inst(LirInst::Pop(r_pop)) if r_pop == r_push => {
                            deleted[i] = true;
                            deleted[j] = true;
                            pass_changed = true;
                            any_changed = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if deleted[i] {
                    i += 1;
                    continue;
                }
            }
            let reg = match lines[i].item {
                LirItem::Inst(LirInst::Pop(r @ (Reg16::BC | Reg16::DE))) => r,
                _ => {
                    i += 1;
                    continue;
                }
            };
            let reg_bits = RegSet::r16(reg);
            let sp_bits = RegSet::r16(Reg16::SP);

            let mut sp_depth: i32 = 0;
            let mut matched_push: Option<usize> = None;
            for (k, line) in lines.iter().enumerate().skip(i + 1) {
                if deleted[k] {
                    continue;
                }
                if line.inline_asm || line.annotations.barrier || line.annotations.region.is_some()
                {
                    break;
                }
                match &line.item {
                    LirItem::Comment(_) | LirItem::Blank => continue,
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Push(r2) if *r2 == reg) && sp_depth == 0 {
                            matched_push = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown || eff.flow != ControlFlow::Next {
                            break;
                        }
                        if eff.reads.intersects(reg_bits) || eff.writes.intersects(reg_bits) {
                            break;
                        }
                        if matches!(inst, LirInst::ExSpHl | LirInst::ExSpIndex(_)) {
                            break;
                        }
                        match inst {
                            LirInst::Push(_) => {
                                sp_depth += 2;
                            }
                            LirInst::Pop(_) => {
                                if sp_depth < 2 {
                                    break;
                                }
                                sp_depth -= 2;
                            }
                            _ => {
                                if eff.stack != StackEffect::Adjust(0)
                                    || eff.reads.intersects(sp_bits)
                                    || eff.writes.intersects(sp_bits)
                                {
                                    break;
                                }
                            }
                        }
                    }
                    _ => break,
                }
            }

            if let Some(push_idx) = matched_push {
                // Verify every sub-register of `reg` is overwritten before being read after `push_idx`.
                let mut need = reg_bits;
                let mut dead = false;
                for (m, line) in lines.iter().enumerate().skip(push_idx + 1) {
                    if deleted[m] {
                        continue;
                    }
                    if line.inline_asm
                        || line.annotations.barrier
                        || line.annotations.region.is_some()
                    {
                        break;
                    }
                    match &line.item {
                        LirItem::Comment(_) | LirItem::Blank => continue,
                        LirItem::Inst(LirInst::Call { cond: None, .. }) => {
                            let Some(uses) = &line.annotations.uses else {
                                break;
                            };
                            let mut call_reads = RegSet::NONE;
                            for &r8 in uses {
                                call_reads |= RegSet::r8(r8);
                            }
                            if call_reads.intersects(need) {
                                break;
                            }
                        }
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            if eff.unknown || eff.flow != ControlFlow::Next {
                                break;
                            }
                            if eff.reads.intersects(need) {
                                break;
                            }
                            need = need.without(eff.writes);
                            if need == RegSet::NONE {
                                dead = true;
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                if dead {
                    deleted[i] = true;
                    deleted[push_idx] = true;
                    pass_changed = true;
                    i = push_idx + 1;
                    continue;
                }
            }
            i += 1;
        }

        if !pass_changed {
            break;
        }
        any_changed = true;
        lines = lines
            .into_iter()
            .enumerate()
            .filter_map(|(idx, line)| (!deleted[idx]).then_some(line))
            .collect();
    }

    (LineBuffer::from(lines), any_changed)
}

fn optimize_lines(lines: &mut Vec<String>, multi_fn_ram_syms: Option<&HashSet<String>>) -> bool {
    let mut any_changed = false;

    if fold_consecutive_add_a_imm(lines) {
        any_changed = true;
    }
    if fold_loop_counter_spill(lines, multi_fn_ram_syms) {
        any_changed = true;
    }
    if fold_hl_bc_hl_roundtrip(lines) {
        any_changed = true;
    }
    if fold_hl_page_offset_step(lines) {
        any_changed = true;
    }
    if fold_rmw_a_inc_dec_to_hl(lines) {
        any_changed = true;
    }
    if fold_u32_carry_preserving_direct_store(lines) {
        any_changed = true;
    }
    if fold_hoist_hl_test_and_set(lines) {
        any_changed = true;
    }
    if fold_dead_xor_a_and_ex_de_hl_call(lines) {
        any_changed = true;
    }
    if fold_hoist_ptr_inc_across_gap(lines) {
        any_changed = true;
    }
    if fold_two_sided_u8_clamp_in_a(lines) {
        any_changed = true;
    }
    if fold_de_imm_add_hl_ldir_wrappers(lines) {
        any_changed = true;
    }

    any_changed
}

fn fold_de_imm_add_hl_ldir_wrappers(lines: &mut Vec<String>) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(lines.len() + 8);
    let mut i = 0usize;
    let n = lines.len();
    fn ld_pair(line: &str) -> Option<(&str, &str)> {
        let rest = strip_comment(line).strip_prefix("ld ")?;
        let (a, b) = rest.split_once(',')?;
        Some((a.trim(), b.trim()))
    }
    let parse_u16_hex = |s: &str| -> Option<u16> {
        let t = s.trim();
        if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            u16::from_str_radix(h, 16).ok()
        } else {
            t.parse::<u16>().ok()
        }
    };

    while i < n {
        // 1. Page-aligned `0xHH00 + r` via `#599` `ld de, 0xHH00; add hl, de; ex de, hl` (-4 B).
        if let Some(("l", r)) = ld_pair(&lines[i])
            && matches!(r, "a" | "b" | "c" | "d" | "e")
            && let Some(i1) = next_code(lines, i + 1)
            && ld_pair(&lines[i1]) == Some(("h", "0x00"))
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(("de", imm_s)) = ld_pair(&lines[i2])
            && let Some(base_u16) = parse_u16_hex(imm_s)
            && (base_u16 & 0x00FF) == 0
            && let Some(i3) = next_code(lines, i2 + 1)
            && strip_comment(&lines[i3]) == "add hl, de"
            && let Some(i4) = next_code(lines, i3 + 1)
            && strip_comment(&lines[i4]) == "ex de, hl"
        {
            let hi = (base_u16 >> 8) as u8;
            out.push(format!("    ld d, 0x{hi:02X}"));
            out.push(format!("    ld e, {r}"));
            changed = true;
            i = i4 + 1;
            continue;
        }

        // 2. Leaf `ldir` wrapper (`#422.3`) after `#599` puts `BASE` in `DE` directly.
        if let Some((m_pos, "a")) = ld_pair(&lines[i])
            && m_pos.starts_with("(__aun_ram")
            && let Some(i1) = next_code(lines, i + 1)
            && ld_pair(&lines[i1]) == Some(("a", "c"))
            && let Some(i2) = next_code(lines, i1 + 1)
            && strip_comment(&lines[i2]) == "or a"
            && let Some(i3) = next_code(lines, i2 + 1)
            && strip_comment(&lines[i3]) == "ret z"
            && let Some(i4) = next_code(lines, i3 + 1)
        {
            // Match either:
            //  (A) `ex de, hl; ld de, BASE; ld (m_src), hl; ld a, (m_pos); ld l, a; ld h, 0x00; add hl, de; ex de, hl`
            //  (B) `(ld (m_src), de | ex de, hl; ld (m_src), hl); ld a, (m_pos); ld l, a; ld h, 0x00; ld de, BASE; add hl, de; ex de, hl`
            let parsed: Option<(&str, &str, usize)> = if strip_comment(&lines[i4]) == "ex de, hl"
                && let Some(i5) = next_code(lines, i4 + 1)
                && let Some(("de", base_s)) = ld_pair(&lines[i5])
                && !base_s.starts_with('(')
                && let Some(i6) = next_code(lines, i5 + 1)
                && let Some((m_src, "hl")) = ld_pair(&lines[i6])
                && m_src.starts_with("(__aun_ram")
                && let Some(i7) = next_code(lines, i6 + 1)
                && ld_pair(&lines[i7]) == Some(("a", m_pos))
                && let Some(i8) = next_code(lines, i7 + 1)
                && ld_pair(&lines[i8]) == Some(("l", "a"))
                && let Some(i9) = next_code(lines, i8 + 1)
                && ld_pair(&lines[i9]) == Some(("h", "0x00"))
                && let Some(i10) = next_code(lines, i9 + 1)
                && strip_comment(&lines[i10]) == "add hl, de"
                && let Some(i11) = next_code(lines, i10 + 1)
                && strip_comment(&lines[i11]) == "ex de, hl"
            {
                Some((m_src, base_s, i11))
            } else {
                let src_spill = if let Some((m_src, "de")) = ld_pair(&lines[i4])
                    && m_src.starts_with("(__aun_ram")
                {
                    Some((m_src, i4))
                } else if strip_comment(&lines[i4]) == "ex de, hl"
                    && let Some(i5) = next_code(lines, i4 + 1)
                    && let Some((m_src, "hl")) = ld_pair(&lines[i5])
                    && m_src.starts_with("(__aun_ram")
                {
                    Some((m_src, i5))
                } else {
                    None
                };
                if let Some((m_src, isrc)) = src_spill
                    && let Some(i5) = next_code(lines, isrc + 1)
                    && ld_pair(&lines[i5]) == Some(("a", m_pos))
                    && let Some(i6) = next_code(lines, i5 + 1)
                    && ld_pair(&lines[i6]) == Some(("l", "a"))
                    && let Some(i7) = next_code(lines, i6 + 1)
                    && ld_pair(&lines[i7]) == Some(("h", "0x00"))
                    && let Some(i8) = next_code(lines, i7 + 1)
                    && let Some(("de", base_s)) = ld_pair(&lines[i8])
                    && !base_s.starts_with('(')
                    && let Some(i9) = next_code(lines, i8 + 1)
                    && strip_comment(&lines[i9]) == "add hl, de"
                    && let Some(i10) = next_code(lines, i9 + 1)
                    && strip_comment(&lines[i10]) == "ex de, hl"
                {
                    Some((m_src, base_s, i10))
                } else {
                    None
                }
            };
            if let Some((m_src, base_s, i_end)) = parsed
                && let Some(mut nxt) = next_code(lines, i_end + 1)
            {
                if ld_pair(&lines[nxt]) == Some(("a", "c"))
                    && let Some(nn) = next_code(lines, nxt + 1)
                {
                    nxt = nn;
                }
                if ld_pair(&lines[nxt]) == Some(("hl", m_src))
                    && let Some(i_b0) = next_code(lines, nxt + 1)
                    && ld_pair(&lines[i_b0]) == Some(("b", "0x00"))
                    && let Some(i_ldir) = next_code(lines, i_b0 + 1)
                    && strip_comment(&lines[i_ldir]) == "ldir"
                    && let Some(i_ret) = next_code(lines, i_ldir + 1)
                    && strip_comment(&lines[i_ret]) == "ret"
                {
                    out.push("    ld b, 0x00".to_string());
                    out.push("    ld l, a".to_string());
                    out.push("    ld a, c".to_string());
                    out.push("    or a".to_string());
                    out.push("    ret z".to_string());
                    if let Some(u) = parse_u16_hex(base_s)
                        && (u & 0x00FF) == 0
                    {
                        out.push(format!("    ld h, 0x{:02X}", (u >> 8) as u8));
                        out.push("    ex de, hl".to_string());
                    } else {
                        out.push("    ld h, 0x00".to_string());
                        out.push("    push de".to_string());
                        out.push(format!("    ld de, {base_s}"));
                        out.push("    add hl, de".to_string());
                        out.push("    ex de, hl".to_string());
                        out.push("    pop hl".to_string());
                    }
                    out.push("    ldir".to_string());
                    out.push(lines[i_ret].clone());
                    changed = true;
                    i = i_ret + 1;
                    continue;
                }
            }
        }

        out.push(lines[i].clone());
        i += 1;
    }
    if changed {
        *lines = out;
    }
    changed
}

// ---------------------------------------------------------------------------
// Parsing & liveness helpers
// ---------------------------------------------------------------------------

fn strip_comment(line: &str) -> &str {
    line.split(';').next().unwrap_or("").trim()
}

fn live_annotation(line: &str) -> Option<&str> {
    let (_, comment) = line.split_once(';')?;
    let idx = comment.find("@live=")?;
    let rest = &comment[idx + 6..];
    Some(rest.split_whitespace().next().unwrap_or(""))
}

fn uses_annotation(line: &str) -> Option<&str> {
    let (_, comment) = line.split_once(';')?;
    let idx = comment.find("@uses=")?;
    let rest = &comment[idx + 6..];
    Some(rest.split_whitespace().next().unwrap_or(""))
}

fn is_blank_or_comment(line: &str) -> bool {
    strip_comment(line).is_empty()
}

fn is_label(code: &str) -> Option<&str> {
    code.strip_suffix(':')
        .filter(|s| !s.is_empty() && !s.contains(' ') && !s.contains('\t'))
}

fn is_directive(code: &str) -> bool {
    code.starts_with('.') || code.contains(" = ")
}

fn next_code(lines: &[String], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if !is_blank_or_comment(&lines[i]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn parse_u8_imm(s: &str) -> Option<u8> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u8::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u8>().ok()
    }
}

fn parse_i32_imm(s: &str) -> Option<i32> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        i32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<i32>().ok()
    }
}

/// Parses a fixed memory expression `(EXPR)` -> `EXPR` (excluding `(hl)`, `(de)`, `(bc)`, `(sp)`, `(ix...)`, `(iy...)`).
fn parse_direct_mem(op: &str) -> Option<&str> {
    let inner = op.trim().strip_prefix('(')?.strip_suffix(')')?.trim();
    let lower = inner.to_ascii_lowercase();
    if matches!(lower.as_str(), "hl" | "de" | "bc" | "sp" | "c")
        || lower.starts_with("ix")
        || lower.starts_with("iy")
    {
        return None;
    }
    Some(inner)
}

/// Parses `BASE + OFF`, `BASE - OFF`, or `0xNNNN` into `(base_sym, offset)`.
fn parse_sym_offset(expr: &str) -> Option<(String, i32)> {
    let t = expr.trim();
    if let Some(val) = parse_i32_imm(t) {
        return Some((String::new(), val));
    }
    if let Some((base, off_s)) = t.rsplit_once(" + ")
        && let Ok(off) = off_s.trim().parse::<i32>()
    {
        let b = base.trim();
        if !b.is_empty() && !b.contains('(') && !b.contains(')') {
            return Some((b.to_string(), off));
        }
    }
    if let Some((base, off_s)) = t.rsplit_once(" - ")
        && let Ok(off) = off_s.trim().parse::<i32>()
    {
        let b = base.trim();
        if !b.is_empty() && !b.contains('(') && !b.contains(')') {
            return Some((b.to_string(), -off));
        }
    }
    if !t.is_empty()
        && !t.contains(' ')
        && !t.contains('(')
        && !t.contains(')')
        && t.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
    {
        return Some((t.to_string(), 0));
    }
    None
}

fn build_label_map(lines: &[String]) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(lbl) = is_label(strip_comment(line)) {
            map.insert(lbl.to_string(), i);
        }
    }
    map
}

fn is_bb_label_name(lbl: &str) -> bool {
    lbl.contains("_bb") || lbl.contains("_j") || lbl.contains("_L") || lbl.starts_with('.')
}

/// Conservative check: returns `true` if `reg` (one of `"a"`, `"hl"`, `"de"`, `"bc"`, `"flags"`)
/// is definitely dead starting at `start` (respecting `@live=` on `ret`/`call` and following `jr`/`jp`).
fn reg_dead_after(
    lines: &[String],
    label_pos: &HashMap<String, usize>,
    start: usize,
    reg: &str,
) -> bool {
    let mut visited = HashSet::new();
    let mut budget = 40usize;
    reg_dead_dfs(lines, label_pos, start, reg, &mut visited, &mut budget)
}

fn live_set_contains_reg(live: &str, reg: &str) -> bool {
    let regs: Vec<&str> = live.split(',').filter(|s| !s.is_empty()).collect();
    match reg {
        "a" => regs
            .iter()
            .any(|&r| r.eq_ignore_ascii_case("a") || r.eq_ignore_ascii_case("af")),
        "hl" => regs.iter().any(|&r| {
            r.eq_ignore_ascii_case("hl")
                || r.eq_ignore_ascii_case("h")
                || r.eq_ignore_ascii_case("l")
        }),
        "de" => regs.iter().any(|&r| {
            r.eq_ignore_ascii_case("de")
                || r.eq_ignore_ascii_case("d")
                || r.eq_ignore_ascii_case("e")
        }),
        "bc" => regs.iter().any(|&r| {
            r.eq_ignore_ascii_case("bc")
                || r.eq_ignore_ascii_case("b")
                || r.eq_ignore_ascii_case("c")
        }),
        "flags" => regs.iter().any(|&r| {
            r.eq_ignore_ascii_case("f")
                || r.eq_ignore_ascii_case("af")
                || r.eq_ignore_ascii_case("flags")
        }),
        _ => true,
    }
}

fn reg_dead_dfs(
    lines: &[String],
    label_pos: &HashMap<String, usize>,
    mut k: usize,
    reg: &str,
    visited: &mut HashSet<usize>,
    budget: &mut usize,
) -> bool {
    while k < lines.len() {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if !visited.insert(k) {
            return true;
        }
        let raw = &lines[k];
        let code = strip_comment(raw);
        if code.is_empty() {
            k += 1;
            continue;
        }
        if let Some(lbl) = is_label(code) {
            if is_bb_label_name(lbl) {
                k += 1;
                continue;
            }
            return false;
        }
        if is_directive(code) {
            return false;
        }

        // Control transfer with optional `@live=`
        if code == "ret" {
            if let Some(live) = live_annotation(raw) {
                return !live_set_contains_reg(live, reg);
            }
            return reg == "flags";
        }
        if let Some(rest) = code.strip_prefix("ret ") {
            let _ = rest;
            if reg == "flags" {
                return false;
            }
            if let Some(live) = live_annotation(raw)
                && !live_set_contains_reg(live, reg)
            {
                k += 1;
                continue;
            }
            return false;
        }
        if let Some(rest) = code.strip_prefix("call ") {
            if rest.contains(',') {
                if reg == "flags" {
                    return false;
                }
                return false;
            }
            if let Some(uses) = uses_annotation(raw)
                && live_set_contains_reg(uses, reg)
            {
                return false;
            }
            if let Some(live) = live_annotation(raw) {
                return !live_set_contains_reg(live, reg);
            }
            return reg == "flags";
        }
        if let Some(rest) = code
            .strip_prefix("jp ")
            .or_else(|| code.strip_prefix("jr "))
        {
            if let Some((_cc, tgt)) = rest.split_once(',') {
                if reg == "flags" {
                    return false;
                }
                let tgt = tgt.trim();
                let Some(&tp) = label_pos.get(tgt) else {
                    return false;
                };
                return reg_dead_dfs(lines, label_pos, k + 1, reg, visited, budget)
                    && reg_dead_dfs(lines, label_pos, tp + 1, reg, visited, budget);
            } else {
                let tgt = rest.trim();
                if tgt == "(hl)" || tgt == "(ix)" || tgt == "(iy)" {
                    return false;
                }
                if let Some(&tp) = label_pos.get(tgt) {
                    k = tp + 1;
                    continue;
                }
                if let Some(uses) = uses_annotation(raw)
                    && live_set_contains_reg(uses, reg)
                {
                    return false;
                }
                if let Some(live) = live_annotation(raw) {
                    return !live_set_contains_reg(live, reg);
                }
                return false;
            }
        }
        if code.starts_with("djnz ") {
            if reg == "bc" {
                return false;
            }
            let tgt = code.strip_prefix("djnz ").unwrap().trim();
            let Some(&tp) = label_pos.get(tgt) else {
                return false;
            };
            return reg_dead_dfs(lines, label_pos, k + 1, reg, visited, budget)
                && reg_dead_dfs(lines, label_pos, tp + 1, reg, visited, budget);
        }

        // Check if `code` overwrites `reg` without reading it, or reads `reg`.
        let (reads, kills) = inst_reads_kills_reg(code, reg);
        if reads {
            return false;
        }
        if kills {
            return true;
        }
        k += 1;
    }
    false
}

/// Conservative `(reads_reg, kills_reg_without_reading)` for a single Z80 instruction.
fn inst_reads_kills_reg(code: &str, reg: &str) -> (bool, bool) {
    let lower = code.to_ascii_lowercase();
    let (mn, ops_s) = lower
        .split_once(char::is_whitespace)
        .map(|(m, r)| (m, r.trim()))
        .unwrap_or((lower.as_str(), ""));
    let ops: Vec<&str> = if ops_s.is_empty() {
        Vec::new()
    } else {
        ops_s.split(',').map(str::trim).collect()
    };

    if reg == "flags" {
        let reads_f = matches!(
            mn,
            "adc" | "sbc" | "ccf" | "daa" | "rla" | "rra" | "rl" | "rr"
        ) || (mn == "push" && ops.first() == Some(&"af"))
            || (matches!(mn, "jr" | "jp" | "call" | "ret") && ops.len() >= 2)
            || (mn == "ret" && ops.len() == 1);
        if reads_f {
            return (true, false);
        }
        let writes_all_f = matches!(
            mn,
            "add" | "sub" | "and" | "or" | "xor" | "cp" | "rlc" | "rrc" | "sla" | "sra" | "srl"
        ) && !(mn == "add" && ops.first() == Some(&"hl"));
        let writes_all_f = writes_all_f || (mn == "pop" && ops.first() == Some(&"af"));
        return (false, writes_all_f);
    }

    let op_mentions = |op: &str, target: &str| -> bool {
        match target {
            "a" => op == "a" || op == "af",
            "hl" => op == "hl" || op == "h" || op == "l" || op == "(hl)",
            "de" => op == "de" || op == "d" || op == "e" || op == "(de)",
            "bc" => op == "bc" || op == "b" || op == "c" || op == "(bc)",
            _ => true,
        }
    };

    match mn {
        "ld" if ops.len() == 2 => {
            let dst = ops[0];
            let src = ops[1];
            let reads_src = op_mentions(src, reg);
            let reads_dst_mem = dst.starts_with('(') && op_mentions(dst, reg);
            if reads_src || reads_dst_mem {
                return (true, false);
            }
            if dst == reg {
                return (false, true);
            }
            (false, false)
        }
        "xor" if ops.len() == 1 && ops[0] == "a" => {
            if reg == "a" {
                (false, true)
            } else {
                (false, false)
            }
        }
        "pop" if ops.len() == 1 => {
            if ops[0] == reg || (reg == "a" && ops[0] == "af") {
                (false, true)
            } else {
                (false, false)
            }
        }
        "push" if ops.len() == 1 => (op_mentions(ops[0], reg), false),
        "inc" | "dec" if ops.len() == 1 => (op_mentions(ops[0], reg), false),
        "add" | "adc" | "sub" | "sbc" | "and" | "or" | "xor" | "cp" => {
            let reads_a = reg == "a" && (ops.len() == 1 || ops.first() == Some(&"a"));
            let reads_any = ops.iter().any(|o| op_mentions(o, reg));
            (reads_a || reads_any, false)
        }
        "ex" => {
            if ops.len() == 2 && ops[0] == "de" && ops[1] == "hl" {
                (reg == "de" || reg == "hl", false)
            } else {
                (true, false)
            }
        }
        "bit" | "set" | "res" | "rlc" | "rrc" | "rl" | "rr" | "sla" | "sra" | "srl" => {
            (ops.iter().any(|o| op_mentions(o, reg)), false)
        }
        "scf" | "ccf" | "nop" => (false, false),
        "cpl" | "neg" | "daa" | "rla" | "rra" | "rlca" | "rrca" => (reg == "a", false),
        _ => (true, false),
    }
}

fn inst_touches_reg8(code: &str, r: &str) -> bool {
    let pair = match r {
        "b" | "c" => "bc",
        "d" | "e" => "de",
        "h" | "l" => "hl",
        _ => return true,
    };
    let lower = code.to_ascii_lowercase();
    let (mn, ops_s) = lower
        .split_once(char::is_whitespace)
        .map(|(m, rest)| (m, rest.trim()))
        .unwrap_or((lower.as_str(), ""));
    if matches!(
        mn,
        "call" | "jp" | "jr" | "ret" | "djnz" | "ldir" | "lddr" | "exx" | "ex" | "rst"
    ) {
        if mn == "ex" && ops_s == "de, hl" {
            return pair == "de" || pair == "hl";
        }
        return true;
    }
    let ops: Vec<&str> = if ops_s.is_empty() {
        Vec::new()
    } else {
        ops_s.split(',').map(str::trim).collect()
    };
    ops.iter()
        .any(|&op| op == r || op == pair || op == format!("({pair})"))
}

fn inst_writes_hl(code: &str) -> bool {
    let lower = code.to_ascii_lowercase();
    let (mn, ops_s) = lower
        .split_once(char::is_whitespace)
        .map(|(m, rest)| (m, rest.trim()))
        .unwrap_or((lower.as_str(), ""));
    if matches!(
        mn,
        "call" | "jp" | "jr" | "ret" | "djnz" | "ldir" | "lddr" | "exx" | "rst"
    ) {
        return true;
    }
    let ops: Vec<&str> = if ops_s.is_empty() {
        Vec::new()
    } else {
        ops_s.split(',').map(str::trim).collect()
    };
    match mn {
        "ld" if ops.len() == 2 => matches!(ops[0], "hl" | "h" | "l"),
        "inc" | "dec" | "pop" if ops.len() == 1 => matches!(ops[0], "hl" | "h" | "l"),
        "add" | "adc" | "sbc" if ops.len() == 2 => ops[0] == "hl",
        "ex" => ops.contains(&"hl"),
        "set" | "res" | "rlc" | "rrc" | "rl" | "rr" | "sla" | "sra" | "srl" => {
            ops.iter().any(|&o| matches!(o, "h" | "l"))
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Pattern 1 (#459.1a): Consecutive `add a, c1; add a, c2` -> `add a, (c1+c2)&0xFF`
// ---------------------------------------------------------------------------

fn fold_consecutive_add_a_imm(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let code = strip_comment(&lines[i]);
        if let Some(imm1_s) = code.strip_prefix("add a, ")
            && let Some(c1) = parse_u8_imm(imm1_s)
            && let Some(n1) = next_code(lines, i + 1)
            && let Some(imm2_s) = strip_comment(&lines[n1]).strip_prefix("add a, ")
            && let Some(c2) = parse_u8_imm(imm2_s)
            && reg_dead_after(lines, &label_pos, n1 + 1, "flags")
        {
            let sum = c1.wrapping_add(c2);
            if sum == 0 {
                mark_deleted(&mut lines[i]);
                mark_deleted(&mut lines[n1]);
            } else {
                lines[i] = format!("    add a, 0x{sum:02X}");
                mark_deleted(&mut lines[n1]);
            }
            changed = true;
            i = n1 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 2 (#459.1b): Eliminate intra-BB loop-counter spill
//   ld a, r; (inc a | dec a); ld (S), a; ...; ld a, (S); ld r, a
// -> (inc r | dec r); ld a, r; ...; ld a, r
// ---------------------------------------------------------------------------

fn fold_loop_counter_spill(
    lines: &mut Vec<String>,
    multi_fn_ram_syms: Option<&HashSet<String>>,
) -> bool {
    let label_pos = build_label_map(lines);
    // Count how many times each `(__aun_ram + N)` appears across the entire listing.
    let mut ram_refs: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        let code = strip_comment(line);
        if let Some(idx) = code.find("(__aun_ram")
            && let Some(end) = code[idx..].find(')')
        {
            let key = code[idx + 1..idx + end].trim().to_string();
            *ram_refs.entry(key).or_default() += 1;
        }
    }

    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let c0 = strip_comment(&lines[i]);
        let Some(r) = c0
            .strip_prefix("ld a, ")
            .map(str::trim)
            .filter(|r| matches!(*r, "b" | "c" | "d" | "e"))
            .map(str::to_string)
        else {
            i += 1;
            continue;
        };
        let Some(i1) = next_code(lines, i + 1) else {
            break;
        };
        let c1 = strip_comment(&lines[i1]);
        let is_inc = c1 == "inc a";
        let is_dec = c1 == "dec a";
        if !is_inc && !is_dec {
            i += 1;
            continue;
        }
        let Some(i2) = next_code(lines, i1 + 1) else {
            break;
        };
        let c2 = strip_comment(&lines[i2]);
        let Some(slot) = c2
            .strip_prefix("ld ")
            .and_then(|s| s.strip_suffix(", a"))
            .and_then(parse_direct_mem)
            .filter(|m| m.starts_with("__aun_ram"))
            .map(str::to_string)
        else {
            i += 1;
            continue;
        };
        // Only safe if `slot` is referenced exactly twice (this store + the matching reload)
        // and not shared with any other function in the module.
        if ram_refs.get(&slot).copied().unwrap_or(0) != 2
            || multi_fn_ram_syms.is_some_and(|s| s.contains(&slot))
        {
            i += 1;
            continue;
        }

        // Scan forward in the same straight-line block for `ld a, (slot); ld r, a`.
        let mut k = i2 + 1;
        let mut found: Option<(usize, usize)> = None;
        while let Some(cur) = next_code(lines, k) {
            let ck = strip_comment(&lines[cur]);
            if is_label(ck).is_some() || is_directive(ck) {
                break;
            }
            if let Some(m) = ck.strip_prefix("ld a, ").and_then(parse_direct_mem)
                && m == slot
            {
                if let Some(next) = next_code(lines, cur + 1)
                    && strip_comment(&lines[next]) == format!("ld {r}, a")
                {
                    found = Some((cur, next));
                }
                break;
            }
            if inst_touches_reg8(ck, &r) || ck.contains(&slot) {
                break;
            }
            k = cur + 1;
        }

        if let Some((reload_i, mov_r_i)) = found {
            let op = if is_inc { "inc" } else { "dec" };
            lines[i] = format!("    {op} {r}");
            lines[i1] = format!("    ld a, {r}");
            mark_deleted(&mut lines[i2]);
            if reg_dead_after(lines, &label_pos, mov_r_i + 1, "a") {
                mark_deleted(&mut lines[reload_i]);
            } else {
                lines[reload_i] = format!("    ld a, {r}");
            }
            mark_deleted(&mut lines[mov_r_i]);
            changed = true;
            i = mov_r_i + 1;
            continue;
        }
        i += 1;
    }

    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 3 (#459.2): Eliminate dead `HL -> BC -> HL` round-trips
// ---------------------------------------------------------------------------

fn is_hl_to_bc(c0: &str, c1: &str) -> bool {
    (c0 == "ld b, h" && c1 == "ld c, l") || (c0 == "ld c, l" && c1 == "ld b, h")
}

fn is_bc_to_hl(c0: &str, c1: &str) -> bool {
    (c0 == "ld h, b" && c1 == "ld l, c") || (c0 == "ld l, c" && c1 == "ld h, b")
}

fn fold_hl_bc_hl_roundtrip(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    // Count incoming references to every label.
    let mut ref_count: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        let code = strip_comment(line);
        for prefix in ["jr ", "jp ", "djnz ", "call "] {
            if let Some(rest) = code.strip_prefix(prefix) {
                let tgt = rest.rsplit(',').next().unwrap_or("").trim();
                *ref_count.entry(tgt.to_string()).or_default() += 1;
            }
        }
    }

    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let c0 = strip_comment(&lines[i]);
        let Some(i1) = next_code(lines, i + 1) else {
            break;
        };
        if !is_hl_to_bc(c0, strip_comment(&lines[i1])) {
            i += 1;
            continue;
        }
        // Scan 1..=3 instructions that don't touch HL or BC up to a conditional `jr/jp cc, L1`.
        let mut cur = i1 + 1;
        let mut branch_idx = None;
        let mut target_lbl = String::new();
        for _ in 0..4 {
            let Some(ni) = next_code(lines, cur) else {
                break;
            };
            let cn = strip_comment(&lines[ni]);
            if let Some(rest) = cn.strip_prefix("jr ").or_else(|| cn.strip_prefix("jp "))
                && let Some((_, tgt)) = rest.split_once(',')
            {
                branch_idx = Some(ni);
                target_lbl = tgt.trim().to_string();
                break;
            }
            if is_label(cn).is_some()
                || is_directive(cn)
                || inst_touches_reg8(cn, "h")
                || inst_touches_reg8(cn, "l")
                || inst_touches_reg8(cn, "b")
                || inst_touches_reg8(cn, "c")
            {
                break;
            }
            cur = ni + 1;
        }
        let Some(br_i) = branch_idx else {
            i += 1;
            continue;
        };
        // Check fallthrough immediately restores `BC -> HL` and `BC` is dead after.
        let Some(ft0) = next_code(lines, br_i + 1) else {
            i += 1;
            continue;
        };
        let Some(ft1) = next_code(lines, ft0 + 1) else {
            i += 1;
            continue;
        };
        if !is_bc_to_hl(strip_comment(&lines[ft0]), strip_comment(&lines[ft1]))
            || !reg_dead_after(lines, &label_pos, ft1 + 1, "bc")
        {
            i += 1;
            continue;
        }
        // Target label `L1` must have exactly 1 branch ref and no fallthrough from predecessor.
        if ref_count.get(&target_lbl).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let Some(&t_lbl_idx) = label_pos.get(&target_lbl) else {
            i += 1;
            continue;
        };
        // Verify instruction immediately preceding `L1:` is unconditional control transfer.
        let prev_is_barrier = (0..t_lbl_idx)
            .rev()
            .find(|&p| !is_blank_or_comment(&lines[p]))
            .is_some_and(|p| {
                let pc = strip_comment(&lines[p]);
                pc == "ret"
                    || (pc.starts_with("jp ") && !pc.contains(','))
                    || (pc.starts_with("jr ") && !pc.contains(','))
            });
        if !prev_is_barrier {
            i += 1;
            continue;
        }

        // Check `L1:` body: either `ld h,b; ld l,c` directly, OR `ld a,b; or c; jr/jp cc, L4; ld h,b; ld l,c`.
        let Some(t0) = next_code(lines, t_lbl_idx + 1) else {
            i += 1;
            continue;
        };
        let Some(t1) = next_code(lines, t0 + 1) else {
            i += 1;
            continue;
        };
        let ct0 = strip_comment(&lines[t0]);
        let ct1 = strip_comment(&lines[t1]);
        if is_bc_to_hl(ct0, ct1) && reg_dead_after(lines, &label_pos, t1 + 1, "bc") {
            mark_deleted(&mut lines[i]);
            mark_deleted(&mut lines[i1]);
            mark_deleted(&mut lines[ft0]);
            mark_deleted(&mut lines[ft1]);
            mark_deleted(&mut lines[t0]);
            mark_deleted(&mut lines[t1]);
            changed = true;
            i = ft1 + 1;
            continue;
        }
        if ((ct0 == "ld a, b" && ct1 == "or c") || (ct0 == "ld a, c" && ct1 == "or b"))
            && let Some(t2) = next_code(lines, t1 + 1)
            && let Some(rest2) = strip_comment(&lines[t2])
                .strip_prefix("jr ")
                .or_else(|| strip_comment(&lines[t2]).strip_prefix("jp "))
            && let Some((_, l4)) = rest2.split_once(',')
            && let Some(&l4_idx) = label_pos.get(l4.trim())
            && reg_dead_after(lines, &label_pos, l4_idx + 1, "bc")
            && let Some(t3) = next_code(lines, t2 + 1)
            && let Some(t4) = next_code(lines, t3 + 1)
            && is_bc_to_hl(strip_comment(&lines[t3]), strip_comment(&lines[t4]))
            && reg_dead_after(lines, &label_pos, t4 + 1, "bc")
        {
            mark_deleted(&mut lines[i]);
            mark_deleted(&mut lines[i1]);
            mark_deleted(&mut lines[ft0]);
            mark_deleted(&mut lines[ft1]);
            lines[t0] = "    ld a, h".to_string();
            lines[t1] = "    or l".to_string();
            mark_deleted(&mut lines[t3]);
            mark_deleted(&mut lines[t4]);
            changed = true;
            i = ft1 + 1;
            continue;
        }
        i += 1;
    }

    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 4 (#459.3): `0xHH00 + r + k1` -> `0xHH00 + r + k2` via `inc l` / `dec l`
// ---------------------------------------------------------------------------

/// Matches `ld a, <r>; [add a, <imm8>]; ld l, a; ld h, <hi>` starting at `i`.
/// Returns `(last_idx, hi, reg, off)`.
fn match_hl_page_expr(lines: &[String], i: usize) -> Option<(usize, u8, &'static str, u8)> {
    let c0 = strip_comment(&lines[i]);
    let reg = match c0.strip_prefix("ld a, ").map(str::trim)? {
        "b" => "b",
        "c" => "c",
        "d" => "d",
        "e" => "e",
        _ => return None,
    };
    let i1 = next_code(lines, i + 1)?;
    let c1 = strip_comment(&lines[i1]);
    let (off, l_idx) = if let Some(imm_s) = c1.strip_prefix("add a, ") {
        let off = parse_u8_imm(imm_s)?;
        (off, next_code(lines, i1 + 1)?)
    } else if c1 == "inc a" {
        (1, next_code(lines, i1 + 1)?)
    } else if c1 == "dec a" {
        (0xFF, next_code(lines, i1 + 1)?)
    } else {
        (0, i1)
    };
    if strip_comment(&lines[l_idx]) != "ld l, a" {
        return None;
    }
    let h_idx = next_code(lines, l_idx + 1)?;
    let hi = parse_u8_imm(strip_comment(&lines[h_idx]).strip_prefix("ld h, ")?)?;
    Some((h_idx, hi, reg, off))
}

fn fold_hl_page_offset_step(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut hl_state: Option<(u8, &'static str, u8)> = None;
    let mut i = 0;

    while i < lines.len() {
        let code = strip_comment(&lines[i]);
        if code.is_empty() {
            i += 1;
            continue;
        }
        if is_label(code).is_some() || is_directive(code) {
            hl_state = None;
            i += 1;
            continue;
        }

        if let Some((last_idx, hi, reg, off)) = match_hl_page_expr(lines, i) {
            if let Some((cur_hi, cur_reg, cur_off)) = hl_state
                && cur_hi == hi
                && cur_reg == reg
                && reg_dead_after(lines, &label_pos, last_idx + 1, "a")
                && reg_dead_after(lines, &label_pos, last_idx + 1, "flags")
            {
                let delta = off.wrapping_sub(cur_off) as i8;
                if (-2..=2).contains(&delta) {
                    for line in lines.iter_mut().take(last_idx + 1).skip(i) {
                        mark_deleted(line);
                    }
                    match delta {
                        1 => lines[i] = "    inc l".to_string(),
                        -1 => lines[i] = "    dec l".to_string(),
                        2 => {
                            lines[i] = "    inc l".to_string();
                            lines[i + 1] = "    inc l".to_string();
                        }
                        -2 => {
                            lines[i] = "    dec l".to_string();
                            lines[i + 1] = "    dec l".to_string();
                        }
                        _ => {}
                    }
                    hl_state = Some((hi, reg, off));
                    changed = true;
                    i = last_idx + 1;
                    continue;
                }
            }
            hl_state = Some((hi, reg, off));
            i = last_idx + 1;
            continue;
        }

        if let Some((hi, reg, off)) = hl_state {
            if code == "inc l" {
                hl_state = Some((hi, reg, off.wrapping_add(1)));
            } else if code == "dec l" {
                hl_state = Some((hi, reg, off.wrapping_sub(1)));
            } else if inst_writes_hl(code) || inst_touches_reg8(code, reg) {
                // Note: reading `reg` doesn't invalidate `reg`, only writing it does;
                // `inst_touches_reg8` is conservative and safe.
                let is_pure_read_of_reg = code.starts_with("ld (hl), ")
                    || code.starts_with("cp ")
                    || code.starts_with("or ")
                    || code.starts_with("and ")
                    || code.starts_with("xor ");
                if inst_writes_hl(code) || !is_pure_read_of_reg {
                    hl_state = None;
                }
            }
        }
        i += 1;
    }

    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 5 (#460.1): `ld a, (ADDR); inc/dec a; ld (ADDR), a` -> `ld hl, ADDR; inc/dec (hl)`
// ---------------------------------------------------------------------------

fn fold_rmw_a_inc_dec_to_hl(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let c0 = strip_comment(&lines[i]);
        if let Some(addr) = c0
            .strip_prefix("ld a, ")
            .and_then(parse_direct_mem)
            .map(str::to_string)
            && let Some(i1) = next_code(lines, i + 1)
            && let c1 = strip_comment(&lines[i1])
            && (c1 == "inc a" || c1 == "dec a")
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(addr2) = strip_comment(&lines[i2])
                .strip_prefix("ld ")
                .and_then(|s| s.strip_suffix(", a"))
                .and_then(parse_direct_mem)
            && addr2 == addr
            && reg_dead_after(lines, &label_pos, i2 + 1, "a")
            && reg_dead_after(lines, &label_pos, i2 + 1, "hl")
        {
            let op = if c1 == "inc a" { "inc" } else { "dec" };
            lines[i] = format!("    ld hl, {addr}");
            lines[i1] = format!("    {op} (hl)");
            mark_deleted(&mut lines[i2]);
            changed = true;
            i = i2 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 6 (#460.2): Carry-preserving direct low-word store in `u32 += u32`
// ---------------------------------------------------------------------------

fn fold_u32_carry_preserving_direct_store(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let c0 = strip_comment(&lines[i]);
        if (c0 == "add hl, de" || c0 == "add hl, bc")
            && let Some(i1) = next_code(lines, i + 1)
            && strip_comment(&lines[i1]) == "push hl"
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(hl_src) = strip_comment(&lines[i2]).strip_prefix("ld hl, ")
            && let Some(i3) = next_code(lines, i2 + 1)
            && let Some(de_src) = strip_comment(&lines[i3]).strip_prefix("ld de, ")
            && let Some(i4) = next_code(lines, i3 + 1)
            && strip_comment(&lines[i4]) == "adc hl, de"
            && let Some(i5) = next_code(lines, i4 + 1)
            && strip_comment(&lines[i5]) == "ex de, hl"
            && let Some(i6) = next_code(lines, i5 + 1)
            && strip_comment(&lines[i6]) == "pop hl"
            && let Some(i7) = next_code(lines, i6 + 1)
            && let Some(dst_lo) = strip_comment(&lines[i7])
                .strip_prefix("ld ")
                .and_then(|s| s.strip_suffix(", hl"))
                .and_then(parse_direct_mem)
                .map(str::to_string)
            && let Some(i8) = next_code(lines, i7 + 1)
            && strip_comment(&lines[i8]) == "ex de, hl"
            && let Some(i9) = next_code(lines, i8 + 1)
            && let Some(dst_hi) = strip_comment(&lines[i9])
                .strip_prefix("ld ")
                .and_then(|s| s.strip_suffix(", hl"))
                .and_then(parse_direct_mem)
                .map(str::to_string)
            && parse_direct_mem(hl_src) != Some(dst_lo.as_str())
            && parse_direct_mem(de_src) != Some(dst_lo.as_str())
            && reg_dead_after(lines, &label_pos, i9 + 1, "de")
        {
            // `ld (dst_lo), hl` preserves the Carry flag on Z80!
            lines[i1] = format!("    ld ({dst_lo}), hl");
            lines[i5] = format!("    ld ({dst_hi}), hl");
            mark_deleted(&mut lines[i6]);
            mark_deleted(&mut lines[i7]);
            mark_deleted(&mut lines[i8]);
            mark_deleted(&mut lines[i9]);
            changed = true;
            i = i9 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 7a (#460.3): Hoist `ld hl, ADDR` across test-and-set
//   ld a, (ADDR); <alu_a_no_hl>; jr/jp cc, L; ld hl, ADDR; ld a, (hl)
// -> ld hl, ADDR; ld a, (hl); <alu_a_no_hl>; jr/jp cc, L; ld a, (hl)
// ---------------------------------------------------------------------------

fn fold_hoist_hl_test_and_set(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let c0 = strip_comment(&lines[i]);
        if let Some(addr) = c0
            .strip_prefix("ld a, ")
            .and_then(parse_direct_mem)
            .map(str::to_string)
            && let Some(i1) = next_code(lines, i + 1)
            && let c1 = strip_comment(&lines[i1])
            && (c1.starts_with("and ")
                || c1.starts_with("or ")
                || c1.starts_with("xor ")
                || c1.starts_with("cp ")
                || c1 == "or a")
            && !c1.contains("(hl)")
            && !inst_writes_hl(c1)
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(rest2) = strip_comment(&lines[i2])
                .strip_prefix("jr ")
                .or_else(|| strip_comment(&lines[i2]).strip_prefix("jp "))
            && let Some((_, tgt)) = rest2.split_once(',')
            && let Some(&tgt_idx) = label_pos.get(tgt.trim())
            && reg_dead_after(lines, &label_pos, tgt_idx + 1, "hl")
            && let Some(i3) = next_code(lines, i2 + 1)
            && strip_comment(&lines[i3]) == format!("ld hl, {addr}")
            && let Some(i4) = next_code(lines, i3 + 1)
            && strip_comment(&lines[i4]) == "ld a, (hl)"
        {
            lines[i] = format!("    ld hl, {addr}\n    ld a, (hl)");
            mark_deleted(&mut lines[i3]);
            changed = true;
            i = i4 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        let expanded: Vec<String> = lines
            .iter()
            .filter(|l| l.as_str() != DELETED)
            .flat_map(|l| l.split('\n').map(String::from))
            .collect();
        *lines = expanded;
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 7b (#460.3): Adjacent `ld hl, BASE + N1` -> `ld hl, BASE + N2` via `inc/dec hl`
// ---------------------------------------------------------------------------

fn fold_adjacent_hl_sym_addr(lines: &mut Vec<String>) -> bool {
    let mut changed = false;
    let mut hl_addr: Option<(String, i32)> = None;
    let mut i = 0;

    while i < lines.len() {
        let code = strip_comment(&lines[i]);
        if code.is_empty() {
            i += 1;
            continue;
        }
        if is_label(code).is_some() || is_directive(code) {
            hl_addr = None;
            i += 1;
            continue;
        }
        if let Some(expr) = code.strip_prefix("ld hl, ")
            && !expr.starts_with('(')
            && let Some((base, off)) = parse_sym_offset(expr)
        {
            if let Some((ref cur_base, cur_off)) = hl_addr
                && cur_base == &base
            {
                let delta = off - cur_off;
                if (-2..=2).contains(&delta) {
                    match delta {
                        0 => mark_deleted(&mut lines[i]),
                        1 => lines[i] = "    inc hl".to_string(),
                        -1 => lines[i] = "    dec hl".to_string(),
                        2 => lines[i] = "    inc hl\n    inc hl".to_string(),
                        -2 => lines[i] = "    dec hl\n    dec hl".to_string(),
                        _ => {}
                    }
                    hl_addr = Some((base, off));
                    changed = true;
                    i += 1;
                    continue;
                }
            }
            hl_addr = Some((base, off));
            i += 1;
            continue;
        }
        if code == "inc hl" {
            if let Some((_, ref mut off)) = hl_addr {
                *off += 1;
            }
        } else if code == "dec hl" {
            if let Some((_, ref mut off)) = hl_addr {
                *off -= 1;
            }
        } else if (code.starts_with("jr ") || code.starts_with("jp ")) && code.contains(',') {
            // Conditional branch does not modify HL on the fallthrough path.
        } else if code.starts_with("djnz ") {
            // `djnz` only modifies B, preserving HL on the fallthrough path.
        } else if inst_writes_hl(code) {
            hl_addr = None;
        }
        i += 1;
    }

    if changed {
        let expanded: Vec<String> = lines
            .iter()
            .filter(|l| l.as_str() != DELETED)
            .flat_map(|l| l.split('\n').map(String::from))
            .collect();
        *lines = expanded;
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 8 (#460.4): Dead `xor a` + `ld d, h; ld e, l; call F` -> `ex de, hl`
// ---------------------------------------------------------------------------

fn fold_dead_xor_a_and_ex_de_hl_call(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut i = 0;

    while i < lines.len() {
        let code = strip_comment(&lines[i]);

        // 8a: Dead `xor a` when both `A` and `flags` are dead immediately after it.
        if code == "xor a"
            && reg_dead_after(lines, &label_pos, i + 1, "a")
            && reg_dead_after(lines, &label_pos, i + 1, "flags")
        {
            mark_deleted(&mut lines[i]);
            changed = true;
            i += 1;
            continue;
        }

        // 8b: `ld d, h; ld e, l` (or `ld e, l; ld d, h`) -> `ex de, hl` when `HL` is dead after.
        if let Some(i1) = next_code(lines, i + 1) {
            let c1 = strip_comment(&lines[i1]);
            let is_hl_to_de =
                (code == "ld d, h" && c1 == "ld e, l") || (code == "ld e, l" && c1 == "ld d, h");
            if is_hl_to_de && reg_dead_after(lines, &label_pos, i1 + 1, "hl") {
                lines[i] = "    ex de, hl".to_string();
                mark_deleted(&mut lines[i1]);
                changed = true;
                i = i1 + 1;
                continue;
            }
        }
        i += 1;
    }

    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 9 (#473.5): Hoist `inc hl; ld (MEM), hl` right after `ld hl, (MEM); ld a, (hl)`
// when `HL` and `MEM` are unused in the intervening gap (`-3 B`), and fold
// `ld a, IMM; ld (ADDR), a; ...; ld a, IMM; ld (ADDR+1), a` -> `ld hl, ADDR; ld (hl), IMM; ...; inc hl; ld (hl), IMM`
// ---------------------------------------------------------------------------

fn fold_hoist_ptr_inc_across_gap(lines: &mut Vec<String>) -> bool {
    let label_pos = build_label_map(lines);
    let mut changed = false;
    let mut i = 0usize;

    while i < lines.len() {
        let c0 = strip_comment(&lines[i]);
        if let Some(mem) = c0
            .strip_prefix("ld hl, ")
            .and_then(parse_direct_mem)
            .map(str::to_string)
            && let Some(i1) = next_code(lines, i + 1)
            && strip_comment(&lines[i1]) == "ld a, (hl)"
        {
            // Scan forward up to 8 instructions that don't touch HL or `mem` for `ld hl, (mem); inc hl; ld (mem), hl`.
            let mut k = i1 + 1;
            let mut steps = 0usize;
            let mut found = None;
            while steps < 8
                && let Some(cur) = next_code(lines, k)
            {
                let ck = strip_comment(&lines[cur]);
                if is_label(ck).is_some() || is_directive(ck) {
                    break;
                }
                if ck == format!("ld hl, ({mem})")
                    && let Some(c_inc) = next_code(lines, cur + 1)
                    && strip_comment(&lines[c_inc]) == "inc hl"
                    && let Some(c_st) = next_code(lines, c_inc + 1)
                    && strip_comment(&lines[c_st]) == format!("ld ({mem}), hl")
                {
                    found = Some((cur, c_inc, c_st));
                    break;
                }
                if inst_writes_hl(ck)
                    || inst_reads_kills_reg(ck, "hl").0
                    || ck.contains(&mem)
                    || ck.starts_with("call ")
                    || ck.starts_with("jp ")
                    || ck.starts_with("jr ")
                    || ck.starts_with("ret")
                {
                    break;
                }
                k = cur + 1;
                steps += 1;
            }
            if let Some((cur, c_inc, c_st)) = found
                && reg_dead_after(lines, &label_pos, c_st + 1, "hl")
            {
                lines[i1] = format!("    ld a, (hl)\n    inc hl\n    ld ({mem}), hl");
                mark_deleted(&mut lines[cur]);
                mark_deleted(&mut lines[c_inc]);
                mark_deleted(&mut lines[c_st]);
                changed = true;
                let expanded: Vec<String> = lines
                    .iter()
                    .filter(|l| l.as_str() != DELETED)
                    .flat_map(|l| l.split('\n').map(String::from))
                    .collect();
                *lines = expanded;
                i += 3;
                continue;
            }
        }
        i += 1;
    }

    changed
}

/// #571: Folds a 20-byte scratch-register two-sided `u8` clamp (`x as| u8 in LO..=HI`):
/// ```z80
///     ld r, a
///     cp LO
///     jr c, L_lo
///     cp HI+1
///     jr c, L_done
///     ld r, HI
///     jr L_done
/// L_lo:
///     ld r, LO
/// L_done:
///     ld a, r      ; r dead afterward (or `ld dst, r` when dst != r)
/// ```
/// (and the symmetric upper-first order) into a compact 12-byte `A`-register clamp:
/// ```z80
///     cp LO
///     jr nc, L_lo
///     ld a, LO
/// L_lo:
///     cp HI+1
///     jr c, L_done
///     ld a, HI
/// L_done:
/// ```
fn fold_two_sided_u8_clamp_in_a(lines: &mut Vec<String>) -> bool {
    // Count explicit jump references to every label so we only rewrite clamps whose
    // internal labels `L_lo` and `L_done` have no external predecessors.
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        let t = strip_comment(line);
        if let Some((_, tgt)) = t.split_once(',') {
            if t.starts_with("jr ") || t.starts_with("jp ") {
                *ref_counts.entry(tgt.trim().to_string()).or_insert(0) += 1;
            }
        } else if let Some(rest) = t
            .strip_prefix("jr ")
            .or_else(|| t.strip_prefix("jp "))
            .or_else(|| t.strip_prefix("djnz "))
        {
            *ref_counts.entry(rest.trim().to_string()).or_insert(0) += 1;
        }
    }

    let parse_cp_imm = |t: &str| -> Option<u8> { parse_u8_imm(t.strip_prefix("cp ")?.trim()) };
    let parse_ld_r_imm = |t: &str, r: &str| -> Option<u8> {
        let rest = t.strip_prefix("ld ")?;
        let (dst, src) = rest.split_once(',')?;
        if dst.trim() != r {
            return None;
        }
        parse_u8_imm(src.trim())
    };
    fn parse_cond_jr_jp(t: &str) -> Option<(&str, &str)> {
        let rest = t.strip_prefix("jr ").or_else(|| t.strip_prefix("jp "))?;
        let (cc, tgt) = rest.split_once(',')?;
        Some((cc.trim(), tgt.trim()))
    }
    fn parse_uncond_jr_jp(t: &str) -> Option<&str> {
        let rest = t.strip_prefix("jr ").or_else(|| t.strip_prefix("jp "))?;
        if rest.contains(',') {
            return None;
        }
        Some(rest.trim())
    }
    fn parse_lbl(t: &str) -> Option<&str> {
        if t.ends_with(':') && !t.ends_with("::") && !t.contains(' ') {
            Some(&t[..t.len() - 1])
        } else {
            None
        }
    }

    let next_code_idx = |lines: &[String], mut k: usize| -> Option<usize> {
        while k < lines.len() {
            if lines[k] != DELETED && !strip_comment(&lines[k]).is_empty() {
                return Some(k);
            }
            k += 1;
        }
        None
    };

    let n = lines.len();
    let mut changed = false;
    let mut i = 0usize;
    while i < n {
        if lines[i] == DELETED {
            i += 1;
            continue;
        }
        let t0 = strip_comment(&lines[i]);

        // Form 2 (#580.2): Direct-store two-sided clamp duplicating `ld <dst>, a`:
        //   cp LO; jr c, L_lo; cp HI+1; jr c, L_st; ld a, HI; L_st: ld <dst>, a; jr L_done;
        //   L_lo: ld a, LO; ld <dst>, a; L_done:
        // (and symmetric upper-first order) -> compact single-store A-register clamp.
        if let Some(c1) = parse_cp_imm(t0) {
            let mut idxs = [0usize; 12];
            idxs[0] = i;
            let mut ok_seq = true;
            for slot in 1..12 {
                if let Some(nk) = next_code_idx(lines, idxs[slot - 1] + 1) {
                    idxs[slot] = nk;
                } else {
                    ok_seq = false;
                    break;
                }
            }
            if ok_seq {
                fn parse_store_a(t: &str) -> Option<&str> {
                    let rest = t.strip_prefix("ld ")?;
                    let (dst, src) = rest.split_once(',')?;
                    let dst = dst.trim();
                    (src.trim() == "a" && dst != "a").then_some(dst)
                }
                if let Some((cc1, l_mid)) = parse_cond_jr_jp(strip_comment(&lines[idxs[1]]))
                    && let Some(c2) = parse_cp_imm(strip_comment(&lines[idxs[2]]))
                    && let Some((cc2, l_st)) = parse_cond_jr_jp(strip_comment(&lines[idxs[3]]))
                    && let Some(v_fall) = parse_ld_r_imm(strip_comment(&lines[idxs[4]]), "a")
                    && let Some(lbl5) = parse_lbl(strip_comment(&lines[idxs[5]]))
                    && let Some(dst6) = parse_store_a(strip_comment(&lines[idxs[6]]))
                    && let Some(l_jmp) = parse_uncond_jr_jp(strip_comment(&lines[idxs[7]]))
                    && let Some(lbl8) = parse_lbl(strip_comment(&lines[idxs[8]]))
                    && let Some(v_mid) = parse_ld_r_imm(strip_comment(&lines[idxs[9]]), "a")
                    && let Some(dst10) = parse_store_a(strip_comment(&lines[idxs[10]]))
                    && let Some(lbl11) = parse_lbl(strip_comment(&lines[idxs[11]]))
                    && lbl5 == l_st
                    && lbl8 == l_mid
                    && lbl11 == l_jmp
                    && dst6 == dst10
                    && l_mid != l_st
                    && l_mid != l_jmp
                    && l_st != l_jmp
                    && ref_counts.get(l_mid).copied().unwrap_or(0) == 1
                    && ref_counts.get(l_st).copied().unwrap_or(0) == 1
                {
                    let bounds = if cc1 == "c"
                        && cc2 == "c"
                        && v_mid == c1
                        && c1 > 0
                        && v_fall < 255
                        && c2 == v_fall + 1
                        && c1 <= v_fall
                    {
                        Some((c1, v_fall))
                    } else if cc1 == "nc"
                        && cc2 == "nc"
                        && v_fall == c2
                        && c2 > 0
                        && v_mid < 255
                        && c1 == v_mid + 1
                        && c2 <= v_mid
                    {
                        Some((c2, v_mid))
                    } else {
                        None
                    };
                    if let Some((lo, hi)) = bounds {
                        let hi_plus_1 = hi + 1;
                        let l_mid_s = l_mid.to_string();
                        let l_st_s = l_st.to_string();
                        let dst_s = dst6.to_string();
                        lines[idxs[0]] = format!("    cp 0x{lo:02X}");
                        lines[idxs[1]] = format!("    jr nc, {l_mid_s}");
                        lines[idxs[2]] = format!("    ld a, 0x{lo:02X}");
                        lines[idxs[3]] = format!("{l_mid_s}:");
                        lines[idxs[4]] = format!("    cp 0x{hi_plus_1:02X}");
                        lines[idxs[5]] = format!("    jr c, {l_st_s}");
                        lines[idxs[6]] = format!("    ld a, 0x{hi:02X}");
                        lines[idxs[7]] = format!("{l_st_s}:");
                        lines[idxs[8]] = format!("    ld {dst_s}, a");
                        mark_deleted(&mut lines[idxs[9]]);
                        mark_deleted(&mut lines[idxs[10]]);
                        changed = true;
                        i = idxs[11] + 1;
                        continue;
                    }
                }
            }
            i += 1;
            continue;
        }

        // Form 1 (#571, #580.1): Scratch-register two-sided clamp entered via either
        // `ld r, a` (input already in A) or `ld a, r` (input already in r).
        let Some(rest0) = t0.strip_prefix("ld ") else {
            i += 1;
            continue;
        };
        let Some((lhs0_raw, rhs0_raw)) = rest0.split_once(',') else {
            i += 1;
            continue;
        };
        let lhs0 = lhs0_raw.trim();
        let rhs0 = rhs0_raw.trim();
        let (r, entry_from_reg) =
            if rhs0 == "a" && matches!(lhs0, "b" | "c" | "d" | "e" | "h" | "l") {
                (lhs0, false)
            } else if lhs0 == "a" && matches!(rhs0, "b" | "c" | "d" | "e" | "h" | "l") {
                (rhs0, true)
            } else {
                i += 1;
                continue;
            };
        let mut idxs = [0usize; 11];
        idxs[0] = i;
        let mut ok_seq = true;
        for slot in 1..11 {
            if let Some(nk) = next_code_idx(lines, idxs[slot - 1] + 1) {
                idxs[slot] = nk;
            } else {
                ok_seq = false;
                break;
            }
        }
        if !ok_seq {
            break;
        }
        let t1 = strip_comment(&lines[idxs[1]]);
        let t2 = strip_comment(&lines[idxs[2]]);
        let t3 = strip_comment(&lines[idxs[3]]);
        let t4 = strip_comment(&lines[idxs[4]]);
        let t5 = strip_comment(&lines[idxs[5]]);
        let t6 = strip_comment(&lines[idxs[6]]);
        let t7 = strip_comment(&lines[idxs[7]]);
        let t8 = strip_comment(&lines[idxs[8]]);
        let t9 = strip_comment(&lines[idxs[9]]);

        let Some(c1) = parse_cp_imm(t1) else {
            i += 1;
            continue;
        };
        let Some((cc1, l_mid)) = parse_cond_jr_jp(t2) else {
            i += 1;
            continue;
        };
        let Some(c2) = parse_cp_imm(t3) else {
            i += 1;
            continue;
        };
        let Some((cc2, l_done)) = parse_cond_jr_jp(t4) else {
            i += 1;
            continue;
        };
        let Some(v_fall) = parse_ld_r_imm(t5, r) else {
            i += 1;
            continue;
        };
        let Some(l_jump) = parse_uncond_jr_jp(t6) else {
            i += 1;
            continue;
        };
        let Some(lbl7) = parse_lbl(t7) else {
            i += 1;
            continue;
        };
        let Some(v_mid) = parse_ld_r_imm(t8, r) else {
            i += 1;
            continue;
        };
        let Some(lbl9) = parse_lbl(t9) else {
            i += 1;
            continue;
        };
        if l_jump != l_done
            || lbl7 != l_mid
            || lbl9 != l_done
            || l_mid == l_done
            || ref_counts.get(l_mid).copied().unwrap_or(0) != 1
            || ref_counts.get(l_done).copied().unwrap_or(0) != 2
        {
            i += 1;
            continue;
        }

        // Order A: `cp LO; jr c, L_lo; cp HI+1; jr c, L_done; ld r, HI; jr L_done; L_lo: ld r, LO`
        // Order B: `cp HI+1; jr nc, L_hi; cp LO; jr nc, L_done; ld r, LO; jr L_done; L_hi: ld r, HI`
        let bounds = if cc1 == "c"
            && cc2 == "c"
            && v_mid == c1
            && c1 > 0
            && v_fall < 255
            && c2 == v_fall + 1
            && c1 <= v_fall
        {
            Some((c1, v_fall))
        } else if cc1 == "nc"
            && cc2 == "nc"
            && v_fall == c2
            && c2 > 0
            && v_mid < 255
            && c1 == v_mid + 1
            && c2 <= v_mid
        {
            Some((c2, v_mid))
        } else {
            None
        };
        let Some((lo, hi)) = bounds else {
            i += 1;
            continue;
        };

        // Check `idxs[10]`: `ld a, r` (or `ld dst, r` for another 8-bit reg when `r` is dead).
        let t10 = strip_comment(&lines[idxs[10]]);
        let Some(rest10) = t10.strip_prefix("ld ") else {
            i += 1;
            continue;
        };
        let Some((dst10_raw, src10_raw)) = rest10.split_once(',') else {
            i += 1;
            continue;
        };
        let dst10 = dst10_raw.trim();
        if src10_raw.trim() != r || !matches!(dst10, "a" | "b" | "c" | "d" | "e" | "h" | "l") {
            i += 1;
            continue;
        }
        if !super::size_peep::is_reg8_dead_forward(lines, idxs[10] + 1, r) {
            i += 1;
            continue;
        }

        let hi_plus_1 = hi + 1;
        let l_mid_s = l_mid.to_string();
        let l_done_s = l_done.to_string();
        let dst10_s = dst10.to_string();

        let base = usize::from(entry_from_reg);
        lines[idxs[base]] = format!("    cp 0x{lo:02X}");
        lines[idxs[base + 1]] = format!("    jr nc, {l_mid_s}");
        lines[idxs[base + 2]] = format!("    ld a, 0x{lo:02X}");
        lines[idxs[base + 3]] = format!("{l_mid_s}:");
        lines[idxs[base + 4]] = format!("    cp 0x{hi_plus_1:02X}");
        lines[idxs[base + 5]] = format!("    jr c, {l_done_s}");
        lines[idxs[base + 6]] = format!("    ld a, 0x{hi:02X}");
        lines[idxs[base + 7]] = format!("{l_done_s}:");
        for del_slot in (base + 8)..10 {
            mark_deleted(&mut lines[idxs[del_slot]]);
        }
        if dst10_s == "a" {
            mark_deleted(&mut lines[idxs[10]]);
        } else {
            lines[idxs[10]] = format!("    ld {dst10_s}, a");
        }
        changed = true;
        i = idxs[10] + 1;
    }

    if changed {
        lines.retain(|l| l != DELETED);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::{fold_adjacent_hl_sym_addr, optimize_lines};

    fn optimize_str(asm: &str) -> (String, bool) {
        let mut lines: Vec<String> = asm.lines().map(String::from).collect();
        let changed = optimize_lines(&mut lines, None);
        let changed_final = fold_adjacent_hl_sym_addr(&mut lines);
        (lines.join("\n"), changed || changed_final)
    }

    #[test]
    fn issue459_add_imm_loop_spill_hl_bc_roundtrip_and_page_step() {
        let asm = [
            "hud_score_digits_add_u16_bb24:",
            "    ld a, b",
            "    dec a",
            "    ld (__aun_ram + 563), a",
            "    add a, 0x04",
            "    add a, 0x2C",
            "    ld l, a",
            "    ld h, 0xF1",
            "    ld (hl), 0x30",
            "    ld a, (__aun_ram + 563)",
            "    ld b, a",
            "    dec ix",
            "    or a",
            "    jr nz, hud_score_digits_add_u16_bb24",
            "    ret ; @live=",
            "hud_div60_range:",
            "    ld (__aun_ram + 555), bc",
            "    ld b, h",
            "    ld c, l",
            "    ld a, e",
            "    or a",
            "    jr nz, hud_div60_range_bb1",
            "    ld l, c",
            "    ld h, b",
            "    ld de, 0x001E",
            "    call __aun_udiv16 ; @live=hl,de",
            "    ret ; @live=hl",
            "hud_div60_range_bb1:",
            "    ld a, b",
            "    or c",
            "    jr z, hud_div60_range_bb4",
            "    ld h, b",
            "    ld l, c",
            "    ret ; @live=hl",
            "hud_div60_range_bb4:",
            "    ld hl, 0x0000",
            "    ret ; @live=hl",
            "hud_update_hand_bb36:",
            "    ld a, c",
            "    add a, 0x03",
            "    ld l, a",
            "    ld h, 0xF1",
            "    ld (hl), e",
            "    ld a, c",
            "    add a, 0x04",
            "    ld l, a",
            "    ld h, 0xF1",
            "    ld (hl), 0x5D",
            "    ret ; @live=",
        ]
        .join("\n");

        let (opt, changed) = optimize_str(&asm);
        assert!(changed);
        // #459.1a: `add a, 0x04; add a, 0x2C` -> `add a, 0x30`
        assert!(opt.contains("add a, 0x30"), "expected add a, 0x30:\n{opt}");
        assert!(
            !opt.contains("add a, 0x04"),
            "unexpected add a, 0x04:\n{opt}"
        );
        // #459.1b: `ld (__aun_ram + 563), a` eliminated via `dec b; ld a, b`
        assert!(
            opt.contains("dec b\n    ld a, b"),
            "expected dec b; ld a, b:\n{opt}"
        );
        assert!(
            !opt.contains("__aun_ram + 563"),
            "spill should be gone:\n{opt}"
        );
        // #459.2: `HL -> BC -> HL` round-trip eliminated
        assert!(!opt.contains("ld b, h"), "ld b, h should be gone:\n{opt}");
        assert!(!opt.contains("ld l, c"), "ld l, c should be gone:\n{opt}");
        assert!(
            opt.contains("ld a, h\n    or l"),
            "expected ld a, h; or l:\n{opt}"
        );
        // #459.3: `0xF100 + c + 4` -> `inc l`
        assert!(
            opt.contains("ld (hl), e\n    inc l\n    ld (hl), 0x5D"),
            "expected inc l:\n{opt}"
        );
    }

    #[test]
    fn issue460_rmw_u32_store_hoist_hl_adjacent_hl_xor_and_ex_de_hl() {
        let asm = [
            "test_rmw:",
            "    ld a, (__aun_ram + 719)",
            "    inc a",
            "    ld (__aun_ram + 719), a",
            "    ret ; @live=",
            "test_u32:",
            "    ld hl, (__aun_ram + 558)",
            "    ld de, 0x93E0",
            "    add hl, de",
            "    push hl",
            "    ld hl, (__aun_ram + 560)",
            "    ld de, 0x0004",
            "    adc hl, de",
            "    ex de, hl",
            "    pop hl",
            "    ld (__aun_ram + 558), hl",
            "    ex de, hl",
            "    ld (__aun_ram + 560), hl",
            "    ret ; @live=",
            "test_hoist_and_adj:",
            "    ld a, (__aun_ram + 721)",
            "    and b",
            "    jr nz, test_hoist_and_adj_bb43",
            "    ld hl, __aun_ram + 721",
            "    ld a, (hl)",
            "    or b",
            "    ld (hl), a",
            "    ld hl, __aun_ram + 720",
            "    inc (hl)",
            "test_hoist_and_adj_bb43:",
            "    ret ; @live=",
            "test_dead_xor_and_ex:",
            "    xor a",
            "    ld (0xF021), hl",
            "    ld hl, 0xF024",
            "    ld a, (hl)",
            "    ld d, h",
            "    ld e, l",
            "    call hud_put_2ch ; @live=a,de",
            "    ret ; @live=",
        ]
        .join("\n");

        let (opt, changed) = optimize_str(&asm);
        assert!(changed);
        // #460.1
        assert!(
            opt.contains("ld hl, __aun_ram + 719\n    inc (hl)"),
            "expected ld hl, __aun_ram + 719; inc (hl):\n{opt}"
        );
        // #460.2
        assert!(
            opt.contains("add hl, de\n    ld (__aun_ram + 558), hl\n    ld hl, (__aun_ram + 560)"),
            "expected direct low-word store preserving carry:\n{opt}"
        );
        assert!(!opt.contains("push hl"), "push hl should be gone:\n{opt}");
        // #460.3
        assert!(
            opt.contains("ld hl, __aun_ram + 721\n    ld a, (hl)\n    and b"),
            "expected hoisted ld hl, __aun_ram + 721:\n{opt}"
        );
        assert!(
            opt.contains("ld (hl), a\n    dec hl\n    inc (hl)"),
            "expected dec hl instead of ld hl, __aun_ram + 720:\n{opt}"
        );
        // #460.4
        assert!(!opt.contains("xor a"), "dead xor a should be gone:\n{opt}");
        assert!(
            opt.contains("ex de, hl\n    call hud_put_2ch"),
            "expected ex de, hl before call:\n{opt}"
        );
    }

    #[test]
    fn issue458_rematerialize_readonly_global_loads_without_ram_copy() {
        let src = r#"
static mut G_CUR_TIME: u16 @ 0xEC8C = 0;
static mut G_PREV_TIME: u16 @ 0xECAD = 0;
static mut G_FLAG: u8 @ 0xEC89 = 0;
static mut G_OUT: u16 @ 0xF024 = 0;

pub fn hud_update_time_like(force: u8) {
    let cur: u16 = G_CUR_TIME;
    let prev: u16 = G_PREV_TIME;
    let flg: u8 = G_FLAG;
    if force != 0 || cur != prev {
        G_OUT = cur +% (flg as u16);
        G_PREV_TIME = cur;
    }
}
"#;
        let mut program = aun_front::compile_str(0, src).expect("compile_str");
        aun_ir::opt::optimize_program(&mut program);
        let out = crate::compile_z80(&program).expect("compile_z80");
        let asm = &out.asm_listing;
        // #458: Fixed-address globals must NOT be copied into `__aun_ram` spill slots at entry!
        assert!(
            !asm.contains("ld hl, (0xEC8C)\n    ld (__aun_ram")
                && !asm.contains("ld hl, (0xECAD)\n    ld (__aun_ram")
                && !asm.contains("ld a, (0xEC89)\n    ld (__aun_ram"),
            "issue #458: expected zero global-to-__aun_ram spill copies:\n{asm}"
        );
    }

    #[test]
    fn issue469_rematerialize_global_across_disjoint_ptr_arg_call_and_sibling_field() {
        let src = r#"
struct State {
    a: u16,
    b: u16,
}
struct Win {
    lo: u8,
    hi: u8,
}
struct Hud {
    win: Win,
    out: u16,
}
static mut G_STATE: State @ 0xEC8C = State { a: 0, b: 0 };
static mut G_HUD: Hud @ 0xF020 = Hud { win: Win { lo: 0, hi: 0 }, out: 0 };

#[inline(never)]
fn write_win(v: u16, w: &mut Win) {
    w.lo = (v & 0xFF) as u8;
    w.hi = (v >> 8) as u8;
}

pub fn hud_update_time_469(force: u8) {
    let cur: u16 = G_STATE.a;
    if force != 0 || cur != G_STATE.b {
        write_win(cur, &mut G_HUD.win);
        G_STATE.b = cur;
        G_HUD.out = cur;
    }
}
"#;
        let mut program = aun_front::compile_str(0, src).expect("compile_str");
        aun_ir::opt::optimize_program(&mut program);
        let out = crate::compile_z80(&program).expect("compile_z80");
        let asm = &out.asm_listing;
        assert!(
            !asm.contains("ld hl, (0xEC8C)\n    ld (__aun_ram"),
            "issue #469: expected G_STATE.a (0xEC8C) to rematerialize across write_win(&mut G_HUD.win) and G_STATE.b write:\n{asm}"
        );
    }

    #[test]
    fn issue472_rematerialize_global_across_osr_and_index_calls() {
        let src = r#"
struct CampaignState {
    fev_mult: u8,
}
struct HudWork {
    line: [u8; 44],
}
static mut G_CAMPAIGN: CampaignState @ 0xF020 = CampaignState { fev_mult: 0 };
#[align(256)]
static mut G_HUD: HudWork = HudWork { line: [0; 44] };

#[inline(never)]
pub fn hud_fill_blank() {
    G_HUD.line = [b' '; 44];
}

#[inline(never)]
pub fn hud_put_str(pos: u8, s: &const [u8]) {
    let mut p: u8 = pos;
    for i in 0u16..s.len() {
        G_HUD.line[p] = s[i];
        p = p +% 1u8;
    }
}

#[inline(never)]
pub fn hud_put_2d(pos: u8, val: u8) {
    let tens: u8 = (val / 10u8) +% b'0';
    let ones: u8 = (val % 10u8) +% b'0';
    G_HUD.line[pos] = tens;
    G_HUD.line[pos +% 1u8] = ones;
}

pub fn hud_update_hand_472() -> u8 {
    let fm: u8 = G_CAMPAIGN.fev_mult;
    hud_fill_blank();
    hud_put_str(1u8, b"FEVER x .0   s");
    hud_put_2d(8u8, fm >> 1u8);
    let half: u8 = if (fm & 1u8) != 0u8 { b'5' } else { b'0' };
    return half;
}
"#;
        let mut program = aun_front::compile_str(0, src).expect("compile_str");
        aun_ir::opt::optimize_program(&mut program);
        let out = crate::compile_z80(&program).expect("compile_z80");
        let asm = &out.asm_listing;
        assert!(
            !asm.contains("ld a, (0xF020)\n    ld (__aun_ram"),
            "issue #472: expected G_CAMPAIGN.fev_mult (0xF020) to rematerialize without __aun_ram spill:\n{asm}"
        );
    }

    #[test]
    fn issue560_coalesce_pop_push_pairs_positive_and_negative_soundness() {
        use super::{LineBuffer, LirLine, coalesce_pop_push_pairs};
        // Positive: consecutive calls with dead BC/DE in between collapse both pop/push pairs.
        let pos = "\
foo:
    push de
    push bc
    call f1 ; @uses=a,e
    pop bc
    pop de
    push de
    ld e, 0x05
    ld a, 0x0A
    push bc
    call f2 ; @uses=a,e
    pop bc
    pop de
    ret ; @live=a
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &pos.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (out, changed) = coalesce_pop_push_pairs(&buf);
        assert!(
            changed,
            "expected nested DE and BC pop/push pairs to coalesce"
        );
        let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
        assert_eq!(
            text.matches("push bc").count(),
            1,
            "expected 1 push bc:\n{text}"
        );
        assert_eq!(
            text.matches("pop bc").count(),
            1,
            "expected 1 pop bc:\n{text}"
        );
        assert_eq!(
            text.matches("push de").count(),
            1,
            "expected 1 push de:\n{text}"
        );
        assert_eq!(
            text.matches("pop de").count(),
            1,
            "expected 1 pop de:\n{text}"
        );

        // Negative 1: middle instruction reads B -> must NOT drop pop bc / push bc.
        let neg_mid = "\
foo:
    push bc
    call f1 ; @uses=a
    pop bc
    ld a, b
    push bc
    call f2 ; @uses=a
    pop bc
    ret ; @live=a
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &neg_mid.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (_, changed) = coalesce_pop_push_pairs(&buf);
        assert!(!changed, "must not coalesce when middle reads B");

        // Negative 2: post-push call reads B via @uses=a,b -> must NOT drop pop bc / push bc.
        let neg_after = "\
foo:
    push bc
    call f1 ; @uses=a
    pop bc
    ld a, 0x01
    push bc
    call f2 ; @uses=a,b
    pop bc
    ret ; @live=a
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &neg_after.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (_, changed) = coalesce_pop_push_pairs(&buf);
        assert!(
            !changed,
            "must not coalesce when callee reads B after push bc"
        );

        // Negative 3: unbalanced stack depth between pop bc and push bc -> must NOT coalesce.
        let neg_sp = "\
foo:
    push bc
    call f1 ; @uses=a
    pop bc
    push de
    push bc
    call f2 ; @uses=a
    pop bc
    pop de
    ret ; @live=a
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &neg_sp.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (_, changed) = coalesce_pop_push_pairs(&buf);
        assert!(!changed, "must not coalesce across unbalanced push de");
    }

    #[test]
    fn issue597_eliminates_adjacent_noop_push_pop_pairs() {
        use super::{LineBuffer, LirLine, coalesce_pop_push_pairs};

        let pos = "\
foo:
    ld a, (hl)
    push bc
    push af
    pop af
    pop bc
    sub 0x01
    ret
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &pos.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (out, changed) = coalesce_pop_push_pairs(&buf);
        assert!(changed);
        let text = LirLine::into_legacy_lines(out.to_vec()).join("\n");
        assert!(
            !text.contains("push") && !text.contains("pop"),
            "adjacent nested push/pop pairs must be eliminated:\n{text}"
        );

        let neg_mismatch = "\
foo:
    push hl
    pop de
    ret
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &neg_mismatch.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (_, changed) = coalesce_pop_push_pairs(&buf);
        assert!(!changed, "mismatched push hl; pop de must not be dropped");

        let neg_label = "\
foo:
    push af
mid:
    pop af
    ret
";
        let buf = LineBuffer::from(LirLine::parse_legacy_lines(
            &neg_label.lines().map(String::from).collect::<Vec<_>>(),
        ));
        let (_, changed) = coalesce_pop_push_pairs(&buf);
        assert!(!changed, "must not drop push/pop across a label");
    }
}
