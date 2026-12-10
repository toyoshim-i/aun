//! Extended Z80 size & cross-block peepholes (#407, #409, #410).

use super::buffer::LineBuffer;
use super::size_peep::{
    DELETED_LINE, find_label_idx, is_gpr8, is_hl_dead_forward, is_reg8_dead_forward,
    is_trimmed_inst, parse_cond_jump, parse_label, parse_ld_pair, parse_u8_imm, parse_u16_lit,
    parse_uncond_jump,
};
use crate::lir::LirLine;
use std::collections::HashMap;

fn next_real_idx(lines: &[String], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        let l = &lines[i];
        if l != DELETED_LINE {
            let t = l.split(';').next().unwrap_or("").trim();
            if !t.is_empty() {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn is_terminator(t: &str) -> bool {
    t == "ret"
        || t == "reti"
        || t == "retn"
        || t == "jp (hl)"
        || t == "jp (ix)"
        || t == "jp (iy)"
        || parse_uncond_jump(t).is_some()
}

/// Counts incoming CFG edges (explicit jump/djnz references + fallthrough) for every label.
fn count_label_preds(lines: &[String]) -> HashMap<String, usize> {
    let mut preds: HashMap<String, usize> = HashMap::new();
    let mut prev_falls_through = false;
    for line in lines {
        if line == DELETED_LINE {
            continue;
        }
        let t = line.split(';').next().unwrap_or("").trim();
        if t.is_empty() {
            continue;
        }
        if let Some(lbl) = parse_label(t) {
            if prev_falls_through {
                *preds.entry(lbl.to_string()).or_default() += 1;
            }
            continue;
        }
        if let Some((_, _, tgt)) = parse_cond_jump(t) {
            *preds.entry(tgt.to_string()).or_default() += 1;
            prev_falls_through = true;
        } else if let Some((_, tgt)) = parse_uncond_jump(t) {
            *preds.entry(tgt.to_string()).or_default() += 1;
            prev_falls_through = false;
        } else if let Some(rest) = t.strip_prefix("djnz ") {
            let tgt = rest.trim();
            if !tgt.is_empty() {
                *preds.entry(tgt.to_string()).or_default() += 1;
            }
            prev_falls_through = true;
        } else if is_terminator(t) {
            prev_falls_through = false;
        } else {
            // Conservatively count `call` or data references to labels as well so we never
            // treat a called/table-referenced label as single-pred.
            if let Some(rest) = t.strip_prefix("call ") {
                let tgt = rest.split(',').next_back().unwrap_or("").trim();
                if !tgt.is_empty() {
                    *preds.entry(tgt.to_string()).or_default() += 2;
                }
            }
            prev_falls_through = true;
        }
    }
    preds
}

/// Counts explicit jump/branch references (excluding fallthrough) to each label.
fn count_label_refs(lines: &[String]) -> HashMap<String, usize> {
    let mut refs: HashMap<String, usize> = HashMap::new();
    for line in lines {
        if line == DELETED_LINE {
            continue;
        }
        let t = line.split(';').next().unwrap_or("").trim();
        if t.is_empty() || parse_label(t).is_some() {
            continue;
        }
        if let Some((_, _, tgt)) = parse_cond_jump(t) {
            *refs.entry(tgt.to_string()).or_default() += 1;
        } else if let Some((_, tgt)) = parse_uncond_jump(t) {
            *refs.entry(tgt.to_string()).or_default() += 1;
        } else if let Some(rest) = t.strip_prefix("djnz ") {
            let tgt = rest.trim();
            if !tgt.is_empty() {
                *refs.entry(tgt.to_string()).or_default() += 1;
            }
        }
    }
    refs
}

pub(super) fn optimize_z80_size_peepholes_ext(lines: &LineBuffer) -> (LineBuffer, bool) {
    let mut out: Vec<String> = LirLine::into_legacy_lines(lines.iter().cloned().collect());
    let n = out.len();
    let mut changed = false;

    // Pattern A (#409.2): `ld hl, <imm16>; [inc hl | dec hl]*; push hl; pop ix` -> `ld ix, 0xNNNN`
    // when `HL` is dead after `pop ix`.
    let mut i = 0usize;
    while i + 2 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if let Some(("hl", imm_s)) = parse_ld_pair(&out[i])
            && !imm_s.starts_with('(')
            && let Some(base_val) = parse_u16_lit(imm_s)
        {
            let mut k = i + 1;
            let mut delta: i32 = 0;
            let mut steps = 0usize;
            while k < n && steps < 8 {
                if out[k] == DELETED_LINE {
                    k += 1;
                    continue;
                }
                if is_trimmed_inst(&out[k], "inc hl") {
                    delta += 1;
                    steps += 1;
                    k += 1;
                } else if is_trimmed_inst(&out[k], "dec hl") {
                    delta -= 1;
                    steps += 1;
                    k += 1;
                } else {
                    break;
                }
            }
            if let Some(p_idx) = next_real_idx(&out, k)
                && is_trimmed_inst(&out[p_idx], "push hl")
                && let Some(pop_idx) = next_real_idx(&out, p_idx + 1)
                && is_trimmed_inst(&out[pop_idx], "pop ix")
                && is_hl_dead_forward(&out, pop_idx + 1)
            {
                let folded = (base_val as i32 + delta) as u16;
                out[i] = format!("    ld ix, 0x{folded:04X}");
                for slot in &mut out[i + 1..=pop_idx] {
                    *slot = DELETED_LINE.to_string();
                }
                changed = true;
                i = pop_idx + 1;
                continue;
            }
        }
        i += 1;
    }

    // Pattern B (#410.2): Redundant `ld hl, (<addr>)` right after `ld hl, (<addr>); push hl; pop ix`.
    // `push hl; pop ix` preserves `HL`, so the second `ld hl, (<addr>)` is completely redundant.
    i = 0;
    while i + 3 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if let Some(("hl", mem1)) = parse_ld_pair(&out[i])
            && mem1.starts_with('(')
            && mem1.ends_with(')')
            && let Some(i1) = next_real_idx(&out, i + 1)
            && is_trimmed_inst(&out[i1], "push hl")
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && is_trimmed_inst(&out[i2], "pop ix")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && parse_ld_pair(&out[i3]) == Some(("hl", mem1))
        {
            out[i3] = DELETED_LINE.to_string();
            changed = true;
            i = i3 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern C (#410.3): Collapse short-circuit `0/1` materialization next to existing
    // `ld r, 0x00; jr merge` / `ld r, 0x01` blocks:
    //   ld a, 0x01
    //   jr <cc>, <cmp_lbl>
    //   xor a
    // <cmp_lbl>:
    //   ld <r>, a
    //   jr <merge_lbl>
    // <false_lbl>:
    //   ld <r>, 0x00
    //   jr <merge_lbl>
    // <true_lbl>:
    //   ld <r>, 0x01
    // -> `jr <cc>, <true_lbl>` (falling through directly into `<false_lbl>`) (-6 B).
    let label_refs = count_label_refs(&out);
    i = 0;
    while i + 9 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        let ok = parse_ld_pair(&out[i])
            .is_some_and(|(lhs, rhs)| lhs == "a" && parse_u8_imm(rhs).is_some_and(|(v, _)| v == 1));
        if ok
            && let Some(i_jr) = next_real_idx(&out, i + 1)
            && let Some((mn, cc, cmp_lbl)) = parse_cond_jump(&out[i_jr])
            && label_refs.get(cmp_lbl).copied().unwrap_or(0) == 1
            && let Some(i_xor) = next_real_idx(&out, i_jr + 1)
            && is_trimmed_inst(&out[i_xor], "xor a")
            && let Some(i_clbl) = next_real_idx(&out, i_xor + 1)
            && parse_label(&out[i_clbl]) == Some(cmp_lbl)
            && let Some(i_ldr) = next_real_idx(&out, i_clbl + 1)
            && let Some((reg_r, "a")) = parse_ld_pair(&out[i_ldr])
            && is_gpr8(reg_r)
            && let Some(i_jm) = next_real_idx(&out, i_ldr + 1)
            && let Some((_, merge_lbl)) = parse_uncond_jump(&out[i_jm])
            && let Some(i_flbl) = next_real_idx(&out, i_jm + 1)
            && parse_label(&out[i_flbl]).is_some()
            && let Some(i_ld0) = next_real_idx(&out, i_flbl + 1)
            && parse_ld_pair(&out[i_ld0])
                .is_some_and(|(l, r)| l == reg_r && parse_u8_imm(r).is_some_and(|(v, _)| v == 0))
            && let Some(i_jf) = next_real_idx(&out, i_ld0 + 1)
            && parse_uncond_jump(&out[i_jf]).is_some_and(|(_, m)| m == merge_lbl)
            && let Some(i_tlbl) = next_real_idx(&out, i_jf + 1)
            && let Some(true_lbl) = parse_label(&out[i_tlbl])
            && let Some(i_ld1) = next_real_idx(&out, i_tlbl + 1)
            && parse_ld_pair(&out[i_ld1])
                .is_some_and(|(l, r)| l == reg_r && parse_u8_imm(r).is_some_and(|(v, _)| v == 1))
            && let Some(merge_idx) = find_label_idx(&out, merge_lbl)
            && is_reg8_dead_forward(&out, merge_idx + 1, "a")
        {
            // Verify `<true_lbl>` reaches `<merge_lbl>` immediately (fallthrough or jump).
            let true_reaches_merge = next_real_idx(&out, i_ld1 + 1).is_some_and(|nx| {
                parse_label(&out[nx]) == Some(merge_lbl)
                    || parse_uncond_jump(&out[nx]).is_some_and(|(_, m)| m == merge_lbl)
            });
            if true_reaches_merge {
                let replacement = format!("    {mn} {cc}, {true_lbl}");
                out[i] = replacement;
                for slot in &mut out[i + 1..=i_jm] {
                    *slot = DELETED_LINE.to_string();
                }
                changed = true;
                i = i_flbl;
                continue;
            }
        }
        i += 1;
    }

    // Pattern D (#407.2): Fuse u16 compare-and-subtract across single-pred branch or fallthrough:
    //   ld hl, <m1>
    //   ld de, <m2>
    //   or a
    //   sbc hl, de
    //   jr|jp c|nc, <tgt>
    // If `<lbl>:` (either `<tgt>` or immediate fallthrough label) has a single predecessor and
    // begins with `ld hl, <m1>; [ld de, <m2>;] or a; sbc hl, de`, delete the duplicate subtract!
    let label_preds = count_label_preds(&out);
    i = 0;
    while i + 4 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if let Some(("hl", m1)) = parse_ld_pair(&out[i])
            && let Some(i_de) = next_real_idx(&out, i + 1)
            && let Some(("de", m2)) = parse_ld_pair(&out[i_de])
            && let Some(i_ora) = next_real_idx(&out, i_de + 1)
            && is_trimmed_inst(&out[i_ora], "or a")
            && let Some(i_sbc) = next_real_idx(&out, i_ora + 1)
            && is_trimmed_inst(&out[i_sbc], "sbc hl, de")
            && let Some(i_br) = next_real_idx(&out, i_sbc + 1)
            && let Some((_, cc, tgt)) = parse_cond_jump(&out[i_br])
            && matches!(cc, "c" | "nc")
        {
            let m1_s = m1.to_string();
            let m2_s = m2.to_string();
            let tgt_s = tgt.to_string();
            let mut candidates: Vec<usize> = Vec::new();
            if label_preds.get(&tgt_s).copied().unwrap_or(0) == 1
                && let Some(ti) = find_label_idx(&out, &tgt_s)
            {
                candidates.push(ti);
            }
            if let Some(fi) = next_real_idx(&out, i_br + 1)
                && let Some(flbl) = parse_label(&out[fi])
                && label_preds.get(flbl).copied().unwrap_or(0) == 1
            {
                candidates.push(fi);
            }
            for lbl_idx in candidates {
                if let Some(b0) = next_real_idx(&out, lbl_idx + 1)
                    && parse_ld_pair(&out[b0]) == Some(("hl", m1_s.as_str()))
                    && let Some(b1) = next_real_idx(&out, b0 + 1)
                {
                    let (b_ora, b_sbc) = if parse_ld_pair(&out[b1]) == Some(("de", m2_s.as_str())) {
                        (
                            next_real_idx(&out, b1 + 1),
                            next_real_idx(&out, b1 + 1).and_then(|x| next_real_idx(&out, x + 1)),
                        )
                    } else {
                        (Some(b1), next_real_idx(&out, b1 + 1))
                    };
                    if let (Some(bo), Some(bs)) = (b_ora, b_sbc)
                        && is_trimmed_inst(&out[bo], "or a")
                        && is_trimmed_inst(&out[bs], "sbc hl, de")
                    {
                        for slot in &mut out[b0..=bs] {
                            *slot = DELETED_LINE.to_string();
                        }
                        changed = true;
                    }
                }
            }
            i = i_br + 1;
            continue;
        }
        i += 1;
    }

    // Pattern E (#407.3, #413): Fuse u32 compare-and-subtract across single-pred branch or fallthrough:
    //   ld hl, <a_lo>; ld de, <b_lo>; or a; sbc hl, de
    //   ld hl, <a_hi>; ld de, <b_hi>; sbc hl, de
    //   jr|jp c|nc, <other>
    // <lbl>: (single pred)
    //   ld hl, <a_lo>; ld de, <b_lo>; or a; sbc hl, de; ld <dst_lo>, hl
    //   ld hl, <a_hi>; ld de, <b_hi>; sbc hl, de; ld <dst_hi>, hl
    // - If `BC` is dead at the branch: save low diff in `BC` (`ld c, l; ld b, h`) and store `ld <dst_lo>, bc; ld <dst_hi>, hl` (-15 B, 0 stack).
    // - Else if `DE` is dead at the branch (#413, e.g. `C` live for `inc c`): save low diff via `push hl` after low `sbc` and `pop de` after high `sbc` (both preserve flags & balance SP before the branch!), then store `ld <dst_lo>, de; ld <dst_hi>, hl` (-15 B).
    let label_preds2 = if changed {
        count_label_preds(&out)
    } else {
        label_preds
    };
    let mut insertions: Vec<(usize, Vec<String>)> = Vec::new();
    i = 0;
    while i + 7 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if let Some(("hl", a_lo)) = parse_ld_pair(&out[i])
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some(("de", b_lo)) = parse_ld_pair(&out[i1])
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && is_trimmed_inst(&out[i2], "or a")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "sbc hl, de")
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && let Some(("hl", a_hi)) = parse_ld_pair(&out[i4])
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && let Some(("de", b_hi)) = parse_ld_pair(&out[i5])
            && let Some(i6) = next_real_idx(&out, i5 + 1)
            && is_trimmed_inst(&out[i6], "sbc hl, de")
            && let Some(i7) = next_real_idx(&out, i6 + 1)
            && let Some((_, cc, tgt)) = parse_cond_jump(&out[i7])
            && matches!(cc, "c" | "nc")
        {
            let bc_dead =
                is_reg8_dead_forward(&out, i7, "b") && is_reg8_dead_forward(&out, i7, "c");
            let de_dead = !bc_dead
                && is_reg8_dead_forward(&out, i7, "d")
                && is_reg8_dead_forward(&out, i7, "e");
            if !bc_dead && !de_dead {
                i = i7 + 1;
                continue;
            }
            let lo_reg = if bc_dead { "bc" } else { "de" };
            let (alo, blo, ahi, bhi, tgt_s) = (
                a_lo.to_string(),
                b_lo.to_string(),
                a_hi.to_string(),
                b_hi.to_string(),
                tgt.to_string(),
            );
            let mut candidates: Vec<usize> = Vec::new();
            if label_preds2.get(&tgt_s).copied().unwrap_or(0) == 1
                && let Some(ti) = find_label_idx(&out, &tgt_s)
            {
                candidates.push(ti);
            }
            if let Some(fi) = next_real_idx(&out, i7 + 1)
                && let Some(flbl) = parse_label(&out[fi])
                && label_preds2.get(flbl).copied().unwrap_or(0) == 1
            {
                candidates.push(fi);
            }
            let mut fused_here = false;
            for lbl_idx in candidates {
                if let Some(b0) = next_real_idx(&out, lbl_idx + 1)
                    && parse_ld_pair(&out[b0]) == Some(("hl", alo.as_str()))
                    && let Some(b1) = next_real_idx(&out, b0 + 1)
                    && parse_ld_pair(&out[b1]) == Some(("de", blo.as_str()))
                    && let Some(b2) = next_real_idx(&out, b1 + 1)
                    && is_trimmed_inst(&out[b2], "or a")
                    && let Some(b3) = next_real_idx(&out, b2 + 1)
                    && is_trimmed_inst(&out[b3], "sbc hl, de")
                    && let Some(b4) = next_real_idx(&out, b3 + 1)
                    && let Some((dst_lo, "hl")) = parse_ld_pair(&out[b4])
                    && dst_lo.starts_with('(')
                    && dst_lo != ahi.as_str()
                    && dst_lo != bhi.as_str()
                    && let Some(b5) = next_real_idx(&out, b4 + 1)
                    && parse_ld_pair(&out[b5]) == Some(("hl", ahi.as_str()))
                    && let Some(b6) = next_real_idx(&out, b5 + 1)
                    && parse_ld_pair(&out[b6]) == Some(("de", bhi.as_str()))
                    && let Some(b7) = next_real_idx(&out, b6 + 1)
                    && is_trimmed_inst(&out[b7], "sbc hl, de")
                    && let Some(b8) = next_real_idx(&out, b7 + 1)
                    && let Some((dst_hi, "hl")) = parse_ld_pair(&out[b8])
                    && dst_hi.starts_with('(')
                {
                    let dst_lo_s = dst_lo.to_string();
                    let dst_hi_s = dst_hi.to_string();
                    out[b0] = format!("    ld {dst_lo_s}, {lo_reg}");
                    out[b1] = format!("    ld {dst_hi_s}, hl");
                    for slot in &mut out[b2..=b8] {
                        *slot = DELETED_LINE.to_string();
                    }
                    fused_here = true;
                    changed = true;
                }
            }
            if fused_here {
                if bc_dead {
                    insertions.push((
                        i3,
                        vec!["    ld c, l".to_string(), "    ld b, h".to_string()],
                    ));
                } else {
                    insertions.push((i3, vec!["    push hl".to_string()]));
                    insertions.push((i6, vec!["    pop de".to_string()]));
                }
            }
            i = i7 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern F (#414.2): Redundant `push hl; push ix; pop hl; ...; pop hl` around ldir setup:
    //   push hl; pop ix; ld hl, <imm>; push hl; push ix; pop hl; ld de, <off>; add hl, de; ex de, hl; pop hl
    // -> `push hl; pop ix; ld de, <off>; add hl, de; ex de, hl; ld hl, <imm>` (-5 B).
    i = 0;
    while i + 9 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if is_trimmed_inst(&out[i], "push hl")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && is_trimmed_inst(&out[i1], "pop ix")
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && let Some(("hl", imm_s)) = parse_ld_pair(&out[i2])
            && !imm_s.starts_with('(')
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "push hl")
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && is_trimmed_inst(&out[i4], "push ix")
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && is_trimmed_inst(&out[i5], "pop hl")
            && let Some(i6) = next_real_idx(&out, i5 + 1)
            && let Some(("de", off_s)) = parse_ld_pair(&out[i6])
            && let Some(i7) = next_real_idx(&out, i6 + 1)
            && is_trimmed_inst(&out[i7], "add hl, de")
            && let Some(i8) = next_real_idx(&out, i7 + 1)
            && is_trimmed_inst(&out[i8], "ex de, hl")
            && let Some(i9) = next_real_idx(&out, i8 + 1)
            && is_trimmed_inst(&out[i9], "pop hl")
        {
            let imm_owned = imm_s.to_string();
            let off_owned = off_s.to_string();
            out[i2] = format!("    ld de, {off_owned}");
            out[i3] = "    add hl, de".to_string();
            out[i4] = "    ex de, hl".to_string();
            out[i5] = format!("    ld hl, {imm_owned}");
            for slot in &mut out[i6..=i9] {
                *slot = DELETED_LINE.to_string();
            }
            changed = true;
            i = i9 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern G (#414.3a): `ld l, a; ld h, <HI>; ld (hl), <r>; inc a; ld l, a; ld h, <HI>`
    // -> `inc l` when `a` is dead after `ld h, <HI>` (-3 B).
    i = 0;
    while i + 5 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if parse_ld_pair(&out[i]) == Some(("l", "a"))
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some(("h", h_imm)) = parse_ld_pair(&out[i1])
            && parse_u8_imm(h_imm).is_some_and(|(v, _)| v != 0)
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && parse_ld_pair(&out[i2]).is_some_and(|(lhs, _)| lhs == "(hl)")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "inc a")
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && parse_ld_pair(&out[i4]) == Some(("l", "a"))
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && parse_ld_pair(&out[i5]) == Some(("h", h_imm))
            && is_reg8_dead_forward(&out, i5 + 1, "a")
        {
            out[i3] = "    inc l".to_string();
            out[i4] = DELETED_LINE.to_string();
            out[i5] = DELETED_LINE.to_string();
            changed = true;
            i = i5 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern H (#414.3b): `ld <r>, a; cp <imm>; jr|jp <cc>, <tgt>` -> delete redundant `ld a, <r>`
    // at single-pred `<tgt>:` or single-pred fallthrough label (-1 B per site).
    let label_preds3 = if changed {
        count_label_preds(&out)
    } else {
        label_preds2
    };
    i = 0;
    while i + 2 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if let Some((reg_r, "a")) = parse_ld_pair(&out[i])
            && is_gpr8(reg_r)
            && let Some(i1) = next_real_idx(&out, i + 1)
            && out[i1].trim().starts_with("cp ")
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && let Some((_, _, tgt)) = parse_cond_jump(&out[i2])
        {
            let r_s = reg_r.to_string();
            let tgt_s = tgt.to_string();
            let mut cands = Vec::new();
            if label_preds3.get(&tgt_s).copied().unwrap_or(0) == 1
                && let Some(ti) = find_label_idx(&out, &tgt_s)
            {
                cands.push(ti);
            }
            if let Some(fi) = next_real_idx(&out, i2 + 1)
                && let Some(flbl) = parse_label(&out[fi])
                && label_preds3.get(flbl).copied().unwrap_or(0) == 1
            {
                cands.push(fi);
            }
            for lbl_idx in cands {
                if let Some(b0) = next_real_idx(&out, lbl_idx + 1)
                    && parse_ld_pair(&out[b0]) == Some(("a", r_s.as_str()))
                {
                    out[b0] = DELETED_LINE.to_string();
                    changed = true;
                }
            }
            i = i2 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern I (#414.4): `ld d, b; ld e, c; ld (hl), e; inc hl; ld (hl), d`
    // -> `ld (hl), c; inc hl; ld (hl), b` when `d` and `e` are dead afterwards (-2 B).
    i = 0;
    while i + 4 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if parse_ld_pair(&out[i]) == Some(("d", "b"))
            && let Some(i1) = next_real_idx(&out, i + 1)
            && parse_ld_pair(&out[i1]) == Some(("e", "c"))
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && parse_ld_pair(&out[i2]) == Some(("(hl)", "e"))
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "inc hl")
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && parse_ld_pair(&out[i4]) == Some(("(hl)", "d"))
            && is_reg8_dead_forward(&out, i4 + 1, "d")
            && is_reg8_dead_forward(&out, i4 + 1, "e")
        {
            out[i] = DELETED_LINE.to_string();
            out[i1] = DELETED_LINE.to_string();
            out[i2] = "    ld (hl), c".to_string();
            out[i4] = "    ld (hl), b".to_string();
            changed = true;
            i = i4 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern J (#415.2): When `HL` holds `0xVVVV` (identical high/low byte, e.g. `0xFFFF` or `0x0000`)
    // and `A` holds `0xVV`, coalesce contiguous `ld (addr), a; ld (addr + 1), a` -> `ld (addr), hl` (-3 B).
    let mut hl_rep_byte: Option<u8> = None;
    let mut a_const_byte: Option<u8> = None;
    i = 0;
    while i < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        let t = out[i].split(';').next().unwrap_or("").trim();
        if t.is_empty() {
            i += 1;
            continue;
        }
        if let Some(("hl", rhs)) = parse_ld_pair(&out[i]) {
            if !rhs.starts_with('(')
                && let Some(v) = parse_u16_lit(rhs)
                && (v >> 8) == (v & 0xFF)
            {
                hl_rep_byte = Some((v & 0xFF) as u8);
            } else {
                hl_rep_byte = None;
            }
            i += 1;
            continue;
        }
        if is_trimmed_inst(&out[i], "xor a") {
            a_const_byte = Some(0);
            i += 1;
            continue;
        }
        if let Some(("a", rhs)) = parse_ld_pair(&out[i]) {
            a_const_byte = if !rhs.starts_with('(') {
                parse_u8_imm(rhs).map(|(v, _)| v)
            } else {
                None
            };
            i += 1;
            continue;
        }
        if let Some(hb) = hl_rep_byte
            && a_const_byte == Some(hb)
            && let Some((m1, "a")) = parse_ld_pair(&out[i])
            && let Some(a1) = m1
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .and_then(parse_u16_lit)
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some((m2, "a")) = parse_ld_pair(&out[i1])
            && let Some(a2) = m2
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
                .and_then(parse_u16_lit)
            && a2 == a1.wrapping_add(1)
        {
            let m1_s = m1.to_string();
            out[i] = format!("    ld {m1_s}, hl");
            out[i1] = DELETED_LINE.to_string();
            changed = true;
            i = i1 + 1;
            continue;
        }
        if parse_label(t).is_some()
            || t.starts_with("call ")
            || t.starts_with("jp ")
            || t.starts_with("jr ")
            || t.starts_with("djnz ")
            || t == "ret"
            || (!matches!(parse_ld_pair(&out[i]), Some((lhs, "hl")) if lhs.starts_with('('))
                && !matches!(parse_ld_pair(&out[i]), Some((lhs, "a")) if lhs.starts_with('(')))
        {
            hl_rep_byte = None;
            a_const_byte = None;
        }
        i += 1;
    }

    // Pattern K (#412): Clean up `u8`->`u16` zero-extension into `BC` and round-trip `BC` spill around `ldir`:
    //   1) `ld l, c; ld h, 0x00; ld b, h; ld c, l` (HL dead) -> `ld b, 0x00` (-3 B).
    //   2) `ld h, b; ld l, c; ld (<m1>), hl; ld hl, (<m2>); ld bc, (<m1>)` (m1 != m2, dead after) -> `ld hl, (<m2>)` (-9 B).
    i = 0;
    while i + 3 < n {
        if out[i] == DELETED_LINE {
            i += 1;
            continue;
        }
        if parse_ld_pair(&out[i]) == Some(("l", "c"))
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some(("h", z_s)) = parse_ld_pair(&out[i1])
            && parse_u8_imm(z_s).is_some_and(|(v, _)| v == 0)
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && parse_ld_pair(&out[i2]) == Some(("b", "h"))
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && parse_ld_pair(&out[i3]) == Some(("c", "l"))
            && is_hl_dead_forward(&out, i3 + 1)
        {
            out[i] = "    ld b, 0x00".to_string();
            out[i1] = DELETED_LINE.to_string();
            out[i2] = DELETED_LINE.to_string();
            out[i3] = DELETED_LINE.to_string();
            changed = true;
            i = i3 + 1;
            continue;
        }
        if parse_ld_pair(&out[i]) == Some(("h", "b"))
            && let Some(i1) = next_real_idx(&out, i + 1)
            && parse_ld_pair(&out[i1]) == Some(("l", "c"))
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && let Some((m1, "hl")) = parse_ld_pair(&out[i2])
            && m1.starts_with("(__aun_ram")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && let Some(("hl", m2)) = parse_ld_pair(&out[i3])
            && m2 != m1
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && parse_ld_pair(&out[i4]) == Some(("bc", m1))
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && is_trimmed_inst(&out[i5], "ldir")
        {
            out[i] = DELETED_LINE.to_string();
            out[i1] = DELETED_LINE.to_string();
            out[i2] = DELETED_LINE.to_string();
            out[i4] = DELETED_LINE.to_string();
            changed = true;
            i = i5 + 1;
            continue;
        }
        // Pattern M1 (#422.2): Page-aligned `0xHH00 + r` via HL/DE swap:
        //   ld l, r; ld h, 0x00; ex de, hl; ld hl, 0xHH00; add hl, de; ex de, hl (8 B)
        //   -> ld d, 0xHH; ld e, r (3 B, -5 B!)
        if let Some(("l", r)) = parse_ld_pair(&out[i])
            && matches!(r, "a" | "b" | "c" | "d" | "e")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && parse_ld_pair(&out[i1]) == Some(("h", "0x00"))
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && is_trimmed_inst(&out[i2], "ex de, hl")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && let Some(("hl", imm_s)) = parse_ld_pair(&out[i3])
            && let Some(base_u16) = parse_u16_lit(imm_s)
            && (base_u16 & 0x00FF) == 0
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && is_trimmed_inst(&out[i4], "add hl, de")
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && is_trimmed_inst(&out[i5], "ex de, hl")
        {
            let hi = (base_u16 >> 8) as u8;
            let r_owned = r.to_string();
            out[i] = format!("    ld d, 0x{hi:02X}");
            out[i1] = format!("    ld e, {r_owned}");
            out[i2] = DELETED_LINE.to_string();
            out[i3] = DELETED_LINE.to_string();
            out[i4] = DELETED_LINE.to_string();
            out[i5] = DELETED_LINE.to_string();
            changed = true;
            i = i5 + 1;
            continue;
        }
        // Pattern M2 (#422.1): Dead `ld hl, (__aun_ram...)` immediately overwritten before any
        // read of `h`/`l`/`hl` (e.g. followed by `ld a, (m2); ld d, 0xHH; ld e, a; ld hl, (m)`
        // or `ld a, (m2); ld l, a; ld h, 0x00`).
        if let Some(("hl", mem)) = parse_ld_pair(&out[i])
            && mem.starts_with("(__aun_ram")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some((d1, s1)) = parse_ld_pair(&out[i1])
            && d1 == "a"
            && !s1.contains("hl")
            && s1 != "h"
            && s1 != "l"
            && let Some(i2) = next_real_idx(&out, i1 + 1)
        {
            let dead_via_lh = matches!(parse_ld_pair(&out[i2]), Some(("l", "a")))
                && next_real_idx(&out, i2 + 1)
                    .is_some_and(|i3| matches!(parse_ld_pair(&out[i3]), Some(("h", _))));
            let dead_via_de_hl = matches!(parse_ld_pair(&out[i2]), Some(("d", _)))
                && next_real_idx(&out, i2 + 1).is_some_and(|i3| {
                    matches!(parse_ld_pair(&out[i3]), Some(("e", "a")))
                        && next_real_idx(&out, i3 + 1)
                            .is_some_and(|i4| matches!(parse_ld_pair(&out[i4]), Some(("hl", _))))
                });
            if dead_via_lh || dead_via_de_hl {
                out[i] = DELETED_LINE.to_string();
                changed = true;
                i = i1;
                continue;
            }
        }
        // Pattern M3 (#422.3, #426): Leaf `ldir` wrapper spilling `(A=pos, DE=src, C=len)` to RAM
        // and immediately reloading them for `ldir; ret` with zero calls in between (in either
        // reload order: `pos` then `src`, or `src` then `pos`):
        //   ld (m_pos), a; ld (m_src), de; ld l, c; ld h, 0x00; ld (m_len), hl;
        //   ld a, h; or l; ret z;
        //   { ld a, (m_pos); ld d, 0xHH; ld e, a; ld hl, (m_src)
        //   | ld hl, (m_src); ld a, (m_pos); ld d, 0xHH; ld e, a };
        //   ld bc, (m_len); ldir; ret
        //   -> ld b, 0x00; ld l, a; ld a, c; or a; ret z; ld h, 0xHH; ex de, hl; ldir; ret (14 B!)
        if let Some((m_pos, "a")) = parse_ld_pair(&out[i])
            && m_pos.starts_with("(__aun_ram")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some((m_src, "de")) = parse_ld_pair(&out[i1])
            && m_src.starts_with("(__aun_ram")
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && parse_ld_pair(&out[i2]) == Some(("l", "c"))
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && parse_ld_pair(&out[i3]) == Some(("h", "0x00"))
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && let Some((m_len, "hl")) = parse_ld_pair(&out[i4])
            && m_len.starts_with("(__aun_ram")
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && parse_ld_pair(&out[i5]) == Some(("a", "h"))
            && let Some(i6) = next_real_idx(&out, i5 + 1)
            && is_trimmed_inst(&out[i6], "or l")
            && let Some(i7) = next_real_idx(&out, i6 + 1)
            && is_trimmed_inst(&out[i7], "ret z")
            && let Some(i8) = next_real_idx(&out, i7 + 1)
            && let Some(i9) = next_real_idx(&out, i8 + 1)
            && let Some(i10) = next_real_idx(&out, i9 + 1)
            && let Some(i11) = next_real_idx(&out, i10 + 1)
            && let Some(hi_imm) = (|| {
                // Order A: `ld a, (m_pos); ld d, 0xHH; ld e, a; ld hl, (m_src)`
                if parse_ld_pair(&out[i8]) == Some(("a", m_pos))
                    && let Some(("d", hi)) = parse_ld_pair(&out[i9])
                    && parse_u8_imm(hi).is_some()
                    && parse_ld_pair(&out[i10]) == Some(("e", "a"))
                    && parse_ld_pair(&out[i11]) == Some(("hl", m_src))
                {
                    return Some(hi);
                }
                // Order B (#426): `ld hl, (m_src); ld a, (m_pos); ld d, 0xHH; ld e, a`
                if parse_ld_pair(&out[i8]) == Some(("hl", m_src))
                    && parse_ld_pair(&out[i9]) == Some(("a", m_pos))
                    && let Some(("d", hi)) = parse_ld_pair(&out[i10])
                    && parse_u8_imm(hi).is_some()
                    && parse_ld_pair(&out[i11]) == Some(("e", "a"))
                {
                    return Some(hi);
                }
                None
            })()
            && let Some(i12) = next_real_idx(&out, i11 + 1)
            && parse_ld_pair(&out[i12]) == Some(("bc", m_len))
            && let Some(i13) = next_real_idx(&out, i12 + 1)
            && is_trimmed_inst(&out[i13], "ldir")
            && let Some(i14) = next_real_idx(&out, i13 + 1)
            && out[i14]
                .split(';')
                .next()
                .is_some_and(|c| c.trim() == "ret")
        {
            let hi_str = hi_imm.to_string();
            out[i] = "    ld b, 0x00".to_string();
            out[i1] = "    ld l, a".to_string();
            out[i2] = "    ld a, c".to_string();
            out[i3] = "    or a".to_string();
            out[i4] = DELETED_LINE.to_string();
            out[i5] = DELETED_LINE.to_string();
            out[i6] = DELETED_LINE.to_string();
            // i7 stays `ret z`
            out[i8] = format!("    ld h, {hi_str}");
            out[i9] = "    ex de, hl".to_string();
            out[i10] = DELETED_LINE.to_string();
            out[i11] = DELETED_LINE.to_string();
            out[i12] = DELETED_LINE.to_string();
            // i13 stays `ldir`, i14 stays `ret`
            changed = true;
            i = i14 + 1;
            continue;
        }
        // Pattern N1 (#432.3): Page-aligned base `0xXX00 + u8` folding:
        //   ld l, r; ld h, 0x00; ld de, 0xXX00; add hl, de  (when DE is dead after)
        //   -> ld l, r; ld h, 0xXX  (-4 B, preserves DE!)
        if let Some(("l", r)) = parse_ld_pair(&out[i])
            && matches!(r, "a" | "b" | "c" | "d" | "e")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && parse_ld_pair(&out[i1]) == Some(("h", "0x00"))
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && let Some(("de", base_s)) = parse_ld_pair(&out[i2])
            && let Some(base_u16) = parse_u16_lit(base_s)
            && (base_u16 & 0x00FF) == 0
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "add hl, de")
            && is_reg8_dead_forward(&out, i3 + 1, "d")
            && is_reg8_dead_forward(&out, i3 + 1, "e")
        {
            let hi = (base_u16 >> 8) as u8;
            out[i1] = format!("    ld h, 0x{hi:02X}");
            out[i2] = DELETED_LINE.to_string();
            out[i3] = DELETED_LINE.to_string();
            changed = true;
            i = i3 + 1;
            continue;
        }
        // Pattern N2 (#432.2): Dead upper-byte `xor a` / 4x `rla` [/ `ld l, h; ld h, a`] in `(u16 >> 4) as u8`:
        if is_trimmed_inst(&out[i], "xor a")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && is_trimmed_inst(&out[i1], "add hl, hl")
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && is_trimmed_inst(&out[i2], "rla")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "add hl, hl")
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && is_trimmed_inst(&out[i4], "rla")
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && is_trimmed_inst(&out[i5], "add hl, hl")
            && let Some(i6) = next_real_idx(&out, i5 + 1)
            && is_trimmed_inst(&out[i6], "rla")
            && let Some(i7) = next_real_idx(&out, i6 + 1)
            && is_trimmed_inst(&out[i7], "add hl, hl")
            && let Some(i8) = next_real_idx(&out, i7 + 1)
            && is_trimmed_inst(&out[i8], "rla")
            && let Some(i9) = next_real_idx(&out, i8 + 1)
        {
            if parse_ld_pair(&out[i9]) == Some(("a", "h")) {
                // `xor a; (add hl, hl; rla)x4; ld a, h` -> `(add hl, hl)x4; ld a, h` (-5 B)
                out[i] = DELETED_LINE.to_string();
                out[i2] = DELETED_LINE.to_string();
                out[i4] = DELETED_LINE.to_string();
                out[i6] = DELETED_LINE.to_string();
                out[i8] = DELETED_LINE.to_string();
                changed = true;
                i = i9 + 1;
                continue;
            }
            if parse_ld_pair(&out[i9]) == Some(("l", "h"))
                && let Some(i10) = next_real_idx(&out, i9 + 1)
                && parse_ld_pair(&out[i10]) == Some(("h", "a"))
                && let Some(i11) = next_real_idx(&out, i10 + 1)
                && let Some((dst_r, "l")) = parse_ld_pair(&out[i11])
                && matches!(dst_r, "a" | "b" | "c" | "d" | "e")
                && (dst_r == "a" || is_reg8_dead_forward(&out, i11 + 1, "a"))
                && is_reg8_dead_forward(&out, i11 + 1, "h")
                && is_reg8_dead_forward(&out, i11 + 1, "l")
            {
                let dst_owned = dst_r.to_string();
                out[i] = DELETED_LINE.to_string();
                out[i2] = DELETED_LINE.to_string();
                out[i4] = DELETED_LINE.to_string();
                out[i6] = DELETED_LINE.to_string();
                out[i8] = DELETED_LINE.to_string();
                out[i9] = DELETED_LINE.to_string();
                out[i10] = DELETED_LINE.to_string();
                out[i11] = format!("    ld {dst_owned}, h");
                changed = true;
                i = i11 + 1;
                continue;
            }
        }
        // Pattern N3 (#432.1): Contiguous zero-init `xor a; ld hl, BASE; (ld (hl), a; inc hl) x N; ld (hl), a`
        // plus optional trailing `ld hl, 0x0000; ld (BASE + N + 1), hl` -> 10 B `djnz` loop when >= 6 bytes!
        if is_trimmed_inst(&out[i], "xor a")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && let Some(("hl", base_expr)) = parse_ld_pair(&out[i1])
            && !base_expr.starts_with('(')
            && let Some(mut cur) = next_real_idx(&out, i1 + 1)
            && parse_ld_pair(&out[cur]) == Some(("(hl)", "a"))
        {
            let base_owned = base_expr.to_string();
            let mut count: u16 = 1;
            let mut last_idx = cur;
            loop {
                let Some(ni) = next_real_idx(&out, cur + 1) else {
                    break;
                };
                if !is_trimmed_inst(&out[ni], "inc hl") {
                    break;
                }
                let Some(ns) = next_real_idx(&out, ni + 1) else {
                    break;
                };
                if parse_ld_pair(&out[ns]) != Some(("(hl)", "a")) {
                    break;
                }
                count += 1;
                cur = ns;
                last_idx = ns;
            }
            // Check optional trailing `ld hl, 0x0000; ld (BASE + count), hl`!
            let mut merged_word = false;
            if let Some(base_parsed) = parse_sym_plus_off(&base_owned)
                && let Some(w0) = next_real_idx(&out, last_idx + 1)
                && parse_ld_pair(&out[w0]) == Some(("hl", "0x0000"))
                && let Some(w1) = next_real_idx(&out, w0 + 1)
                && let Some((w_mem, "hl")) = parse_ld_pair(&out[w1])
                && let Some(inner) = w_mem.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
                && let Some((wsym, woff)) = parse_sym_plus_off(inner)
                && wsym == base_parsed.0
                && woff == base_parsed.1.wrapping_add(count)
            {
                count += 2;
                last_idx = w1;
                merged_word = true;
            }
            if (6..=255).contains(&count)
                && is_reg8_dead_forward(&out, last_idx + 1, "b")
                && (!merged_word
                    || (is_reg8_dead_forward(&out, last_idx + 1, "h")
                        && is_reg8_dead_forward(&out, last_idx + 1, "l")))
            {
                let lbl = format!("__aun_zrun_{i}");
                for line in out.iter_mut().take(last_idx + 1).skip(i1 + 1) {
                    *line = DELETED_LINE.to_string();
                }
                insertions.push((
                    i1,
                    vec![
                        format!("    ld b, 0x{count:02X}"),
                        format!("{lbl}:"),
                        "    ld (hl), a".to_string(),
                        "    inc hl".to_string(),
                        format!("    djnz {lbl}"),
                    ],
                ));
                changed = true;
                i = last_idx + 1;
                continue;
            }
        }
        // Pattern N4 (#431.2): Redundant `ld (hl), a; <1..3 non-A/HL/mem ops>; ld a, (hl)` -> drop reload (-1 B).
        if parse_ld_pair(&out[i]) == Some(("(hl)", "a")) {
            let mut k = i + 1;
            let mut steps = 0usize;
            while steps < 4 {
                let Some(nk) = next_real_idx(&out, k) else {
                    break;
                };
                if parse_ld_pair(&out[nk]) == Some(("a", "(hl)")) {
                    out[nk] = DELETED_LINE.to_string();
                    changed = true;
                    break;
                }
                // Only allow pure register ops on b/c/d/e that do not touch A, HL, or memory.
                let code = out[nk].split(';').next().unwrap_or("").trim();
                let safe_mid = if let Some((dst, src)) = parse_ld_pair(&out[nk]) {
                    matches!(dst, "b" | "c" | "d" | "e")
                        && (matches!(src, "a" | "b" | "c" | "d" | "e" | "h" | "l")
                            || parse_u8_imm(src).is_some())
                } else {
                    matches!(
                        code,
                        "inc b"
                            | "dec b"
                            | "inc c"
                            | "dec c"
                            | "inc d"
                            | "dec d"
                            | "inc e"
                            | "dec e"
                    )
                };
                if !safe_mid {
                    break;
                }
                k = nk + 1;
                steps += 1;
            }
        }
        // Pattern M3b (#422.3): Leaf `ldir` wrapper when `len` is already in `C` (not spilled):
        //   ld (m_pos), a; ld a, c; or a; ret z; ld (m_src), de; ld a, (m_pos);
        //   (ld d, 0xHH; ld e, a  OR  ld l, a; ld h, 0x00; ex de, hl; ld hl, BASE; add hl, de; ex de, hl);
        //   [optional: ld a, c]; ld hl, (m_src); ld b, 0x00; ldir; ret
        //   -> 14 B (page-aligned 0xHH00) or 18 B (general BASE), zero RAM spills!
        if let Some((m_pos, "a")) = parse_ld_pair(&out[i])
            && m_pos.starts_with("(__aun_ram")
            && let Some(i1) = next_real_idx(&out, i + 1)
            && parse_ld_pair(&out[i1]) == Some(("a", "c"))
            && let Some(i2) = next_real_idx(&out, i1 + 1)
            && is_trimmed_inst(&out[i2], "or a")
            && let Some(i3) = next_real_idx(&out, i2 + 1)
            && is_trimmed_inst(&out[i3], "ret z")
            && let Some(i4) = next_real_idx(&out, i3 + 1)
            && let Some((m_src, "de")) = parse_ld_pair(&out[i4])
            && m_src.starts_with("(__aun_ram")
            && let Some(i5) = next_real_idx(&out, i4 + 1)
            && parse_ld_pair(&out[i5]) == Some(("a", m_pos))
            && let Some(i6) = next_real_idx(&out, i5 + 1)
        {
            // Match either folded `ld d, 0xHH; ld e, a` or general `ld l, a; ld h, 0x00; ex de, hl; ld hl, BASE; add hl, de; ex de, hl`.
            let addr_match: Option<(Option<String>, Option<String>, usize)> =
                if let Some(("d", hi_imm)) = parse_ld_pair(&out[i6])
                    && parse_u8_imm(hi_imm).is_some()
                    && let Some(i7) = next_real_idx(&out, i6 + 1)
                    && parse_ld_pair(&out[i7]) == Some(("e", "a"))
                {
                    Some((Some(hi_imm.to_string()), None, i7))
                } else if parse_ld_pair(&out[i6]) == Some(("l", "a"))
                    && let Some(i7) = next_real_idx(&out, i6 + 1)
                    && parse_ld_pair(&out[i7]) == Some(("h", "0x00"))
                    && let Some(i8) = next_real_idx(&out, i7 + 1)
                    && is_trimmed_inst(&out[i8], "ex de, hl")
                    && let Some(i9) = next_real_idx(&out, i8 + 1)
                    && let Some(("hl", base_s)) = parse_ld_pair(&out[i9])
                    && !base_s.starts_with('(')
                    && let Some(i10) = next_real_idx(&out, i9 + 1)
                    && is_trimmed_inst(&out[i10], "add hl, de")
                    && let Some(i11) = next_real_idx(&out, i10 + 1)
                    && is_trimmed_inst(&out[i11], "ex de, hl")
                {
                    Some((None, Some(base_s.to_string()), i11))
                } else {
                    None
                };
            if let Some((hi_opt, base_opt, addr_end)) = addr_match
                && let Some(mut next_i) = next_real_idx(&out, addr_end + 1)
            {
                if parse_ld_pair(&out[next_i]) == Some(("a", "c"))
                    && let Some(ni) = next_real_idx(&out, next_i + 1)
                {
                    next_i = ni;
                }
                if parse_ld_pair(&out[next_i]) == Some(("hl", m_src))
                    && let Some(i_b0) = next_real_idx(&out, next_i + 1)
                    && parse_ld_pair(&out[i_b0]) == Some(("b", "0x00"))
                    && let Some(i_ldir) = next_real_idx(&out, i_b0 + 1)
                    && is_trimmed_inst(&out[i_ldir], "ldir")
                    && let Some(i_ret) = next_real_idx(&out, i_ldir + 1)
                    && out[i_ret]
                        .split(';')
                        .next()
                        .is_some_and(|c| c.trim() == "ret")
                {
                    out[i] = "    ld b, 0x00".to_string();
                    out[i1] = "    ld l, a".to_string();
                    out[i2] = "    ld a, c".to_string();
                    // Insert `or a` before `ret z` by replacing i2/i3:
                    out[i3] = "    or a".to_string();
                    out[i4] = "    ret z".to_string();
                    for item in out.iter_mut().take(i_ldir).skip(i5) {
                        *item = DELETED_LINE.to_string();
                    }
                    if let Some(hi_str) = hi_opt {
                        out[i5] = format!("    ld h, {hi_str}");
                        out[i6] = "    ex de, hl".to_string();
                    } else if let Some(base_str) = base_opt {
                        insertions.push((
                            i4,
                            vec![
                                "    ld h, 0x00".to_string(),
                                "    push de".to_string(),
                                format!("    ld de, {base_str}"),
                                "    add hl, de".to_string(),
                                "    ex de, hl".to_string(),
                                "    pop hl".to_string(),
                            ],
                        ));
                    }
                    changed = true;
                    i = i_ret + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    // Pattern L (#410.1): Late dead-register caching of repeatedly read spilled `u8` locals.
    // When `E` or `D` is completely untouched from the first `ld a, (__aun_ram + X)` read to
    // the end of a function (no calls, no jumps bypassing the first read, no writes or address-
    // taking of `(__aun_ram + X)`), insert `ld e, a` (1 B) after the first read and rewrite
    // all subsequent `ld a, (__aun_ram + X)` (3 B) to `ld a, e` (1 B), enabling `bit N, e`.
    if promote_late_dead_reg_u8_reads(&mut out, &mut insertions) {
        changed = true;
    }
    if strip_unused_push_pop_ix(&mut out) {
        changed = true;
    }
    let mut appended_helpers: Vec<String> = Vec::new();
    if outline_countdown_to_zero_helpers(&mut out, &mut appended_helpers) {
        changed = true;
    }

    if !changed {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }

    let mut final_lines: Vec<String> =
        Vec::with_capacity(out.len() + insertions.len() * 2 + appended_helpers.len());
    let mut ins_map: HashMap<usize, Vec<String>> = HashMap::new();
    for (idx, extra) in insertions {
        ins_map.entry(idx).or_default().extend(extra);
    }
    for (idx, l) in out.into_iter().enumerate() {
        if l != DELETED_LINE {
            final_lines.push(l);
        }
        if let Some(extra) = ins_map.remove(&idx) {
            final_lines.extend(extra);
        }
    }
    if !appended_helpers.is_empty() {
        // Insert right after the last `ret` so helpers always land in the code section
        // (before any trailing `.db`/`.dw` ROM data) and are unreachable by fallthrough.
        if let Some(last_ret) = final_lines
            .iter()
            .rposition(|l| l.split(';').next().unwrap_or("").trim() == "ret")
        {
            final_lines.splice((last_ret + 1)..(last_ret + 1), appended_helpers);
        } else {
            final_lines.extend(appended_helpers);
        }
    }
    (
        LineBuffer::from(LirLine::parse_legacy_lines(&final_lines)),
        true,
    )
}

fn parse_sym_plus_off(expr: &str) -> Option<(String, u16)> {
    let t = expr.trim();
    if let Some((sym, off_s)) = t.split_once('+') {
        let sym = sym.trim();
        let off = off_s.trim().parse::<u16>().ok().or_else(|| {
            off_s
                .trim()
                .strip_prefix("0x")
                .and_then(|h| u16::from_str_radix(h, 16).ok())
        })?;
        return Some((sym.to_string(), off));
    }
    if let Some(v) = parse_u16_lit(t) {
        return Some((String::new(), v));
    }
    if !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return Some((t.to_string(), 0));
    }
    None
}

/// #431.3: Removes unused `push ix` / `pop ix` pairs from functions that never touch `ix`/`ixh`/`ixl`
/// and have no inline asm, stack-pointer arithmetic, or external calls.
fn strip_unused_push_pop_ix(out: &mut [String]) -> bool {
    let mut fn_bounds: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_name: Option<String> = None;
    for (idx, line) in out.iter().enumerate() {
        if is_top_level_fn_label(line) {
            let lbl = line.trim().trim_end_matches(':');
            let is_intra = cur_name
                .as_deref()
                .is_some_and(|fn_n| super::is_intra_fn_label(lbl, Some(fn_n)));
            if !is_intra {
                if let Some(s) = cur_start {
                    fn_bounds.push((s, idx));
                }
                cur_start = Some(idx);
                cur_name = Some(lbl.to_string());
            }
        }
    }
    if let Some(s) = cur_start {
        fn_bounds.push((s, out.len()));
    }
    let mut any_changed = false;
    for (fn_s, fn_e) in fn_bounds {
        let Some(first_i) = next_real_idx(out, fn_s + 1) else {
            continue;
        };
        if first_i >= fn_e || !is_trimmed_inst(&out[first_i], "push ix") {
            continue;
        }
        let mut pop_idxs: Vec<usize> = Vec::new();
        let mut ok = true;
        for (idx, line) in out.iter().enumerate().take(fn_e).skip(first_i + 1) {
            let low = line.to_ascii_lowercase();
            let code = low.split(';').next().unwrap_or("").trim();
            if code.is_empty() || code == DELETED_LINE.trim() || code.ends_with(':') {
                continue;
            }
            if code == "pop ix" {
                pop_idxs.push(idx);
                continue;
            }
            if code.contains("ix")
                || code.contains("sp")
                || code.contains("__aun_asm_")
                || code.starts_with("call ")
                || code.starts_with("rst ")
            {
                ok = false;
                break;
            }
        }
        if !ok || pop_idxs.is_empty() {
            continue;
        }
        out[first_i] = DELETED_LINE.to_string();
        for pi in pop_idxs {
            out[pi] = DELETED_LINE.to_string();
        }
        any_changed = true;
    }
    any_changed
}

/// #430: Outlines repeated 16-bit and 8-bit countdown-to-zero idioms
/// (`if t != 0 { t -= 1; if t == 0 { ... } }`) to shared `__aun_dec16_z` (15 B) and
/// `__aun_dec8_z` (8 B) helpers when net code size strictly decreases.
fn outline_countdown_to_zero_helpers(
    out: &mut [String],
    appended_helpers: &mut Vec<String>,
) -> bool {
    let mut label_idx: HashMap<String, usize> = HashMap::new();
    for (idx, line) in out.iter().enumerate() {
        if let Some(lbl) = line.trim().strip_suffix(':') {
            label_idx.insert(lbl.to_string(), idx);
        }
    }
    let has_dec16 = label_idx.contains_key("__aun_dec16_z");
    let has_dec8 = label_idx.contains_key("__aun_dec8_z");

    // Map each line index to its enclosing function span `(fn_s, fn_e)` to check DE/HL liveness.
    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_s: Option<usize> = None;
    let mut cur_n: Option<String> = None;
    for (idx, line) in out.iter().enumerate() {
        if is_top_level_fn_label(line) {
            let lbl = line.trim().trim_end_matches(':');
            if !cur_n
                .as_deref()
                .is_some_and(|fn_n| super::is_intra_fn_label(lbl, Some(fn_n)))
            {
                if let Some(s) = cur_s {
                    fn_spans.push((s, idx));
                }
                cur_s = Some(idx);
                cur_n = Some(lbl.to_string());
            }
        }
    }
    if let Some(s) = cur_s {
        fn_spans.push((s, out.len()));
    }
    let de_dead_in_enclosing_fn = |pos: usize| -> bool {
        fn_spans
            .iter()
            .find(|&&(s, e)| pos >= s && pos < e)
            .is_some_and(|&(s, e)| {
                !out[s..e]
                    .iter()
                    .any(|l| inst_touches_reg_e_or_d(l, 'd') || inst_touches_reg_e_or_d(l, 'e'))
            })
    };

    // 1. Find all 16-bit countdown sites:
    //    ld hl, (ADDR); ld a, h; or l; (jr z, L | ret z); dec hl; ld (ADDR), hl; ld a, h; or l; (jr nz, L | ret nz)
    let mut dec16_sites: Vec<([usize; 9], String, String)> = Vec::new();
    let mut i = 0usize;
    while i < out.len() {
        if let Some(("hl", mem)) = parse_ld_pair(&out[i])
            && let Some(addr_inner) = mem.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
            && !matches!(addr_inner, "hl" | "de" | "bc")
            && !addr_inner.starts_with("ix")
            && !addr_inner.starts_with("iy")
            && let Some(i1) = next_real_idx(out, i + 1)
            && parse_ld_pair(&out[i1]) == Some(("a", "h"))
            && let Some(i2) = next_real_idx(out, i1 + 1)
            && is_trimmed_inst(&out[i2], "or l")
            && let Some(i3) = next_real_idx(out, i2 + 1)
            && let Some(br_kind) = {
                let c = out[i3].split(';').next().unwrap_or("").trim();
                if let Some(lbl) = c
                    .strip_prefix("jr z,")
                    .or_else(|| c.strip_prefix("jp z,"))
                    .map(str::trim)
                {
                    Some(Some(lbl.to_string()))
                } else if c == "ret z" {
                    Some(None)
                } else {
                    None
                }
            }
            && let Some(i4) = next_real_idx(out, i3 + 1)
            && is_trimmed_inst(&out[i4], "dec hl")
            && let Some(i5) = next_real_idx(out, i4 + 1)
            && parse_ld_pair(&out[i5]) == Some((mem, "hl"))
            && let Some(i6) = next_real_idx(out, i5 + 1)
            && parse_ld_pair(&out[i6]) == Some(("a", "h"))
            && let Some(i7) = next_real_idx(out, i6 + 1)
            && is_trimmed_inst(&out[i7], "or l")
            && let Some(i8) = next_real_idx(out, i7 + 1)
            && (match &br_kind {
                Some(lbl1) => out[i8]
                    .split(';')
                    .next()
                    .and_then(|c| {
                        let t = c.trim();
                        t.strip_prefix("jr nz,")
                            .or_else(|| t.strip_prefix("jp nz,"))
                    })
                    .is_some_and(|l| l.trim() == lbl1),
                None => out[i8]
                    .split(';')
                    .next()
                    .is_some_and(|c| c.trim() == "ret nz"),
            })
            && (de_dead_in_enclosing_fn(i)
                || (is_reg8_dead_forward(out, i8 + 1, "d")
                    && is_reg8_dead_forward(out, i8 + 1, "e")
                    && br_kind.as_deref().is_none_or(|lbl1| {
                        label_idx.get(lbl1).is_some_and(|&tidx| {
                            is_reg8_dead_forward(out, tidx + 1, "d")
                                && is_reg8_dead_forward(out, tidx + 1, "e")
                        })
                    })))
        {
            let tail_inst = match br_kind {
                Some(lbl1) => format!("    jp nz, {lbl1}"),
                None => "    ret nz".to_string(),
            };
            dec16_sites.push((
                [i, i1, i2, i3, i4, i5, i6, i7, i8],
                addr_inner.to_string(),
                tail_inst,
            ));
            i = i8 + 1;
            continue;
        }
        i += 1;
    }

    // 2. Find all 8-bit countdown sites:
    //    Form A (12 B): ld a, (ADDR); or a; jr z, L; dec a; ld (ADDR), a; jr nz, L (saves 4 B)
    //    Form B (10 B): ld hl, ADDR; ld a, (hl); or a; jr z, L; dec (hl); jr nz, L (saves 2 B)
    let mut dec8_sites: Vec<(Vec<usize>, String, String, usize)> = Vec::new();
    let mut j = 0usize;
    while j < out.len() {
        if let Some(("a", mem)) = parse_ld_pair(&out[j])
            && let Some(addr_inner) = mem.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
            && !matches!(addr_inner, "hl" | "de" | "bc")
            && !addr_inner.starts_with("ix")
            && !addr_inner.starts_with("iy")
            && let Some(j1) = next_real_idx(out, j + 1)
            && is_trimmed_inst(&out[j1], "or a")
            && let Some(j2) = next_real_idx(out, j1 + 1)
            && let Some(lbl1) = out[j2]
                .split(';')
                .next()
                .and_then(|c| {
                    let t = c.trim();
                    t.strip_prefix("jr z,").or_else(|| t.strip_prefix("jp z,"))
                })
                .map(str::trim)
            && let Some(j3) = next_real_idx(out, j2 + 1)
            && is_trimmed_inst(&out[j3], "dec a")
            && let Some(j4) = next_real_idx(out, j3 + 1)
            && parse_ld_pair(&out[j4]) == Some((mem, "a"))
            && let Some(j5) = next_real_idx(out, j4 + 1)
            && let Some(lbl2) = out[j5]
                .split(';')
                .next()
                .and_then(|c| {
                    let t = c.trim();
                    t.strip_prefix("jr nz,")
                        .or_else(|| t.strip_prefix("jp nz,"))
                })
                .map(str::trim)
            && lbl1 == lbl2
            && is_reg8_dead_forward(out, j5 + 1, "h")
            && is_reg8_dead_forward(out, j5 + 1, "l")
            && label_idx.get(lbl1).is_some_and(|&tidx| {
                is_reg8_dead_forward(out, tidx + 1, "h") && is_reg8_dead_forward(out, tidx + 1, "l")
            })
        {
            dec8_sites.push((
                vec![j, j1, j2, j3, j4, j5],
                addr_inner.to_string(),
                lbl1.to_string(),
                4,
            ));
            j = j5 + 1;
            continue;
        }
        if let Some(("hl", addr_expr)) = parse_ld_pair(&out[j])
            && !addr_expr.starts_with('(')
            && let Some(j1) = next_real_idx(out, j + 1)
            && parse_ld_pair(&out[j1]) == Some(("a", "(hl)"))
            && let Some(j2) = next_real_idx(out, j1 + 1)
            && is_trimmed_inst(&out[j2], "or a")
            && let Some(j3) = next_real_idx(out, j2 + 1)
            && let Some(lbl1) = out[j3]
                .split(';')
                .next()
                .and_then(|c| {
                    let t = c.trim();
                    t.strip_prefix("jr z,").or_else(|| t.strip_prefix("jp z,"))
                })
                .map(str::trim)
            && let Some(j4) = next_real_idx(out, j3 + 1)
            && is_trimmed_inst(&out[j4], "dec (hl)")
            && let Some(j5) = next_real_idx(out, j4 + 1)
            && let Some(lbl2) = out[j5]
                .split(';')
                .next()
                .and_then(|c| {
                    let t = c.trim();
                    t.strip_prefix("jr nz,")
                        .or_else(|| t.strip_prefix("jp nz,"))
                })
                .map(str::trim)
            && lbl1 == lbl2
        {
            dec8_sites.push((
                vec![j, j1, j2, j3, j4, j5],
                addr_expr.to_string(),
                lbl1.to_string(),
                2,
            ));
            j = j5 + 1;
            continue;
        }
        j += 1;
    }

    let mut changed = false;
    // 16-bit helper is 15 B; each site saves 7 B -> profitable at >= 3 sites (or >= 1 if already present).
    if dec16_sites.len() >= if has_dec16 { 1 } else { 3 } {
        for (idxs, addr, tail_inst) in dec16_sites {
            out[idxs[0]] = format!("    ld hl, {addr}");
            out[idxs[1]] = "    call __aun_dec16_z".to_string();
            out[idxs[2]] = tail_inst;
            for &k in &idxs[3..] {
                out[k] = DELETED_LINE.to_string();
            }
        }
        if !has_dec16 {
            appended_helpers.extend([
                String::new(),
                "__aun_dec16_z:".to_string(),
                "    ld e, (hl)".to_string(),
                "    inc hl".to_string(),
                "    ld d, (hl)".to_string(),
                "    ld a, d".to_string(),
                "    or e".to_string(),
                "    jr z, __aun_dec16_nz".to_string(),
                "    dec de".to_string(),
                "    ld (hl), d".to_string(),
                "    dec hl".to_string(),
                "    ld (hl), e".to_string(),
                "    ld a, d".to_string(),
                "    or e".to_string(),
                "    ret".to_string(),
                "__aun_dec16_nz:".to_string(),
                "    inc a".to_string(),
                "    ret".to_string(),
            ]);
        }
        changed = true;
    }

    // 8-bit helper is 8 B; outline when total byte savings > 8 (or >= 1 site if already present).
    let dec8_savings: usize = dec8_sites.iter().map(|s| s.3).sum();
    if (!has_dec8 && dec8_savings > 8) || (has_dec8 && !dec8_sites.is_empty()) {
        for (idxs, addr, lbl, _) in dec8_sites {
            out[idxs[0]] = format!("    ld hl, {addr}");
            out[idxs[1]] = "    call __aun_dec8_z".to_string();
            out[idxs[2]] = format!("    jp nz, {lbl}");
            for &k in &idxs[3..] {
                out[k] = DELETED_LINE.to_string();
            }
        }
        if !has_dec8 {
            appended_helpers.extend([
                String::new(),
                "__aun_dec8_z:".to_string(),
                "    ld a, (hl)".to_string(),
                "    or a".to_string(),
                "    jr z, __aun_dec8_nz".to_string(),
                "    dec (hl)".to_string(),
                "    ret".to_string(),
                "__aun_dec8_nz:".to_string(),
                "    inc a".to_string(),
                "    ret".to_string(),
            ]);
        }
        changed = true;
    }

    changed
}

fn is_top_level_fn_label(line: &str) -> bool {
    let t = line.trim();
    if !t.ends_with(':') || line.starts_with(' ') || line.starts_with('\t') {
        return false;
    }
    let name = &t[..t.len() - 1];
    !name.is_empty()
        && !name.starts_with('.')
        && !name.contains("_bb")
        && !name.contains("_cmp_")
        && !name.contains("_ovf_")
        && !name.contains("_tail")
}

fn inst_touches_reg_e_or_d(t: &str, reg: char) -> bool {
    let low = t.to_ascii_lowercase();
    let code = low.split(';').next().unwrap_or("").trim();
    if code.is_empty() || code.ends_with(':') {
        return false;
    }
    let mut parts = code.splitn(2, char::is_whitespace);
    let op = parts.next().unwrap_or("");
    let args = parts.next().unwrap_or("").trim();
    if matches!(
        op,
        "call" | "rst" | "exx" | "ldir" | "lddr" | "ldi" | "ldd" | "cpir" | "cpdr" | "djnz"
    ) {
        return true;
    }
    if op == "ex" && args.contains("de") {
        return true;
    }
    if op == "ret" {
        // Check `@live=` annotation if present.
        if let Some(live_part) = low.split("@live=").nth(1) {
            return live_part
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|tok| tok == "de" || tok.len() == 1 && tok.starts_with(reg));
        }
        return false;
    }
    // Check all register tokens in `args`.
    for tok in args.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if tok == "de" || (tok.len() == 1 && tok.starts_with(reg)) {
            return true;
        }
    }
    false
}

fn inst_overwrites_a_without_reading(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    let code = low.split(';').next().unwrap_or("").trim();
    if code.is_empty() || code.ends_with(':') {
        return false;
    }
    if code == "xor a" {
        return true;
    }
    if let Some(("a", src)) = parse_ld_pair(line) {
        return !src.eq_ignore_ascii_case("a");
    }
    false
}

fn reg_a_dead_at_idx(out: &[String], start: usize, fn_e: usize) -> bool {
    let mut k = start;
    while k < fn_e {
        let low = out[k].to_ascii_lowercase();
        let code = low.split(';').next().unwrap_or("").trim();
        if code.is_empty() || code == DELETED_LINE.trim() || code.ends_with(':') {
            k += 1;
            continue;
        }
        if inst_overwrites_a_without_reading(&out[k]) {
            return true;
        }
        let op = code.split_whitespace().next().unwrap_or("");
        if op == "ret" {
            if let Some(live_part) = low.split("@live=").nth(1) {
                return !live_part
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|tok| tok == "a" || tok == "af");
            }
            return false;
        }
        // Any instruction that might read A or branch conservatively stops the scan.
        let args = code.strip_prefix(op).unwrap_or("").trim();
        let reads_a = matches!(
            op,
            "and"
                | "or"
                | "xor"
                | "cp"
                | "add"
                | "adc"
                | "sub"
                | "sbc"
                | "inc"
                | "dec"
                | "rla"
                | "rra"
                | "rlca"
                | "rrca"
                | "cpl"
                | "neg"
                | "daa"
                | "call"
                | "jp"
                | "jr"
                | "djnz"
                | "rst"
                | "out"
                | "push"
        ) || args
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .any(|tok| tok == "a" || tok == "af");
        if reads_a {
            return false;
        }
        k += 1;
    }
    false
}

fn promote_late_dead_reg_u8_reads(
    out: &mut [String],
    insertions: &mut Vec<(usize, Vec<String>)>,
) -> bool {
    let mut fn_bounds: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_name: Option<String> = None;
    for (idx, line) in out.iter().enumerate() {
        if is_top_level_fn_label(line) {
            let lbl = line.trim().trim_end_matches(':');
            let is_intra = cur_name
                .as_deref()
                .is_some_and(|fn_n| super::is_intra_fn_label(lbl, Some(fn_n)));
            if !is_intra {
                if let Some(s) = cur_start {
                    fn_bounds.push((s, idx));
                }
                cur_start = Some(idx);
                cur_name = Some(lbl.to_string());
            }
        }
    }
    if let Some(s) = cur_start {
        fn_bounds.push((s, out.len()));
    }

    let mut any_changed = false;
    for (fn_s, fn_e) in fn_bounds {
        // Map every label inside this function to its line index.
        let mut label_idx: HashMap<String, usize> = HashMap::new();
        for (idx, line) in out.iter().enumerate().take(fn_e).skip(fn_s) {
            let t = line.trim();
            if let Some(lbl) = t.strip_suffix(':') {
                label_idx.insert(lbl.to_string(), idx);
            }
        }
        // Collect `ld a, (__aun_ram...)` read positions grouped by memory operand.
        let mut mem_reads: HashMap<String, Vec<usize>> = HashMap::new();
        let mut mem_order: Vec<String> = Vec::new();
        for (idx, line) in out.iter().enumerate().take(fn_e).skip(fn_s) {
            if let Some(("a", mem)) = parse_ld_pair(line)
                && mem.starts_with("(__aun_ram")
                && mem.ends_with(')')
            {
                let entry = mem_reads.entry(mem.to_string()).or_default();
                if entry.is_empty() {
                    mem_order.push(mem.to_string());
                }
                entry.push(idx);
            }
        }

        let mut used_regs = [false; 2]; // [e, d]
        for mem in mem_order {
            let reads = &mem_reads[&mem];
            if reads.len() < 3 {
                continue;
            }
            let first = reads[0];
            let last_read = *reads.last().unwrap();
            // Compute the latest `cache_pos <= first` that dominates all reads (#410.1, #428):
            // pull `cache_pos` backward over any jump `[fn_s..cache_pos)` that lands inside
            // `(cache_pos..=last_read]` or any jump `[cache_pos..fn_e)` that jumps before `cache_pos`.
            let mut cache_pos = first;
            let mut cfg_ok = true;
            for _ in 0..16 {
                let mut pulled = cache_pos;
                for (idx, line) in out.iter().enumerate().take(fn_e).skip(fn_s) {
                    let code = line.split(';').next().unwrap_or("").trim();
                    let target = if let Some(rest) = code.strip_prefix("jr ") {
                        rest.rsplit(',').next().map(str::trim)
                    } else if let Some(rest) = code.strip_prefix("jp ") {
                        rest.rsplit(',').next().map(str::trim)
                    } else {
                        code.strip_prefix("djnz ").map(str::trim)
                    };
                    if let Some(lbl) = target {
                        if let Some(&tidx) = label_idx.get(lbl) {
                            if idx < pulled && tidx > pulled && tidx <= last_read {
                                pulled = idx;
                            }
                            if idx >= pulled && tidx < pulled {
                                pulled = tidx;
                            }
                        } else if idx >= pulled {
                            // External tail-call jump inside suffix: may read D/E as arguments.
                            cfg_ok = false;
                            break;
                        }
                    }
                    if idx >= pulled && line.contains("__aun_asm_") {
                        cfg_ok = false;
                        break;
                    }
                }
                if !cfg_ok || pulled == cache_pos {
                    break;
                }
                cache_pos = pulled;
            }
            if !cfg_ok || cache_pos <= fn_s {
                continue;
            }
            // Verify `mem` is never written in `[cache_pos..fn_e)` or address-taken anywhere.
            let raw_sym = &mem[1..mem.len() - 1];
            let mem_modified_or_escaped = out[fn_s..fn_e].iter().enumerate().any(|(off, line)| {
                let idx = fn_s + off;
                let code = line.split(';').next().unwrap_or("").trim();
                if code.contains(raw_sym) && !code.contains(&mem) {
                    return true;
                }
                if idx >= cache_pos
                    && let Some((dst, _)) = parse_ld_pair(line)
                    && dst == mem
                {
                    return true;
                }
                false
            });
            if mem_modified_or_escaped {
                continue;
            }
            // Pick a completely dead register (`e` or `d`) across `[cache_pos..fn_e)`.
            let mut chosen: Option<(usize, char)> = None;
            for (ri, rch) in [(0, 'e'), (1, 'd')] {
                if !used_regs[ri]
                    && !out[cache_pos..fn_e]
                        .iter()
                        .any(|l| inst_touches_reg_e_or_d(l, rch))
                {
                    chosen = Some((ri, rch));
                    break;
                }
            }
            let Some((ri, rch)) = chosen else {
                continue;
            };
            if cache_pos == first {
                used_regs[ri] = true;
                insertions.push((first, vec![format!("    ld {rch}, a")]));
                for &ridx in &reads[1..] {
                    out[ridx] = format!("    ld a, {rch}");
                }
                any_changed = true;
            } else {
                // #428: Find a safe point at or just before `cache_pos` (same basic block) where
                // `A` is dead (so `ld a, (mem); ld {rch}, a` preserves all live registers & flags),
                // or right after `ld (mem), a` (where `A` already holds `mem`, needing only `ld {rch}, a`).
                let mut hoist_site: Option<(usize, Vec<String>)> = None;
                let mut probe = cache_pos;
                while probe > fn_s {
                    if out[probe].trim().ends_with(':') {
                        if reg_a_dead_at_idx(out, probe + 1, fn_e) {
                            hoist_site = Some((
                                probe,
                                vec![format!("    ld a, {mem}"), format!("    ld {rch}, a")],
                            ));
                        }
                        break;
                    }
                    if reg_a_dead_at_idx(out, probe, fn_e) {
                        hoist_site = Some((
                            probe - 1,
                            vec![format!("    ld a, {mem}"), format!("    ld {rch}, a")],
                        ));
                        break;
                    }
                    let prev = probe - 1;
                    if prev > fn_s
                        && parse_ld_pair(&out[prev]) == Some((mem.as_str(), "a"))
                        && !inst_touches_reg_e_or_d(&out[prev], rch)
                    {
                        hoist_site = Some((prev, vec![format!("    ld {rch}, a")]));
                        break;
                    }
                    if prev <= fn_s
                        || out[prev].trim().ends_with(':')
                        || inst_touches_reg_e_or_d(&out[prev], rch)
                    {
                        break;
                    }
                    let pcode = out[prev].split(';').next().unwrap_or("").trim();
                    if pcode.starts_with("jr ")
                        || pcode.starts_with("jp ")
                        || pcode.starts_with("ret")
                    {
                        break;
                    }
                    probe = prev;
                }
                let Some((ins_after, ins_lines)) = hoist_site else {
                    continue;
                };
                used_regs[ri] = true;
                insertions.push((ins_after, ins_lines));
                for &ridx in reads {
                    out[ridx] = format!("    ld a, {rch}");
                }
                any_changed = true;
            }
            // Fold `ld a, {rch}; and (1<<bit); jr/jp/ret z|nz` -> `bit {bit}, {rch}` (-1 B each)
            // whenever `A` is dead on both fallthrough and branch target.
            for &ridx in reads {
                if out[ridx].trim() != format!("ld a, {rch}") {
                    continue;
                }
                let Some(i_and) = next_real_idx(out, ridx + 1) else {
                    continue;
                };
                if i_and >= fn_e {
                    continue;
                }
                let and_code = out[i_and].split(';').next().unwrap_or("").trim();
                let Some(mask_s) = and_code.strip_prefix("and ") else {
                    continue;
                };
                let Some((mask, _)) = parse_u8_imm(mask_s.trim()) else {
                    continue;
                };
                if mask.count_ones() != 1 {
                    continue;
                }
                let Some(i_br) = next_real_idx(out, i_and + 1) else {
                    continue;
                };
                if i_br >= fn_e {
                    continue;
                }
                let br_code = out[i_br].split(';').next().unwrap_or("").trim();
                let br_target: Option<Option<&str>> =
                    if let Some(rest) = br_code.strip_prefix("jr z,") {
                        Some(Some(rest.trim()))
                    } else if let Some(rest) = br_code.strip_prefix("jr nz,") {
                        Some(Some(rest.trim()))
                    } else if let Some(rest) = br_code.strip_prefix("jp z,") {
                        Some(Some(rest.trim()))
                    } else if let Some(rest) = br_code.strip_prefix("jp nz,") {
                        Some(Some(rest.trim()))
                    } else if br_code == "ret z" || br_code == "ret nz" {
                        Some(None)
                    } else {
                        None
                    };
                let Some(target_opt) = br_target else {
                    continue;
                };
                let fall_dead = reg_a_dead_at_idx(out, i_br + 1, fn_e);
                let target_dead = match target_opt {
                    None => {
                        let low = out[i_br].to_ascii_lowercase();
                        low.split("@live=").nth(1).is_some_and(|lp| {
                            !lp.split(|c: char| !c.is_ascii_alphanumeric())
                                .any(|tok| tok == "a" || tok == "af")
                        })
                    }
                    Some(lbl) => label_idx
                        .get(lbl)
                        .is_some_and(|&tidx| reg_a_dead_at_idx(out, tidx + 1, fn_e)),
                };
                if fall_dead && target_dead {
                    let bit = mask.trailing_zeros();
                    out[ridx] = DELETED_LINE.to_string();
                    out[i_and] = format!("    bit {bit}, {rch}");
                    any_changed = true;
                }
            }
        }
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::super::optimize_asm;

    #[test]
    fn issues407_409_410_extended_z80_peepholes() {
        let asm = "\
test_fn:
    ; #409.2: ld hl, imm; inc hl; inc hl; push hl; pop ix -> ld ix, imm+2
    ld hl, 0xFE68
    inc hl
    inc hl
    push hl
    pop ix
    ; #410.2: duplicate ld hl, (addr) right after push hl; pop ix
    ld hl, (__aun_ram + 554)
    push hl
    pop ix
    ld hl, (__aun_ram + 554)
    ld (hl), b
    ; #407.2: u16 compare-and-subtract fusion
test_fn_bb20:
    ld hl, (__aun_ram + 559)
    ld de, (__aun_ram + 561)
    or a
    sbc hl, de
    jr nc, test_fn_bb21
    jr test_fn_bb22
test_fn_bb21:
    ld hl, (__aun_ram + 559)
    or a
    sbc hl, de
    ld (__aun_ram + 559), hl
    inc c
    jp test_fn_bb20
test_fn_bb22:
    ; #410.3: short-circuit 0/1 materialization
    ld a, (__aun_ram + 556)
    and 0x10
    ld a, 0x01
    jr nz, test_fn_cmp_2
    xor a
test_fn_cmp_2:
    ld b, a
    jr test_fn_bb25
test_fn_bb66:
    ld b, 0x00
    jr test_fn_bb25
test_fn_bb65:
    ld b, 0x01
test_fn_bb25:
    ld a, b
    ret ; @live=a
";
        let opt = optimize_asm(asm);
        assert!(
            opt.contains("ld ix, 0xFE6A"),
            "issue #409.2: expected ld ix, 0xFE6A:\n{opt}"
        );
        assert_eq!(
            opt.matches("ld hl, (__aun_ram + 554)").count(),
            1,
            "issue #410.2: expected redundant ld hl, (__aun_ram + 554) eliminated:\n{opt}"
        );
        assert_eq!(
            opt.matches("sbc hl, de").count(),
            1,
            "issue #407.2: expected duplicate sbc hl, de in bb21 eliminated:\n{opt}"
        );
        assert!(
            !opt.contains("test_fn_cmp_2"),
            "issue #410.3: expected short-circuit cmp_2 label collapsed:\n{opt}"
        );
    }

    #[test]
    fn issue410_1_promotes_late_dead_e_for_repeated_spilled_u8_reads() {
        let asm = "\
_hud_poll_controls:
    ld (__aun_ram + 556), a
    call some_early_helper
_hud_poll_controls_bb5:
    ld a, (__aun_ram + 556)
    and 0x01
    jr z, _hud_poll_controls_bb6
    ld b, 0x01
_hud_poll_controls_bb6:
    ld a, (__aun_ram + 556)
    and 0x02
    jr z, _hud_poll_controls_bb7
    ld c, 0x01
_hud_poll_controls_bb7:
    ld a, (__aun_ram + 556)
    and 0x04
    jr z, _hud_poll_controls_bb8
    ld (ix + 0), b
_hud_poll_controls_bb8:
    ld a, (__aun_ram + 556)
    and 0x08
    jr z, _hud_poll_controls_bb9
    ld (ix + 1), c
_hud_poll_controls_bb9:
    ret ; @live=a
";
        let opt = optimize_asm(asm);
        assert_eq!(
            opt.matches("ld a, (__aun_ram + 556)").count(),
            1,
            "issue #410.1: expected only 1 RAM load of (__aun_ram + 556) after caching in E:\n{opt}"
        );
        assert!(
            opt.contains("ld e, a"),
            "issue #410.1: expected ld e, a after first load:\n{opt}"
        );
    }

    #[test]
    fn issue422_hud_put_str_ldir_collapses_to_14_bytes() {
        let asm = "\
hud_put_str:
    ld (__aun_ram + 556), a
    ld (__aun_ram + 554), de
    ld l, c
    ld h, 0x00
    ld (__aun_ram + 557), hl
    ld a, h
    or l
    ret z
    ld hl, (__aun_ram + 554)
    ld a, (__aun_ram + 556)
    ld l, a
    ld h, 0x00
    ex de, hl
    ld hl, 0xF100
    add hl, de
    ex de, hl
    ld hl, (__aun_ram + 554)
    ld bc, (__aun_ram + 557)
    ldir
    ret ; @live=
";
        let opt = optimize_asm(asm);
        assert!(
            !opt.contains("__aun_ram"),
            "issue #422: expected zero RAM spills in hud_put_str:\n{opt}"
        );
        assert!(
            opt.contains("ld b, 0x00")
                && opt.contains("ld l, a")
                && opt.contains("ld a, c")
                && opt.contains("or a")
                && opt.contains("ret z")
                && opt.contains("ld h, 0xF1")
                && opt.contains("ex de, hl")
                && opt.contains("ldir"),
            "issue #422: expected ideal 14-byte ldir sequence:\n{opt}"
        );
    }

    #[test]
    fn issue409_3_page_aligned_inc_l_after_reg_cache_and_gpr_start() {
        let asm = "\
hand_bb36:
    ld l, c
    ld h, 0xF1
    ld (hl), 0x5B
    ld a, c
    add a, 0x01
    ld l, a
    ld (hl), d
    ld a, c
    add a, 0x02
    ld l, a
    ld (hl), e
    ld a, c
    add a, 0x03
    ld l, a
    ld h, 0xF1
    ld (hl), 0x5D
    ret ; @live=
";
        let opt = optimize_asm(asm);
        assert_eq!(
            opt.matches("inc l").count(),
            3,
            "issue #409.3: expected 3 inc l steps across page-aligned stores:\n{opt}"
        );
    }

    #[test]
    fn issues407_and_408_codegen_u32_hi_zero_and_direct_ix_5arg_call() {
        let src = r#"
#[inline(never)]
fn fill_box(x: u8, y: u8, w: u8, h: u8, c: u8) -> u8 {
    x +% y +% w +% h +% c
}

#[inline(never)]
pub fn check_u32_small(v: u32) -> u8 {
    if v <= 0xFFFFu32 {
        1u8
    } else {
        0u8
    }
}

#[inline(never)]
pub fn draw_boxes(boxes: &[[u8; 5]; 5]) -> u8 {
    let mut acc: u8 = 0u8;
    for i in 0u8..5u8 {
        let b = &boxes[i];
        acc = acc +% fill_box(b[0], b[1], b[2], b[3], b[4]);
    }
    acc
}

pub fn main() -> u8 {
    let boxes: [[u8; 5]; 5] = [[1, 2, 3, 4, 5]; 5];
    check_u32_small(100u32) +% draw_boxes(&boxes)
}
"#;
        let mut program = aun_front::compile_str(0, src).expect("compile");
        program.opt_goal = aun_ir::OptGoal::Size;
        let out = crate::compile_z80_with_options(&program, &[], crate::CompileOptions::release())
            .expect("z80");
        let asm = &out.asm_listing;
        assert!(
            !asm.contains("0xFFFF"),
            "issue #407: u32 <= 0xFFFF should lower to hi == 0 without 0xFFFF literal:\n{asm}"
        );
        assert!(
            !asm.contains("ex (sp), hl"),
            "issue #408: 5-arg struct-field call should load directly from (ix + d) without ex (sp), hl:\n{asm}"
        );
    }

    #[test]
    fn issues413_414_415_417_peepholes_and_divrem_fusion() {
        let asm = "\
hud_ops:
    ; #413: u32 while rem >= p10 { rem -= p10; c += 1 } with C live!
hud_ops_bb5:
    ld hl, (__aun_ram + 558)
    ld de, (__aun_ram + 562)
    or a
    sbc hl, de
    ld hl, (__aun_ram + 560)
    ld de, (__aun_ram + 564)
    sbc hl, de
    jr nc, hud_ops_bb6
    jr hud_ops_bb7
hud_ops_bb6:
    ld hl, (__aun_ram + 558)
    ld de, (__aun_ram + 562)
    or a
    sbc hl, de
    ld (__aun_ram + 558), hl
    ld hl, (__aun_ram + 560)
    ld de, (__aun_ram + 564)
    sbc hl, de
    ld (__aun_ram + 560), hl
    inc c
    jr hud_ops_bb5
hud_ops_bb7:
    ; #414.2: redundant push hl; push ix; pop hl; ...; pop hl
    push hl
    pop ix
    ld hl, 0xF100
    push hl
    push ix
    pop hl
    ld de, 0x0024
    add hl, de
    ex de, hl
    pop hl
    ; #414.3a: ld l, a; ld h, 0xF1; ld (hl), b; inc a; ld l, a; ld h, 0xF1 -> inc l
    ld l, a
    ld h, 0xF1
    ld (hl), b
    inc a
    ld l, a
    ld h, 0xF1
    ld (hl), c
    ; #414.3b: ld c, a; cp 0x64; jr nc, hud_ops_bb8; hud_ops_bb8: ld a, c
    ld a, b
    ld c, a
    cp 0x64
    jr nc, hud_ops_bb8
    ret ; @live=c
hud_ops_bb8:
    ld a, c
    ; #414.4: ld d, b; ld e, c; ld (hl), e; inc hl; ld (hl), d
    ld d, b
    ld e, c
    ld (hl), e
    inc hl
    ld (hl), d
    ; #415.2: HL == 0xFFFF, A == 0xFF, contiguous byte stores -> ld (addr), hl
    ld hl, 0xFFFF
    ld (0xF154), hl
    ld a, 0xFF
    ld (0xF156), a
    ld (0xF157), a
    ld (0xF158), a
    ret ; @live=a
";
        let opt = optimize_asm(asm);
        assert_eq!(
            opt.matches("sbc hl, de").count(),
            2,
            "issue #413: expected duplicate u32 sbc hl, de in bb6 fused via push hl/pop de:\n{opt}"
        );
        assert!(
            opt.contains("ld (__aun_ram + 558), de"),
            "issue #413: expected ld (__aun_ram + 558), de:\n{opt}"
        );
        assert!(
            !opt.contains("\n    push ix"),
            "issue #414.2: expected push ix eliminated:\n{opt}"
        );
        assert!(
            opt.contains("\n    inc l"),
            "issue #414.3a: expected inc l:\n{opt}"
        );
        assert!(
            !opt.contains("\n    ld a, c"),
            "issue #414.3b: expected redundant ld a, c eliminated:\n{opt}"
        );
        assert!(
            opt.contains("\n    ld (hl), c")
                && opt.contains("\n    ld (hl), b")
                && !opt.contains("\n    ld d, b"),
            "issue #414.4: expected direct ld (hl), c / ld (hl), b:\n{opt}"
        );
        assert!(
            opt.contains("\n    ld (0xF156), hl") && !opt.contains("\n    ld (0xF157), a"),
            "issue #415.2: expected contiguous 0xFF pair coalesced to ld (0xF156), hl:\n{opt}"
        );

        // #417: u16 div + `rem_sec -% (mins as u16) *% 60` fused into single __aun_udiv16!
        let src = r#"
#[inline(never)]
pub fn fmt_time(rem_sec: u16) -> u8 {
    let mins: u8 = (rem_sec / 60u16) as u8;
    let secs: u8 = (rem_sec -% (mins as u16) *% 60u16) as u8;
    mins +% secs
}
pub fn main() -> u8 {
    fmt_time(125u16)
}
"#;
        let mut prog = aun_front::compile_str(0, src).expect("front");
        prog.opt_goal = aun_ir::OptGoal::Size;
        let out = crate::compile_z80_with_options(&prog, &[], crate::CompileOptions::release())
            .expect("z80");
        let fn_start = out.asm_listing.find("fmt_time:").unwrap();
        let fn_end = out.asm_listing[fn_start..]
            .find("\nmain:")
            .map(|o| fn_start + o)
            .unwrap();
        let fn_asm = &out.asm_listing[fn_start..fn_end];
        assert_eq!(
            fn_asm.matches("call __aun_udivmod16").count(),
            1,
            "issue #417: expected single fused __aun_udivmod16 call:\n{fn_asm}"
        );
        assert!(
            !fn_asm.contains("call __aun_udiv16") && !fn_asm.contains("call __aun_mul16"),
            "issue #417: expected no separate div or multiply for remainder:\n{fn_asm}"
        );
    }

    #[test]
    fn issues426_427_428_ldir_tail_loop_and_multi_block_joy_bit_cache() {
        // #426: exact 32 B hud_put_str (src loaded before pos) collapses to 14 B with zero spills!
        let asm426 = "\
hud_put_str:
    ld (__aun_ram + 556), a
    ld (__aun_ram + 554), de
    ld l, c
    ld h, 0x00
    ld (__aun_ram + 557), hl
    ld a, h
    or l
    ret z
    ld hl, (__aun_ram + 554)
    ld a, (__aun_ram + 556)
    ld d, 0xF1
    ld e, a
    ld bc, (__aun_ram + 557)
    ldir
    ret ; @live=
";
        let opt426 = optimize_asm(asm426);
        assert!(
            !opt426.contains("__aun_ram")
                && opt426.contains("ld b, 0x00")
                && opt426.contains("ld h, 0xF1")
                && opt426.contains("ex de, hl")
                && opt426.contains("ldir"),
            "issue #426: expected zero-spill 14 B ldir:\n{opt426}"
        );

        // #427.2: identical multi-block carry loops (bb33 and bb11) merge via jr/jp!
        let asm427 = "\
hud_score_digits_add_u16:
    or a
    jr z, hud_score_digits_add_u16_bb10
    ld b, 0x04
hud_score_digits_add_u16_bb33:
    ld a, (ix + 0)
    add a, c
    cp 0x0A
    jr c, hud_score_digits_add_u16_bb34
    sub 0x0A
    ld c, 0x01
    jr hud_score_digits_add_u16_bb35
hud_score_digits_add_u16_bb34:
    ld c, 0x00
hud_score_digits_add_u16_bb35:
    ld (ix + 0), a
    dec ix
    djnz hud_score_digits_add_u16_bb33
    pop ix
    ret ; @live=
hud_score_digits_add_u16_bb10:
    ld b, 0x08
hud_score_digits_add_u16_bb11:
    ld a, (ix + 0)
    add a, c
    cp 0x0A
    jr c, hud_score_digits_add_u16_bb12
    sub 0x0A
    ld c, 0x01
    jr hud_score_digits_add_u16_bb13
hud_score_digits_add_u16_bb12:
    ld c, 0x00
hud_score_digits_add_u16_bb13:
    ld (ix + 0), a
    dec ix
    djnz hud_score_digits_add_u16_bb11
    pop ix
    ret ; @live=
";
        let opt427 = optimize_asm(asm427);
        assert_eq!(
            opt427.matches("djnz ").count(),
            1,
            "issue #427.2: expected identical carry loops bb33/bb11 merged into a single loop:\n{opt427}"
        );

        // #428: multi-block if-else chain caches joy in dead E and folds 6x `bit N, e`!
        let asm428 = "\
_hud_poll_controls:
    ld (__aun_ram + 556), a
    call _read_pad
    ld a, (0xF000)
    or a
    jr z, _hud_poll_controls_bb2
    ld a, (__aun_ram + 556)
    and 0x10
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb2:
    ld a, (0xF001)
    ld (0xF002), a
    ld a, (__aun_ram + 556)
    and 0x20
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb3:
    ld a, (0xF003)
    ld (0xF004), a
    ld a, (__aun_ram + 556)
    and 0x01
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb4:
    ld a, (0xF005)
    ld (0xF006), a
    ld a, (__aun_ram + 556)
    and 0x02
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb5:
    ld a, (0xF007)
    ld (0xF008), a
    ld a, (__aun_ram + 556)
    and 0x04
    jr nz, _hud_poll_controls_bb9
_hud_poll_controls_bb6:
    ld a, (0xF009)
    ld (0xF00A), a
    ld a, (__aun_ram + 556)
    and 0x08
    jr nz, _hud_poll_controls_bb9
    xor a
    ret ; @live=a
_hud_poll_controls_bb9:
    ld a, 0x01
    ret ; @live=a
";
        let opt428 = optimize_asm(asm428);
        assert_eq!(
            opt428.matches("ld a, (__aun_ram + 556)").count(),
            1,
            "issue #428: expected joy loaded only once from __aun_ram + 556:\n{opt428}"
        );
        assert_eq!(
            opt428.matches("bit ").count(),
            6,
            "issue #428: expected all 6 bit tests lowered to `bit N, e`:\n{opt428}"
        );
    }
}
