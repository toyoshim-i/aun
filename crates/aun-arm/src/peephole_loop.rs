//! ARM Cortex-M33 post-schedule loop peepholes (#755).
//!
//! 1. `fold_mov_before_adc_sbc`: forwards dead `mov rTmp, rSrc` across 0..=3 independent
//!    instructions into `adc` / `sbc` source operands (`mov r1, r0; smlawb ...; adc r5, r5, r1`
//!    -> `smlawb ...; adc r5, r5, r0`).
//! 2. `hoist_loop_const_index_bias`: hoists constant index biases out of single-entry loops
//!    (`subs r2, r5, #1; add r2, r4, r2, lsl #1` -> `sub r4, r4, #2` in preheader +
//!    `add r2, r4, r5, lsl #1`), exact modulo 2^32 for all `u32` inputs.

use crate::peephole_dsp::is_reg_dead_after;
use std::collections::HashMap;

pub(crate) fn optimize_arm_loops(asm: &str) -> String {
    let s1 = fold_mov_before_adc_sbc(asm);
    let s2 = fold_sub_shr_shl_to_uxt(&s1);
    let s3 = hoist_loop_const_index_bias(&s2);
    eliminate_redundant_mov_imm(&s3)
}

fn is_gpr(tok: &str) -> bool {
    matches!(
        tok,
        "r0" | "r1"
            | "r2"
            | "r3"
            | "r4"
            | "r5"
            | "r6"
            | "r7"
            | "r8"
            | "r9"
            | "r10"
            | "r11"
            | "r12"
            | "r14"
            | "lr"
    )
}

fn mentions_reg(text: &str, reg: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok == reg)
}

fn replace_reg_token(text: &str, from: &str, to: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            if cur == from {
                out.push_str(to);
            } else {
                out.push_str(&cur);
            }
            cur.clear();
            out.push(ch);
        }
    }
    if cur == from {
        out.push_str(to);
    } else {
        out.push_str(&cur);
    }
    out
}

fn compute_inline_asm_mask(lines: &[String]) -> Vec<bool> {
    let mut mask = vec![false; lines.len()];
    let mut depth = 0usize;
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if t.starts_with("; @aun_inline_asm_begin") {
            depth += 1;
            mask[i] = true;
        } else if t.starts_with("; @aun_inline_asm_end") {
            mask[i] = true;
            depth = depth.saturating_sub(1);
        } else if depth > 0 {
            mask[i] = true;
        }
    }
    mask
}

fn parse_mov_rr(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("mov ")?;
    let (a, b) = rest.split_once(',')?;
    let (a, b) = (a.trim(), b.trim());
    if is_gpr(a) && is_gpr(b) {
        Some((a, b))
    } else {
        None
    }
}

fn is_control_or_barrier(mn: &str) -> bool {
    matches!(
        mn,
        "bl" | "blx"
            | "b"
            | "beq"
            | "bne"
            | "blt"
            | "bge"
            | "ble"
            | "bgt"
            | "blo"
            | "bhs"
            | "bls"
            | "bhi"
            | "bmi"
            | "bpl"
            | "cbz"
            | "cbnz"
            | "it"
            | "ite"
            | "itt"
            | "itee"
            | "itte"
            | "itet"
            | "ittt"
            | "pop"
            | "push"
            | "bx"
            | "tbb"
            | "tbh"
    )
}

fn inst_writes_reg(mn: &str, rest: &str, reg: &str) -> bool {
    if mn == "pop" {
        return mentions_reg(rest, reg);
    }
    if matches!(mn, "str" | "strb" | "strh" | "strd") {
        // Only writes a register if post-indexed / pre-indexed writeback is present.
        return (rest.contains("],") || rest.contains("]!")) && mentions_reg(rest, reg);
    }
    if matches!(mn, "cmp" | "cmn" | "tst" | "teq") {
        return false;
    }
    if matches!(mn, "smull" | "smlal" | "umull" | "umlal") {
        let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
        return ops.len() >= 2 && (ops[0] == reg || ops[1] == reg);
    }
    if (rest.contains("],") || rest.contains("]!")) && mentions_reg(rest, reg) {
        return true;
    }
    rest.split_once(',')
        .is_some_and(|(dst, _)| dst.trim() == reg)
}

/// Folds `mov ra, rb; [0..=3 independent insts]; adc|sbc dst, srcs(ra)` -> `adc|sbc dst, srcs(rb)`
/// when `ra` is dead after the `adc`/`sbc` instruction (#755).
fn fold_mov_before_adc_sbc(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(ToOwned::to_owned).collect();
    let in_asm = compute_inline_asm_mask(&lines);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;

    while i < lines.len() {
        if !in_asm[i]
            && let Some((ra, rb)) = parse_mov_rr(&lines[i])
            && ra != rb
            && ra != "r9"
        {
            let mut forwarded = false;
            let max_k = (i + 5).min(lines.len());
            for k in (i + 1)..max_k {
                if in_asm[k] {
                    break;
                }
                let tk = lines[k].trim();
                if tk.is_empty() || tk.ends_with(':') || tk.starts_with('.') || tk.starts_with(';')
                {
                    break;
                }
                let Some((mn, rest)) = tk.split_once(' ') else {
                    break;
                };
                if is_control_or_barrier(mn) {
                    break;
                }
                if matches!(mn, "adc" | "sbc")
                    && let Some((dst_s, srcs)) = rest.split_once(',')
                {
                    let dst_t = dst_s.trim();
                    if mentions_reg(srcs, ra) && is_reg_dead_after(&lines, k, ra, dst_t) {
                        let new_srcs = replace_reg_token(srcs, ra, rb);
                        for mid in &lines[i + 1..k] {
                            out.push(mid.clone());
                        }
                        out.push(format!("    {mn} {dst_t},{new_srcs}"));
                        i = k + 1;
                        forwarded = true;
                        break;
                    }
                }
                if mentions_reg(rest, ra) || inst_writes_reg(mn, rest, rb) {
                    break;
                }
            }
            if forwarded {
                continue;
            }
        }
        out.push(lines[i].clone());
        i += 1;
    }

    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// Folds `lsr|lsrs|asr|asrs rQ, rU, #16|#8; [0..=3 independent insts]; sub rDst, rU, rQ, lsl #16|#8`
/// into `uxth rDst, rU` / `uxtb rDst, rU` (#759).
/// Bit-exact for all signed and unsigned 32-bit values of `rU` and breaks the RAW dependency on `rQ`.
fn fold_sub_shr_shl_to_uxt(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(ToOwned::to_owned).collect();
    let in_asm = compute_inline_asm_mask(&lines);

    for i in 0..lines.len() {
        if in_asm[i] {
            continue;
        }
        let t = lines[i].trim();
        let Some((mn, rest)) = t.split_once(' ') else {
            continue;
        };
        if !matches!(mn, "lsr" | "lsrs" | "asr" | "asrs") {
            continue;
        }
        let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
        if ops.len() != 3 {
            continue;
        }
        let (rq, ru, sh_s) = (ops[0], ops[1], ops[2]);
        if !is_gpr(rq) || !is_gpr(ru) || rq == ru {
            continue;
        }
        let uxt_mn = match sh_s {
            "#16" => "uxth",
            "#8" => "uxtb",
            _ => continue,
        };
        let expected_sh = format!("lsl {sh_s}");
        let rq_s = rq.to_string();
        let ru_s = ru.to_string();

        let max_k = (i + 5).min(lines.len());
        for k in (i + 1)..max_k {
            if in_asm[k] {
                break;
            }
            let tk = lines[k].trim();
            if tk.is_empty() || tk.ends_with(':') || tk.starts_with('.') || tk.starts_with(';') {
                break;
            }
            let Some((mn_k, rest_k)) = tk.split_once(' ') else {
                break;
            };
            if is_control_or_barrier(mn_k) {
                break;
            }
            if mn_k == "sub" {
                let kops: Vec<&str> = rest_k.split(',').map(str::trim).collect();
                if kops.len() == 4
                    && is_gpr(kops[0])
                    && kops[1] == ru_s
                    && kops[2] == rq_s
                    && kops[3] == expected_sh
                {
                    let dst = kops[0].to_string();
                    lines[k] = format!("    {uxt_mn} {dst}, {ru_s}");
                    break;
                }
            }
            if inst_writes_reg(mn_k, rest_k, &rq_s) || inst_writes_reg(mn_k, rest_k, &ru_s) {
                break;
            }
        }
    }

    let mut res = lines.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

fn parse_add_sub_imm(line: &str) -> Option<(bool, bool, &str, &str, u32)> {
    // Returns (is_sub, sets_flags, dst, src, imm)
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    let (is_sub, sets_flags) = match mn {
        "sub" => (true, false),
        "subs" => (true, true),
        "add" => (false, false),
        "adds" => (false, true),
        _ => return None,
    };
    let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
    if ops.len() != 3 {
        return None;
    }
    let (dst, src, imm_s) = (ops[0], ops[1], ops[2]);
    if !is_gpr(dst) || !is_gpr(src) {
        return None;
    }
    let imm: u32 = imm_s.strip_prefix('#')?.parse().ok()?;
    if imm == 0 || imm > 255 {
        return None;
    }
    Some((is_sub, sets_flags, dst, src, imm))
}

fn parse_add_base_shifted(line: &str) -> Option<(&str, &str, &str, u32)> {
    // Matches `add rDst, rBase, rIdx, lsl #sh` (sh in 0..=3)
    let t = line.trim();
    let rest = t.strip_prefix("add ")?;
    let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
    if ops.len() != 4 {
        return None;
    }
    let (dst, base, idx, sh_s) = (ops[0], ops[1], ops[2], ops[3]);
    if !is_gpr(dst) || !is_gpr(base) || !is_gpr(idx) {
        return None;
    }
    let sh: u32 = sh_s.strip_prefix("lsl #")?.parse().ok()?;
    if sh > 3 {
        return None;
    }
    Some((dst, base, idx, sh))
}

fn are_flags_dead_after(lines: &[String], idx: usize, end_exclusive: usize) -> bool {
    for line in lines.iter().take(end_exclusive).skip(idx + 1) {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with('.') {
            continue;
        }
        if t.ends_with(':') {
            return false;
        }
        let Some((mn, _)) = t.split_once(' ') else {
            return false;
        };
        if matches!(
            mn,
            "adc"
                | "adcs"
                | "sbc"
                | "sbcs"
                | "it"
                | "ite"
                | "itt"
                | "itee"
                | "itte"
                | "itet"
                | "ittt"
                | "beq"
                | "bne"
                | "blt"
                | "bge"
                | "ble"
                | "bgt"
                | "blo"
                | "bhs"
                | "bls"
                | "bhi"
                | "bmi"
                | "bpl"
                | "bvs"
                | "bvc"
        ) {
            return false;
        }
        if matches!(
            mn,
            "adds"
                | "subs"
                | "cmp"
                | "cmn"
                | "tst"
                | "teq"
                | "ands"
                | "orrs"
                | "eors"
                | "lsls"
                | "lsrs"
                | "asrs"
                | "movs"
                | "rsbs"
                | "negs"
        ) {
            return true;
        }
        if matches!(mn, "b" | "bl" | "blx" | "bx" | "pop") {
            return false;
        }
    }
    false
}

fn parse_branch_target(line: &str) -> Option<&str> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if matches!(
        mn,
        "b" | "beq"
            | "bne"
            | "blt"
            | "bge"
            | "ble"
            | "bgt"
            | "blo"
            | "bhs"
            | "bls"
            | "bhi"
            | "bmi"
            | "bpl"
    ) {
        Some(rest.trim())
    } else if matches!(mn, "cbz" | "cbnz") {
        rest.split_once(',').map(|(_, tgt)| tgt.trim())
    } else {
        None
    }
}

/// Checks conservatively that `reg` is never read in `lines[start..fn_end]`.
fn is_reg_unread_in_range(lines: &[String], start: usize, fn_end: usize, reg: &str) -> bool {
    for line in &lines[start..fn_end] {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with('.') || t.ends_with(':') {
            continue;
        }
        if !mentions_reg(t, reg) {
            continue;
        }
        let Some((mn, _rest)) = t.split_once(' ') else {
            return false;
        };
        if mn == "pop" {
            // `pop {..., reg, ...}` overwrites `reg` without reading it.
            continue;
        }
        return false;
    }
    true
}

/// Hoists loop-invariant constant index bias `(idx -/+ c) << sh` into the loop preheader's
/// base pointer register (`sub/add rBase, rBase, #(c << sh)`) when `rBase` is exclusively used
/// with that exact bias inside the loop and unread after the loop (#755).
fn hoist_loop_const_index_bias(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(ToOwned::to_owned).collect();

    loop {
        let in_asm = compute_inline_asm_mask(&lines);
        // Find function boundaries (non-local labels starting without `.` and without `__bb`).
        let mut fn_starts: Vec<usize> = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            let t = line.trim();
            if let Some(lbl) = t.strip_suffix(':')
                && !lbl.starts_with('.')
                && !lbl.contains("__bb")
            {
                fn_starts.push(idx);
            }
        }

        let mut applied = false;
        for f_i in 0..fn_starts.len() {
            let fn_start = fn_starts[f_i];
            let fn_end = fn_starts.get(f_i + 1).copied().unwrap_or(lines.len());

            // Map labels within this function to their line indices.
            let mut label_pos: HashMap<&str, usize> = HashMap::new();
            for (idx, line) in lines.iter().enumerate().take(fn_end).skip(fn_start) {
                let t = line.trim();
                if let Some(lbl) = t.strip_suffix(':') {
                    label_pos.insert(lbl, idx);
                }
            }

            // Look for backward branches inside this function.
            struct BiasRewrite {
                ins_pos: usize,
                pre_inst: String,
                edits: Vec<(usize, String)>,
            }
            let mut rewrite: Option<BiasRewrite> = None;
            for back in fn_start..fn_end {
                if in_asm[back] {
                    continue;
                }
                let Some(target) = parse_branch_target(&lines[back]) else {
                    continue;
                };
                let Some(&hdr) = label_pos.get(target) else {
                    continue;
                };
                if hdr >= back || hdr <= fn_start {
                    continue;
                }
                // No inline asm or calls inside the loop.
                if (hdr..=back).any(|k| {
                    in_asm[k]
                        || lines[k].trim().starts_with("bl ")
                        || lines[k].trim().starts_with("blx ")
                }) {
                    continue;
                }
                // Verify no branch outside `hdr..=back` jumps to `target` (single fallthrough entry).
                let has_external_jump = (fn_start..fn_end).any(|k| {
                    !(hdr..=back).contains(&k) && parse_branch_target(&lines[k]) == Some(target)
                });
                if has_external_jump {
                    continue;
                }
                // Find preheader insertion point (just before any `.balign` preceding `hdr`).
                let mut ins_pos = hdr;
                while ins_pos > fn_start {
                    let prev = lines[ins_pos - 1].trim();
                    if prev.is_empty() || prev.starts_with(".balign") {
                        ins_pos -= 1;
                    } else {
                        break;
                    }
                }
                if ins_pos <= fn_start {
                    continue;
                }
                let prev_t = lines[ins_pos - 1].trim();
                if prev_t.starts_with("b ")
                    || prev_t.starts_with("bx ")
                    || (prev_t.starts_with("pop ") && prev_t.contains("pc"))
                {
                    continue;
                }

                // Collect candidate `(sub_line, add_line)` pairs inside `(hdr + 1)..back`,
                // allowing up to 4 independent intervening instructions (e.g. post-schedule
                // `ldr`s in 4x-unrolled loops, #772).
                struct MatchPair {
                    sub_line: usize,
                    add_line: usize,
                    is_sub: bool,
                    byte_off: u32,
                    dst: String,
                    base: String,
                    idx: String,
                    sh: u32,
                }
                let mut by_base: HashMap<String, Vec<MatchPair>> = HashMap::new();
                for j in (hdr + 1)..back.saturating_sub(1) {
                    let Some((is_sub, sets_flags, r_tmp, r_idx, imm)) =
                        parse_add_sub_imm(&lines[j])
                    else {
                        continue;
                    };
                    if r_tmp == r_idx {
                        continue;
                    }
                    let mut found_add: Option<(usize, &str, &str, u32)> = None;
                    let max_k = (j + 6).min(back);
                    for k in (j + 1)..max_k {
                        if in_asm[k] {
                            break;
                        }
                        let tk = lines[k].trim();
                        if tk.is_empty() || tk.starts_with(';') {
                            continue;
                        }
                        if tk.ends_with(':') || tk.starts_with('.') {
                            break;
                        }
                        if let Some((r_dst, r_base, r_tmp2, sh)) = parse_add_base_shifted(tk)
                            && r_tmp2 == r_tmp
                        {
                            found_add = Some((k, r_dst, r_base, sh));
                            break;
                        }
                        let Some((mn_k, rest_k)) = tk.split_once(' ') else {
                            break;
                        };
                        if is_control_or_barrier(mn_k)
                            || mentions_reg(tk, r_tmp)
                            || inst_writes_reg(mn_k, rest_k, r_idx)
                        {
                            break;
                        }
                    }
                    let Some((add_k, r_dst, r_base, sh)) = found_add else {
                        continue;
                    };
                    if r_base == "r9" || r_base == r_tmp || r_base == r_idx || r_dst == r_base {
                        continue;
                    }
                    // Ensure `r_base` was not modified between `j` and `add_k`.
                    if ((j + 1)..add_k).any(|m| {
                        let tm = lines[m].trim();
                        tm.split_once(' ')
                            .is_some_and(|(mn_m, rest_m)| inst_writes_reg(mn_m, rest_m, r_base))
                    }) {
                        continue;
                    }
                    let Some(byte_off) = imm.checked_shl(sh) else {
                        continue;
                    };
                    if byte_off == 0 || byte_off > 4095 {
                        continue;
                    }
                    if sets_flags && !are_flags_dead_after(&lines, j, back + 1) {
                        continue;
                    }
                    if r_dst != r_tmp && !is_reg_dead_after(&lines, add_k, r_tmp, r_dst) {
                        continue;
                    }
                    by_base
                        .entry(r_base.to_string())
                        .or_default()
                        .push(MatchPair {
                            sub_line: j,
                            add_line: add_k,
                            is_sub,
                            byte_off,
                            dst: r_dst.to_string(),
                            base: r_base.to_string(),
                            idx: r_idx.to_string(),
                            sh,
                        });
                }

                let mut sorted_bases: Vec<(String, Vec<MatchPair>)> = by_base.into_iter().collect();
                sorted_bases.sort_unstable_by(|a, b| a.0.cmp(&b.0));
                for (base, pairs) in sorted_bases {
                    if pairs.is_empty() {
                        continue;
                    }
                    let (is_sub, byte_off) = (pairs[0].is_sub, pairs[0].byte_off);
                    if !pairs
                        .iter()
                        .all(|p| p.is_sub == is_sub && p.byte_off == byte_off)
                    {
                        continue;
                    }
                    // Every mention of `base` in `(hdr + 1)..=back` must be one of `pairs`'s `add_line`.
                    let all_uses_matched = ((hdr + 1)..=back).all(|k| {
                        let t = lines[k].trim();
                        if t.is_empty() || t.starts_with(';') || !mentions_reg(t, &base) {
                            return true;
                        }
                        pairs.iter().any(|p| p.add_line == k)
                    });
                    if !all_uses_matched {
                        continue;
                    }
                    // Verify `base` is unread after the loop in this function.
                    if !is_reg_unread_in_range(&lines, back + 1, fn_end, &base) {
                        continue;
                    }

                    let pre_inst = if is_sub {
                        format!("    sub {base}, {base}, #{byte_off}")
                    } else {
                        format!("    add {base}, {base}, #{byte_off}")
                    };
                    let mut edits: Vec<(usize, String)> = Vec::new();
                    for p in &pairs {
                        edits.push((p.sub_line, String::new()));
                        edits.push((
                            p.add_line,
                            format!("    add {}, {}, {}, lsl #{}", p.dst, p.base, p.idx, p.sh),
                        ));
                    }
                    rewrite = Some(BiasRewrite {
                        ins_pos,
                        pre_inst,
                        edits,
                    });
                    break;
                }
                if rewrite.is_some() {
                    break;
                }
            }

            if let Some(BiasRewrite {
                ins_pos,
                pre_inst,
                edits,
            }) = rewrite
            {
                let mut remove_lines = std::collections::HashSet::new();
                for (line_idx, repl) in edits {
                    if repl.is_empty() {
                        remove_lines.insert(line_idx);
                    } else {
                        lines[line_idx] = repl;
                    }
                }
                let mut new_lines = Vec::with_capacity(lines.len() + 1);
                for (idx, line) in lines.into_iter().enumerate() {
                    if idx == ins_pos {
                        new_lines.push(pre_inst.clone());
                    }
                    if !remove_lines.contains(&idx) {
                        new_lines.push(line);
                    }
                }
                lines = new_lines;
                applied = true;
                break;
            }
        }
        if !applied {
            break;
        }
    }

    let mut res = lines.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

fn parse_cmp_imm_local(line: &str) -> Option<(&str, u32)> {
    let rest = line.trim().strip_prefix("cmp ")?;
    let (rx, imm) = rest.split_once(',')?;
    let v = imm.trim().strip_prefix('#')?.parse::<u32>().ok()?;
    Some((rx.trim(), v))
}

fn usat_bits_for_max(hi: u32) -> Option<u32> {
    let span = hi.checked_add(1)?;
    if span.is_power_of_two() && span.trailing_zeros() >= 1 && span.trailing_zeros() <= 31 {
        Some(span.trailing_zeros())
    } else {
        None
    }
}

fn parse_it_mov_imm<'a>(line: &'a str, mn: &str) -> Option<(&'a str, u32)> {
    let rest = line.trim().strip_prefix(mn)?.strip_prefix(' ')?;
    let (rd, imm) = rest.split_once(',')?;
    let v = imm.trim().strip_prefix('#')?.parse::<u32>().ok()?;
    Some((rd.trim(), v))
}

fn parse_it_mov_reg<'a>(line: &'a str, mn: &str) -> Option<(&'a str, &'a str)> {
    let rest = line.trim().strip_prefix(mn)?.strip_prefix(' ')?;
    let (rd, rs) = rest.split_once(',')?;
    Some((rd.trim(), rs.trim()))
}

fn reg_token_in(s: &str, reg: &str) -> bool {
    let b = s.as_bytes();
    let rb = reg.as_bytes();
    let mut pos = 0;
    while pos + rb.len() <= b.len() {
        if &b[pos..pos + rb.len()] == rb {
            let before_ok = pos == 0 || !b[pos - 1].is_ascii_alphanumeric();
            let after_ok = pos + rb.len() == b.len() || !b[pos + rb.len()].is_ascii_alphanumeric();
            if before_ok && after_ok {
                return true;
            }
        }
        pos += 1;
    }
    false
}

/// Conservative forward check within the current basic block: returns true if `reg` is
/// unconditionally overwritten before any read (or at a function return if caller-saved `r0..r3, r12`).
fn reg_dead_after_in_block(rest: &[&str], reg: &str) -> bool {
    for &l in rest {
        let t = l.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('.') {
            continue;
        }
        if t.ends_with(':') {
            return false;
        }
        if t.starts_with("pop ") || t == "bx lr" {
            return matches!(reg, "r1" | "r2" | "r3" | "r12");
        }
        if t.starts_with("it") || t.starts_with("b") || t.starts_with("cb") {
            return false;
        }
        let Some((mn, ops)) = t.split_once(' ') else {
            return false;
        };
        if matches!(
            mn,
            "str" | "strh" | "strb" | "cmp" | "cmn" | "tst" | "teq" | "push" | "bl" | "blx"
        ) {
            if reg_token_in(ops, reg) {
                return false;
            }
            continue;
        }
        if let Some((dst, rhs)) = ops.split_once(',') {
            if reg_token_in(rhs, reg) {
                return false;
            }
            if dst.trim() == reg {
                return true;
            }
        } else if reg_token_in(ops, reg) {
            return false;
        }
    }
    false
}

/// Collapses already-IT-converted `[0, 2^k - 1]` clamps (including VRP-unsigned `hi`/`ls`
/// upper-bound sequences emitted after #793) into single-cycle `usat rD, #k, rX` (#292, #629, #631, #632).
pub(crate) fn collapse_it_sat_clamps(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let n = lines.len();
    let mut out = String::with_capacity(asm.len());
    let mut i = 0usize;
    while i < n {
        // Pattern 1: `cmp rX, #0; it lt; movlt rX, #0; cmp rX, #hi; it gt/hi; movgt/movhi rX, #hi`
        if i + 5 < n
            && let Some((rx, 0)) = parse_cmp_imm_local(lines[i])
            && lines[i + 1].trim() == "it lt"
            && lines[i + 2].trim() == format!("movlt {rx}, #0")
            && let Some((rx2, hi)) = parse_cmp_imm_local(lines[i + 3])
            && rx2 == rx
            && matches!(lines[i + 4].trim(), "it gt" | "it hi")
            && (lines[i + 5].trim() == format!("movgt {rx}, #{hi}")
                || lines[i + 5].trim() == format!("movhi {rx}, #{hi}"))
            && let Some(k) = usat_bits_for_max(hi)
        {
            let _ =
                std::fmt::Write::write_fmt(&mut out, format_args!("    usat {rx}, #{k}, {rx}\n"));
            i += 6;
            continue;
        }

        // Pattern 2 (7 lines):
        //   cmp rX, #hi; ite hi/gt; movhi/movgt rD, #hi; movls/movle rD, rX;
        //   cmp rX, #0; it lt; movlt rD, #0
        // Pattern 3 (8 lines):
        //   cmp rX, #hi; ite hi/gt; movhi/movgt rT, #hi; movls/movle rT, rX;
        //   cmp rX, #0; ite lt; movlt rD, #0; movge rD, rT   (when rT == rD or rT dead afterward)
        if i + 6 < n
            && let Some((rx, hi)) = parse_cmp_imm_local(lines[i])
            && let Some(k) = usat_bits_for_max(hi)
            && let Some((m_hi, m_ls)) = match lines[i + 1].trim() {
                "ite hi" => Some(("movhi", "movls")),
                "ite gt" => Some(("movgt", "movle")),
                _ => None,
            }
            && let Some((rt, v_hi)) = parse_it_mov_imm(lines[i + 2], m_hi)
            && v_hi == hi
            && let Some((rt2, rs2)) = parse_it_mov_reg(lines[i + 3], m_ls)
            && rt2 == rt
            && rs2 == rx
            && let Some((rx2, 0)) = parse_cmp_imm_local(lines[i + 4])
            && rx2 == rx
        {
            if lines[i + 5].trim() == "it lt"
                && let Some((rd, 0)) = parse_it_mov_imm(lines[i + 6], "movlt")
                && rd == rt
            {
                let _ = std::fmt::Write::write_fmt(
                    &mut out,
                    format_args!("    usat {rd}, #{k}, {rx}\n"),
                );
                i += 7;
                continue;
            }
            if i + 7 < n
                && lines[i + 5].trim() == "ite lt"
                && let Some((rd, 0)) = parse_it_mov_imm(lines[i + 6], "movlt")
                && let Some((rd2, rs_t)) = parse_it_mov_reg(lines[i + 7], "movge")
                && rd2 == rd
                && rs_t == rt
                && (rt == rd || reg_dead_after_in_block(&lines[i + 8..], rt))
            {
                let _ = std::fmt::Write::write_fmt(
                    &mut out,
                    format_args!("    usat {rd}, #{k}, {rx}\n"),
                );
                i += 8;
                continue;
            }
        }

        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue755_folds_mov_before_adc_across_smlawb() {
        let asm = "\
foo:
    adds r6, r6, r8
    lsl r3, r3, #1
    smlawb r3, r3, r12, r1
    mov r1, r0
    smlawb r10, r3, r12, r11
    adc r5, r5, r1
    ssat r3, #16, r10
    bx lr
";
        let out = optimize_arm_loops(asm);
        assert!(
            out.contains("    smlawb r10, r3, r12, r11\n    adc r5, r5, r0\n")
                && !out.contains("mov r1, r0"),
            "expected mov r1, r0 folded into adc r5, r5, r0:\n{out}"
        );
    }

    #[test]
    fn issue755_hoists_const_index_bias_into_preheader() {
        let asm = "\
render:
    push {r4, r5, r6, r7, lr}
    movw r4, #:lower16:PCM
    movt r4, #:upper16:PCM
    .balign 4
render__bb2:
    subs r2, r5, #1
    add r2, r4, r2, lsl #1
    ldrsh r12, [r2, #0]
    ldrsh r3, [r2, #4]
    add r5, r5, #1
    cmp r5, r7
    blo render__bb2
    pop {r4, r5, r6, r7, pc}
";
        let out = optimize_arm_loops(asm);
        assert!(
            out.contains(
                "    sub r4, r4, #2\n    .balign 4\nrender__bb2:\n    add r2, r4, r5, lsl #1\n"
            ) && !out.contains("subs r2, r5, #1"),
            "expected hoisted sub r4, r4, #2 and simplified add:\n{out}"
        );
    }
}

/// #769: Fold a short-lived scratch ALU op feeding `ssat`/`usat` in place into `rDst`
/// (e.g. `rsb r2, r4, r3, lsl #1; smlal ...; ssat r4, #31, r2` -> `rsb r4, r4, r3, lsl #1;
/// smlal ...; ssat r4, #31, r4`) whenever `rTmp` is dead after `ssat`/`usat` and neither
/// `rTmp` nor `rDst` is touched in between. Freeing `r2` lets `hoist_loop_r9_loads_cfg`
/// hoist loop-invariant `[r9, #off]` loads (such as `svf_k` in `render_voice_svf` HPF).
pub(crate) fn fold_in_place_sat_temp_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    let has_sat = lines[fn_start..fn_end].iter().any(|l| {
        let t = l.trim();
        t.starts_with("ssat ") || t.starts_with("usat ")
    });
    if !has_sat {
        return;
    }
    let (_, live_after) = crate::peephole_cfg::compute_fn_liveness(lines, fn_start, fn_end);
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let mut it_rem = 0usize;
    let mut off = 0usize;
    while off < len {
        if in_asm[fn_start + off] {
            it_rem = 0;
            off += 1;
            continue;
        }
        let t = lines[fn_start + off].trim().to_string();
        if t.is_empty() || t.starts_with("//") || t.ends_with(':') || t.starts_with('.') {
            if t.ends_with(':') {
                it_rem = 0;
            }
            off += 1;
            continue;
        }
        if let Some((mn, _)) = crate::peephole_cfg::split_insn(&t) {
            if mn.starts_with("it") {
                it_rem = mn.len().saturating_sub(1);
                off += 1;
                continue;
            }
            if it_rem > 0 {
                it_rem -= 1;
                off += 1;
                continue;
            }
        }
        let Some((mn, ops)) = crate::peephole_cfg::split_insn(&t) else {
            off += 1;
            continue;
        };
        if !matches!(
            mn,
            "rsb" | "add" | "sub" | "lsl" | "asr" | "lsr" | "orr" | "and" | "eor"
        ) {
            off += 1;
            continue;
        }
        let Some((r_tmp_raw, rest_raw)) = ops.split_once(',') else {
            off += 1;
            continue;
        };
        let r_tmp = r_tmp_raw.trim();
        let rest = rest_raw.trim();
        if !matches!(r_tmp, "r0" | "r1" | "r2" | "r3" | "r12") {
            off += 1;
            continue;
        }
        let tmp_m = crate::peephole_cfg::reg_mask(r_tmp);
        let (u_def, d_def) = crate::peephole_cfg::insn_use_def(&t, false);
        if d_def != tmp_m || (u_def & tmp_m) != 0 {
            off += 1;
            continue;
        }

        let mut mid_touched = 0u16;
        let mut matched: Option<(usize, String, String, String, String)> = None;
        let scan_end = (off + 7).min(len);
        for use_off in (off + 1)..scan_end {
            if in_asm[fn_start + use_off] {
                break;
            }
            let ut = lines[fn_start + use_off].trim();
            if ut.is_empty() || ut.starts_with("//") {
                continue;
            }
            if ut.ends_with(':') || ut.starts_with('.') {
                break;
            }
            let Some((umn, uops)) = crate::peephole_cfg::split_insn(ut) else {
                break;
            };
            if umn.starts_with('b')
                || umn.starts_with("it")
                || matches!(umn, "cbz" | "cbnz" | "bl" | "blx" | "tbb" | "tbh")
            {
                break;
            }
            if matches!(umn, "ssat" | "usat") {
                let parts: Vec<&str> = uops.split(',').map(str::trim).collect();
                if parts.len() >= 3 && parts[2] == r_tmp {
                    let r_dst = parts[0];
                    let dst_m = crate::peephole_cfg::reg_mask(r_dst);
                    if dst_m != 0
                        && r_dst != r_tmp
                        && (mid_touched & dst_m) == 0
                        && (live_after[use_off] & tmp_m) == 0
                    {
                        let tail = if parts.len() > 3 {
                            format!(", {}", parts[3..].join(", "))
                        } else {
                            String::new()
                        };
                        matched = Some((
                            use_off,
                            umn.to_string(),
                            r_dst.to_string(),
                            parts[1].to_string(),
                            tail,
                        ));
                    }
                    break;
                }
            }
            let (u, d) = crate::peephole_cfg::insn_use_def(ut, false);
            if ((u | d) & tmp_m) != 0 {
                break;
            }
            mid_touched |= u | d;
        }

        if let Some((use_off, sat_mn, r_dst, sat_bits, sat_tail)) = matched {
            lines[fn_start + off] = format!("    {mn} {r_dst}, {rest}");
            lines[fn_start + use_off] =
                format!("    {sat_mn} {r_dst}, {sat_bits}, {r_dst}{sat_tail}");
            off = use_off + 1;
            continue;
        }
        off += 1;
    }
}

fn parse_arm_u32_imm(tok: &str) -> Option<u32> {
    let s = tok.trim().strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

/// Parses `mov rD, #imm`, `movs rD, #imm`, or `movw rD, #imm` -> `(sets_flags, dst, val)`.
fn parse_mov_imm(line: &str) -> Option<(bool, &str, u32)> {
    let t = line.trim();
    let (sets_flags, rest) = if let Some(r) = t.strip_prefix("movs ") {
        (true, r)
    } else if let Some(r) = t.strip_prefix("mov ") {
        (false, r)
    } else if let Some(r) = t.strip_prefix("movw ") {
        (false, r)
    } else {
        return None;
    };
    let (dst, imm_tok) = rest.split_once(',')?;
    let dst = dst.trim();
    if !is_gpr(dst) {
        return None;
    }
    let val = parse_arm_u32_imm(imm_tok)?;
    Some((sets_flags, dst, val))
}

/// Returns `true` if NZCV flags set at `start - 1` are provably overwritten (or discarded at a
/// call/return) before any flag-reading instruction within the same basic block (#774).
fn flags_dead_after_in_bb(lines: &[String], in_asm: &[bool], start: usize) -> bool {
    for k in start..lines.len() {
        if in_asm[k] {
            return false;
        }
        let t = lines[k].trim();
        if t.is_empty() || t.starts_with(';') || t.starts_with("//") {
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            return false;
        }
        let mn = t.split_whitespace().next().unwrap_or("");
        if matches!(
            mn,
            "cmp"
                | "cmn"
                | "tst"
                | "teq"
                | "adds"
                | "subs"
                | "rsbs"
                | "ands"
                | "orrs"
                | "eors"
                | "bics"
                | "lsls"
                | "lsrs"
                | "asrs"
                | "movs"
                | "mvns"
                | "muls"
                | "negs"
                | "bl"
                | "blx"
                | "bx"
        ) {
            return true;
        }
        if mn == "pop" && t.contains("pc") {
            return true;
        }
        if matches!(
            mn,
            "str"
                | "strb"
                | "strh"
                | "strd"
                | "ldr"
                | "ldrb"
                | "ldrh"
                | "ldrsb"
                | "ldrsh"
                | "ldrd"
                | "mov"
                | "movw"
                | "movt"
                | "mvn"
                | "add"
                | "sub"
                | "rsb"
                | "and"
                | "orr"
                | "eor"
                | "bic"
                | "lsl"
                | "lsr"
                | "asr"
                | "mul"
                | "mla"
                | "mls"
                | "smull"
                | "umull"
                | "smlal"
                | "umlal"
                | "smulwb"
                | "smlawb"
                | "smmul"
                | "smmla"
                | "ssat"
                | "usat"
                | "uxtb"
                | "uxth"
                | "sxtb"
                | "sxth"
                | "ubfx"
                | "sbfx"
                | "bfi"
                | "rev"
                | "rev16"
                | "rbit"
                | "clz"
                | "sdiv"
                | "udiv"
                | "push"
        ) {
            continue;
        }
        return false;
    }
    false
}

/// Eliminates redundant `mov`/`movs`/`movw rD, #imm` within a basic block when `rD` already
/// holds `#imm` (and, for `movs`, NZCV flags are dead before being overwritten) (#774).
fn eliminate_redundant_mov_imm(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(ToOwned::to_owned).collect();
    let in_asm = compute_inline_asm_mask(&lines);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut known_imm: HashMap<&str, u32> = HashMap::new();

    for i in 0..lines.len() {
        let line = &lines[i];
        let t = line.trim();
        if in_asm[i] {
            known_imm.clear();
            out.push(line.clone());
            continue;
        }
        if t.is_empty() || t.starts_with(';') || t.starts_with("//") {
            out.push(line.clone());
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            known_imm.clear();
            out.push(line.clone());
            continue;
        }
        if let Some((sets_flags, dst, val)) = parse_mov_imm(t) {
            if known_imm.get(dst) == Some(&val)
                && (!sets_flags || flags_dead_after_in_bb(&lines, &in_asm, i + 1))
            {
                continue;
            }
            known_imm.insert(dst, val);
            out.push(line.clone());
            continue;
        }
        if let Some(rest) = t.strip_prefix("movt ")
            && let Some((dst, imm_tok)) = rest.split_once(',')
            && is_gpr(dst.trim())
            && let Some(hi) = parse_arm_u32_imm(imm_tok)
        {
            let dst = dst.trim();
            if let Some(cur) = known_imm.get_mut(dst) {
                *cur = (*cur & 0xFFFF) | ((hi & 0xFFFF) << 16);
            }
            out.push(line.clone());
            continue;
        }
        let Some((mn, rest)) = t.split_once(' ') else {
            known_imm.clear();
            out.push(line.clone());
            continue;
        };
        if is_control_or_barrier(mn) || mn.starts_with("ldm") || mn.starts_with("stm") {
            if mn != "push" {
                known_imm.clear();
            }
            out.push(line.clone());
            continue;
        }
        if mn == "ldrd" {
            let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
            if ops.len() >= 2 {
                known_imm.remove(ops[0]);
                known_imm.remove(ops[1]);
            }
            if rest.contains("],") || rest.contains("]!") {
                known_imm.retain(|&r, _| !mentions_reg(rest, r));
            }
        } else {
            known_imm.retain(|&r, _| !inst_writes_reg(mn, rest, r));
        }
        out.push(line.clone());
    }

    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// Frees a scratch register in a single-BB call-free loop that still contains read-only
/// `[r9, #off]` loads so the immediately following `hoist_loop_r9_loads_cfg` can hoist more
/// loop-invariant loads out of the loop (#781):
/// 1. Consolidates a single-def short-lived scratch register (`r0..r3, r11, r12`) into another
///    already-used loop scratch register that is dead across its short live range.
/// 2. Splits a register (`r1`, `r0`, `r2`, `r3`, `r12`) whose only definitions in the loop are
///    `K >= 2` read-only `ldr r, [r9, #off]` loads by retargeting `K - 1` of them (and their
///    uses) into locally-dead loop scratch registers, leaving `r` with a single definition that
///    `hoist_loop_r9_loads_cfg` can hoist directly into the preheader.
pub(crate) fn retarget_multi_r9_reload_reg_cfg(
    lines: &mut [String],
    fn_start: usize,
    fn_end: usize,
) -> bool {
    use crate::peephole_cfg::{
        compute_fn_liveness, insn_use_def, parse_r9_word_mem, reg_mask, split_insn,
    };
    let len = fn_end - fn_start;
    if len < 6 {
        return false;
    }
    // Require a `push {` prologue (matching `hoist_loop_r9_loads_cfg`) and no `r9` address escape.
    if !lines[fn_start..fn_end]
        .iter()
        .any(|l| l.trim().starts_with("push {"))
        || lines[fn_start..fn_end].iter().any(|l| {
            let t = l.trim();
            t.contains("r9")
                && !t.contains("[r9, #")
                && !t.starts_with("//")
                && !t.starts_with("movw r9,")
                && !t.starts_with("movt r9,")
        })
    {
        return false;
    }
    let mut changed = promote_bb_r9_spill_to_reload_reg_cfg(lines, fn_start, fn_end);

    let mut label_off: HashMap<String, usize> = HashMap::new();
    let mut branch_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_off.insert(lbl.to_string(), off);
        } else if let Some(tgt) = parse_branch_target(t) {
            branch_srcs.entry(tgt.to_string()).or_default().push(off);
        }
    }

    let mut headers: Vec<(String, usize)> = label_off.into_iter().collect();
    headers.sort_unstable_by_key(|&(_, off)| off);

    const SCRATCH_REGS: [&str; 6] = ["r11", "r3", "r2", "r0", "r1", "r12"];

    for (hdr_lbl, h_off) in headers {
        if h_off == 0 {
            continue;
        }
        let Some(srcs) = branch_srcs.get(&hdr_lbl) else {
            continue;
        };
        let back_edges: Vec<usize> = srcs.iter().copied().filter(|&s| s > h_off).collect();
        if back_edges.len() != 1 || srcs.iter().any(|&s| s < h_off) {
            continue;
        }
        let latch_off = back_edges[0];
        let body = &lines[fn_start + h_off..=fn_start + latch_off];
        if !body.iter().any(|l| l.contains("[r9, #"))
            || body
                .iter()
                .any(|l| l.trim().starts_with("str") && l.contains("[r9,"))
        {
            continue;
        }
        // Require a straight-line single-BB call-free, IT-free loop body.
        let single_bb = !body.iter().any(|l| l.contains('\n'))
            && body[..body.len() - 1].iter().all(|l| {
                let t = l.trim();
                split_insn(t).is_none_or(|(mn, _)| {
                    !mn.starts_with('b')
                        && !mn.starts_with("it")
                        && !matches!(mn, "cbz" | "cbnz" | "pop" | "push" | "tbb" | "tbh")
                })
            })
            && body[1..].iter().all(|l| {
                let t = l.trim();
                t.strip_suffix(':')
                    .filter(|lbl| !lbl.contains(' '))
                    .is_none_or(|lbl| {
                        branch_srcs
                            .get(lbl)
                            .is_none_or(|ss| ss.iter().all(|&s| s >= h_off && s <= latch_off))
                    })
            });
        if !single_bb {
            continue;
        }

        // Phase 1: Consolidate any single-def short-lived scratch register into another
        // already-touched loop scratch register so `hoist_loop_r9_loads_cfg` gains a free reg.
        loop {
            let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
            let mut loop_touched = 0u16;
            for o in h_off..=latch_off {
                let (u, d) = insn_use_def(&lines[fn_start + o], false);
                loop_touched |= u | d;
            }
            let mut did_any = false;
            for &rc in &["r2", "r3", "r0", "r1", "r12", "r11"] {
                let rc_m = reg_mask(rc);
                if (live_before[h_off] & rc_m) != 0 || (loop_touched & rc_m) == 0 {
                    continue;
                }
                let mut first_o: Option<usize> = None;
                let mut last_o: usize = 0;
                let mut defs = 0usize;
                for o in h_off..=latch_off {
                    let (u, d) = insn_use_def(&lines[fn_start + o], false);
                    if ((u | d) & rc_m) != 0 {
                        if first_o.is_none() {
                            first_o = Some(o);
                        }
                        last_o = o;
                        if (d & rc_m) != 0 {
                            defs += 1;
                        }
                    }
                }
                let Some(def_o) = first_o else { continue };
                if defs != 1 || last_o <= def_o || last_o - def_o > 4 {
                    continue;
                }
                if (live_after[last_o] & rc_m) != 0 {
                    continue;
                }
                let (u_def, d_def) = insn_use_def(&lines[fn_start + def_o], false);
                if (d_def & rc_m) == 0 || (u_def & rc_m) != 0 {
                    continue;
                }
                let mut span_touched = 0u16;
                for o in def_o..last_o {
                    let (u, d) = insn_use_def(&lines[fn_start + o], false);
                    span_touched |= u | d;
                }
                let (u_last, d_last) = insn_use_def(&lines[fn_start + last_o], false);
                let cand = SCRATCH_REGS.into_iter().find(|&r_alt| {
                    if r_alt == rc {
                        return false;
                    }
                    let m = reg_mask(r_alt);
                    (loop_touched & m) != 0
                        && (live_before[def_o] & m) == 0
                        && (span_touched & m) == 0
                        && (u_last & m) == 0
                        && ((d_last & m) != 0 || (live_after[last_o] & m) == 0)
                });
                if let Some(r_alt) = cand {
                    for o in def_o..=last_o {
                        lines[fn_start + o] = replace_reg_token(&lines[fn_start + o], rc, r_alt);
                    }
                    changed = true;
                    did_any = true;
                    break;
                }
            }
            if !did_any {
                break;
            }
        }

        // Phase 2: Split a register whose only loop defs are `K >= 2` read-only `[r9, #off]`
        // loads by retargeting `K - 1` of them into locally-dead already-touched loop scratch regs.
        let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
        let mut loop_touched = 0u16;
        let mut stored_offs: Vec<u32> = Vec::new();
        for o in h_off..=latch_off {
            let (u, d) = insn_use_def(&lines[fn_start + o], false);
            loop_touched |= u | d;
            if let Some(("str", _, off)) = parse_r9_word_mem(&lines[fn_start + o]) {
                stored_offs.push(off);
            }
        }
        for &r_dst in &["r1", "r0", "r2", "r3", "r12"] {
            let rd_m = reg_mask(r_dst);
            if (live_before[h_off] & rd_m) != 0 || (loop_touched & rd_m) == 0 {
                continue;
            }
            let mut r9_defs: Vec<(usize, u32)> = Vec::new();
            let mut non_r9_def = false;
            for o in h_off..=latch_off {
                let (_, d) = insn_use_def(&lines[fn_start + o], false);
                if (d & rd_m) == 0 {
                    continue;
                }
                if let Some(("ldr", dst, off)) = parse_r9_word_mem(&lines[fn_start + o])
                    && dst == r_dst
                    && !stored_offs.contains(&off)
                {
                    r9_defs.push((o, off));
                } else {
                    non_r9_def = true;
                    break;
                }
            }
            if non_r9_def || r9_defs.len() < 2 {
                continue;
            }
            // For each `r9_defs[i]`, find its last use before the next def and a locally-dead `r_alt`.
            let mut rewrites: Vec<(usize, usize, &'static str)> = Vec::new();
            for i in 0..r9_defs.len() {
                let def_o = r9_defs[i].0;
                let next_def = if i + 1 < r9_defs.len() {
                    r9_defs[i + 1].0
                } else {
                    latch_off + 1
                };
                let mut last_use = def_o;
                for o in (def_o + 1)..next_def {
                    let (u, _) = insn_use_def(&lines[fn_start + o], false);
                    if (u & rd_m) != 0 {
                        last_use = o;
                    }
                }
                if last_use == def_o || (live_after[last_use] & rd_m) != 0 {
                    continue;
                }
                let mut span_touched = 0u16;
                for o in def_o..last_use {
                    let (u, d) = insn_use_def(&lines[fn_start + o], false);
                    span_touched |= u | d;
                }
                let (u_last, d_last) = insn_use_def(&lines[fn_start + last_use], false);
                let cand = SCRATCH_REGS.into_iter().find(|&r_alt| {
                    if r_alt == r_dst {
                        return false;
                    }
                    let m = reg_mask(r_alt);
                    (loop_touched & m) != 0
                        && (live_before[def_o] & m) == 0
                        && (span_touched & m) == 0
                        && (u_last & m) == 0
                        && ((d_last & m) != 0 || (live_after[last_use] & m) == 0)
                });
                if let Some(r_alt) = cand {
                    rewrites.push((def_o, last_use, r_alt));
                }
            }
            // Need to retarget `K - 1` defs so exactly 1 def remains in `r_dst` for hoisting.
            let need = r9_defs.len() - 1;
            if rewrites.len() >= need {
                for &(def_o, last_use, r_alt) in rewrites.iter().take(need) {
                    for o in def_o..=last_use {
                        lines[fn_start + o] = replace_reg_token(&lines[fn_start + o], r_dst, r_alt);
                    }
                }
                changed = true;
                break;
            }
        }
    }
    changed
}

/// Promotes a function-local 2-ref `[r9, #off]` spill pair (`str rSrc, [r9, #off]; ...;
/// ldr rDst, [r9, #off]`) in the same straight-line BB into `mov rDst, rSrc` when `off` lies
/// in `[r9_vals: lo..hi)` and `rDst` is dead at `str` and untouched between `str` and `ldr` (#783).
fn promote_bb_r9_spill_to_reload_reg_cfg(
    lines: &mut [String],
    fn_start: usize,
    fn_end: usize,
) -> bool {
    use crate::peephole_cfg::{
        compute_fn_liveness, insn_use_def, parse_r9_word_mem, reg_mask, split_insn,
    };
    let Some(hdr) = lines[fn_start].find("[r9_vals: ") else {
        return false;
    };
    let rest = &lines[fn_start][hdr + 10..];
    let Some(end_b) = rest.find(']') else {
        return false;
    };
    let Some((lo_s, hi_s)) = rest[..end_b].split_once("..") else {
        return false;
    };
    let (Ok(v_lo), Ok(v_hi)) = (lo_s.trim().parse::<u32>(), hi_s.trim().parse::<u32>()) else {
        return false;
    };
    if v_lo >= v_hi {
        return false;
    }
    let len = fn_end - fn_start;
    let mut slot_refs: HashMap<u32, usize> = HashMap::new();
    for l in &lines[fn_start..fn_end] {
        if let Some((_, _, off)) = parse_r9_word_mem(l) {
            *slot_refs.entry(off).or_default() += 1;
        } else if l.contains("[r9, #") {
            // Byte/halfword r9 access — conservatively skip matching offset via overlap check below.
            if let Some(p) = l.find("[r9, #")
                && let Some(num) = l[p + 6..].split(']').next()
                && let Ok(off) = num.trim().parse::<u32>()
            {
                *slot_refs.entry(off).or_default() += 2;
            }
        }
    }
    let (live_before, _) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut changed = false;
    let mut i = 0usize;
    while i < len {
        let Some(("str", rsrc, off)) = parse_r9_word_mem(&lines[fn_start + i]) else {
            i += 1;
            continue;
        };
        if off < v_lo || off >= v_hi || slot_refs.get(&off).copied().unwrap_or(0) < 2 {
            i += 1;
            continue;
        }
        // Check no overlapping [r9, #off2] refs within 3 bytes.
        if (off.saturating_sub(3)..=off.saturating_add(3))
            .any(|o2| o2 != off && slot_refs.contains_key(&o2))
        {
            i += 1;
            continue;
        }
        let rsrc = rsrc.to_string();
        let mut found_ldr: Option<(usize, String)> = None;
        for j in (i + 1)..len {
            let t = lines[fn_start + j].trim();
            if t.is_empty() || t.starts_with("//") || t.starts_with('.') {
                continue;
            }
            if t.ends_with(':') {
                break;
            }
            if let Some((mn, rdst, loff)) = parse_r9_word_mem(t)
                && loff == off
            {
                if mn == "ldr" {
                    found_ldr = Some((j, rdst.to_string()));
                }
                break;
            }
            if let Some((mn, _)) = split_insn(t)
                && (mn.starts_with('b')
                    || mn.starts_with("it")
                    || matches!(mn, "cbz" | "cbnz" | "pop" | "push" | "tbb" | "tbh"))
            {
                break;
            }
        }
        if let Some((j, rdst)) = found_ldr {
            let rdst_m = reg_mask(&rdst);
            if rdst_m != 0 && (live_before[i] & rdst_m) == 0 {
                let untouched = ((i + 1)..j).all(|k| {
                    let (u, d) = insn_use_def(&lines[fn_start + k], false);
                    ((u | d) & rdst_m) == 0
                });
                if untouched {
                    if slot_refs.get(&off).copied().unwrap_or(0) == 2 {
                        if rdst == rsrc {
                            lines[fn_start + i].clear();
                        } else {
                            lines[fn_start + i] = format!("    mov {rdst}, {rsrc}");
                        }
                    } else if rdst != rsrc {
                        lines[fn_start + i] =
                            format!("{}\n    mov {rdst}, {rsrc}", lines[fn_start + i]);
                    }
                    lines[fn_start + j].clear();
                    changed = true;
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    changed
}

/// Forward entry-block stores of function-invariant callee-saved registers (`r4..=r11`, excluding
/// `r9`) — both direct `str rK, [r9, #off]` and constant-offset `add rT, rK, #imm; str rT, [r9, #off]`
/// — to all reloads `ldr rD, [r9, #off]` across the function (#940).
/// Directly folds into an immediately following `[rD, ...]` load/store when `rD` dies there;
/// otherwise replaces with `mov rD, rK` or `add rD, rK, #imm`, allowing dead-frame-store
/// elimination to drop the entry spills.
pub(crate) fn forward_entry_invariant_reg_frame_spills(
    lines: &mut [String],
    fn_start: usize,
    fn_end: usize,
) {
    use crate::peephole_cfg::{compute_fn_liveness, insn_use_def, reg_mask, split_insn};
    let len = fn_end - fn_start;
    if len < 4 {
        return;
    }
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    if (fn_start..fn_end).any(|i| in_asm[i]) {
        return;
    }
    let mut r9_escaped = false;
    let mut r9_store_bytes: HashMap<u32, usize> = HashMap::new();
    let mut label_refs: std::collections::HashSet<String> = std::collections::HashSet::new();
    for line in &lines[fn_start..fn_end] {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.starts_with('.') {
            continue;
        }
        if !t.ends_with(':') {
            for tok in t.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                if tok.contains("__bb") {
                    label_refs.insert(tok.to_string());
                }
            }
        }
        if let Some((mn, _, _, off)) = crate::peephole_dsp::parse_frame_r9_mem(t) {
            if matches!(mn, "str" | "strh" | "strb") {
                let w = match mn {
                    "strb" => 1u32,
                    "strh" => 2,
                    _ => 4,
                };
                for b in off..off + w {
                    *r9_store_bytes.entry(b).or_default() += 1;
                }
            }
        } else if t.contains("r9") && !t.starts_with("movw r9,") && !t.starts_with("movt r9,") {
            r9_escaped = true;
        }
    }
    if r9_escaped {
        return;
    }

    // Count non-push/pop definitions of each callee-saved register `r4..=r11` (excluding `r9`).
    let cs_regs: [&str; 7] = ["r4", "r5", "r6", "r7", "r8", "r10", "r11"];
    let mut cs_def_count = [0usize; 7];
    let mut cs_def_off = [usize::MAX; 7];
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        let Some((mn, _)) = split_insn(t) else {
            continue;
        };
        if matches!(mn, "push" | "pop") {
            continue;
        }
        let (_, d) = insn_use_def(t, false);
        for (ci, &r) in cs_regs.iter().enumerate() {
            if (d & reg_mask(r)) != 0 {
                cs_def_count[ci] += 1;
                if cs_def_off[ci] == usize::MAX {
                    cs_def_off[ci] = off;
                }
            }
        }
    }
    let mut invariant_cs: HashMap<&str, usize> = HashMap::new();
    for (ci, &r) in cs_regs.iter().enumerate() {
        if cs_def_count[ci] == 1 {
            invariant_cs.insert(r, cs_def_off[ci]);
        }
    }
    if invariant_cs.is_empty() {
        return;
    }

    // Scan entry BB (stopping at first referenced label, branch, call, or `it` block) for
    // single-store `[r9, #slot]` holding `rK` or `rK + #imm`.
    let mut slot_expr: HashMap<u32, (&'static str, u32, usize)> = HashMap::new();
    let mut temp_add: HashMap<String, (&'static str, u32)> = HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.starts_with('.') {
            continue;
        }
        if let Some(lbl) = t.strip_suffix(':') {
            if off > 0 && label_refs.contains(lbl) {
                break;
            }
            continue;
        }
        let Some((mn, ops)) = split_insn(t) else {
            break;
        };
        if matches!(
            mn,
            "bl" | "blx" | "bx" | "b" | "cbz" | "cbnz" | "tbb" | "tbh"
        ) || mn.starts_with("it")
            || (mn.starts_with('b') && mn.len() == 3)
            || (mn == "pop" && ops.contains("pc"))
        {
            break;
        }
        if let Some((smn, reg, _, r9off)) = crate::peephole_dsp::parse_frame_r9_mem(t)
            && smn == "str"
            && (r9off..r9off + 4).all(|b| r9_store_bytes.get(&b).copied() == Some(1))
        {
            if let Some(&def_o) = invariant_cs.get(reg)
                && def_o < off
                && let Some(&rk) = cs_regs.iter().find(|&&r| r == reg)
            {
                slot_expr.insert(r9off, (rk, 0, off));
            } else if let Some(&(rk, imm)) = temp_add.get(reg) {
                slot_expr.insert(r9off, (rk, imm, off));
            }
            continue;
        }
        // Track `add rT, rK, #imm` (`0 < imm <= 4095`).
        let (_, def_m) = insn_use_def(t, false);
        temp_add.retain(|r, _| (def_m & reg_mask(r)) == 0);
        if matches!(mn, "add" | "adds") {
            let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
            if parts.len() == 3
                && let Some(&def_o) = invariant_cs.get(parts[1])
                && def_o < off
                && let Some(&rk) = cs_regs.iter().find(|&&r| r == parts[1])
                && parts[0] != rk
                && let Some(imm_s) = parts[2].strip_prefix('#')
                && let Ok(imm) = imm_s.parse::<u32>()
                && imm > 0
                && imm <= 4095
            {
                temp_add.insert(parts[0].to_string(), (rk, imm));
            }
        }
    }
    if slot_expr.is_empty() {
        return;
    }

    let (_, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let is_gp0_12 = |r: &str| {
        matches!(
            r,
            "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" | "r8" | "r10" | "r11" | "r12"
        )
    };
    let mut it_rem = 0usize;
    let mut off = 0usize;
    while off < len {
        let t = lines[fn_start + off].trim().to_string();
        if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.starts_with('.') {
            off += 1;
            continue;
        }
        if t.ends_with(':') {
            it_rem = 0;
            off += 1;
            continue;
        }
        if it_rem > 0 {
            it_rem -= 1;
            off += 1;
            continue;
        }
        if let Some((mn, _)) = split_insn(&t)
            && mn.starts_with("it")
            && mn.len() <= 5
            && mn[1..].bytes().all(|b| b == b't' || b == b'e')
        {
            it_rem = mn.len() - 1;
            off += 1;
            continue;
        }
        if let Some((mn, rd, _, r9off)) = crate::peephole_dsp::parse_frame_r9_mem(&t)
            && mn == "ldr"
            && is_gp0_12(rd)
            && let Some(&(rk, imm, store_off)) = slot_expr.get(&r9off)
            && off > store_off
        {
            // Look ahead to the next instruction in the same BB for direct `[rD, ...]` folding.
            let next_off = ((off + 1)..len).find(|&k| {
                let kt = lines[fn_start + k].trim();
                !(kt.is_empty() || kt.starts_with("//"))
            });
            let mut folded = false;
            if let Some(no) = next_off {
                let nt = lines[fn_start + no].trim().to_string();
                if let Some((nmn, nops)) = split_insn(&nt)
                    && matches!(
                        nmn,
                        "ldr" | "ldrh" | "ldrsh" | "ldrb" | "ldrsb" | "str" | "strh" | "strb"
                    )
                    && let Some((nrd, rest)) = nops.split_once(',')
                    && nrd.trim() != rd
                    && (live_after[no] & reg_mask(rd)) == 0
                {
                    let mem = rest.trim();
                    if imm == 0 {
                        let pat = format!("[{rd},");
                        let pat0 = format!("[{rd}]");
                        if mem.starts_with(&pat) && !mem.ends_with('!') {
                            let new_mem = format!("[{rk},{}", &mem[pat.len()..]);
                            lines[fn_start + no] = format!("    {nmn} {}, {new_mem}", nrd.trim());
                            lines[fn_start + off].clear();
                            folded = true;
                        } else if mem == pat0 {
                            lines[fn_start + no] = format!("    {nmn} {}, [{rk}]", nrd.trim());
                            lines[fn_start + off].clear();
                            folded = true;
                        }
                    } else if let Some(inner) =
                        mem.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
                    {
                        if inner.trim() == rd {
                            lines[fn_start + no] =
                                format!("    {nmn} {}, [{rk}, #{imm}]", nrd.trim());
                            lines[fn_start + off].clear();
                            folded = true;
                        } else if let Some((base, disp_s)) = inner.split_once(',')
                            && base.trim() == rd
                            && let Some(d_str) = disp_s.trim().strip_prefix('#')
                            && let Ok(disp) = d_str.parse::<u32>()
                            && imm + disp <= 4095
                        {
                            let total = imm + disp;
                            lines[fn_start + no] =
                                format!("    {nmn} {}, [{rk}, #{total}]", nrd.trim());
                            lines[fn_start + off].clear();
                            folded = true;
                        }
                    }
                }
            }
            if !folded {
                if imm == 0 {
                    if rd == rk {
                        lines[fn_start + off].clear();
                    } else {
                        lines[fn_start + off] = format!("    mov {rd}, {rk}");
                    }
                } else {
                    lines[fn_start + off] = format!("    add {rd}, {rk}, #{imm}");
                }
            }
        }
        off += 1;
    }
}

/// Lowers unguarded dense `cmp rF, #k; bne next` match chains (>= 5 arms, `max_val <= 32`,
/// density >= 50%) — including chains inside loops and arms containing `bl` calls — into
/// `cmp rF, #max_val; bhi default; tbb [pc, rF]` (#939).
pub(crate) fn lower_unguarded_dense_match_to_tbb_cfg(
    lines: &mut [String],
    fn_start: usize,
    fn_end: usize,
) {
    use std::collections::HashSet;
    let len = fn_end - fn_start;
    if len < 16 {
        return;
    }
    struct Blk {
        label: Option<String>,
        label_line: Option<usize>,
        inst_lines: Vec<usize>,
        has_directive: bool,
    }
    let mut blocks: Vec<Blk> = Vec::new();
    let mut cur = Blk {
        label: None,
        label_line: None,
        inst_lines: Vec::new(),
        has_directive: false,
    };
    let mut fn_prefix = String::from("__tbbu");
    for (idx, raw) in lines.iter().enumerate().take(fn_end).skip(fn_start) {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
            && !lbl.starts_with('.')
        {
            if blocks.is_empty() && cur.label.is_none() && cur.inst_lines.is_empty() {
                fn_prefix = lbl.to_string();
            }
            if cur.label.is_some() || !cur.inst_lines.is_empty() || cur.has_directive {
                blocks.push(cur);
            }
            cur = Blk {
                label: Some(lbl.to_string()),
                label_line: Some(idx),
                inst_lines: Vec::new(),
                has_directive: false,
            };
        } else if t.starts_with('.') {
            cur.has_directive = true;
        } else {
            cur.inst_lines.push(idx);
        }
    }
    if cur.label.is_some() || !cur.inst_lines.is_empty() || cur.has_directive {
        blocks.push(cur);
    }
    if blocks.len() < 10 {
        return;
    }

    let mut label_to_bb: HashMap<String, usize> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        if let Some(ref lbl) = b.label {
            label_to_bb.insert(lbl.clone(), bi);
        }
    }
    let mut branch_refs: HashMap<String, usize> = HashMap::new();
    for raw in lines.iter().take(fn_end).skip(fn_start) {
        let t = raw.trim();
        if t.is_empty() || t.starts_with("//") || t.ends_with(':') {
            continue;
        }
        for tok in t.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
            if label_to_bb.contains_key(tok) {
                *branch_refs.entry(tok.to_string()).or_default() += 1;
            }
        }
    }
    let is_uncond_term = |line: &str| -> bool {
        let t = line.trim();
        t.starts_with("b ")
            || t.starts_with("bx ")
            || t.starts_with("tbb ")
            || (t.starts_with("pop ") && t.contains("pc"))
    };
    let has_ft: Vec<bool> = (0..blocks.len())
        .map(|bi| {
            bi > 0
                && blocks[bi - 1]
                    .inst_lines
                    .last()
                    .is_none_or(|&idx| !is_uncond_term(&lines[idx]))
        })
        .collect();
    fn parse_cmp_imm(line: &str) -> Option<(&str, u32)> {
        let rest = line.trim().strip_prefix("cmp ")?;
        let (reg, imm) = rest.split_once(',')?;
        let val = imm.trim().strip_prefix('#')?.parse::<u32>().ok()?;
        Some((reg.trim(), val))
    }
    fn parse_br(line: &str) -> Option<(&str, &str)> {
        let t = line.trim();
        let (mn, tgt) = t.split_once(' ')?;
        Some((mn, tgt.trim()))
    }
    let is_tbb_reg = |r: &str| {
        matches!(
            r,
            "r0" | "r1"
                | "r2"
                | "r3"
                | "r4"
                | "r5"
                | "r6"
                | "r7"
                | "r8"
                | "r9"
                | "r10"
                | "r11"
                | "r12"
        )
    };

    let mut claimed: HashSet<usize> = HashSet::new();
    for entry_bb in 0..blocks.len() {
        if claimed.contains(&entry_bb) || blocks[entry_bb].has_directive {
            continue;
        }
        let ei = &blocks[entry_bb].inst_lines;
        if ei.len() < 2 {
            continue;
        }
        let cmp0_line = ei[ei.len() - 2];
        let bne0_line = ei[ei.len() - 1];
        let Some((rf_s, val0)) = parse_cmp_imm(&lines[cmp0_line]) else {
            continue;
        };
        let rf = rf_s.to_string();
        if !is_tbb_reg(&rf) || val0 > 32 {
            continue;
        }
        let Some(("bne", next0_lbl)) = parse_br(&lines[bne0_line]) else {
            continue;
        };
        let Some(&next0_bb) = label_to_bb.get(next0_lbl) else {
            continue;
        };
        let arm0_bb = entry_bb + 1;
        if next0_bb <= arm0_bb
            || blocks[arm0_bb]
                .label
                .as_ref()
                .is_none_or(|l| branch_refs.get(l).copied().unwrap_or(0) != 0)
            || branch_refs.get(next0_lbl).copied().unwrap_or(0) != 1
            || has_ft[next0_bb]
        {
            continue;
        }

        let mut arms: Vec<(u32, usize, usize)> = vec![(val0, entry_bb, arm0_bb)];
        let mut used_vals: HashSet<u32> = HashSet::from([val0]);
        let mut cur_bb = next0_bb;
        let mut chain_ok = true;
        while cur_bb + 1 < blocks.len() {
            let ci = &blocks[cur_bb].inst_lines;
            if ci.len() != 2 || blocks[cur_bb].has_directive {
                break;
            }
            let Some((cr, val)) = parse_cmp_imm(&lines[ci[0]]) else {
                break;
            };
            if cr != rf || val > 32 || used_vals.contains(&val) {
                break;
            }
            let Some(("bne", next_lbl)) = parse_br(&lines[ci[1]]) else {
                break;
            };
            let Some(&next_bb) = label_to_bb.get(next_lbl) else {
                break;
            };
            let arm_bb = cur_bb + 1;
            if next_bb <= arm_bb {
                chain_ok = false;
                break;
            }
            let Some(ref arm_lbl) = blocks[arm_bb].label else {
                chain_ok = false;
                break;
            };
            if branch_refs.get(arm_lbl).copied().unwrap_or(0) != 0
                || branch_refs.get(next_lbl).copied().unwrap_or(0) != 1
                || has_ft[next_bb]
            {
                chain_ok = false;
                break;
            }
            used_vals.insert(val);
            arms.push((val, cur_bb, arm_bb));
            cur_bb = next_bb;
        }
        if !chain_ok || arms.len() < 5 {
            continue;
        }
        let max_val = arms.iter().map(|&(v, _, _)| v).max().unwrap_or(0);
        if max_val > 32 || arms.len() * 2 < (max_val as usize + 1) {
            continue;
        }
        let default_bb = cur_bb;
        if default_bb <= entry_bb || blocks[default_bb].label.is_none() {
            continue;
        }

        let mut deleted_bbs: HashSet<usize> = arms[1..].iter().map(|&(_, d, _)| d).collect();
        let safe_fallthrough = arms.iter().all(|&(_, _, arm_bb)| {
            let ends_uncond = blocks[arm_bb]
                .inst_lines
                .last()
                .is_some_and(|&idx| is_uncond_term(&lines[idx]));
            ends_uncond || !deleted_bbs.contains(&(arm_bb + 1))
        });
        if !safe_fallthrough {
            continue;
        }

        // Deduplicate identical self-contained arm bodies.
        let mut body_to_lbl: HashMap<Vec<String>, String> = HashMap::new();
        let mut val_to_lbl: HashMap<u32, String> = HashMap::new();
        for &(val, _, arm_bb) in &arms {
            let arm_lbl = blocks[arm_bb].label.as_ref().unwrap().clone();
            let ends_uncond = blocks[arm_bb]
                .inst_lines
                .last()
                .is_some_and(|&idx| is_uncond_term(&lines[idx]));
            if ends_uncond && !blocks[arm_bb].has_directive {
                let sig: Vec<String> = blocks[arm_bb]
                    .inst_lines
                    .iter()
                    .map(|&idx| lines[idx].trim().to_string())
                    .collect();
                if let Some(existing_lbl) = body_to_lbl.get(&sig) {
                    val_to_lbl.insert(val, existing_lbl.clone());
                    deleted_bbs.insert(arm_bb);
                    continue;
                }
                body_to_lbl.insert(sig, arm_lbl.clone());
            }
            val_to_lbl.insert(val, arm_lbl);
        }

        let default_lbl = blocks[default_bb].label.as_ref().unwrap().clone();
        let mut table_targets: Vec<String> = Vec::with_capacity((max_val + 1) as usize);
        for v in 0..=max_val {
            table_targets.push(
                val_to_lbl
                    .get(&v)
                    .cloned()
                    .unwrap_or_else(|| default_lbl.clone()),
            );
        }

        // Verify all targets are strictly forward of `entry_bb` and fit in 8-bit `tbb` offsets.
        let mut max_target_bb = entry_bb;
        let mut forward_ok = true;
        for lbl in &table_targets {
            if let Some(&tb) = label_to_bb.get(lbl)
                && tb > entry_bb
            {
                max_target_bb = max_target_bb.max(tb);
            } else {
                forward_ok = false;
                break;
            }
        }
        if !forward_ok {
            continue;
        }
        let table_bytes = (max_val as usize + 1).div_ceil(2) * 2;
        let mut span_bytes = table_bytes + 4;
        for (bi, b) in blocks
            .iter()
            .enumerate()
            .take(max_target_bb)
            .skip(entry_bb + 1)
        {
            if deleted_bbs.contains(&bi) {
                continue;
            }
            span_bytes += b.inst_lines.len() * 4;
        }
        if span_bytes > 500 {
            continue;
        }

        let tbl_lbl = format!("{fn_prefix}__tbbu_{entry_bb}");
        let mut tbb_block = format!(
            "    cmp {rf}, #{max_val}\n    bhi {default_lbl}\n    tbb [pc, {rf}]\n{tbl_lbl}:"
        );
        for tgt in &table_targets {
            tbb_block.push_str(&format!("\n    .byte ({tgt} - {tbl_lbl}) / 2"));
        }
        tbb_block.push_str("\n    .align 2");
        lines[cmp0_line] = tbb_block;
        lines[bne0_line].clear();
        for bi in &deleted_bbs {
            if let Some(ll) = blocks[*bi].label_line {
                lines[ll].clear();
            }
            for &il in &blocks[*bi].inst_lines {
                lines[il].clear();
            }
        }
        claimed.insert(entry_bb);
        claimed.extend(deleted_bbs);
    }
}

#[cfg(test)]
mod sat_temp_tests {
    use super::fold_in_place_sat_temp_cfg;

    #[test]
    fn issue769_folds_rsb_ssat_in_place_and_frees_r2_for_svf_k_hoist() {
        let asm = "\
__svf_hpf:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__svf_hpf__bb0:
    cmp r7, r1
    bhs __svf_hpf__bb4
__svf_hpf__bb39:
    ldrsh r3, [r7, #0]
    smull r12, r0, r11, r4
    lsl r8, r3, #8
    sub r10, r8, r5
    smlal r12, r0, r6, r10
    lsr r12, r12, #28
    orr r3, r12, r0, lsl #4
    smull r12, r0, r6, r4
    rsb r2, r4, r3, lsl #1
    smlal r12, r0, r14, r10
    ssat r4, #31, r2
    lsr r12, r12, #28
    orr r10, r12, r0, lsl #4
    ldr r0, [r9, #356]
    add r10, r5, r10
    smull r12, r0, r0, r3
    lsr r12, r12, #28
    orr r0, r12, r0, lsl #4
    sub r8, r8, r0
    sub r8, r8, r10
    ssat r8, #16, r8, asr #8
    strh r8, [r7], #2
    rsb r5, r5, r10, lsl #1
    ssat r5, #31, r5
    cmp r7, r1
    blo __svf_hpf__bb39
__svf_hpf__bb4:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
        let mut lines: Vec<String> = asm.lines().map(String::from).collect();
        let end = lines.len();
        fold_in_place_sat_temp_cfg(&mut lines, 0, end);
        let folded = lines.join("\n");
        assert!(
            folded.contains("rsb r4, r4, r3, lsl #1")
                && folded.contains("ssat r4, #31, r4")
                && !folded.contains("r2"),
            "issue #769: expected rsb/ssat folded in place into r4 freeing r2:\n{folded}"
        );

        let full = crate::peephole_cfg::run_cfg_post_opts(asm);
        let loop_body = full
            .split("__svf_hpf__bb39:")
            .nth(1)
            .expect("bb39")
            .split("__svf_hpf__bb4:")
            .next()
            .unwrap();
        assert!(
            !loop_body.contains("[r9, #356]"),
            "issue #769: svf_k ([r9, #356]) must be hoisted out of bb39 into r2:\n{full}"
        );
    }

    #[test]
    fn issue781_hoists_two_of_three_deltas_into_r12_and_r1() {
        let asm = "\
// fn render_voice_mix_ramp [ret: none] [r9_vals: 600..624]
__core__render_voice_mix_ramp_87:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
__core__render_voice_mix_ramp_87__bb14:
    cmp r5, r0
    bhs __core__render_voice_mix_ramp_87__bb17
    ldr r14, [r9, #604]
__core__render_voice_mix_ramp_87__bb15:
__core__render_voice_mix_ramp_87__bb16:
    ldr r1, [r9, #608]
    ldrsh r3, [r5, #0]
    ldr r2, [r4, #0]
    adds r6, r6, r1
    asr r11, r6, #5
    smlawb r2, r11, r3, r2
    add r8, r8, r14
    str r2, [r4, #0]
    ldr r1, [r9, #612]
    ldr r2, [r4, #128]
    adds r7, r7, r1
    asr r11, r7, #5
    smlawb r2, r11, r3, r2
    asr r11, r8, #5
    str r2, [r4, #128]
    ldr r2, [r4, #256]
    adds r5, r5, #2
    smlawb r2, r11, r3, r2
    str r2, [r4, #256]
    ldr r1, [r9, #616]
    ldr r2, [r4, #384]
    add r10, r10, r1
    asr r11, r10, #5
    smlawb r3, r11, r3, r2
    str r3, [r4, #384]
    adds r4, r4, #4
    cmp r5, r0
    blo __core__render_voice_mix_ramp_87__bb15
__core__render_voice_mix_ramp_87__bb17:
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
        let full = crate::peephole_cfg::run_cfg_post_opts(asm);
        let loop_body = full
            .split("__core__render_voice_mix_ramp_87__bb16:")
            .nth(1)
            .expect("bb16")
            .split("__core__render_voice_mix_ramp_87__bb17:")
            .next()
            .unwrap();
        let r9_reloads = loop_body.matches("[r9, #").count();
        assert_eq!(
            r9_reloads, 1,
            "issue #781: expected 3 [r9] reloads reduced to 1 using r12 and r1:\n{full}"
        );
        crate::asm::assemble_arm(&full, 0x1000_0000, 0x2008_1000, None, None)
            .expect("issue #781 rewritten loop must assemble cleanly");
    }

    #[test]
    fn issue940_invariant_ptr_param_avoids_frame_spill_and_reload() {
        let asm = "\
// fn fds_loop [ret: none] [r9_vals: 1280..1360]
__fds_loop_0:
    push {r4, r5, r6, r7, r8, r10, r11, lr}
    mov r4, r0
    add r0, r4, #16
    str r0, [r9, #1308]
    str r4, [r9, #1320]
    movs r11, #0
__fds_loop_0__bb1:
    ldr r1, [r9, #1320]
    ldr r3, [r1, r11, lsl #2]
    ldr r2, [r9, #1308]
    ldr r5, [r2, #4]
    adds r3, r3, r5
    str r3, [r4, #0]
    adds r11, r11, #1
    cmp r11, #4
    blo __fds_loop_0__bb1
    pop {r4, r5, r6, r7, r8, r10, r11, pc}
";
        let opt = crate::peephole_cfg::run_cfg_post_opts(asm);
        let cleaned = crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&opt);
        assert!(
            cleaned.contains("ldr r3, [r4, r11, lsl #2]"),
            "#940: expected direct [r4, r11, lsl #2] load:\n{cleaned}"
        );
        assert!(
            cleaned.contains(", [r4, #20]"),
            "#940: expected direct [r4, #20] load (16 + 4):\n{cleaned}"
        );
        assert!(
            !cleaned.contains("[r9, #1320]") && !cleaned.contains("[r9, #1308]"),
            "#940: dead entry spills [r9, #1320] and [r9, #1308] should be eliminated:\n{cleaned}"
        );
    }
}
