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

                for (base, pairs) in by_base {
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
}
