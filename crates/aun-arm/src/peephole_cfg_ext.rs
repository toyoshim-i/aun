//! Extended CFG-liveness-backed ARM Thumb-2 post-DSP optimizations (#628, #630).

use crate::peephole_cfg::{
    all_mentioned_mask, compute_fn_liveness, insn_use_def, reg_mask, split_insn,
};

fn is_arm_reg(r: &str) -> bool {
    reg_mask(r) != 0
}

fn parse_imm_u32(s: &str) -> Option<u32> {
    let t = s.trim().strip_prefix('#')?;
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_shift_imm_nonflags(line: &str) -> Option<(&str, &str, &str, u32)> {
    let (mn, ops) = split_insn(line)?;
    if !matches!(mn, "asr" | "lsl") {
        return None;
    }
    let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
    if parts.len() != 3 || !is_arm_reg(parts[0]) || !is_arm_reg(parts[1]) {
        return None;
    }
    let k = parse_imm_u32(parts[2])?;
    let in_range = (mn == "asr" && (1..=32).contains(&k)) || (mn == "lsl" && (1..=31).contains(&k));
    in_range.then_some((mn, parts[0], parts[1], k))
}

fn parse_sat_plain(line: &str) -> Option<(&str, &str, u32, &str)> {
    let (mn, ops) = split_insn(line)?;
    if !matches!(mn, "ssat" | "usat") {
        return None;
    }
    let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
    if parts.len() != 3 || !is_arm_reg(parts[0]) || !is_arm_reg(parts[2]) {
        return None;
    }
    let bits = parse_imm_u32(parts[1])?;
    Some((mn, parts[0], bits, parts[2]))
}

fn parse_mov_rr(line: &str) -> Option<(&str, &str)> {
    let (mn, ops) = split_insn(line)?;
    if mn != "mov" {
        return None;
    }
    let (dst, src) = ops.split_once(',')?;
    let dst = dst.trim();
    let src = src.trim();
    (is_arm_reg(dst) && is_arm_reg(src)).then_some((dst, src))
}

fn next_insn_in_bb(lines: &[String], fn_start: usize, mut off: usize, len: usize) -> Option<usize> {
    while off < len {
        let t = lines[fn_start + off].trim();
        if t.is_empty() || t.starts_with("//") {
            off += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            return None;
        }
        return Some(off);
    }
    None
}

/// #628: Fold `asr`/`lsl rT, rN, #k` into a following `ssat`/`usat rD, #bits, rT`
/// (`-> ssat/usat rD, #bits, rN, asr/lsl #k`) using exact CFG liveness so shifts right before
/// a loop backedge or branch fold whenever `rT` is dead on all outgoing edges (or `rD == rT`).
/// Also folds across an intervening dead `mov rM, rT`.
fn fold_shift_into_sat_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    let (_, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let mut it_rem = 0usize;
    let mut off = 0usize;
    while off < len {
        if in_asm[fn_start + off] {
            off += 1;
            continue;
        }
        let t = lines[fn_start + off].trim();
        if let Some((mn, _)) = split_insn(t) {
            if mn.starts_with("it")
                && mn.len() <= 5
                && mn[2..].bytes().all(|b| b == b't' || b == b'e')
            {
                it_rem = mn.len() - 1;
                off += 1;
                continue;
            }
            if it_rem > 0 {
                it_rem -= 1;
                off += 1;
                continue;
            }
        }

        if let Some((sh_mn, rt, rn, k)) = parse_shift_imm_nonflags(&lines[fn_start + off])
            && let Some(n1) = next_insn_in_bb(lines, fn_start, off + 1, len)
        {
            let sh_mn = sh_mn.to_string();
            let rt = rt.to_string();
            let rn = rn.to_string();
            // Form A: `asr/lsl rT, rN, #k; ssat/usat rD, #bits, rT`
            if !in_asm[fn_start + n1]
                && let Some((sat_mn, rd, bits, sat_rn)) = parse_sat_plain(&lines[fn_start + n1])
                && sat_rn == rt
                && (rd == rt || (live_after[n1] & reg_mask(&rt)) == 0)
            {
                let fused = format!("    {sat_mn} {rd}, #{bits}, {rn}, {sh_mn} #{k}");
                lines[fn_start + off].clear();
                lines[fn_start + n1] = fused;
                off = n1 + 1;
                continue;
            }
            // Form B: `asr/lsl rT, rN, #k; mov rM, rT; ssat/usat rD, #bits, rM`
            if !in_asm[fn_start + n1]
                && let Some((rm, mov_src)) = parse_mov_rr(&lines[fn_start + n1])
                && mov_src == rt
                && let Some(n2) = next_insn_in_bb(lines, fn_start, n1 + 1, len)
                && !in_asm[fn_start + n2]
                && let Some((sat_mn, rd, bits, sat_rn)) = parse_sat_plain(&lines[fn_start + n2])
                && sat_rn == rm
                && (rd == rt || (live_after[n2] & reg_mask(&rt)) == 0)
                && (rd == rm || (live_after[n2] & reg_mask(rm)) == 0)
            {
                let fused = format!("    {sat_mn} {rd}, #{bits}, {rn}, {sh_mn} #{k}");
                lines[fn_start + off].clear();
                lines[fn_start + n1].clear();
                lines[fn_start + n2] = fused;
                off = n2 + 1;
                continue;
            }
        }
        off += 1;
    }
}

fn store_has_writeback(mem: &str) -> bool {
    mem.ends_with('!') || mem.contains("],")
}

fn parse_store_base(line: &str) -> Option<(&str, &str, &str, &str)> {
    let (mn, ops) = split_insn(line)?;
    if !matches!(mn, "str" | "strh" | "strb") {
        return None;
    }
    let (val_r, mem) = ops.split_once(',')?;
    let val_r = val_r.trim();
    let mem = mem.trim();
    if !is_arm_reg(val_r) || !mem.starts_with('[') {
        return None;
    }
    let inner = mem.strip_prefix('[')?.split(']').next()?;
    let base_r = inner.split(',').next()?.trim();
    Some((mn, val_r, base_r, mem))
}

/// #629: Forward `mov rT, rS` into an immediately following `str`/`strh`/`strb rT, [rBase...]`
/// using exact CFG liveness when `rT` dies after the store, does not appear in the addressing
/// operand, and forwarding `rS` does not trigger ARM UNPREDICTABLE writeback (`Rt == Rn`).
fn forward_mov_into_store_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    let (_, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let mut it_rem = 0usize;
    let mut off = 0usize;
    while off < len {
        if in_asm[fn_start + off] {
            off += 1;
            continue;
        }
        let t = lines[fn_start + off].trim();
        if let Some((mn, _)) = split_insn(t) {
            if mn.starts_with("it")
                && mn.len() <= 5
                && mn[2..].bytes().all(|b| b == b't' || b == b'e')
            {
                it_rem = mn.len() - 1;
                off += 1;
                continue;
            }
            if it_rem > 0 {
                it_rem -= 1;
                off += 1;
                continue;
            }
        }

        if let Some((rt, rs)) = parse_mov_rr(&lines[fn_start + off])
            && rt != rs
            && let Some(n1) = next_insn_in_bb(lines, fn_start, off + 1, len)
            && !in_asm[fn_start + n1]
            && let Some((smn, sval, sbase, smem)) = parse_store_base(&lines[fn_start + n1])
            && sval == rt
            && (all_mentioned_mask(smem) & reg_mask(rt)) == 0
            && !(store_has_writeback(smem) && sbase == rs)
            && (live_after[n1] & reg_mask(rt)) == 0
        {
            let new_store = format!("    {smn} {rs}, {smem}");
            lines[fn_start + off].clear();
            lines[fn_start + n1] = new_store;
            off = n1 + 1;
            continue;
        }
        off += 1;
    }
}

fn is_nonflags_single_dst_alu(mn: &str) -> bool {
    matches!(
        mn,
        "add"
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
            | "smulwb"
            | "ssat"
            | "usat"
            | "ubfx"
            | "sbfx"
            | "ldr"
            | "ldrh"
            | "ldrb"
            | "ldrsh"
            | "ldrsb"
    )
}

fn is_bb_barrier_insn(mn: &str) -> bool {
    mn.starts_with('b')
        || mn.starts_with("it")
        || mn == "cbz"
        || mn == "cbnz"
        || mn == "push"
        || mn == "pop"
        || mn == "svc"
        || mn == "bkpt"
}

/// #630: Retarget a non-flag-setting ALU instruction `mn rT, <rhs>` directly to `rD` when a
/// later `mov rD, rT` in the same basic block copies it back across independent instructions
/// (neither reading nor writing `rT` or `rD`) and `rT` is dead on all outgoing CFG edges after
/// the `mov`. Preserves all CPU flags.
fn coalesce_alu_mov_across_independent_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    for _ in 0..4 {
        let (_, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
        let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
        let mut changed = false;
        let mut it_rem = 0usize;
        let mut off = 0usize;
        while off < len {
            if in_asm[fn_start + off] {
                off += 1;
                continue;
            }
            let t = lines[fn_start + off].trim();
            if let Some((mn, ops)) = split_insn(t) {
                if mn.starts_with("it")
                    && mn.len() <= 5
                    && mn[2..].bytes().all(|b| b == b't' || b == b'e')
                {
                    it_rem = mn.len() - 1;
                    off += 1;
                    continue;
                }
                if it_rem > 0 {
                    it_rem -= 1;
                    off += 1;
                    continue;
                }
                if is_nonflags_single_dst_alu(mn)
                    && let Some((rt, rhs)) = ops.split_once(',')
                    && let rt = rt.trim()
                    && is_arm_reg(rt)
                    && (!mn.starts_with("ldr") || !store_has_writeback(rhs))
                {
                    let mn = mn.to_string();
                    let rt = rt.to_string();
                    let rhs = rhs.trim().to_string();
                    let mask_rt = reg_mask(&rt);
                    let mut touched = 0u16;
                    let mut steps = 0usize;
                    let mut j = off + 1;
                    let mut matched: Option<(usize, String)> = None;
                    while j < len && steps < 16 {
                        if in_asm[fn_start + j] {
                            break;
                        }
                        let jt = lines[fn_start + j].trim();
                        if jt.is_empty() || jt.starts_with("//") {
                            j += 1;
                            continue;
                        }
                        if jt.ends_with(':') || jt.starts_with('.') {
                            break;
                        }
                        let Some((jmn, _)) = split_insn(jt) else {
                            break;
                        };
                        if is_bb_barrier_insn(jmn) {
                            break;
                        }
                        if let Some((rd, rs)) = parse_mov_rr(jt)
                            && rs == rt
                            && rd != rt
                        {
                            let mask_rd = reg_mask(rd);
                            if (touched & mask_rd) == 0 && (live_after[j] & mask_rt) == 0 {
                                matched = Some((j, rd.to_string()));
                            }
                            break;
                        }
                        let (u, d) = insn_use_def(&lines[fn_start + j], false);
                        if ((u | d) & mask_rt) != 0 {
                            break;
                        }
                        touched |= u | d;
                        steps += 1;
                        j += 1;
                    }
                    if let Some((mov_off, rd)) = matched {
                        lines[fn_start + off] = format!("    {mn} {rd}, {rhs}");
                        lines[fn_start + mov_off].clear();
                        changed = true;
                        // Recompute liveness before another rewrite in the same pass so
                        // `live_after` reflects the widened live range of `rd`.
                        break;
                    }
                }
            }
            off += 1;
        }
        if !changed {
            break;
        }
    }
}

/// Folds `add rT, rBase, #imm; <0..=3 unrelated insns>; str|ldr rVal, [rT, #0]` into
/// `str|ldr rVal, [rBase, #imm]` when `rT` dies at the memory op and `imm <= 4095` (#652).
fn fold_add_imm_zero_mem_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let (_live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut off = 0usize;
    let mut it_rem = 0usize;
    while off + 1 < len {
        let abs = fn_start + off;
        if in_asm[abs] {
            it_rem = 0;
            off += 1;
            continue;
        }
        let t = lines[abs].trim();
        if let Some((mn, _)) = split_insn(t) {
            if it_rem > 0 {
                it_rem -= 1;
                off += 1;
                continue;
            }
            if mn.starts_with("it")
                && mn.len() <= 4
                && mn[1..].bytes().all(|b| b == b't' || b == b'e')
            {
                it_rem = mn.len() - 1;
                off += 1;
                continue;
            }
            if mn == "add"
                && let Some((_, ops)) = split_insn(t)
            {
                let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
                if parts.len() == 3
                    && is_arm_reg(parts[0])
                    && is_arm_reg(parts[1])
                    && parts[0] != parts[1]
                    && let Some(imm) = parse_imm_u32(parts[2])
                    && imm <= 4095
                {
                    let rt = parts[0].to_string();
                    let rbase = parts[1].to_string();
                    let rt_m = reg_mask(&rt);
                    let rb_m = reg_mask(&rbase);
                    let mut cur = off + 1;
                    let mut steps = 0usize;
                    while steps < 4 {
                        let Some(k) = next_insn_in_bb(lines, fn_start, cur, len) else {
                            break;
                        };
                        if in_asm[fn_start + k] {
                            break;
                        }
                        let kt = lines[fn_start + k].trim();
                        let Some((kmn, kops)) = split_insn(kt) else {
                            break;
                        };
                        if is_bb_barrier_insn(kmn)
                            || (kmn.starts_with("it")
                                && kmn.len() <= 4
                                && kmn[1..].bytes().all(|b| b == b't' || b == b'e'))
                        {
                            break;
                        }
                        let (ku, kd) = insn_use_def(kt, false);
                        if (ku & rt_m) != 0 {
                            let is_store = matches!(kmn, "str" | "strh" | "strb");
                            let is_load =
                                matches!(kmn, "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb");
                            if (is_store || is_load)
                                && (live_after[k] & rt_m) == 0
                                && let Some((rval_raw, mem_raw)) = kops.split_once(',')
                            {
                                let rval = rval_raw.trim();
                                let mem = mem_raw.trim();
                                let expected_mem = format!("[{rt}, #0]");
                                if mem == expected_mem
                                    && is_arm_reg(rval)
                                    && (!is_store || rval != rt)
                                {
                                    lines[fn_start + k] =
                                        format!("    {kmn} {rval}, [{rbase}, #{imm}]");
                                    lines[abs].clear();
                                }
                            }
                            break;
                        }
                        if (kd & (rt_m | rb_m)) != 0 {
                            break;
                        }
                        cur = k + 1;
                        steps += 1;
                    }
                }
            }
        }
        off += 1;
    }
}

pub(crate) fn run_cfg_ext_opts(lines: &mut [String], fn_start: usize, fn_end: usize) {
    fold_shift_into_sat_cfg(lines, fn_start, fn_end);
    forward_mov_into_store_cfg(lines, fn_start, fn_end);
    coalesce_alu_mov_across_independent_cfg(lines, fn_start, fn_end);
    fold_add_imm_zero_mem_cfg(lines, fn_start, fn_end);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_ext(asm: &str) -> String {
        let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
        let end = lines.len();
        run_cfg_ext_opts(&mut lines, 0, end);
        lines
            .into_iter()
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn issue628_folds_asr_into_ssat_with_cfg_liveness_and_respects_live_successor() {
        // Exact SVF loop tail from #628: `r8` is dead at both loop header (`__bb4`) and exit (`__bb3`).
        let svf = "\
// fn svf [r9_vals: 0..0] [ret_live: 0x0]
__bb4:
    ldrsh r3, [r7, #0]
    rsb r8, r5, r3, lsl #8
    add r8, r5, r8
    asr r8, r8, #8
    ssat r3, #16, r8
    strh r3, [r7], #2
    cmp r7, r11
    blo __bb4
    b __bb3
__bb3:
    bx lr
";
        let got = run_ext(svf);
        assert!(
            got.contains("    ssat r3, #16, r8, asr #8") && !got.contains("asr r8, r8, #8"),
            "issue #628: expected asr folded into ssat when r8 dead on both outgoing edges:\n{got}"
        );
        crate::asm::assemble_arm(&got, 0x1000_0000, 0x2008_1000, None, None)
            .expect("folded ssat asr #8 must assemble cleanly");

        // Soundness: if exit block `__bb3` reads `r8`, MUST keep separate `asr r8, r8, #8`!
        let live_exit = svf.replace("__bb3:\n    bx lr", "__bb3:\n    mov r0, r8\n    bx lr");
        let got_live = run_ext(&live_exit);
        assert!(
            got_live.contains("    asr r8, r8, #8\n    ssat r3, #16, r8"),
            "issue #628 soundness: live r8 in exit successor must keep separate asr:\n{got_live}"
        );

        // Distinct shift source (`asr r8, r2, #8; ssat r3, #16, r8`) with `r2` live at exit.
        let distinct_src = "\
// fn distinct [r9_vals: 0..0] [ret_live: 0x1]
distinct:
    asr r8, r2, #8
    ssat r3, #16, r8
    strh r3, [r7], #2
    mov r0, r2
    bx lr
";
        let got_distinct = run_ext(distinct_src);
        assert!(
            got_distinct.contains("    ssat r3, #16, r2, asr #8")
                && !got_distinct.contains("asr r8, r2, #8"),
            "issue #628: distinct source r2 must fold into ssat while preserving r2:\n{got_distinct}"
        );

        // Aliasing (`rD == rT == rN`): `asr r8, r8, #8; ssat r8, #16, r8` -> `ssat r8, #16, r8, asr #8`.
        let alias = "\
// fn alias [r9_vals: 0..0] [ret_live: 0x0]
alias:
    asr r8, r8, #8
    ssat r8, #16, r8
    strh r8, [r7, #0]
    bx lr
";
        let got_alias = run_ext(alias);
        assert!(
            got_alias.contains("    ssat r8, #16, r8, asr #8")
                && !got_alias.contains("asr r8, r8, #8"),
            "issue #628: in-place aliasing ssat must fold:\n{got_alias}"
        );
    }

    #[test]
    fn issue629_forwards_usat_mov_into_strh_and_guards_writeback_and_address_regs() {
        // Exact SDM sequence from #629:
        let sdm = "\
// fn sdm [r9_vals: 0..0] [ret_live: 0x0]
__bb6:
    add r12, r2, #32768
    usat r12, #7, r12, asr #16
    mov r11, r12
    strh r11, [r4, #4]
    sub r11, r2, r12, lsl #16
    add r2, r5, r11, lsl #1
    bx lr
";
        let got = run_ext(sdm);
        assert!(
            got.contains("    usat r12, #7, r12, asr #16\n    strh r12, [r4, #4]\n    sub r11, r2, r12, lsl #16")
                && !got.contains("mov r11, r12"),
            "issue #629: expected mov r11, r12 forwarded into strh r12, [r4, #4]:\n{got}"
        );
        crate::asm::assemble_arm(&got, 0x1000_0000, 0x2008_1000, None, None)
            .expect("strh r12, [r4, #4] must assemble cleanly");

        // Soundness: writeback aliasing (`mov r11, r4; strh r11, [r4], #2`) MUST NOT fold to UNPREDICTABLE `strh r4, [r4], #2`.
        let wb_alias = "\
// fn wb [r9_vals: 0..0] [ret_live: 0x0]
wb:
    mov r11, r4
    strh r11, [r4], #2
    mov r11, #0
    bx lr
";
        let got_wb = run_ext(wb_alias);
        assert!(
            got_wb.contains("    mov r11, r4\n    strh r11, [r4], #2"),
            "issue #629 soundness: writeback Rt == Rn must not be produced:\n{got_wb}"
        );

        // Soundness: addressing operand using `r11` (`strh r11, [r4, r11]`) MUST NOT drop `mov r11, r12`.
        let addr_use = "\
// fn addr [r9_vals: 0..0] [ret_live: 0x0]
addr:
    mov r11, r12
    strh r11, [r4, r11]
    mov r11, #0
    bx lr
";
        let got_addr = run_ext(addr_use);
        assert!(
            got_addr.contains("    mov r11, r12\n    strh r11, [r4, r11]"),
            "issue #629 soundness: store address mentioning r11 must keep mov:\n{got_addr}"
        );

        // Soundness: if `r11` is live after store, MUST NOT drop `mov r11, r12`.
        let live_rt = "\
// fn live [r9_vals: 0..0] [ret_live: 0x1]
live:
    mov r11, r12
    strh r11, [r4, #4]
    mov r0, r11
    bx lr
";
        let got_live = run_ext(live_rt);
        assert!(
            got_live.contains("    mov r11, r12\n    strh r11, [r4, #4]"),
            "issue #629 soundness: live r11 must keep mov:\n{got_live}"
        );
    }

    #[test]
    fn issue630_coalesces_loop_counter_add_and_mov_across_independent_insns() {
        // Exact 5-way SDM loop tail from #630:
        let sdm = "\
// fn sdm_loop [r9_vals: 0..0] [ret_live: 0x0]
__bb5:
    add r12, r2, #32768
    usat r12, #7, r12, asr #16
    strh r12, [r4, #16]
    add r6, r6, #10
    add r12, r7, #5
    mov r8, r3
    mov r10, r11
    add r4, r4, #20
    mov r7, r12
    cmp r7, #25
    blo __bb5
__bb7:
    bx lr
";
        let got = run_ext(sdm);
        assert!(
            got.contains("    add r7, r7, #5\n")
                && !got.contains("add r12, r7, #5")
                && !got.contains("mov r7, r12"),
            "issue #630: expected add r12, r7, #5 + mov r7, r12 coalesced to add r7, r7, #5:\n{got}"
        );
        crate::asm::assemble_arm(&got, 0x1000_0000, 0x2008_1000, None, None)
            .expect("coalesced add r7, r7, #5 must assemble cleanly");

        // Soundness: if loop exit `__bb7` reads `r12`, MUST NOT retarget `add r12, r7, #5`.
        let live_exit = sdm.replace("__bb7:\n    bx lr", "__bb7:\n    mov r0, r12\n    bx lr");
        let got_live = run_ext(&live_exit);
        assert!(
            got_live.contains("    add r12, r7, #5\n") && got_live.contains("    mov r7, r12\n"),
            "issue #630 soundness: live r12 at loop exit must preserve add r12 + mov r7, r12:\n{got_live}"
        );

        // Soundness: if an intervening instruction reads old `r7`, MUST NOT retarget `add` to `r7`.
        let reads_old_r7 = sdm.replace("    mov r8, r3\n", "    mov r8, r7\n");
        let got_r7 = run_ext(&reads_old_r7);
        assert!(
            got_r7.contains("    add r12, r7, #5\n") && got_r7.contains("    mov r7, r12\n"),
            "issue #630 soundness: intervening read of old r7 must block retarget:\n{got_r7}"
        );
    }

    #[test]
    fn issue652_folds_add_imm_into_zero_offset_mem_and_coalesces_ldr_mov() {
        let asm = "\
// fn mix [ret: none] [r9_vals: 0..0]
mix:
    ldr r0, [r4, #128]
    str r2, [r4, #0]
    mov r1, r0
    add r0, r4, #128
    str r3, [r0, #0]
    add r2, r1, r3
    str r2, [r4, #4]
    bx lr";
        let out = run_ext(asm);
        assert!(
            out.contains("    ldr r1, [r4, #128]\n") && !out.contains("mov r1, r0"),
            "expected ldr+str+mov coalescing:\n{out}"
        );
        assert!(
            out.contains("    str r3, [r4, #128]\n") && !out.contains("add r0, r4, #128"),
            "expected add+str [r0, #0] folding:\n{out}"
        );
    }
}
