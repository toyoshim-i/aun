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

        if let Some((rt_s, rs_s)) = parse_mov_rr(&lines[fn_start + off])
            && rt_s != rs_s
        {
            let rt = rt_s.to_string();
            let rs = rs_s.to_string();
            let rt_m = reg_mask(&rt);
            let rs_m = reg_mask(&rs);
            let mut cur = off + 1;
            let mut steps = 0usize;
            let mut folded_at: Option<usize> = None;
            while steps <= 4 {
                let Some(k) = next_insn_in_bb(lines, fn_start, cur, len) else {
                    break;
                };
                if in_asm[fn_start + k] {
                    break;
                }
                let kt = lines[fn_start + k].trim();
                let Some((kmn, _)) = split_insn(kt) else {
                    break;
                };
                if is_bb_barrier_insn(kmn) {
                    break;
                }
                if let Some((smn, sval, sbase, smem)) = parse_store_base(kt)
                    && sval == rt
                    && (all_mentioned_mask(smem) & rt_m) == 0
                    && !(store_has_writeback(smem) && sbase == rs)
                    && (live_after[k] & rt_m) == 0
                {
                    let new_store = format!("    {smn} {rs}, {smem}");
                    lines[fn_start + off].clear();
                    lines[fn_start + k] = new_store;
                    folded_at = Some(k);
                    break;
                }
                let (ku, kd) = insn_use_def(kt, false);
                if (ku & rt_m) != 0 || (kd & (rt_m | rs_m)) != 0 {
                    break;
                }
                cur = k + 1;
                steps += 1;
            }
            if let Some(k) = folded_at {
                off = k + 1;
                continue;
            }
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

fn parse_cmp_imm(line: &str) -> Option<(&str, u32)> {
    let (mn, ops) = split_insn(line)?;
    if mn != "cmp" {
        return None;
    }
    let (r, imm) = ops.split_once(',')?;
    let r = r.trim();
    if !is_arm_reg(r) {
        return None;
    }
    Some((r, parse_imm_u32(imm)?))
}

fn parse_branch_target(line: &str) -> Option<(&str, &str)> {
    let (mn, ops) = split_insn(line)?;
    if matches!(
        mn,
        "b" | "beq" | "bne" | "bls" | "blo" | "bhi" | "bhs" | "blt" | "ble" | "bgt" | "bge"
    ) {
        let tgt = ops.trim();
        if !tgt.is_empty() && !tgt.contains(',') {
            return Some((mn, tgt));
        }
    }
    None
}

fn is_uncond_term_line(line: &str) -> bool {
    let t = line.trim();
    if t.starts_with("b ") || t.starts_with("bx ") || t.starts_with("tbb ") {
        return true;
    }
    t.starts_with("pop ") && t.contains("pc")
}

fn is_tbb_index_reg(r: &str) -> bool {
    matches!(
        r,
        "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" | "r8" | "r9" | "r10" | "r11" | "r12"
    )
}

/// Extract the target label from a `tbb`/`tbh` table entry (`.byte (tgt - tbl) / 2` or `.hword`).
pub(crate) fn parse_tbb_table_target(line: &str) -> Option<&str> {
    let t = line.trim();
    let rest = t
        .strip_prefix(".byte (")
        .or_else(|| t.strip_prefix(".hword ("))?;
    Some(rest.split_once(" - ")?.0.trim())
}

struct TbbBlock {
    label: Option<String>,
    label_line: Option<usize>,
    inst_lines: Vec<usize>,
    has_directive: bool,
}

fn is_pure_reg_prefix_insn(line: &str) -> bool {
    let Some((mn, _)) = split_insn(line) else {
        return false;
    };
    !matches!(
        mn,
        "str"
            | "strh"
            | "strb"
            | "strd"
            | "stm"
            | "stmia"
            | "push"
            | "pop"
            | "bl"
            | "blx"
            | "bx"
            | "b"
            | "beq"
            | "bne"
            | "bls"
            | "blo"
            | "bhi"
            | "bhs"
            | "blt"
            | "ble"
            | "bgt"
            | "bge"
            | "cbz"
            | "cbnz"
            | "tbb"
            | "svc"
            | "bkpt"
            | "cpsid"
            | "cpsie"
    )
}

struct TrailingSelectSplit {
    last_val: u32,
    join_lbl: String,
    clear_lines: Vec<usize>,
    replace_line: Option<(usize, String)>,
}

struct TbbCtx<'a> {
    lines: &'a [String],
    fn_start: usize,
    live_in: &'a [u16],
    blocks: &'a [TbbBlock],
    label_to_bb: &'a std::collections::HashMap<String, usize>,
}

/// Checks whether `default_bb` ends with a `cmp rF, #last` conditional select whose false path
/// leaves `rDst` unchanged and branches to `join_lbl`, with a side-effect-free prefix whose
/// written registers are dead at `join_lbl` (#653).
fn try_match_trailing_select(
    ctx: &TbbCtx<'_>,
    entry_bb: usize,
    default_bb: usize,
    rf: &str,
    max_val: u32,
    used_vals: &std::collections::HashSet<u32>,
) -> Option<TrailingSelectSplit> {
    let lines = ctx.lines;
    let fn_start = ctx.fn_start;
    let live_in = ctx.live_in;
    let blocks = ctx.blocks;
    let label_to_bb = ctx.label_to_bb;
    let insts = &blocks[default_bb].inst_lines;
    if insts.len() < 4 {
        return None;
    }
    let last_idx = *insts.last()?;
    let (b_mn, join_lbl) = parse_branch_target(&lines[last_idx])?;
    if b_mn != "b" {
        return None;
    }
    let &join_bb = label_to_bb.get(join_lbl)?;
    if join_bb <= entry_bb {
        return None;
    }
    let join_first_line = blocks[join_bb].inst_lines.first().copied()?;
    let join_live_in = live_in[join_first_line - fn_start];
    let n = insts.len();

    // Match 3 Thumb-2 IT select shapes immediately preceding `b join_lbl`:
    // (A) `cmp rF, #k; it ne; movne rTmp, rDst; mov rDst, rTmp; b join`
    // (B) `cmp rF, #k; it eq; moveq rDst, rTrue; b join`
    // (C) `cmp rF, #k; ite eq; moveq rTmp, rTrue; movne rTmp, rDst; [mov rDst, rTmp]; b join`
    let parse_cond_mov = |idx: usize, want_mn: &str| -> Option<(&str, &str)> {
        let (mn, ops) = split_insn(&lines[idx])?;
        if mn != want_mn {
            return None;
        }
        let (d, s) = ops.split_once(',')?;
        let d = d.trim();
        let s = s.trim();
        (is_arm_reg(d) && !s.is_empty()).then_some((d, s))
    };

    let (cmp_pos, last_val, r_dst, clear_lines, replace_line) = if n >= 5
        && let Some((cr, k)) = parse_cmp_imm(&lines[insts[n - 5]])
        && cr == rf
        && lines[insts[n - 4]].trim() == "it ne"
        && let Some((rt, rd)) = parse_cond_mov(insts[n - 3], "movne")
        && let Some((md, ms)) = parse_mov_rr(&lines[insts[n - 2]])
        && md == rd
        && ms == rt
        && rt != rd
    {
        (
            n - 5,
            k,
            rd,
            vec![insts[n - 5], insts[n - 4], insts[n - 3]],
            None,
        )
    } else if n >= 4
        && let Some((cr, k)) = parse_cmp_imm(&lines[insts[n - 4]])
        && cr == rf
        && lines[insts[n - 3]].trim() == "it eq"
        && let Some((rd, rtrue)) = parse_cond_mov(insts[n - 2], "moveq")
    {
        let rep = if rtrue == rd {
            None
        } else {
            Some((insts[n - 2], format!("    mov {rd}, {rtrue}")))
        };
        let mut clr = vec![insts[n - 4], insts[n - 3]];
        if rep.is_none() {
            clr.push(insts[n - 2]);
        }
        (n - 4, k, rd, clr, rep)
    } else if n >= 6
        && let Some((cr, k)) = parse_cmp_imm(&lines[insts[n - 6]])
        && cr == rf
        && lines[insts[n - 5]].trim() == "ite eq"
        && let Some((rt, rtrue)) = parse_cond_mov(insts[n - 4], "moveq")
        && let Some((rt2, rd)) = parse_cond_mov(insts[n - 3], "movne")
        && rt == rt2
        && let Some((md, ms)) = parse_mov_rr(&lines[insts[n - 2]])
        && md == rd
        && ms == rt
    {
        let rep = if rtrue == rd {
            None
        } else {
            Some((insts[n - 2], format!("    mov {rd}, {rtrue}")))
        };
        let mut clr = vec![insts[n - 6], insts[n - 5], insts[n - 4], insts[n - 3]];
        if rep.is_none() {
            clr.push(insts[n - 2]);
        }
        (n - 6, k, rd, clr, rep)
    } else if n >= 5
        && let Some((cr, k)) = parse_cmp_imm(&lines[insts[n - 5]])
        && cr == rf
        && lines[insts[n - 4]].trim() == "ite eq"
        && let Some((rd, rtrue)) = parse_cond_mov(insts[n - 3], "moveq")
        && let Some((rd2, rd_src)) = parse_cond_mov(insts[n - 2], "movne")
        && rd == rd2
        && rd_src == rd
    {
        let rep = if rtrue == rd {
            None
        } else {
            Some((insts[n - 3], format!("    mov {rd}, {rtrue}")))
        };
        let mut clr = vec![insts[n - 5], insts[n - 4], insts[n - 2]];
        if rep.is_none() {
            clr.push(insts[n - 3]);
        }
        (n - 5, k, rd, clr, rep)
    } else {
        return None;
    };

    if last_val > max_val || used_vals.contains(&last_val) {
        return None;
    }
    let rf_m = reg_mask(rf);
    let rdst_m = reg_mask(r_dst);
    let mut prefix_defs = 0u16;
    let mut it_rem = 0u8;
    for &idx in &insts[..cmp_pos] {
        if !is_pure_reg_prefix_insn(&lines[idx]) {
            return None;
        }
        let t = lines[idx].trim();
        let in_it = it_rem > 0;
        if let Some((mn, _)) = split_insn(t)
            && matches!(mn, "it" | "itt" | "ite" | "ittt" | "itte" | "itet" | "itee")
        {
            it_rem = (mn.len() - 1) as u8;
            continue;
        }
        it_rem = it_rem.saturating_sub(1);
        let (_, defs) = insn_use_def(t, in_it);
        if (defs & (rf_m | rdst_m)) != 0 {
            return None;
        }
        prefix_defs |= defs;
    }
    if it_rem != 0 {
        return None;
    }
    // Every register defined in the prefix (and any temporary written by the select) must be
    // dead on entry to `join_lbl` so jumping straight to `join_lbl` for `rF != last_val` is exact.
    if (prefix_defs & join_live_in) != 0 {
        return None;
    }
    Some(TrailingSelectSplit {
        last_val,
        join_lbl: join_lbl.to_string(),
        clear_lines,
        replace_line,
    })
}

/// Lowers bounded dense/semi-dense sequential `cmp rF, #k; bne next` match chains into a single
/// Thumb-2 `tbb [pc, rF]` byte jump table, deduplicating identical arm bodies (#653).
fn lower_match_to_tbb_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    use std::collections::{HashMap, HashSet};
    let len = fn_end - fn_start;
    if len < 12 {
        return;
    }
    let (live_in, _) = compute_fn_liveness(lines, fn_start, fn_end);

    // Split function into basic blocks.
    let mut blocks: Vec<TbbBlock> = Vec::new();
    let mut cur = TbbBlock {
        label: None,
        label_line: None,
        inst_lines: Vec::new(),
        has_directive: false,
    };
    let mut fn_prefix = String::from("__tbb");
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
            cur = TbbBlock {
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
    if blocks.len() < 6 {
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
    let has_fallthrough_into = |bi: usize| -> bool {
        if bi == 0 {
            return false;
        }
        blocks[bi - 1]
            .inst_lines
            .last()
            .is_none_or(|&idx| !is_uncond_term_line(&lines[idx]))
    };

    for gb in 0..blocks.len() {
        let g_insts = &blocks[gb].inst_lines;
        if g_insts.len() < 2 {
            continue;
        }
        let Some((rf_s, bound)) = parse_cmp_imm(&lines[g_insts[g_insts.len() - 2]]) else {
            continue;
        };
        let rf = rf_s.to_string();
        if !is_tbb_index_reg(&rf) || bound > 32 {
            continue;
        }
        let Some((b_mn, b_tgt)) = parse_branch_target(&lines[g_insts[g_insts.len() - 1]]) else {
            continue;
        };
        let (max_val, entry_bb) = match b_mn {
            "bls" => {
                let Some(&eb) = label_to_bb.get(b_tgt) else {
                    continue;
                };
                if eb <= gb
                    || branch_refs.get(b_tgt).copied().unwrap_or(0) != 1
                    || has_fallthrough_into(eb)
                {
                    continue;
                }
                (bound, eb)
            }
            "blo" if bound >= 1 => {
                let Some(&eb) = label_to_bb.get(b_tgt) else {
                    continue;
                };
                if eb <= gb
                    || branch_refs.get(b_tgt).copied().unwrap_or(0) != 1
                    || has_fallthrough_into(eb)
                {
                    continue;
                }
                (bound - 1, eb)
            }
            "bhi" => {
                let eb = gb + 1;
                if eb >= blocks.len() {
                    continue;
                }
                if blocks[eb]
                    .label
                    .as_ref()
                    .is_some_and(|l| branch_refs.get(l).copied().unwrap_or(0) != 0)
                {
                    continue;
                }
                (bound, eb)
            }
            "bhs" if bound >= 1 => {
                let eb = gb + 1;
                if eb >= blocks.len() {
                    continue;
                }
                if blocks[eb]
                    .label
                    .as_ref()
                    .is_some_and(|l| branch_refs.get(l).copied().unwrap_or(0) != 0)
                {
                    continue;
                }
                (bound - 1, eb)
            }
            _ => continue,
        };
        if !(3..=32).contains(&max_val) {
            continue;
        }

        // Walk sequential `cmp rF, #val; bne next_lbl` dispatch chain from `entry_bb`.
        let mut arms: Vec<(u32, usize, usize)> = Vec::new();
        let mut used_vals: HashSet<u32> = HashSet::new();
        let mut cur_bb = entry_bb;
        let mut chain_ok = true;
        while cur_bb + 1 < blocks.len() {
            let ci = &blocks[cur_bb].inst_lines;
            if ci.len() != 2 || blocks[cur_bb].has_directive {
                break;
            }
            let Some((cr, val)) = parse_cmp_imm(&lines[ci[0]]) else {
                break;
            };
            if cr != rf || val > max_val || used_vals.contains(&val) {
                break;
            }
            let Some((mn, next_lbl)) = parse_branch_target(&lines[ci[1]]) else {
                break;
            };
            if mn != "bne" {
                break;
            }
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
            if branch_refs.get(arm_lbl).copied().unwrap_or(0) != 0 {
                chain_ok = false;
                break;
            }
            if branch_refs.get(next_lbl).copied().unwrap_or(0) != 1 || has_fallthrough_into(next_bb)
            {
                chain_ok = false;
                break;
            }
            used_vals.insert(val);
            arms.push((val, cur_bb, arm_bb));
            cur_bb = next_bb;
        }
        if !chain_ok || arms.len() < 3 {
            continue;
        }
        let default_bb = cur_bb;
        if default_bb <= entry_bb || blocks[default_bb].label.is_none() {
            continue;
        }

        // Build deleted dispatch blocks set (`arms[1..]`'s `disp_bb`s) and check arm fallthrough safety.
        let mut deleted_bbs: HashSet<usize> = arms[1..].iter().map(|&(_, d, _)| d).collect();
        let mut safe_fallthrough = true;
        for &(_, _, arm_bb) in &arms {
            let ends_uncond = blocks[arm_bb]
                .inst_lines
                .last()
                .is_some_and(|&idx| is_uncond_term_line(&lines[idx]));
            if !ends_uncond && deleted_bbs.contains(&(arm_bb + 1)) {
                safe_fallthrough = false;
                break;
            }
        }
        if !safe_fallthrough {
            continue;
        }

        // Deduplicate identical self-contained arm bodies (e.g. `4`/`7` and `5`/`6`).
        let mut body_to_lbl: HashMap<Vec<String>, String> = HashMap::new();
        let mut val_to_lbl: HashMap<u32, String> = HashMap::new();
        for &(val, _, arm_bb) in &arms {
            let arm_lbl = blocks[arm_bb].label.as_ref().unwrap().clone();
            let ends_uncond = blocks[arm_bb]
                .inst_lines
                .last()
                .is_some_and(|&idx| is_uncond_term_line(&lines[idx]));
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

        // Optionally split a trailing `cmp rF, #last` conditional select inside `default_bb`.
        let tbb_ctx = TbbCtx {
            lines,
            fn_start,
            live_in: &live_in,
            blocks: &blocks,
            label_to_bb: &label_to_bb,
        };
        let split =
            try_match_trailing_select(&tbb_ctx, entry_bb, default_bb, &rf, max_val, &used_vals);
        let default_lbl = blocks[default_bb].label.as_ref().unwrap().clone();
        let mut table_targets: Vec<String> = Vec::with_capacity((max_val + 1) as usize);
        for v in 0..=max_val {
            if let Some(lbl) = val_to_lbl.get(&v) {
                table_targets.push(lbl.clone());
            } else if let Some(ref sp) = split {
                if v == sp.last_val {
                    table_targets.push(default_lbl.clone());
                } else {
                    table_targets.push(sp.join_lbl.clone());
                }
            } else {
                table_targets.push(default_lbl.clone());
            }
        }

        // Verify all table targets are strictly forward of `entry_bb` and fit safely in 8-bit
        // halfword `tbb` offsets (`offset <= 500` bytes conservatively).
        let mut max_target_bb = entry_bb;
        let mut forward_ok = true;
        for lbl in &table_targets {
            let Some(&tb) = label_to_bb.get(lbl) else {
                forward_ok = false;
                break;
            };
            if tb <= entry_bb || deleted_bbs.contains(&tb) {
                forward_ok = false;
                break;
            }
            max_target_bb = max_target_bb.max(tb);
        }
        if !forward_ok {
            continue;
        }
        let mut est_bytes = ((max_val + 2) & !1) as usize;
        let mut dir_ok = true;
        for (bi, blk) in blocks
            .iter()
            .enumerate()
            .take(max_target_bb)
            .skip(entry_bb + 1)
        {
            if deleted_bbs.contains(&bi) {
                continue;
            }
            if blk.has_directive {
                dir_ok = false;
                break;
            }
            est_bytes += blk.inst_lines.len() * 4;
        }
        if !dir_ok || est_bytes > 500 {
            continue;
        }

        // Emit `tbb [pc, rF]` + byte offset table in place of `entry_bb`'s first compare.
        let tbl_lbl = format!("{fn_prefix}__tbb_{entry_bb}");
        let mut tbb_block = format!("    tbb [pc, {rf}]\n{tbl_lbl}:");
        for tgt in &table_targets {
            tbb_block.push_str(&format!("\n    .byte ({tgt} - {tbl_lbl}) / 2"));
        }
        tbb_block.push_str("\n    .align 2");
        lines[blocks[entry_bb].inst_lines[0]] = tbb_block;
        lines[blocks[entry_bb].inst_lines[1]].clear();

        // Remove superseded dispatch blocks and deduplicated identical arm blocks.
        for bi in deleted_bbs {
            if let Some(ll) = blocks[bi].label_line {
                lines[ll].clear();
            }
            for &idx in &blocks[bi].inst_lines {
                lines[idx].clear();
            }
        }
        if let Some(sp) = split {
            for idx in sp.clear_lines {
                lines[idx].clear();
            }
            if let Some((idx, rep)) = sp.replace_line {
                lines[idx] = rep;
            }
        }
        // One lowered table per pass avoids stale block/liveness indices.
        break;
    }
}

fn reg_idx_0_12(r: &str) -> Option<usize> {
    let m = reg_mask(r);
    if m == 0 {
        return None;
    }
    let idx = m.trailing_zeros() as usize;
    (idx <= 12).then_some(idx)
}

fn parse_movw_movt_ext(line: &str) -> Option<(&str, usize, u32)> {
    let (mn, ops) = split_insn(line)?;
    if mn != "movw" && mn != "movt" {
        return None;
    }
    let (rd_s, imm_s) = ops.split_once(',')?;
    let rd = reg_idx_0_12(rd_s.trim())?;
    let imm = parse_imm_u32(imm_s.trim())?;
    (imm <= 0xFFFF).then_some((mn, rd, imm))
}

fn is_cond_branch_mn_ext(mn: &str) -> bool {
    matches!(
        mn,
        "beq"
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
    )
}

/// Intra-BB `movw`/`movt` constant CSE & nearby base-address sharing after `ssat` collapse,
/// block merging, DSP fusion, and loop-invariant hoisting (#675, #717):
/// - Eliminates or copies repeated 32-bit constants (e.g. `smmla` `0x5A82_0000`).
/// - Rewrites nearby 32-bit addresses/constants within `±4095` of a live known register into a
///   single `add`/`sub rD, rK, #diff` instead of a 2-insn `movw`/`movt` pair (#717).
/// - Preserves `known_const` across `it*` blocks (invalidating only predicated defs) and
///   conditional branches (fallthrough dominates subsequent straight-line code).
fn cse_movw_movt_after_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let mut known_const: [Option<u32>; 13] = [None; 13];
    let mut off = 0usize;
    let mut it_rem = 0usize;
    while off < len {
        let abs = fn_start + off;
        if in_asm[abs] {
            known_const = [None; 13];
            it_rem = 0;
            off += 1;
            continue;
        }
        let t = lines[abs].trim();
        if t.is_empty() || t.starts_with("//") {
            off += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            known_const = [None; 13];
            it_rem = 0;
            off += 1;
            continue;
        }
        let Some((mn, ops)) = split_insn(t) else {
            known_const = [None; 13];
            off += 1;
            continue;
        };
        if it_rem > 0 {
            it_rem -= 1;
            if is_bb_barrier_insn(mn) {
                known_const = [None; 13];
            } else {
                let (_, mut def_mask) = insn_use_def(t, false);
                if matches!(mn, "smlal" | "umlal") {
                    def_mask |= all_mentioned_mask(ops);
                }
                for (r, slot) in known_const.iter_mut().enumerate() {
                    if (def_mask & (1u16 << r)) != 0 {
                        *slot = None;
                    }
                }
            }
            off += 1;
            continue;
        }
        if mn.starts_with("it") && mn.len() <= 5 && mn[1..].bytes().all(|b| b == b't' || b == b'e')
        {
            it_rem = mn.len() - 1;
            off += 1;
            continue;
        }
        if is_cond_branch_mn_ext(mn) {
            off += 1;
            continue;
        }
        if is_bb_barrier_insn(mn) {
            known_const = [None; 13];
            off += 1;
            continue;
        }
        if let Some(("movw", rd, lo)) = parse_movw_movt_ext(t) {
            if let Some(next_off) = next_insn_in_bb(lines, fn_start, off + 1, len)
                && !in_asm[fn_start + next_off]
                && let Some(("movt", rd2, hi)) = parse_movw_movt_ext(&lines[fn_start + next_off])
                && rd2 == rd
            {
                let full = (hi << 16) | lo;
                if known_const[rd] == Some(full) {
                    lines[abs].clear();
                    lines[fn_start + next_off].clear();
                } else if let Some(rk) = known_const.iter().position(|&c| c == Some(full)) {
                    lines[abs] = format!("    mov r{rd}, r{rk}");
                    lines[fn_start + next_off].clear();
                    known_const[rd] = Some(full);
                } else if let Some((rk, base)) = known_const
                    .iter()
                    .enumerate()
                    .filter_map(|(r, c)| {
                        let base = (*c)?;
                        if r == 9 {
                            return None;
                        }
                        let diff = full.abs_diff(base);
                        (diff <= 4095).then_some((r, base, diff))
                    })
                    .min_by_key(|&(r, base, diff)| (diff, u8::from(r != rd), u8::from(full < base)))
                    .map(|(r, base, _)| (r, base))
                {
                    if full >= base {
                        let diff = full - base;
                        lines[abs] = format!("    add r{rd}, r{rk}, #{diff}");
                    } else {
                        let diff = base - full;
                        lines[abs] = format!("    sub r{rd}, r{rk}, #{diff}");
                    }
                    lines[fn_start + next_off].clear();
                    known_const[rd] = Some(full);
                } else {
                    known_const[rd] = Some(full);
                }
                off = next_off + 1;
                continue;
            }
            if known_const[rd] == Some(lo) {
                lines[abs].clear();
            } else {
                known_const[rd] = Some(lo);
            }
            off += 1;
            continue;
        }
        if matches!(mn, "mov" | "movs")
            && let Some((rd_s, src_s)) = ops.split_once(',')
            && let Some(rd) = reg_idx_0_12(rd_s.trim())
        {
            if let Some(imm) = parse_imm_u32(src_s.trim()) {
                known_const[rd] = Some(imm);
            } else if let Some(rs) = reg_idx_0_12(src_s.trim()) {
                known_const[rd] = known_const[rs];
            } else {
                known_const[rd] = None;
            }
            off += 1;
            continue;
        }
        if matches!(mn, "add" | "adds" | "sub" | "subs") {
            let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
            if parts.len() == 3
                && let Some(rd) = reg_idx_0_12(parts[0])
                && let Some(rn) = reg_idx_0_12(parts[1])
                && let Some(imm) = parse_imm_u32(parts[2])
            {
                known_const[rd] = known_const[rn].map(|base| {
                    if mn.starts_with("add") {
                        base.wrapping_add(imm)
                    } else {
                        base.wrapping_sub(imm)
                    }
                });
                off += 1;
                continue;
            }
        }
        let (_, mut def_mask) = insn_use_def(t, false);
        if matches!(mn, "smlal" | "umlal") {
            def_mask |= all_mentioned_mask(ops);
        }
        for (r, slot) in known_const.iter_mut().enumerate() {
            if (def_mask & (1u16 << r)) != 0 {
                *slot = None;
            }
        }
        off += 1;
    }
}

/// Hoists loop-invariant `movw rX, #lo; movt rX, #hi` pairs out of a call-free natural loop:
/// 1. When `rX` is dead on entry and defined nowhere else in the loop (and the pair is in the
///    header BB), hoists `movw`/`movt` in place.
/// 2. When the same 32-bit constant is materialized >= 2 times in the loop (even across `it`
///    blocks / internal branches, and even if `rX` is reused as scratch in between), hoists it
///    once into a free register (an unused pushed callee-saved reg, `r14` when saved/restored
///    via `push {..., lr}` / `pop {..., pc}`, or an unpushed callee-saved reg widened into a leaf
///    function's `push`/`pop`) and feeds consumers (`smmul`/`smmla`/ALU) directly (#675, #717).
fn hoist_loop_movw_movt_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 6 {
        return;
    }
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    const CS_REGS: &[(&str, u16)] = &[
        ("r11", 1 << 11),
        ("r10", 1 << 10),
        ("r8", 1 << 8),
        ("r7", 1 << 7),
        ("r6", 1 << 6),
        ("r5", 1 << 5),
        ("r4", 1 << 4),
    ];
    let entry_push_off =
        (0..len).find(|&o| split_insn(&lines[fn_start + o]).is_some_and(|(mn, _)| mn == "push"));
    let entry_push_ops = entry_push_off
        .and_then(|o| split_insn(&lines[fn_start + o]).map(|(_, ops)| ops.to_string()));
    let pushed_cs: Vec<(&'static str, u16)> = entry_push_ops
        .as_deref()
        .map(|ops| {
            CS_REGS
                .iter()
                .copied()
                .filter(|(r, _)| ops.contains(r))
                .collect()
        })
        .unwrap_or_default();
    let fn_r14_ok = {
        let chunk = &lines[fn_start..fn_end];
        entry_push_ops
            .as_deref()
            .is_some_and(|ops| ops.ends_with("lr}"))
            && chunk
                .iter()
                .any(|l| l.trim().starts_with("pop {") && l.contains("pc}"))
            && chunk.iter().all(|l| {
                l.trim().starts_with("push {")
                    || !l
                        .split(|c: char| !c.is_ascii_alphanumeric())
                        .any(|s| matches!(s, "lr" | "r14"))
            })
    };
    let unpushed_cs: Vec<(&'static str, u16)> = {
        let can_widen = entry_push_ops
            .as_deref()
            .is_some_and(|ops| !ops.contains("lr"))
            && (0..len).all(|o| {
                let t = lines[fn_start + o].trim();
                if in_asm[fn_start + o] {
                    return false;
                }
                if let Some((mn, ops)) = split_insn(t) {
                    if matches!(mn, "bl" | "blx") {
                        return false;
                    }
                    if mn != "push"
                        && mn != "pop"
                        && ops
                            .split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|tok| matches!(tok, "sp" | "r13"))
                    {
                        return false;
                    }
                }
                true
            });
        if can_widen {
            let mut fn_used_mask = 0u16;
            for o in 0..len {
                let (u, d) = insn_use_def(&lines[fn_start + o], false);
                fn_used_mask |= u | d;
            }
            CS_REGS
                .iter()
                .copied()
                .filter(|(r, m)| {
                    !pushed_cs.iter().any(|(pr, _)| pr == r) && (fn_used_mask & m) == 0
                })
                .collect()
        } else {
            Vec::new()
        }
    };
    let mut newly_pushed: Vec<&'static str> = Vec::new();
    let mut r14_loops: Vec<(usize, usize)> = Vec::new();
    let mut cs_loops: Vec<(u16, usize, usize)> = Vec::new();
    let mut label_off: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut branch_srcs: std::collections::HashMap<String, Vec<usize>> =
        std::collections::HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_off.insert(lbl.to_string(), off);
        } else if let Some((mn, ops)) = split_insn(t)
            && (mn == "b" || is_cond_branch_mn_ext(mn))
        {
            let tgt = if matches!(mn, "cbz" | "cbnz") {
                ops.split_once(',').map_or("", |(_, tg)| tg.trim())
            } else {
                ops
            };
            if !tgt.is_empty() {
                branch_srcs.entry(tgt.to_string()).or_default().push(off);
            }
        }
    }
    let mut headers: Vec<_> = label_off.iter().collect();
    headers.sort_unstable_by_key(|&(_, off)| *off);
    for (hdr_lbl, &h_off) in headers {
        if h_off == 0 {
            continue;
        }
        // Preheader must fall through directly into `hdr_lbl:`.
        let prev_t = lines[fn_start + h_off - 1].trim();
        if let Some((pmn, pops)) = split_insn(prev_t)
            && (pmn == "b"
                || (pmn == "bx" && pops == "lr")
                || (pmn == "pop" && pops.contains("pc")))
        {
            continue;
        }
        let Some(srcs) = branch_srcs.get(hdr_lbl) else {
            continue;
        };
        let back_edges: Vec<usize> = srcs.iter().copied().filter(|&s| s > h_off).collect();
        if back_edges.len() != 1 || srcs.iter().any(|&s| s < h_off) {
            continue;
        }
        let latch_off = back_edges[0];
        // Require a call-free natural loop (may contain `it` blocks and internal branches,
        // but no calls, no `bx`/`tbb`/`tbh`/`pop {pc}`, no inline asm, and no external entry
        // into internal labels).
        let call_free_natural = (h_off..=latch_off).all(|o| {
            let t = lines[fn_start + o].trim();
            if t.contains('\n') || in_asm[fn_start + o] {
                return false;
            }
            if o > h_off
                && let Some(lbl) = t.strip_suffix(':')
                && !lbl.contains(' ')
                && branch_srcs
                    .get(lbl)
                    .is_some_and(|bs| bs.iter().any(|&s| s < h_off || s > latch_off))
            {
                return false;
            }
            split_insn(t).is_none_or(|(m, ops)| {
                !(matches!(m, "bl" | "blx" | "tbb" | "tbh") || (m == "bx" && ops != "lr"))
            })
        });
        if !call_free_natural {
            continue;
        }
        // Pass 1: hoist `movw rX; movt rX` in-place when in the header BB, `rX` is dead on entry,
        // and `rX` is never redefined anywhere in the loop.
        // Also collect all unpredicated `movw rX; movt rX` pairs across the loop for Pass 2.
        type Mov32Site = (usize, usize, usize);
        let mut prefix = String::new();
        let mut o = h_off + 1;
        let mut in_header_bb = true;
        let mut it_rem = 0usize;
        let mut repeated: std::collections::HashMap<(u32, u32), Vec<Mov32Site>> =
            std::collections::HashMap::new();
        while o < latch_off {
            let t = lines[fn_start + o].trim();
            if t.is_empty() || t.starts_with("//") {
                o += 1;
                continue;
            }
            if let Some(lbl) = t.strip_suffix(':')
                && !lbl.contains(' ')
            {
                if branch_srcs.contains_key(lbl) {
                    in_header_bb = false;
                }
                it_rem = 0;
                o += 1;
                continue;
            }
            if it_rem > 0 {
                it_rem -= 1;
                o += 1;
                continue;
            }
            if let Some((mn, _)) = split_insn(t) {
                if mn.starts_with("it")
                    && mn.len() <= 5
                    && mn[1..].bytes().all(|b| b == b't' || b == b'e')
                {
                    it_rem = mn.len() - 1;
                    o += 1;
                    continue;
                }
                if is_bb_barrier_insn(mn) {
                    in_header_bb = false;
                    o += 1;
                    continue;
                }
            }
            if let Some(("movw", rd, lo)) = parse_movw_movt_ext(t)
                && let Some(next_o) = next_insn_in_bb(lines, fn_start, o + 1, latch_off)
                && let Some(("movt", rd2, hi)) = parse_movw_movt_ext(&lines[fn_start + next_o])
                && rd2 == rd
            {
                let rm = 1u16 << rd;
                let other_def = (h_off + 1..=latch_off).any(|k| {
                    k != o && k != next_o && (insn_use_def(&lines[fn_start + k], false).1 & rm) != 0
                });
                if in_header_bb && (live_before[h_off] & rm) == 0 && !other_def {
                    prefix.push_str(&lines[fn_start + o]);
                    prefix.push('\n');
                    prefix.push_str(&lines[fn_start + next_o]);
                    prefix.push('\n');
                    lines[fn_start + o].clear();
                    lines[fn_start + next_o].clear();
                } else {
                    repeated.entry((lo, hi)).or_default().push((o, next_o, rd));
                }
                o = next_o + 1;
                continue;
            }
            o += 1;
        }

        // Pass 2: hoist the most-repeated 32-bit constant(s) (>= 2 occurrences) into a free
        // register (`pushed_cs`, `r14`, or widened leaf `unpushed_cs`) (#675, #717).
        let mut loop_used_mask = live_before[h_off];
        for k in (h_off + 1)..=latch_off {
            let (u, d) = insn_use_def(&lines[fn_start + k], false);
            loop_used_mask |= u | d;
        }
        let mut cands: Vec<((u32, u32), Vec<Mov32Site>)> = repeated
            .into_iter()
            .filter(|(_, sites)| sites.len() >= 2)
            .collect();
        cands.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        for ((lo, hi), sites) in cands {
            // Pick a free register for this loop.
            let mut chosen: Option<(&'static str, Option<u16>, bool)> = None;
            for &(rname, rmask) in &pushed_cs {
                if (loop_used_mask & rmask) == 0
                    && cs_loops
                        .iter()
                        .all(|&(m, a, b)| m != rmask || latch_off < a || h_off > b)
                {
                    chosen = Some((rname, Some(rmask), false));
                    break;
                }
            }
            if chosen.is_none()
                && fn_r14_ok
                && r14_loops.iter().all(|&(a, b)| latch_off < a || h_off > b)
            {
                chosen = Some(("r14", None, false));
            }
            if chosen.is_none() {
                for &(rname, rmask) in &unpushed_cs {
                    if (loop_used_mask & rmask) == 0
                        && cs_loops
                            .iter()
                            .all(|&(m, a, b)| m != rmask || latch_off < a || h_off > b)
                    {
                        chosen = Some((rname, Some(rmask), true));
                        break;
                    }
                }
            }
            let Some((hoist_reg, hoist_mask, needs_push)) = chosen else {
                break;
            };
            prefix.push_str(&format!("    movw {hoist_reg}, #0x{lo:04X}\n"));
            prefix.push_str(&format!("    movt {hoist_reg}, #0x{hi:04X}\n"));
            if let Some(rmask) = hoist_mask {
                loop_used_mask |= rmask;
                cs_loops.push((rmask, h_off, latch_off));
                if needs_push && !newly_pushed.contains(&hoist_reg) {
                    newly_pushed.push(hoist_reg);
                }
            } else {
                r14_loops.push((h_off, latch_off));
            }
            for (w_off, t_off, rd) in sites {
                let rd_name = format!("r{rd}");
                let rd_m = 1u16 << rd;
                // Check if all consumers of `rd` in the same BB before its next def can accept
                // `hoist_reg` directly as a source operand and `rd` dies at the last one.
                let mut consumers: Vec<usize> = Vec::new();
                let mut can_direct = true;
                let mut last_killed_by_def = false;
                for k in (t_off + 1)..=latch_off {
                    let kt = lines[fn_start + k].trim();
                    if kt.is_empty() || kt.starts_with("//") {
                        continue;
                    }
                    if kt.ends_with(':') {
                        can_direct = false;
                        break;
                    }
                    let Some((cmn, cops)) = split_insn(kt) else {
                        can_direct = false;
                        break;
                    };
                    if cmn.starts_with("it") || is_bb_barrier_insn(cmn) {
                        if (insn_use_def(kt, false).0 & rd_m) != 0 {
                            can_direct = false;
                        }
                        break;
                    }
                    let (cu, cd) = insn_use_def(kt, false);
                    if (cu & rd_m) != 0 {
                        let supported = matches!(
                            cmn,
                            "smmul"
                                | "smmla"
                                | "mul"
                                | "mla"
                                | "mls"
                                | "add"
                                | "sub"
                                | "rsb"
                                | "and"
                                | "orr"
                                | "eor"
                                | "bic"
                        );
                        if !supported
                            || !cops.split_once(',').is_some_and(|(dst, rhs)| {
                                dst.trim() != rd_name && (all_mentioned_mask(rhs) & rd_m) != 0
                            })
                        {
                            can_direct = false;
                            break;
                        }
                        consumers.push(k);
                    }
                    if (cd & rd_m) != 0 {
                        last_killed_by_def = true;
                        break;
                    }
                }
                let dead_after = last_killed_by_def
                    || consumers
                        .last()
                        .is_some_and(|&lk| (live_after[lk] & rd_m) == 0);
                if can_direct && !consumers.is_empty() && dead_after {
                    for k in consumers {
                        let kt = lines[fn_start + k].trim().to_string();
                        if let Some((cmn, cops)) = split_insn(&kt)
                            && let Some((dst, rhs)) = cops.split_once(',')
                        {
                            let new_rhs: Vec<String> = rhs
                                .split(',')
                                .map(|p| {
                                    let pt = p.trim();
                                    if pt == rd_name {
                                        hoist_reg.to_string()
                                    } else {
                                        pt.to_string()
                                    }
                                })
                                .collect();
                            lines[fn_start + k] =
                                format!("    {cmn} {}, {}", dst.trim(), new_rhs.join(", "));
                        }
                    }
                    lines[fn_start + w_off].clear();
                    lines[fn_start + t_off].clear();
                } else {
                    lines[fn_start + w_off] = format!("    mov {rd_name}, {hoist_reg}");
                    lines[fn_start + t_off].clear();
                }
            }
        }

        if !prefix.is_empty() {
            prefix.push_str(&lines[fn_start + h_off]);
            lines[fn_start + h_off] = prefix;
        }
    }

    // If any unpushed callee-saved register was widened in a leaf function, update its
    // `push {..}` and matching `pop {..}` instructions in canonical register order.
    if !newly_pushed.is_empty()
        && let Some(push_off) = entry_push_off
    {
        let widen_reg_list = |ops: &str| -> Option<String> {
            let inner = ops.trim().strip_prefix('{')?.strip_suffix('}')?;
            let mut regs: Vec<&str> = inner
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            for &nr in &newly_pushed {
                if !regs.contains(&nr) {
                    regs.push(nr);
                }
            }
            regs.sort_unstable_by_key(|r| match *r {
                "r4" => 4u8,
                "r5" => 5,
                "r6" => 6,
                "r7" => 7,
                "r8" => 8,
                "r9" => 9,
                "r10" => 10,
                "r11" => 11,
                "lr" => 14,
                "pc" => 15,
                _ => 20,
            });
            Some(format!("{{{}}}", regs.join(", ")))
        };
        if let Some((_, pops)) = split_insn(&lines[fn_start + push_off])
            && let Some(new_list) = widen_reg_list(pops)
        {
            lines[fn_start + push_off] = format!("    push {new_list}");
        }
        for o in 0..len {
            if let Some((mn, pops)) = split_insn(&lines[fn_start + o])
                && mn == "pop"
                && let Some(new_list) = widen_reg_list(pops)
            {
                lines[fn_start + o] = format!("    pop {new_list}");
            }
        }
    }
}

/// Collapses adjacent intra-BB `mov rA, rB; mov rC, rA` copy chains (when `rA` is dead after
/// `mov rC, rA`):
/// - Ping-pong `mov r0, r3; mov r3, r0` -> both deleted!
/// - Two-hop `mov r3, r4; mov r12, r3` -> `mov r12, r4`!
///
/// (#719)
fn coalesce_mov_chains_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 2 {
        return;
    }
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let (_, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut it_rem = 0usize;
    let mut off = 0usize;
    while off < len {
        let abs = fn_start + off;
        if in_asm[abs] {
            it_rem = 0;
            off += 1;
            continue;
        }
        let t = lines[abs].trim();
        if t.is_empty() || t.starts_with("//") {
            off += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            it_rem = 0;
            off += 1;
            continue;
        }
        if it_rem > 0 {
            it_rem -= 1;
            off += 1;
            continue;
        }
        if let Some((mn, _)) = split_insn(t)
            && mn.starts_with("it")
            && mn.len() <= 5
            && mn[1..].bytes().all(|b| b == b't' || b == b'e')
        {
            it_rem = mn.len() - 1;
            off += 1;
            continue;
        }
        if let Some((ra, rb)) = parse_mov_rr(t)
            && ra != rb
            && reg_idx_0_12(ra).is_some()
            && reg_idx_0_12(rb).is_some()
            && let Some(n1) = next_insn_in_bb(lines, fn_start, off + 1, len)
            && !in_asm[fn_start + n1]
            && let Some((rc, ra2)) = parse_mov_rr(&lines[fn_start + n1])
            && ra2 == ra
            && reg_idx_0_12(rc).is_some()
            && (live_after[n1] & reg_mask(ra)) == 0
        {
            if rc == rb {
                lines[abs].clear();
                lines[fn_start + n1].clear();
            } else {
                lines[abs] = format!("    mov {rc}, {rb}");
                lines[fn_start + n1].clear();
            }
            off = n1 + 1;
            continue;
        }
        off += 1;
    }
}

/// Hoists a phi-join `mov rDst, rPhi` out of a join label `join:` onto its incoming edges when:
/// - `join:` is entered by fallthrough from `mov rPhi, rSrc` plus one or more unconditional
///   `b join` cold branches,
/// - `rPhi` is dead immediately after `mov rDst, rPhi`.
///
/// This turns hot fallthrough `bhi cold; mov r3, r4; join: mov r12, r3` into
/// `bhi cold; mov r12, r4; join:` (-1 hot instruction per join, #719).
fn hoist_phi_join_mov_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 4 {
        return;
    }
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    if in_asm[fn_start..fn_end].iter().any(|&x| x)
        || (0..len).any(|o| {
            let t = lines[fn_start + o].trim();
            t.contains('\n') || split_insn(t).is_some_and(|(m, _)| matches!(m, "tbb" | "tbh"))
        })
    {
        return;
    }
    let (_, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    // Mark instructions inside `it*` blocks so we never touch predicated `mov` or `b`.
    let mut in_it = vec![false; len];
    let mut it_rem = 0usize;
    for o in 0..len {
        let t = lines[fn_start + o].trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            it_rem = 0;
            continue;
        }
        if it_rem > 0 {
            in_it[o] = true;
            it_rem -= 1;
            continue;
        }
        if let Some((mn, _)) = split_insn(t)
            && mn.starts_with("it")
            && mn.len() <= 5
            && mn[1..].bytes().all(|b| b == b't' || b == b'e')
        {
            it_rem = mn.len() - 1;
        }
    }

    // Collect all branch sources per target label, recording whether every incoming branch is an
    // unpredicated unconditional `b <lbl>`.
    let mut uncond_b_srcs: std::collections::HashMap<String, Vec<usize>> =
        std::collections::HashMap::new();
    let mut has_other_ref: std::collections::HashSet<String> = std::collections::HashSet::new();
    for o in 0..len {
        let t = lines[fn_start + o].trim();
        let Some((mn, ops)) = split_insn(t) else {
            continue;
        };
        if mn == "b" {
            let tgt = ops.trim();
            if in_it[o] {
                has_other_ref.insert(tgt.to_string());
            } else {
                uncond_b_srcs.entry(tgt.to_string()).or_default().push(o);
            }
        } else if is_cond_branch_mn_ext(mn) {
            let tgt = if matches!(mn, "cbz" | "cbnz") {
                ops.split_once(',').map_or("", |(_, tg)| tg.trim())
            } else {
                ops.trim()
            };
            if !tgt.is_empty() {
                has_other_ref.insert(tgt.to_string());
            }
        }
    }

    let prev_insn_in_bb = |lines: &[String], before: usize| -> Option<usize> {
        let mut p = before;
        while p > 0 {
            p -= 1;
            let t = lines[fn_start + p].trim();
            if t.is_empty() || t.starts_with("//") {
                continue;
            }
            if t.ends_with(':') || t.starts_with('.') {
                return None;
            }
            return Some(p);
        }
        None
    };

    for l_off in 1..len {
        let t = lines[fn_start + l_off].trim();
        let Some(lbl) = t.strip_suffix(':') else {
            continue;
        };
        if lbl.contains(' ') || has_other_ref.contains(lbl) {
            continue;
        }
        let Some(br_srcs) = uncond_b_srcs.get(lbl) else {
            continue;
        };
        if br_srcs.is_empty() {
            continue;
        }
        // Require fallthrough predecessor ending with unpredicated `mov rPhi, rSrc`.
        let Some(prev_off) = prev_insn_in_bb(lines, l_off) else {
            continue;
        };
        if in_it[prev_off] {
            continue;
        }
        // First instruction in `lbl:` must be unpredicated `mov rDst, rPhi` with `rPhi` dead after.
        let Some(mov_off) = next_insn_in_bb(lines, fn_start, l_off + 1, len) else {
            continue;
        };
        if in_it[mov_off] {
            continue;
        }
        let Some((rdst, rphi)) = parse_mov_rr(&lines[fn_start + mov_off]) else {
            continue;
        };
        if rdst == rphi || reg_idx_0_12(rdst).is_none() || reg_idx_0_12(rphi).is_none() {
            continue;
        }
        if (live_after[mov_off] & reg_mask(rphi)) != 0 {
            continue;
        }
        let Some((p_dst, p_src)) = parse_mov_rr(&lines[fn_start + prev_off]) else {
            continue;
        };
        if p_dst != rphi || p_src == rphi || reg_idx_0_12(p_src).is_none() {
            continue;
        }
        let (rdst, rphi, p_src) = (rdst.to_string(), rphi.to_string(), p_src.to_string());
        // Rewrite fallthrough `mov rPhi, p_src` -> `mov rDst, p_src` (or clear if rDst == p_src).
        if rdst == p_src {
            lines[fn_start + prev_off].clear();
        } else {
            lines[fn_start + prev_off] = format!("    mov {rdst}, {p_src}");
        }
        // Update each cold `b lbl` edge to deliver the value in `rDst`.
        for &br_off in br_srcs {
            if let Some(bp) = prev_insn_in_bb(lines, br_off)
                && !in_it[bp]
                && let Some((bd, bs)) = parse_mov_rr(&lines[fn_start + bp])
                && bd == rphi
                && reg_idx_0_12(bs).is_some()
            {
                if rdst == bs {
                    lines[fn_start + bp].clear();
                } else {
                    lines[fn_start + bp] = format!("    mov {rdst}, {bs}");
                }
            } else {
                lines[fn_start + br_off] =
                    format!("    mov {rdst}, {rphi}\n{}", lines[fn_start + br_off]);
            }
        }
        lines[fn_start + mov_off].clear();
    }
}

pub(crate) fn run_cfg_ext_opts(lines: &mut [String], fn_start: usize, fn_end: usize) {
    fold_shift_into_sat_cfg(lines, fn_start, fn_end);
    coalesce_mov_chains_cfg(lines, fn_start, fn_end);
    forward_mov_into_store_cfg(lines, fn_start, fn_end);
    coalesce_alu_mov_across_independent_cfg(lines, fn_start, fn_end);
    fold_add_imm_zero_mem_cfg(lines, fn_start, fn_end);
    cse_movw_movt_after_cfg(lines, fn_start, fn_end);
    hoist_loop_movw_movt_cfg(lines, fn_start, fn_end);
    lower_match_to_tbb_cfg(lines, fn_start, fn_end);
    crate::peephole_loop::lower_unguarded_dense_match_to_tbb_cfg(lines, fn_start, fn_end);
    hoist_phi_join_mov_cfg(lines, fn_start, fn_end);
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

    #[test]
    fn issue653_lowers_bounded_match_to_tbb_dedup_arms_and_guards_soundness() {
        let asm = "\
// fn update_voice_mirror [ret: none] [r9_vals: 0..0]
__uvm:
    push {r4, r5, r6, lr}
__uvm__bb0:
    cmp r4, #12
    bls __uvm__bb3
__uvm__bb1:
    pop {r4, r5, r6, pc}
__uvm__bb3:
    cmp r4, #1
    bne __uvm__bb6
__uvm__bb5:
    usat r6, #6, r6
__uvm__bb4:
    add r3, r4, r5, lsl #4
    strb r6, [r2, r3]
    pop {r4, r5, r6, pc}
__uvm__bb6:
    cmp r4, #4
    bne __uvm__bb11
__uvm__bb10:
    usat r6, #7, r6
    b __uvm__bb4
__uvm__bb11:
    cmp r4, #7
    bne __uvm__bb16
__uvm__bb15:
    usat r6, #7, r6
    b __uvm__bb4
__uvm__bb16:
    cmp r4, #5
    bne __uvm__bb21
__uvm__bb20:
    sxtb r0, r6
    ssat r6, #7, r0
    b __uvm__bb4
__uvm__bb21:
    cmp r4, #6
    bne __uvm__bb28
__uvm__bb27:
    sxtb r0, r6
    ssat r6, #7, r0
    b __uvm__bb4
__uvm__bb28:
    and r3, r6, #1
    cmp r5, #0
    it eq
    moveq r3, #0
    cmp r4, #12
    it ne
    movne r3, r6
    mov r6, r3
    b __uvm__bb4";
        let out = run_ext(asm);
        assert!(
            out.contains("    tbb [pc, r4]\n"),
            "expected tbb [pc, r4]:\n{out}"
        );
        assert!(
            !out.contains("__uvm__bb15:") && !out.contains("__uvm__bb27:"),
            "duplicate arms bb15 (7==4) and bb27 (6==5) must be deduplicated:\n{out}"
        );
        assert!(
            !out.contains("cmp r4, #12\n    it ne"),
            "trailing field==12 select must be split into table:\n{out}"
        );
        // Must assemble cleanly to valid Thumb-2 machine code.
        crate::asm::assemble_arm(&out, 0x1000_0000, 0x1000_FFFF, None, None)
            .expect("tbb lowered function must assemble cleanly");

        // Soundness: if `r3` (written by bb28's prefix) is live-in at `__uvm__bb4`, MUST NOT split
        // bb28's trailing select (entries 0/2/3/... must still execute bb28).
        let live_r3 = asm.replace(
            "    add r3, r4, r5, lsl #4\n",
            "    add r3, r3, r5, lsl #4\n",
        );
        let out_live = run_ext(&live_r3);
        assert!(
            out_live.contains("    tbb [pc, r4]\n")
                && out_live.contains("    cmp r4, #12\n    it ne\n"),
            "soundness: live r3 at join must preserve bb28 select:\n{out_live}"
        );
    }

    #[test]
    fn issue667_forwards_mov_into_indexed_strb_across_unrelated_insns() {
        let asm = "\
// fn mmc1_w [ret: none] [r9_vals: 0..0]
mmc1_w:
    mov r2, r3
    ldr r1, [r9, #716]
    and r5, r0, r4, lsr #13
    strb r2, [r1, r5]
    and r2, r3, #16
    str r2, [r1, #0]
    bx lr";
        let out = run_ext(asm);
        assert!(
            out.contains("    strb r3, [r1, r5]\n") && !out.contains("mov r2, r3"),
            "expected mov r2, r3 forwarded into indexed strb:\n{out}"
        );

        // Soundness: if `r3` is overwritten before `strb`, MUST NOT forward.
        let clob = asm.replace("    ldr r1, [r9, #716]\n", "    mov r3, #0\n");
        let out_clob = run_ext(&clob);
        assert!(
            out_clob.contains("    mov r2, r3\n") && out_clob.contains("    strb r2, [r1, r5]\n"),
            "soundness: clobbered source r3 must block forwarding:\n{out_clob}"
        );
    }

    #[test]
    fn issue717_nearby_movw_movt_uses_add_sub_across_it_and_cond_branch() {
        let asm = "\
// fn update_voice_control [ret: none] [r9_vals: 0..0]
update_voice_control:
    movw r1, #0x0040
    movt r1, #0x2001
    ldr r2, [r1, r0, lsl #2]
    cmp r2, #0
    it lt
    movlt r2, #0
    beq done
    movw r3, #0x0080
    movt r3, #0x2001
    str r2, [r3, r0, lsl #2]
    movw r2, #0x0020
    movt r2, #0x2001
    ldr r2, [r2, r0, lsl #2]
done:
    bx lr";
        let out = run_ext(asm);
        assert!(
            out.contains("    add r3, r1, #64\n"),
            "expected nearby 0x20010080 to derive via add from r1 (0x20010040):\n{out}"
        );
        assert!(
            out.contains("    sub r2, r1, #32\n"),
            "expected nearby 0x20010020 to derive via sub from r1 (0x20010040):\n{out}"
        );
        assert_eq!(
            out.matches("movw ").count(),
            1,
            "expected only 1 movw pair for 3 nearby .sram_data addresses:\n{out}"
        );
    }

    #[test]
    fn issue717_hoists_repeated_smmla_const_in_loop_with_it_and_leaf_push_widen() {
        let asm = "\
// fn rv_mix [ret: none] [r9_vals: 0..0]
rv_mix:
    push {r4, r5, r6, r7, r8, r10}
    mov r4, #16
loop_hdr:
    movw r1, #0x0000
    movt r1, #0x5A82
    smmla r5, r6, r1, r7
    ldr r1, [r9, #256]
    cmp r1, #0
    it lt
    movlt r1, #0
    movw r1, #0x0000
    movt r1, #0x5A82
    smmla r8, r10, r1, r12
    subs r4, r4, #1
    bne loop_hdr
    pop {r4, r5, r6, r7, r8, r10}
    bx lr";
        let out = run_ext(asm);
        assert!(
            out.contains("push {r4, r5, r6, r7, r8, r10, r11}")
                && out.contains("pop {r4, r5, r6, r7, r8, r10, r11}"),
            "expected leaf push/pop widened with r11:\n{out}"
        );
        assert!(
            out.contains("    movw r11, #0x0000\n    movt r11, #0x5A82\nloop_hdr:"),
            "expected 0x5A820000 hoisted before loop_hdr into r11:\n{out}"
        );
        assert!(
            out.contains("    smmla r5, r6, r11, r7\n")
                && out.contains("    smmla r8, r10, r11, r12\n"),
            "expected smmla consumers to use hoisted r11 directly:\n{out}"
        );
        assert_eq!(
            out.matches("movw ").count(),
            1,
            "expected zero movw inside loop:\n{out}"
        );
    }

    #[test]
    fn issue719_eliminates_ping_pong_and_hoists_phi_join_mov_across_cold_branch() {
        // Even sample: `bhi cold; mov r3, r4; join: mov r12, r3; strh r12, [r1, r6, lsl #1]`
        // Odd sample (post-CSE): `mov r0, r3; mov r3, r0; join2: mov r12, r3; strh r12, [r1, r4, lsl #1]`
        let asm = "\
// fn output_mix_block [ret: none] [r9_vals: 0..0]
output_mix_block:
    add r3, r4, #24576
    cmp r3, #49152
    bhi cold_even
    mov r3, r4
join_even:
    mov r12, r3
    ldr r3, [r9, #208]
    strh r12, [r3, r6, lsl #1]
    orr r3, r0, r1, lsl #16
    mov r0, r3
    mov r3, r0
    mov r12, r3
    strh r12, [r1, r4, lsl #1]
    bx lr
cold_even:
    movw r3, #0x7FFF
    b join_even";
        let out = run_ext(asm);
        // Even sample: `mov r3, r4` + `join_even: mov r12, r3` hoisted to `mov r12, r4` before `join_even:`.
        assert!(
            out.contains(
                "    bhi cold_even\n    mov r12, r4\njoin_even:\n    ldr r3, [r9, #208]\n    strh r12, [r3, r6, lsl #1]\n"
            ),
            "expected even-sample phi-join mov hoisted to mov r12, r4:\n{out}"
        );
        assert!(
            out.contains("    mov r12, r3\n    b join_even"),
            "expected cold branch to deliver value in r12:\n{out}"
        );
        // Odd sample: `mov r0, r3; mov r3, r0` eliminated completely, and `mov r12, r3` forwarded into `strh r3`.
        assert!(
            !out.contains("mov r0, r3") && !out.contains("mov r3, r0"),
            "expected ping-pong mov r0, r3; mov r3, r0 eliminated:\n{out}"
        );
        assert!(
            out.contains("    strh r3, [r1, r4, lsl #1]\n"),
            "expected odd-sample store to use r3 directly:\n{out}"
        );
    }
}
