//! CFG-liveness-backed ARM Thumb-2 post-DSP optimizations (#386, #387, #388, #389).
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Do not add new multi-BB CFG/loop rewrites on
//! assembly text here; hoist target-independent CFG/loop optimizations into `aun-ir` instead.

use std::collections::{BTreeMap, HashMap};

fn reg_bit(r: &str) -> Option<u8> {
    match r {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        "r4" => Some(4),
        "r5" => Some(5),
        "r6" => Some(6),
        "r7" => Some(7),
        "r8" => Some(8),
        "r9" => Some(9),
        "r10" => Some(10),
        "r11" => Some(11),
        "r12" => Some(12),
        _ => None,
    }
}

pub(crate) fn reg_mask(r: &str) -> u16 {
    reg_bit(r).map_or(0, |b| 1u16 << b)
}

pub(crate) fn all_mentioned_mask(text: &str) -> u16 {
    let mut m = 0u16;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'r' {
            let before_ok =
                i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
            if before_ok {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                let after_ok =
                    j == bytes.len() || (!bytes[j].is_ascii_alphanumeric() && bytes[j] != b'_');
                if after_ok && j > i + 1 {
                    m |= reg_mask(&text[i..j]);
                    i = j;
                    continue;
                }
            }
        }
        i += 1;
    }
    m
}

pub(crate) fn split_insn(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") || t.starts_with('.') || t.ends_with(':') {
        return None;
    }
    match t.split_once(' ') {
        Some((mn, ops)) => Some((mn, ops.trim())),
        None => Some((t, "")),
    }
}

fn parse_imm_u32(s: &str) -> Option<u32> {
    let s = s.trim().strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(neg) = s.strip_prefix('-') {
        neg.parse::<i32>().ok().map(|v| (-v) as u32)
    } else {
        s.parse::<u32>().ok()
    }
}

fn parse_mov_rr(line: &str) -> Option<(&str, &str)> {
    let (mn, ops) = split_insn(line)?;
    if mn != "mov" {
        return None;
    }
    let (rd, rs) = ops.split_once(',')?;
    let (rd, rs) = (rd.trim(), rs.trim());
    (reg_bit(rd).is_some() && reg_bit(rs).is_some()).then_some((rd, rs))
}

fn parse_ret_live_mask(line: &str) -> u16 {
    if line.contains("[ret: none]") {
        0
    } else if line.contains("[ret: r0]") {
        0b0001
    } else {
        0b0011
    }
}

fn parse_r9_vals_range(line: &str) -> Option<(u32, u32)> {
    let idx = line.find("[r9_vals: ")?;
    let rest = &line[idx + 10..];
    let end = rest.find(']')?;
    let (lo_s, hi_s) = rest[..end].split_once("..")?;
    Some((lo_s.trim().parse().ok()?, hi_s.trim().parse().ok()?))
}

pub(crate) fn parse_r9_word_mem(line: &str) -> Option<(&str, &str, u32)> {
    let (mn, ops) = split_insn(line)?;
    if !matches!(mn, "str" | "ldr") {
        return None;
    }
    let (reg, mem) = ops.split_once(',')?;
    let reg = reg.trim();
    reg_bit(reg)?;
    let inner = mem.trim().strip_prefix('[')?.strip_suffix(']')?;
    let (base, off_s) = inner.split_once(',')?;
    if base.trim() != "r9" {
        return None;
    }
    Some((mn, reg, parse_imm_u32(off_s)?))
}

fn is_cond_branch_mn(mn: &str) -> bool {
    matches!(
        mn,
        "beq"
            | "bne"
            | "blt"
            | "ble"
            | "bgt"
            | "bge"
            | "blo"
            | "bls"
            | "bhi"
            | "bhs"
            | "cbz"
            | "cbnz"
    )
}

/// Computes `(uses_mask, defs_mask)` for a single instruction (conservative for IT/unknown).
pub(crate) fn insn_use_def(line: &str, in_it: bool) -> (u16, u16) {
    let Some((mn, ops)) = split_insn(line) else {
        return (0, 0);
    };
    if in_it {
        return (all_mentioned_mask(ops), 0);
    }
    if mn == "push" || mn == "pop" {
        if mn == "pop" && ops.contains("pc") {
            return (0b0011, 0); // return value r0/r1
        }
        return (0, 0);
    }
    if mn == "bx" && ops == "lr" {
        return (0b0011, 0);
    }
    if matches!(mn, "bl" | "blx") {
        return (0b1111 | all_mentioned_mask(ops), 0b1_0000_0000_1111);
    }
    if matches!(mn, "smull" | "umull") {
        let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
        if parts.len() == 4 {
            return (
                reg_mask(parts[2]) | reg_mask(parts[3]),
                reg_mask(parts[0]) | reg_mask(parts[1]),
            );
        }
        return (all_mentioned_mask(ops), 0);
    }
    if matches!(mn, "smlal" | "umlal") {
        return (all_mentioned_mask(ops), 0);
    }
    if matches!(mn, "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb")
        && let Some((dst, rhs)) = ops.split_once(',')
    {
        let u = all_mentioned_mask(rhs);
        let mut d = reg_mask(dst.trim());
        if rhs.contains("],") || rhs.contains("]!") {
            d |= u;
        }
        return (u, d);
    }
    if matches!(mn, "str" | "strh" | "strb") && (ops.contains("],") || ops.contains("]!")) {
        let u = all_mentioned_mask(ops);
        let base_m = ops
            .split_once('[')
            .and_then(|(_, r)| r.split_once(']'))
            .map_or(u, |(inner, _)| all_mentioned_mask(inner));
        return (u, base_m);
    }
    if mn == "movt"
        && let Some((dst, rhs)) = ops.split_once(',')
    {
        let dm = reg_mask(dst.trim());
        return (dm | all_mentioned_mask(rhs), dm);
    }
    if matches!(
        mn,
        "mov"
            | "movs"
            | "movw"
            | "mvn"
            | "add"
            | "adds"
            | "adc"
            | "adcs"
            | "sub"
            | "subs"
            | "rsb"
            | "rsbs"
            | "and"
            | "ands"
            | "orr"
            | "orrs"
            | "eor"
            | "eors"
            | "bic"
            | "lsl"
            | "lsls"
            | "lsr"
            | "lsrs"
            | "asr"
            | "asrs"
            | "mul"
            | "muls"
            | "sdiv"
            | "udiv"
            | "smulwb"
            | "smulbb"
            | "smulbt"
            | "smultb"
            | "smultt"
            | "smlawb"
            | "smlawt"
            | "smmul"
            | "smmla"
            | "mla"
            | "mls"
            | "pkhbt"
            | "pkhtb"
            | "sxtb"
            | "sxth"
            | "uxtb"
            | "uxth"
            | "usat"
            | "ssat"
            | "ubfx"
            | "sbfx"
    ) && let Some((dst, rhs)) = ops.split_once(',')
    {
        return (all_mentioned_mask(rhs), reg_mask(dst.trim()));
    }
    (all_mentioned_mask(ops), 0)
}

/// Computes `(live_before, live_after)` register bitmasks (`r0..r12`) for every line in
/// `lines[fn_start..fn_end]` using exact CFG backward dataflow analysis.
pub(crate) fn compute_fn_liveness(
    lines: &[String],
    fn_start: usize,
    fn_end: usize,
) -> (Vec<u16>, Vec<u16>) {
    let len = fn_end - fn_start;
    if len == 0 {
        return (Vec::new(), Vec::new());
    }
    // Identify basic block start offsets (relative to fn_start).
    let mut is_bb_start = vec![false; len];
    is_bb_start[0] = true;
    let mut label_to_off: HashMap<&str, usize> = HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            is_bb_start[off] = true;
            label_to_off.insert(lbl, off);
        } else if let Some((mn, ops)) = split_insn(t)
            && (mn == "b"
                || is_cond_branch_mn(mn)
                || (mn == "bx" && ops == "lr")
                || (mn == "pop" && ops.contains("pc")))
            && off + 1 < len
        {
            is_bb_start[off + 1] = true;
        }
    }

    let mut bb_starts: Vec<usize> = (0..len).filter(|&o| is_bb_start[o]).collect();
    bb_starts.push(len);
    let n_bbs = bb_starts.len() - 1;
    let mut off_to_bb = vec![0usize; len];
    for bi in 0..n_bbs {
        for slot in &mut off_to_bb[bb_starts[bi]..bb_starts[bi + 1]] {
            *slot = bi;
        }
    }

    let mut line_ud: Vec<(u16, u16)> = vec![(0, 0); len];
    let mut bb_use = vec![0u16; n_bbs];
    let mut bb_def = vec![0u16; n_bbs];
    let mut bb_exit_live = vec![0u16; n_bbs];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];

    let ret_live_mask = parse_ret_live_mask(&lines[fn_start]);
    for bi in 0..n_bbs {
        let s = bb_starts[bi];
        let e = bb_starts[bi + 1];
        let mut it_rem = 0usize;
        let mut u_mask = 0u16;
        let mut d_mask = 0u16;
        let mut falls_through = true;
        for off in s..e {
            let t = lines[fn_start + off].trim();
            if let Some((mn, ops)) = split_insn(t) {
                if it_rem > 0 {
                    it_rem -= 1;
                    let (u, d) = insn_use_def(t, true);
                    line_ud[off] = (u, d);
                    u_mask |= u & !d_mask;
                    continue;
                }
                if mn.starts_with("it")
                    && mn.len() <= 4
                    && mn[1..].bytes().all(|b| b == b't' || b == b'e')
                {
                    it_rem = mn.len() - 1;
                    continue;
                }
                let (mut u, d) = insn_use_def(t, false);
                if (mn == "bx" && ops == "lr") || (mn == "pop" && ops.contains("pc")) {
                    u = ret_live_mask;
                }
                line_ud[off] = (u, d);
                u_mask |= u & !d_mask;
                d_mask |= d;
                if mn == "b" {
                    falls_through = false;
                    if let Some(&to) = label_to_off.get(ops) {
                        succs[bi].push(off_to_bb[to]);
                    } else {
                        // External / unresolved branch target: conservatively assume all regs live.
                        bb_exit_live[bi] = 0x1FFF;
                    }
                } else if is_cond_branch_mn(mn) {
                    let tgt = if matches!(mn, "cbz" | "cbnz") {
                        ops.split_once(',').map_or("", |(_, t)| t.trim())
                    } else {
                        ops
                    };
                    if let Some(&to) = label_to_off.get(tgt) {
                        succs[bi].push(off_to_bb[to]);
                    } else {
                        bb_exit_live[bi] = 0x1FFF;
                    }
                } else if (mn == "bx" && ops == "lr") || (mn == "pop" && ops.contains("pc")) {
                    falls_through = false;
                }
            }
        }
        if falls_through {
            if bi + 1 < n_bbs {
                succs[bi].push(bi + 1);
            } else {
                // Falling off the end without return (synthetic fragment): assume all regs live.
                bb_exit_live[bi] = 0x1FFF;
            }
        }
        bb_use[bi] = u_mask;
        bb_def[bi] = d_mask;
    }

    let mut live_in = vec![0u16; n_bbs];
    let mut live_out = vec![0u16; n_bbs];
    loop {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let mut lo = bb_exit_live[bi];
            for &si in &succs[bi] {
                lo |= live_in[si];
            }
            let li = bb_use[bi] | (lo & !bb_def[bi]);
            if lo != live_out[bi] || li != live_in[bi] {
                live_out[bi] = lo;
                live_in[bi] = li;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut live_before = vec![0u16; len];
    let mut live_after = vec![0u16; len];
    for bi in 0..n_bbs {
        let s = bb_starts[bi];
        let e = bb_starts[bi + 1];
        let mut cur = live_out[bi];
        for off in (s..e).rev() {
            live_after[off] = cur;
            let (u, d) = line_ud[off];
            cur = u | (cur & !d);
            live_before[off] = cur;
        }
    }
    (live_before, live_after)
}

/// Runs all CFG-liveness-backed post-DSP optimizations (#386, #387, #388, #389, #391, #392)
/// in parallel per function chunk (`// fn ...`) while preserving canonical output order.
pub(crate) fn run_cfg_post_opts(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut fn_start = 0usize;
    while fn_start < lines.len() {
        let mut fn_end = fn_start + 1;
        while fn_end < lines.len() && !lines[fn_end].starts_with("// fn ") {
            fn_end += 1;
        }
        chunks.push(lines[fn_start..fn_end].to_vec());
        fn_start = fn_end;
    }

    let flatten = |buf: Vec<String>| -> Vec<String> {
        let mut flat = Vec::with_capacity(buf.len() + 8);
        for l in buf {
            for sub in l.lines() {
                if !sub.is_empty() {
                    flat.push(sub.to_string());
                }
            }
        }
        flat
    };

    let opt_chunks = aun_ir::parallel::par_map_into(chunks, |_, mut chunk| {
        let end = chunk.len();
        collapse_it_add_with_carry_cfg(&mut chunk, 0, end);
        crate::peephole_loop::forward_entry_invariant_reg_frame_spills(&mut chunk, 0, end);
        retarget_clobbering_spill_def_cfg(&mut chunk, 0, end);
        demote_short_loop_cs_temps_cfg(&mut chunk, 0, end);
        crate::peephole_loop::fold_in_place_sat_temp_cfg(&mut chunk, 0, end);
        hoist_loop_r9_loads_cfg(&mut chunk, 0, end, false);

        // Re-split in case loop hoisting prepended `ldr` lines before headers.
        let mut flat = flatten(chunk);
        let n = flat.len();
        optimize_fn_chunk(&mut flat, 0, n);
        // #503: re-split so loop rotation sees every label and header instruction.
        let mut flat = flatten(flat);
        let n = flat.len();
        rotate_r9_bound_loops_cfg(&mut flat, 0, n);
        // #519: recompute liveness after rotation before allocating invariant loads.
        let mut flat = flatten(flat);
        let n = flat.len();
        let has_smlawb = flat.iter().any(|l| l.trim().starts_with("smlawb "));
        if has_smlawb {
            demote_short_loop_cs_temps_cfg(&mut flat, 0, n);
        }
        if has_smlawb || flat.iter().any(|l| l.contains("[r9,")) {
            crate::peephole_loop::fold_in_place_sat_temp_cfg(&mut flat, 0, n);
            hoist_loop_r9_loads_cfg(&mut flat, 0, n, true);
        }
        crate::peephole_cfg_ext::run_cfg_ext_opts(&mut flat, 0, n);
        let mut flat = flatten(flat);
        if flat.iter().any(|l| l.contains("[r9,")) {
            let n = flat.len();
            hoist_loop_r9_loads_cfg(&mut flat, 0, n, true);
            flat = flatten(flat);
            let n = flat.len();
            if crate::peephole_loop::retarget_multi_r9_reload_reg_cfg(&mut flat, 0, n) {
                hoist_loop_r9_loads_cfg(&mut flat, 0, n, true);
            }
        }
        flatten(flat)
    });

    let mut out = String::with_capacity(asm.len());
    for chunk in opt_chunks {
        for l in chunk {
            out.push_str(&l);
            out.push('\n');
        }
    }
    out
}

/// Mnemonics that never read or write CPSR flags (as printed by this backend; `s`-suffixed
/// forms are separate mnemonics).
fn is_flag_neutral_mn(mn: &str) -> bool {
    matches!(
        mn,
        "ldr"
            | "ldrh"
            | "ldrsh"
            | "ldrb"
            | "ldrsb"
            | "str"
            | "strh"
            | "strb"
            | "add"
            | "sub"
            | "rsb"
            | "mov"
            | "movw"
            | "movt"
            | "lsl"
            | "lsr"
            | "asr"
            | "and"
            | "orr"
            | "eor"
            | "mul"
            | "smulwb"
            | "smlawb"
            | "smull"
            | "umull"
            | "smlal"
            | "umlal"
            | "smmla"
            | "ssat"
            | "usat"
            | "sxth"
            | "uxth"
            | "sxtb"
            | "uxtb"
    )
}

/// Collapses the IT-block form of a 64-bit add-with-carry (#502, the branchless
/// counterpart of the #380/#390 diamond collapse):
///
/// ```text
/// add rSum, rA, rB            adds rSum, rA, rB
/// cmp rSum, rA|rB             <flag-neutral insns>
/// ite lo|hs               ->  adc rD, rX, rY
/// mov<cc> rC, #1|#0
/// mov<!cc> rC, #0|#1
/// <flag-neutral insns not touching rC>
/// add rT, rX, rY
/// add rD, rT, rC
/// ```
///
/// `rSum < rA` (unsigned) after `rSum = rA + rB` is exactly the carry out of the add, so
/// `adds` leaves it in C. Requires `rC` (and `rT` unless `rT == rD`) dead afterwards and
/// that the `cmp` flags are not read after the final `add` before the next flag setter.
fn collapse_it_add_with_carry_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    if fn_end <= fn_start {
        return;
    }
    let (_live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let three_regs = |ops: &str| -> Option<(String, String, String)> {
        let p: Vec<&str> = ops.split(',').map(str::trim).collect();
        (p.len() == 3 && p.iter().all(|r| reg_bit(r).is_some()))
            .then(|| (p[0].to_string(), p[1].to_string(), p[2].to_string()))
    };
    let mov_cc_imm = |line: &str| -> Option<(String, String, u32)> {
        let (mn, ops) = split_insn(line)?;
        let cc = mn.strip_prefix("mov")?;
        let (rd, imm) = ops.split_once(',')?;
        let rd = rd.trim();
        reg_bit(rd)?;
        Some((cc.to_string(), rd.to_string(), parse_imm_u32(imm)?))
    };
    let mut i = fn_start;
    while i + 6 < fn_end {
        let Some(("add", aops)) = split_insn(&lines[i]) else {
            i += 1;
            continue;
        };
        let Some((rsum, ra, rb)) = three_regs(aops) else {
            i += 1;
            continue;
        };
        // #612: Scan past flag-neutral instructions between `add rSum, rA, rB` and `cmp`
        // that do not overwrite `rSum` or the compared addend.
        let rsum_mask = reg_mask(&rsum);
        let mut mid_defs = 0u16;
        let mut cmp_i = i + 1;
        while cmp_i + 5 < fn_end {
            let t = lines[cmp_i].trim();
            if t.is_empty() || t.starts_with("//") {
                cmp_i += 1;
                continue;
            }
            let Some((mn, _)) = split_insn(t) else {
                break;
            };
            if mn == "cmp" {
                break;
            }
            if !is_flag_neutral_mn(mn) {
                break;
            }
            let (_, d) = insn_use_def(t, false);
            if (d & rsum_mask) != 0 {
                break;
            }
            mid_defs |= d;
            cmp_i += 1;
        }
        if cmp_i + 5 >= fn_end {
            i += 1;
            continue;
        }
        let Some(("cmp", cops)) = split_insn(&lines[cmp_i]) else {
            i += 1;
            continue;
        };
        let Some((c0, c1)) = cops.split_once(',') else {
            i += 1;
            continue;
        };
        let (c0, c1) = (c0.trim(), c1.trim());
        let (rev_cmp, cmp_addend) = if c0 == rsum && (c1 == ra || c1 == rb) && rsum != c1 {
            (false, c1)
        } else if c1 == rsum && (c0 == ra || c0 == rb) && rsum != c0 {
            (true, c0)
        } else {
            i += 1;
            continue;
        };
        if (mid_defs & reg_mask(cmp_addend)) != 0 {
            i += 1;
            continue;
        }
        let Some(("ite", cc)) = split_insn(&lines[cmp_i + 1]) else {
            i += 1;
            continue;
        };
        let (Some((cc1, rc, v1)), Some((cc2, rc2, v2))) =
            (mov_cc_imm(&lines[cmp_i + 2]), mov_cc_imm(&lines[cmp_i + 3]))
        else {
            i += 1;
            continue;
        };
        // `lo` (or reversed `hi`) = carry set: the then-arm must produce 1 for carry and 0 otherwise.
        let ok_cc = if !rev_cmp {
            match (cc, cc1.as_str(), cc2.as_str()) {
                ("lo", "lo", "hs") => v1 == 1 && v2 == 0,
                ("hs", "hs", "lo") => v1 == 0 && v2 == 1,
                _ => false,
            }
        } else {
            match (cc, cc1.as_str(), cc2.as_str()) {
                ("hi", "hi", "ls") => v1 == 1 && v2 == 0,
                ("ls", "ls", "hi") => v1 == 0 && v2 == 1,
                _ => false,
            }
        };
        if !ok_cc || rc != rc2 || rc == rsum {
            i += 1;
            continue;
        }
        let rc_mask = reg_mask(&rc);
        // Skip flag-neutral instructions that do not touch rC.
        let mut j = cmp_i + 4;
        while j + 1 < fn_end
            && let Some((mn, _)) = split_insn(&lines[j])
            && is_flag_neutral_mn(mn)
            && {
                let (u, d) = insn_use_def(&lines[j], false);
                (u | d) & rc_mask == 0
            }
            && !(split_insn(&lines[j + 1]).is_some_and(|(m, _)| m == "add")
                && split_insn(&lines[j + 1])
                    .and_then(|(_, o)| three_regs(o))
                    .is_some_and(|(_, x, y)| x == rc || y == rc))
        {
            j += 1;
        }
        if j + 1 >= fn_end {
            i += 1;
            continue;
        }
        let (Some(("add", o1)), Some(("add", o2))) =
            (split_insn(&lines[j]), split_insn(&lines[j + 1]))
        else {
            i += 1;
            continue;
        };
        let Some((rd, p, q)) = three_regs(o2) else {
            i += 1;
            continue;
        };
        // Parse `lines[j]` as either `add rt, x, y` or shifted `add rt, x, y, lsl|lsr|asr #k` (#612).
        let o1_parts: Vec<&str> = o1.split(',').map(str::trim).collect();
        let (rt, x, y, sh_suffix): (String, String, String, Option<String>) =
            if o1_parts.len() == 3 && o1_parts.iter().all(|r| reg_bit(r).is_some()) {
                (
                    o1_parts[0].to_string(),
                    o1_parts[1].to_string(),
                    o1_parts[2].to_string(),
                    None,
                )
            } else if o1_parts.len() == 4
                && o1_parts[..3].iter().all(|r| reg_bit(r).is_some())
                && (o1_parts[3].starts_with("lsl #")
                    || o1_parts[3].starts_with("lsr #")
                    || o1_parts[3].starts_with("asr #"))
            {
                (
                    o1_parts[0].to_string(),
                    o1_parts[1].to_string(),
                    o1_parts[2].to_string(),
                    Some(o1_parts[3].to_string()),
                )
            } else {
                i += 1;
                continue;
            };
        // Exactly one of the three summands is rC.
        let (adc_a, adc_b, adc_sh) = if x != rc && y != rc && (p == rt) != (q == rt) {
            let other = if p == rt { &q } else { &p };
            if *other != rc {
                i += 1;
                continue;
            }
            (x.clone(), y.clone(), sh_suffix)
        } else if sh_suffix.is_none() && (x == rc) != (y == rc) && (p == rt) != (q == rt) {
            let other = if p == rt { q.clone() } else { p.clone() };
            if other == rc {
                i += 1;
                continue;
            }
            (if x == rc { y.clone() } else { x.clone() }, other, None)
        } else {
            i += 1;
            continue;
        };
        let off_last = j + 1 - fn_start;
        let dead_after =
            |r: &str| reg_bit(r).is_some_and(|b| live_after[off_last] & (1u16 << b) == 0);
        if (rc != rd && !dead_after(&rc)) || (rt != rd && !dead_after(&rt)) {
            i += 1;
            continue;
        }
        // The cmp flags must not be observed after the final add: the next flag-touching
        // instruction in this block must be a pure flag setter.
        let mut k = j + 2;
        let mut flags_safe = false;
        let mut budget = 64usize;
        while k < fn_end && budget > 0 {
            budget -= 1;
            let t = lines[k].trim();
            if t.is_empty() || t.starts_with("//") {
                k += 1;
                continue;
            }
            if let Some(lbl) = t.strip_suffix(':')
                && !lbl.contains(' ')
            {
                k += 1;
                continue;
            }
            let Some((mn, ops)) = split_insn(t) else {
                break;
            };
            if mn == "b" {
                // Follow the unconditional jump (e.g. a loop back-edge to a header whose
                // first flag-touching instruction is the loop `cmp`).
                let target = format!("{ops}:");
                match (fn_start..fn_end).find(|&x| lines[x].trim() == target) {
                    Some(x) => {
                        k = x + 1;
                        continue;
                    }
                    None => break,
                }
            }
            if matches!(mn, "cmp" | "cmn" | "tst" | "teq" | "adds" | "subs" | "rsbs") {
                flags_safe = true;
                break;
            }
            if !is_flag_neutral_mn(mn) {
                break;
            }
            k += 1;
        }
        if !flags_safe {
            i += 1;
            continue;
        }
        lines[i] = format!("    adds {rsum}, {ra}, {rb}");
        for l in &mut lines[cmp_i..=cmp_i + 3] {
            l.clear();
        }
        lines[j].clear();
        // #612: Fold an immediately preceding `lsl|lsr|asr rS, rSrc, #imm` into `adc rd, other, rSrc, sh #imm`
        // when `rS` is one of the `adc` operands and is dead after `adc` (or equals `rd`).
        let mut fused_adc = false;
        if let Some(sh) = adc_sh {
            lines[j + 1] = format!("    adc {rd}, {adc_a}, {adc_b}, {sh}");
            fused_adc = true;
        } else if j > cmp_i + 4
            && let Some((sh_mn, sh_ops)) = split_insn(&lines[j - 1])
            && matches!(sh_mn, "lsl" | "lsr" | "asr")
        {
            let sp: Vec<&str> = sh_ops.split(',').map(str::trim).collect();
            if sp.len() == 3
                && let Some(sh_imm) = parse_imm_u32(sp[2])
                && (1..=31).contains(&sh_imm)
                && reg_bit(sp[0]).is_some()
                && reg_bit(sp[1]).is_some()
                && (sp[0] == rd || dead_after(sp[0]))
            {
                let other_opt = if sp[0] == adc_b && sp[0] != adc_a {
                    Some(adc_a.as_str())
                } else if sp[0] == adc_a && sp[0] != adc_b {
                    Some(adc_b.as_str())
                } else {
                    None
                };
                if let Some(other) = other_opt {
                    let adc_line = format!("    adc {rd}, {other}, {}, {sh_mn} #{sh_imm}", sp[1]);
                    lines[j - 1].clear();
                    lines[j + 1] = adc_line;
                    fused_adc = true;
                }
            }
        }
        if !fused_adc {
            lines[j + 1] = format!("    adc {rd}, {adc_a}, {adc_b}");
        }
        i = j + 2;
    }
}

/// Retargets a BB-local `op rDst, ...; str rDst, [r9, #store_off]` pair to a free dead register
/// when `rDst` currently holds a cached `[r9, #cached_off]` slot that is reloaded later in the
/// same BB (e.g. preserving `ic1`/`v3` in `r1`/`r3` across adjacent `smull`/`smlal` pairs, #613).
fn retarget_clobbering_spill_def_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    if fn_end <= fn_start + 2 {
        return;
    }
    let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut cand_regs: Vec<&'static str> = vec!["r2", "r0", "r1", "r3", "r12"];
    for l in &lines[fn_start..fn_end] {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("push {")
            && let Some(inner) = rest.strip_suffix('}')
        {
            for tok in inner.split(',').map(str::trim) {
                if let Some(cs) = match tok {
                    "r4" => Some("r4"),
                    "r5" => Some("r5"),
                    "r6" => Some("r6"),
                    "r7" => Some("r7"),
                    "r8" => Some("r8"),
                    "r10" => Some("r10"),
                    "r11" => Some("r11"),
                    _ => None,
                } && !cand_regs.contains(&cs)
                {
                    cand_regs.push(cs);
                }
            }
            break;
        }
    }

    let mut slot_in_reg: [Option<u32>; 13] = [None; 13];
    let mut i = fn_start;
    while i < fn_end {
        let t = lines[i].trim().to_string();
        if t.is_empty() || t.starts_with("//") {
            i += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            slot_in_reg = [None; 13];
            i += 1;
            continue;
        }
        let Some((mn, ops)) = split_insn(&t) else {
            slot_in_reg = [None; 13];
            i += 1;
            continue;
        };
        if mn.starts_with('b') || mn.starts_with("it") || mn == "cbz" || mn == "cbnz" {
            slot_in_reg = [None; 13];
            i += 1;
            continue;
        }
        if let Some((mmn, r, off)) = parse_r9_word_mem(&t) {
            if let Some(rb) = reg_bit(r) {
                if mmn == "str" {
                    for e in &mut slot_in_reg {
                        if *e == Some(off) {
                            *e = None;
                        }
                    }
                    slot_in_reg[rb as usize] = Some(off);
                } else {
                    slot_in_reg[rb as usize] = Some(off);
                }
            }
            i += 1;
            continue;
        }
        if mn == "mov"
            && let Some((rd, rs)) = ops.split_once(',')
            && let (Some(db), Some(sb)) = (reg_bit(rd.trim()), reg_bit(rs.trim()))
        {
            slot_in_reg[db as usize] = slot_in_reg[sb as usize];
            i += 1;
            continue;
        }
        // Check `op rDst, ...; str rDst, [r9, #store_off]` where `rDst` holds a cached slot
        // that is reloaded later in the same BB.
        if i + 1 < fn_end
            && matches!(
                mn,
                "orr"
                    | "add"
                    | "sub"
                    | "rsb"
                    | "and"
                    | "eor"
                    | "lsl"
                    | "lsr"
                    | "asr"
                    | "mul"
                    | "mla"
                    | "mls"
                    | "smulwb"
                    | "smlawb"
                    | "smmul"
                    | "smmla"
                    | "ssat"
                    | "usat"
            )
            && let Some((rd_raw, rest_ops)) = ops.split_once(',')
            && rest_ops.contains(',')
            && let Some(rd_bit) = reg_bit(rd_raw.trim())
            && let Some(cached_off) = slot_in_reg[rd_bit as usize]
            && let Some(("str", st_reg, store_off)) = parse_r9_word_mem(&lines[i + 1])
            && st_reg == rd_raw.trim()
            && store_off != cached_off
        {
            let rd_name = rd_raw.trim();
            let (u_op, _) = insn_use_def(&t, false);
            let rd_m = 1u16 << rd_bit;
            let op_off = i - fn_start;
            let st_off = i + 1 - fn_start;
            if (u_op & rd_m) == 0 && (live_after[st_off] & rd_m) == 0 {
                // Verify `cached_off` is actually reloaded later in this BB before being stored.
                let mut reloaded_later = false;
                for l in &lines[i + 2..fn_end] {
                    let lt = l.trim();
                    if lt.is_empty() || lt.starts_with("//") {
                        continue;
                    }
                    if lt.ends_with(':') || lt.starts_with('.') {
                        break;
                    }
                    let Some((lmn, _)) = split_insn(lt) else {
                        break;
                    };
                    if lmn.starts_with('b')
                        || lmn.starts_with("it")
                        || lmn == "cbz"
                        || lmn == "cbnz"
                    {
                        break;
                    }
                    if let Some((mmn, _, loff)) = parse_r9_word_mem(lt)
                        && loff == cached_off
                    {
                        if mmn == "ldr" {
                            reloaded_later = true;
                        }
                        break;
                    }
                }
                if reloaded_later
                    && let Some(&alt) = cand_regs.iter().find(|&&cand| {
                        let Some(cb) = reg_bit(cand) else {
                            return false;
                        };
                        let cm = 1u16 << cb;
                        cand != rd_name
                            && (u_op & cm) == 0
                            && (live_before[op_off] & cm) == 0
                            && (live_after[st_off] & cm) == 0
                            && slot_in_reg[cb as usize].is_none()
                    })
                {
                    lines[i] = format!("    {mn} {alt}, {}", rest_ops.trim());
                    lines[i + 1] = format!("    str {alt}, [r9, #{store_off}]");
                    if let Some(ab) = reg_bit(alt) {
                        for e in &mut slot_in_reg {
                            if *e == Some(store_off) {
                                *e = None;
                            }
                        }
                        slot_in_reg[ab as usize] = Some(store_off);
                    }
                    i += 2;
                    continue;
                }
            }
        }
        // Default: invalidate registers defined by this instruction.
        let (_, defs) = insn_use_def(&t, false);
        for b in 0..13u8 {
            if (defs & (1u16 << b)) != 0 {
                slot_in_reg[b as usize] = None;
            }
        }
        i += 1;
    }
}

/// Replaces whole-token occurrences of register `from` with `to` in `line`.
fn replace_reg_token(line: &str, from: &str, to: &str) -> String {
    let bytes = line.as_bytes();
    let fb = from.as_bytes();
    let mut out = String::with_capacity(line.len() + 4);
    let mut i = 0usize;
    while i < bytes.len() {
        if i + fb.len() <= bytes.len() && &bytes[i..i + fb.len()] == fb {
            let before_ok =
                i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
            let after_ok = i + fb.len() == bytes.len()
                || (!bytes[i + fb.len()].is_ascii_alphanumeric() && bytes[i + fb.len()] != b'_');
            if before_ok && after_ok {
                out.push_str(to);
                i += fb.len();
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Demotes short-lived callee-saved temporaries inside a loop (e.g. `v2` in `r10` for 3 insns
/// in `render_voice_svf`, #391) into a dead scratch register (`r3`/`r2`/`r1`/`r12`) so the
/// callee-saved register becomes completely unused in the loop for `hoist_loop_r9_loads_cfg`.
fn demote_short_loop_cs_temps_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 6 {
        return;
    }
    let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut label_off: BTreeMap<String, usize> = BTreeMap::new();
    let mut branch_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_off.insert(lbl.to_string(), off);
        } else if let Some((mn, ops)) = split_insn(t)
            && (mn == "b" || is_cond_branch_mn(mn))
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

    for (hdr_lbl, &h_off) in &label_off {
        if h_off == 0 {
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
        let mut used_scr_in_loop = 0u16;
        for &rc in &["r4", "r5", "r6", "r7", "r8", "r10", "r11"] {
            let rc_m = reg_mask(rc);
            if (live_before[h_off] & rc_m) != 0 {
                continue;
            }
            let mut first_o: Option<usize> = None;
            let mut last_o: usize = 0;
            for o in h_off..=latch_off {
                let (u, d) = insn_use_def(&lines[fn_start + o], false);
                if ((u | d) & rc_m) != 0 {
                    if first_o.is_none() {
                        first_o = Some(o);
                    }
                    last_o = o;
                }
            }
            let Some(def_o) = first_o else {
                continue;
            };
            if last_o <= def_o || last_o - def_o > 8 || (live_after[last_o] & rc_m) != 0 {
                continue;
            }
            let (u_def, d_def) = insn_use_def(&lines[fn_start + def_o], false);
            if (d_def & rc_m) == 0 || (u_def & rc_m) != 0 {
                continue;
            }
            // Span must be straight-line (no branches, calls, IT blocks, or referenced labels).
            let mut span_ok = true;
            let mut span_touched_before_last = used_scr_in_loop;
            for o in def_o..=last_o {
                let t = lines[fn_start + o].trim();
                if o > def_o
                    && let Some(lbl) = t.strip_suffix(':')
                    && !lbl.contains(' ')
                    && branch_srcs.contains_key(lbl)
                {
                    span_ok = false;
                    break;
                }
                if let Some((mn, _)) = split_insn(t)
                    && (mn.starts_with('b') || mn.starts_with("it") || mn == "cbz" || mn == "cbnz")
                {
                    span_ok = false;
                    break;
                }
                if o < last_o {
                    let (u, d) = insn_use_def(t, false);
                    span_touched_before_last |= u | d;
                }
            }
            if !span_ok {
                continue;
            }
            let (u_last, d_last) = insn_use_def(&lines[fn_start + last_o], false);
            // Keep a single-definition r1 base free for DSP loop hoisting.
            let scratch = if lines[fn_start + h_off..=fn_start + latch_off]
                .iter()
                .any(|l| l.trim().starts_with("smlawb "))
            {
                ["r3", "r2", "r0", "r1", "r12"]
            } else {
                ["r3", "r2", "r1", "r0", "r12"]
            };
            let cand = scratch.into_iter().find(|&rscr| {
                let m = reg_mask(rscr);
                (live_before[def_o] & m) == 0
                    && (span_touched_before_last & m) == 0
                    && (u_last & m) == 0
                    && ((d_last & m) != 0 || (live_after[last_o] & m) == 0)
            });
            if let Some(rscr) = cand {
                used_scr_in_loop |= reg_mask(rscr);
                for o in def_o..=last_o {
                    lines[fn_start + o] = replace_reg_token(&lines[fn_start + o], rc, rscr);
                }
            }
        }
    }
}

/// Rotates top-tested loops whose header is `ldr rTmp, [r9, #off]; cmp rPtr, rTmp; bhs|bge|... L_exit`
/// into entry-guarded bottom-tested loops (`ldr + cmp + blo|blt hdr`) to eliminate the unconditional
/// backedge branch `b hdr` on every iteration (#392).
fn rotate_r9_bound_loops_cfg(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len < 6 {
        return;
    }
    let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut label_off: BTreeMap<String, usize> = BTreeMap::new();
    let mut branch_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_off.insert(lbl.to_string(), off);
        } else if let Some((mn, ops)) = split_insn(t)
            && (mn == "b" || is_cond_branch_mn(mn))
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

    for (hdr_lbl, &h_off) in &label_off {
        if h_off == 0 || h_off + 4 >= len {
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
        if srcs.len() != 1 || srcs[0] <= h_off + 3 {
            continue;
        }
        let latch_off = srcs[0];
        if split_insn(&lines[fn_start + latch_off]) != Some(("b", hdr_lbl.as_str())) {
            continue;
        }
        // Check 3-insn header: `(ldr rTmp, [r9, #off] | mov rTmp, rBound); cmp rA, rB; <cond_br> L_exit`,
        // or 2-insn header: `cmp rA, rB; <cond_br> L_exit`.
        let (hdr_len, l_ldr_opt, l_cmp, l_br, exit_lbl, inv_br) = if let Some(("ldr", rtmp, _)) =
            parse_r9_word_mem(&lines[fn_start + h_off + 1])
            && let Some(("cmp", cmp_ops)) = split_insn(&lines[fn_start + h_off + 2])
            && let Some((c0, c1)) = cmp_ops.split_once(',')
            && (c0.trim() == rtmp || c1.trim() == rtmp)
            && (live_before[h_off + 4] & reg_mask(rtmp)) == 0
            && let Some((br_mn, ex)) = split_insn(&lines[fn_start + h_off + 3])
            && let Some(inv) = invert_arm_br(br_mn)
        {
            (
                3usize,
                Some(lines[fn_start + h_off + 1].clone()),
                lines[fn_start + h_off + 2].clone(),
                lines[fn_start + h_off + 3].clone(),
                ex.to_string(),
                inv,
            )
        } else if let Some((rtmp, rbound)) = parse_mov_rr(&lines[fn_start + h_off + 1])
            && let Some(("cmp", cmp_ops)) = split_insn(&lines[fn_start + h_off + 2])
            && let Some((c0, c1)) = cmp_ops.split_once(',')
            && (c0.trim() == rtmp || c1.trim() == rtmp)
            && (live_before[h_off + 4] & reg_mask(rtmp)) == 0
            && let Some((br_mn, ex)) = split_insn(&lines[fn_start + h_off + 3])
            && let Some(inv) = invert_arm_br(br_mn)
        {
            if (live_after[h_off + 3] & reg_mask(rtmp)) == 0 {
                let nc0 = if c0.trim() == rtmp { rbound } else { c0.trim() };
                let nc1 = if c1.trim() == rtmp { rbound } else { c1.trim() };
                (
                    3usize,
                    None,
                    format!("    cmp {nc0}, {nc1}"),
                    lines[fn_start + h_off + 3].clone(),
                    ex.to_string(),
                    inv,
                )
            } else {
                (
                    3usize,
                    Some(lines[fn_start + h_off + 1].clone()),
                    lines[fn_start + h_off + 2].clone(),
                    lines[fn_start + h_off + 3].clone(),
                    ex.to_string(),
                    inv,
                )
            }
        } else if let Some(("cmp", _)) = split_insn(&lines[fn_start + h_off + 1])
            && let Some((br_mn, ex)) = split_insn(&lines[fn_start + h_off + 2])
            && let Some(inv) = invert_arm_br(br_mn)
        {
            // #503: the bound was hoisted into a register, leaving `cmp rA, rB; <cond_br> L_exit`.
            (
                2usize,
                None,
                lines[fn_start + h_off + 1].clone(),
                lines[fn_start + h_off + 2].clone(),
                ex.to_string(),
                inv,
            )
        } else {
            continue;
        };

        // Guard before `hdr_lbl:`, body starts at `hdr_lbl:`, latch tests & loops back!
        let guard = match &l_ldr_opt {
            Some(ld) => format!("{ld}\n{l_cmp}\n{l_br}\n{hdr_lbl}:"),
            None => format!("{l_cmp}\n{l_br}\n{hdr_lbl}:"),
        };
        lines[fn_start + h_off] = guard;
        for k in 1..=hdr_len {
            lines[fn_start + h_off + k].clear();
        }
        let exit_falls_through = latch_off + 1 < len
            && lines[fn_start + latch_off + 1].trim().strip_suffix(':') == Some(exit_lbl.as_str());
        let latch_cmp = match &l_ldr_opt {
            Some(ld) => format!("{ld}\n{l_cmp}"),
            None => l_cmp,
        };
        if exit_falls_through {
            lines[fn_start + latch_off] = format!("{latch_cmp}\n    {inv_br} {hdr_lbl}");
        } else {
            lines[fn_start + latch_off] =
                format!("{latch_cmp}\n    {inv_br} {hdr_lbl}\n    b {exit_lbl}");
        }
    }
}

fn invert_arm_br(br_mn: &str) -> Option<&'static str> {
    match br_mn {
        "bhs" => Some("blo"),
        "blo" => Some("bhs"),
        "bhi" => Some("bls"),
        "bls" => Some("bhi"),
        "bge" => Some("blt"),
        "blt" => Some("bge"),
        "bgt" => Some("ble"),
        "ble" => Some("bgt"),
        "beq" => Some("bne"),
        "bne" => Some("beq"),
        _ => None,
    }
}

/// Hoists read-only `[r9, #off]` word loads out of call-free fallthrough-entered loops into
/// already-pushed callee-saved registers that are dead on entry and unused inside the loop
/// (e.g. `svf_a1` -> `r10` in #387, `[r9, #276]` -> `r7/r8/r10/r11` in #389).
fn hoist_loop_r9_loads_cfg(lines: &mut [String], fn_start: usize, fn_end: usize, rotated: bool) {
    let len = fn_end - fn_start;
    if len < 4 {
        return;
    }
    let mut pushed_cs: Vec<&'static str> = Vec::new();
    let mut entry_push_off: Option<usize> = None;
    let mut entry_push_inner = String::new();
    for (off, l) in lines[fn_start..fn_end].iter().enumerate() {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("push {")
            && let Some(inner) = rest.strip_suffix('}')
        {
            entry_push_off = Some(off);
            entry_push_inner = inner.to_string();
            for &cand in &["r4", "r5", "r6", "r7", "r8", "r10", "r11"] {
                if (all_mentioned_mask(inner) & reg_mask(cand)) != 0 {
                    pushed_cs.push(cand);
                }
            }
            break;
        }
    }
    // Unused callee-saved regs (e.g. `r11`) can be added to a leaf function's `push {..., lr}` /
    // `pop {..., pc}` when `sp` is never referenced directly (#716).
    let unpushed_cs: Vec<&'static str> = {
        let chunk = &lines[fn_start..fn_end];
        let can_widen = entry_push_off.is_some()
            && entry_push_inner.ends_with("lr")
            && chunk.iter().any(|l| {
                let t = l.trim();
                t.starts_with("pop {") && t.ends_with("pc}")
            })
            && !chunk.iter().any(|l| {
                let t = l.trim();
                t.contains("sp")
                    || t.starts_with("bl ")
                    || t.starts_with("blx ")
                    || t.starts_with("bx ")
                    || (t.starts_with("push {") && t != format!("push {{{entry_push_inner}}}"))
                    || (t.starts_with("pop {") && !t.ends_with("pc}"))
            });
        if can_widen {
            let fn_mask = chunk
                .iter()
                .fold(0u16, |acc, l| acc | all_mentioned_mask(l));
            ["r4", "r5", "r6", "r7", "r8", "r10", "r11"]
                .into_iter()
                .filter(|&r| !pushed_cs.contains(&r) && (fn_mask & reg_mask(r)) == 0)
                .collect()
        } else {
            Vec::new()
        }
    };
    if pushed_cs.is_empty() && unpushed_cs.is_empty() {
        return;
    }
    let mut newly_pushed: Vec<&'static str> = Vec::new();
    // Skip functions with `r9` address escape (non-frame uses of `r9`).
    if lines[fn_start..fn_end].iter().any(|l| {
        let t = l.trim();
        t.contains("r9")
            && !t.contains("[r9, #")
            && !t.starts_with("//")
            && !t.starts_with("movw r9,")
            && !t.starts_with("movt r9,")
    }) {
        return;
    }

    let (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut label_off: BTreeMap<String, usize> = BTreeMap::new();
    let mut branch_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    for off in 0..len {
        let t = lines[fn_start + off].trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_off.insert(lbl.to_string(), off);
        } else if let Some((mn, ops)) = split_insn(t)
            && (mn == "b" || is_cond_branch_mn(mn))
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

    let mut hoisted_any = vec![false; len];
    // Disjoint single-BB call-free loops can each reuse the saved link register `r14` (#652)
    // when the function saves `lr` on entry, returns via `pop {..., pc}`, and does not
    // otherwise reference `lr`/`r14`.
    let fn_r14_ok = {
        let chunk = &lines[fn_start..fn_end];
        chunk
            .iter()
            .find_map(|l| split_insn(l))
            .is_some_and(|(mn, ops)| mn == "push" && ops.ends_with("lr}"))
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
    let mut r14_loops: Vec<(usize, usize)> = Vec::new();
    let mut headers: Vec<_> = label_off.iter().collect();
    headers.sort_unstable_by_key(|&(_, off)| *off);
    for (hdr_lbl, &h_off) in headers {
        if h_off == 0 || hoisted_any[h_off] {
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
        let outside_jumps = srcs.iter().any(|&s| s < h_off);
        if back_edges.len() != 1 || outside_jumps {
            continue;
        }
        let latch_off = back_edges[0];
        // Verify no external branches jump into the middle of `h_off+1..=latch_off` and no calls.
        let mut bad = false;
        let mut loop_touched = 0u16;
        let mut load_counts: HashMap<u32, usize> = HashMap::new();
        let mut stored_offs: Vec<u32> = Vec::new();
        let mut it_rem = 0usize;
        for o in h_off..=latch_off {
            let t = lines[fn_start + o].trim();
            if o > h_off
                && let Some(lbl) = t.strip_suffix(':')
                && !lbl.contains(' ')
                && branch_srcs
                    .get(lbl)
                    .is_some_and(|ss| ss.iter().any(|&s| s < h_off || s > latch_off))
            {
                bad = true;
                break;
            }
            if let Some((mn, _)) = split_insn(t) {
                if matches!(mn, "bl" | "blx") {
                    bad = true;
                    break;
                }
                if it_rem > 0 {
                    it_rem -= 1;
                    let (u, d) = insn_use_def(t, true);
                    loop_touched |= u | d;
                    if let Some((_, _, r9off)) = parse_r9_word_mem(t) {
                        stored_offs.push(r9off);
                    }
                    continue;
                }
                if mn.starts_with("it")
                    && mn.len() <= 4
                    && mn[1..].bytes().all(|b| b == b't' || b == b'e')
                {
                    it_rem = mn.len() - 1;
                    continue;
                }
            }
            let (u, d) = insn_use_def(t, false);
            loop_touched |= u | d;
            if let Some((mn, _, r9off)) = parse_r9_word_mem(t) {
                if mn == "str" {
                    stored_offs.push(r9off);
                } else {
                    *load_counts.entry(r9off).or_insert(0) += 1;
                }
            }
        }
        if bad {
            continue;
        }
        let mut free_cs: Vec<&'static str> = pushed_cs
            .iter()
            .copied()
            .filter(|&r| ((loop_touched | live_before[h_off]) & reg_mask(r)) == 0)
            .collect();
        let body = &lines[fn_start + h_off..=fn_start + latch_off];
        let single_bb = !body.iter().any(|l| l.contains('\n'))
            && body[..body.len() - 1].iter().all(|l| {
                split_insn(l).is_none_or(|(m, _)| {
                    !is_cond_branch_mn(m) && !matches!(m, "b" | "bx" | "pop" | "push")
                })
            });
        let dsp = single_bb
            && body.iter().any(|l| {
                let t = l.trim();
                t.starts_with("smlawb ") || t.starts_with("smull ") || t.starts_with("smlal ")
            });
        let allow_extra = single_bb && (dsp || rotated);
        if rotated && !single_bb {
            continue;
        }
        if dsp
            && body
                .iter()
                .any(|l| l.trim().starts_with("str") && l.contains("[r9,"))
        {
            continue;
        }
        if allow_extra {
            for r in ["r1", "r0", "r2", "r3", "r12"] {
                if (loop_touched | live_before[h_off]) & reg_mask(r) == 0 {
                    free_cs.push(r);
                }
            }
            for &r in &unpushed_cs {
                if (loop_touched | live_before[h_off]) & reg_mask(r) == 0 && !free_cs.contains(&r) {
                    free_cs.push(r);
                }
            }
            // lr is available as a last-resort register (after r1..r12 so smull/smlal operands
            // prefer non-lr regs) for every disjoint single-BB call-free loop when saved on
            // entry and restored via `pop {..., pc}` (#652, #757).
            if fn_r14_ok
                && ((loop_touched | live_before[h_off]) & reg_mask("r14")) == 0
                && r14_loops.iter().all(|&(a, b)| latch_off < a || h_off > b)
            {
                free_cs.push("r14");
            }
        }
        if free_cs.is_empty() && !allow_extra {
            continue;
        }
        let mut ro_loads: Vec<(u32, usize)> = load_counts
            .into_iter()
            .filter(|(off, _)| !stored_offs.contains(off))
            .collect();
        ro_loads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if ro_loads.is_empty() {
            continue;
        }
        let mut prefix = String::new();
        let mut free = free_cs.into_iter();
        for (r9off, count) in ro_loads {
            // A scratch destination with just one definition can itself
            // carry the invariant across iterations.
            if allow_extra
                && count == 1
                && let Some((_, dst, _)) = lines[fn_start + h_off..=fn_start + latch_off]
                    .iter()
                    .filter_map(|l| parse_r9_word_mem(l))
                    .find(|&(mn, _, off)| mn == "ldr" && off == r9off)
                && reg_mask(dst) & live_before[h_off] == 0
                && lines[fn_start + h_off..=fn_start + latch_off]
                    .iter()
                    .filter(|l| insn_use_def(l, false).1 & reg_mask(dst) != 0)
                    .count()
                    == 1
            {
                let dst = dst.to_string();
                prefix.push_str(&format!("    ldr {dst}, [r9, #{r9off}]\n"));
                for l in &mut lines[fn_start + h_off..=fn_start + latch_off] {
                    if parse_r9_word_mem(l) == Some(("ldr", dst.as_str(), r9off)) {
                        l.clear();
                    }
                }
                continue;
            }
            let Some(rfree) = free.next() else { continue };
            if unpushed_cs.contains(&rfree) && !newly_pushed.contains(&rfree) {
                newly_pushed.push(rfree);
            }
            if rfree == "r14" {
                r14_loops.push((h_off, latch_off));
            }
            prefix.push_str(&format!("    ldr {rfree}, [r9, #{r9off}]\n"));
            for o in h_off..=latch_off {
                if let Some(("ldr", rdst, loff)) = parse_r9_word_mem(&lines[fn_start + o])
                    && loff == r9off
                {
                    let rdst = rdst.to_string();
                    let rdst_m = reg_mask(&rdst);
                    // Feed a single dead consumer directly (scanning past 0..=3 unrelated insns)
                    // instead of inserting a `mov rdst, rfree` (#652).
                    let mut folded = false;
                    if allow_extra {
                        for k in (o + 1)..=(o + 4).min(latch_off) {
                            let cand = &lines[fn_start + k];
                            let (cu, cd) = insn_use_def(cand, false);
                            if (cu & rdst_m) == 0 {
                                if (cd & rdst_m) != 0 {
                                    break;
                                }
                                continue;
                            }
                            if let Some((nmn, ops)) = split_insn(cand) {
                                if matches!(nmn, "smull" | "umull" | "smlal" | "umlal") {
                                    let p: Vec<&str> = ops.split(',').map(str::trim).collect();
                                    let is_acc = matches!(nmn, "smlal" | "umlal");
                                    let dst_kills_old = !is_acc && (p[0] == rdst || p[1] == rdst);
                                    if p.len() == 4
                                        && (p[2] == rdst || p[3] == rdst)
                                        && (!is_acc || (p[0] != rdst && p[1] != rdst))
                                        && (dst_kills_old || (live_after[k] & rdst_m) == 0)
                                    {
                                        let na = if p[2] == rdst { rfree } else { p[2] };
                                        let nb = if p[3] == rdst { rfree } else { p[3] };
                                        lines[fn_start + k] =
                                            format!("    {nmn} {}, {}, {na}, {nb}", p[0], p[1]);
                                        lines[fn_start + o].clear();
                                        folded = true;
                                    }
                                } else if live_after[k] & rdst_m == 0 {
                                    let can_sub = if nmn == "cmp" {
                                        all_mentioned_mask(ops) & rdst_m != 0
                                    } else if matches!(
                                        nmn,
                                        "smlawb"
                                            | "mul"
                                            | "add"
                                            | "adds"
                                            | "sub"
                                            | "subs"
                                            | "rsb"
                                            | "and"
                                            | "orr"
                                            | "eor"
                                            | "bic"
                                            | "ldr"
                                            | "ldrsh"
                                            | "ldrh"
                                            | "ldrb"
                                            | "ldrsb"
                                            | "str"
                                            | "strh"
                                            | "strb"
                                    ) && let Some((dst, args)) = ops.split_once(',')
                                    {
                                        dst.trim() != rdst && all_mentioned_mask(args) & rdst_m != 0
                                    } else {
                                        false
                                    };
                                    if can_sub {
                                        lines[fn_start + k] = replace_reg_token(cand, &rdst, rfree);
                                        lines[fn_start + o].clear();
                                        folded = true;
                                    }
                                }
                            }
                            break;
                        }
                    }
                    if !folded {
                        lines[fn_start + o] = format!("    mov {rdst}, {rfree}");
                    }
                }
            }
        }
        if !prefix.is_empty() {
            prefix.push_str(&lines[fn_start + h_off]);
            lines[fn_start + h_off] = prefix;
            hoisted_any[h_off] = true;
        }
    }
    if !newly_pushed.is_empty()
        && let Some(poff) = entry_push_off
    {
        let mut all_cs: Vec<&'static str> = pushed_cs;
        all_cs.extend(newly_pushed);
        all_cs.sort_by_key(|r| reg_mask(r).trailing_zeros());
        all_cs.dedup();
        let list = all_cs.join(", ");
        lines[fn_start + poff] = format!("    push {{{list}, lr}}");
        for l in &mut lines[fn_start..fn_end] {
            let t = l.trim();
            if t.starts_with("pop {") && t.ends_with("pc}") {
                *l = format!("    pop {{{list}, pc}}");
            }
        }
    }
}

fn optimize_fn_chunk(lines: &mut [String], fn_start: usize, fn_end: usize) {
    let len = fn_end - fn_start;
    if len == 0 {
        return;
    }
    // Pass 1: CFG-backed peepholes (#386, #387, #388, #398, #399).
    let (_live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(lines);
    let mut it_rem = 0usize;
    let mut off = 0usize;
    while off < len {
        let abs = fn_start + off;
        if in_asm[abs] {
            off += 1;
            continue;
        }
        let t = lines[abs].trim().to_string();
        if let Some((mn, _)) = split_insn(&t) {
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
        }

        // #388 item 1: DCE dead `add rD, rN, #imm` (`rD != rN`, e.g. `add r8, r4, #256/#384`
        // left behind after offset folding) when `rD` is dead across the function CFG.
        if let Some(("add", ops)) = split_insn(&t) {
            let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
            if parts.len() == 3
                && parts[0] != parts[1]
                && parse_imm_u32(parts[2]).is_some()
                && let Some(bit) = reg_bit(parts[0])
                && (live_after[off] & (1u16 << bit)) == 0
            {
                lines[abs].clear();
                off += 1;
                continue;
            }
        }

        // #386 item 1 (+ #399): `adds rSum, rLo, rInc; [ldr rTmp, ...]; adc rHi, rHi, rIncHi; mov rLo, rSum`
        //   -> `adds rLo, rLo, rInc; [ldr rTmp, ...]; adc rHi, rHi, rIncHi`
        if off + 2 < len
            && let Some(("adds", aops)) = split_insn(&lines[abs])
        {
            let ap: Vec<&str> = aops.split(',').map(str::trim).collect();
            let (adc_step, mov_step) = if off + 3 < len
                && split_insn(&lines[abs + 1]).is_some_and(|(m, _)| m == "ldr")
                && split_insn(&lines[abs + 2]).is_some_and(|(m, _)| m == "adc")
                && parse_mov_rr(&lines[abs + 3]).is_some()
            {
                (2usize, 3usize)
            } else if split_insn(&lines[abs + 1]).is_some_and(|(m, _)| m == "adc")
                && parse_mov_rr(&lines[abs + 2]).is_some()
            {
                (1usize, 2usize)
            } else {
                (0usize, 0usize)
            };
            if adc_step > 0
                && let Some(("adc", cops)) = split_insn(&lines[abs + adc_step])
                && let Some((md, ms)) = parse_mov_rr(&lines[abs + mov_step])
            {
                let cp: Vec<&str> = cops.split(',').map(str::trim).collect();
                let mid_ok = adc_step == 1 || {
                    let (u, d) = insn_use_def(&lines[abs + 1], false);
                    let m = reg_mask(md) | reg_mask(ms);
                    ((u | d) & m) == 0
                };
                if mid_ok
                    && ap.len() == 3
                    && cp.len() == 3
                    && ap[0] == ms
                    && (ap[1] == md || ap[2] == md)
                    && md != cp[1]
                    && md != cp[2]
                    && reg_bit(ms).is_some_and(|b| (live_after[off + mov_step] & (1u16 << b)) == 0)
                {
                    let new_adds = format!("    adds {md}, {}, {}", ap[1], ap[2]);
                    lines[abs] = new_adds;
                    lines[abs + mov_step].clear();
                    off += mov_step + 1;
                    continue;
                }
            }
        }

        // #386 item 2: `strh|str|strb rVal, [rBase, #0]; <0..=4 non-rBase insns>; add rBase, rBase, #imm`
        //   -> `strh|str|strb rVal, [rBase], #imm`
        if let Some((smn, sops)) = split_insn(&t)
            && matches!(smn, "str" | "strh" | "strb")
            && let Some((val_r, mem)) = sops.split_once(',')
            && let Some(inner) = mem
                .trim()
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
            && let Some((base_r, z)) = inner.split_once(',')
            && z.trim() == "#0"
        {
            let (val_r, base_r) = (val_r.trim().to_string(), base_r.trim().to_string());
            if val_r != base_r && reg_bit(&base_r).is_some() {
                let bmask = reg_mask(&base_r);
                let mut found_add: Option<(usize, u32)> = None;
                for step in 1..=5usize {
                    if off + step >= len || in_asm[abs + step] {
                        break;
                    }
                    let lt = lines[abs + step].trim();
                    if lt.is_empty() || lt.starts_with("//") {
                        continue;
                    }
                    if lt.ends_with(':') || lt.starts_with('.') {
                        break;
                    }
                    let Some((lmn, lops)) = split_insn(lt) else {
                        break;
                    };
                    if lmn == "add" {
                        let p: Vec<&str> = lops.split(',').map(str::trim).collect();
                        if p.len() == 3
                            && p[0] == base_r
                            && p[1] == base_r
                            && let Some(imm) = parse_imm_u32(p[2])
                            && (1..=255).contains(&imm)
                        {
                            found_add = Some((abs + step, imm));
                            break;
                        }
                    }
                    if lmn.starts_with('b')
                        || lmn.starts_with("it")
                        || lmn == "cbz"
                        || lmn == "cbnz"
                        || (all_mentioned_mask(lops) & bmask) != 0
                    {
                        break;
                    }
                }
                if let Some((add_abs, imm)) = found_add {
                    lines[abs] = format!("    {smn} {val_r}, [{base_r}], #{imm}");
                    lines[add_abs].clear();
                    off += 1;
                    continue;
                }
            }
        }

        // #386 item 3: `lsl rT, rN, #k; add rD, rM, rT` -> `add rD, rM, rN, lsl #k`
        if off + 1 < len
            && !in_asm[abs + 1]
            && let Some(("lsl", lops)) = split_insn(&t)
            && let Some(("add", aops)) = split_insn(&lines[abs + 1])
        {
            let lp: Vec<&str> = lops.split(',').map(str::trim).collect();
            let ap: Vec<&str> = aops.split(',').map(str::trim).collect();
            if lp.len() == 3
                && ap.len() == 3
                && let Some(k) = parse_imm_u32(lp[2])
                && (1..=31).contains(&k)
                && reg_bit(lp[0]).is_some()
                && reg_bit(lp[1]).is_some()
                && reg_bit(ap[0]).is_some()
                && reg_bit(ap[1]).is_some()
                && reg_bit(ap[2]).is_some()
            {
                let rt = lp[0];
                let rn = lp[1];
                let rt_dead = ap[0] == rt
                    || reg_bit(rt).is_some_and(|b| (live_after[off + 1] & (1u16 << b)) == 0);
                if rt_dead && (ap[2] == rt || ap[1] == rt) && ap[1] != ap[2] {
                    let rm = if ap[2] == rt { ap[1] } else { ap[2] };
                    let new_add = format!("    add {}, {rm}, {rn}, lsl #{k}", ap[0]);
                    lines[abs].clear();
                    lines[abs + 1] = new_add;
                    off += 2;
                    continue;
                }
            }
        }

        // #387 item 2 & #398: `mov rT, rS; <0..=4 indep insns>; <smull|umull|smulwb|smlawb|cmp|...>`
        //   -> forward `rS` directly into the consumer's operands and delete `mov rT, rS`.
        if let Some((rt, rs)) = parse_mov_rr(&t)
            && matches!(rt, "r0" | "r1" | "r2" | "r3" | "r12")
            && rt != rs
            && reg_bit(rs).is_some()
        {
            let (rt, rs) = (rt.to_string(), rs.to_string());
            let rt_m = reg_mask(&rt);
            let rs_m = reg_mask(&rs);
            for step in 1..=5usize {
                if off + step >= len || in_asm[abs + step] {
                    break;
                }
                let lt = lines[abs + step].trim();
                if lt.is_empty() || lt.starts_with("//") {
                    continue;
                }
                if lt.ends_with(':') || lt.starts_with('.') {
                    break;
                }
                let Some((lmn, lops)) = split_insn(lt) else {
                    break;
                };
                if matches!(lmn, "smull" | "umull") {
                    let p: Vec<&str> = lops.split(',').map(str::trim).collect();
                    if p.len() == 4
                        && (p[2] == rt || p[3] == rt)
                        && (p[0] == rt || p[1] == rt || (live_after[off + step] & rt_m) == 0)
                    {
                        let na = if p[2] == rt { rs.as_str() } else { p[2] };
                        let nb = if p[3] == rt { rs.as_str() } else { p[3] };
                        lines[abs + step] = format!("    {lmn} {}, {}, {na}, {nb}", p[0], p[1]);
                        lines[abs].clear();
                    }
                    break;
                }
                if matches!(
                    lmn,
                    "smulwb" | "smulbb" | "smulbt" | "smultb" | "smultt" | "mul"
                ) {
                    let p: Vec<&str> = lops.split(',').map(str::trim).collect();
                    if p.len() == 3
                        && (p[1] == rt || p[2] == rt)
                        && (p[0] == rt || (live_after[off + step] & rt_m) == 0)
                    {
                        let na = if p[1] == rt { rs.as_str() } else { p[1] };
                        let nb = if p[2] == rt { rs.as_str() } else { p[2] };
                        lines[abs + step] = format!("    {lmn} {}, {na}, {nb}", p[0]);
                        lines[abs].clear();
                    }
                    break;
                }
                if matches!(
                    lmn,
                    "smlawb" | "smlabb" | "smlabt" | "smlatb" | "smlatt" | "smmla" | "mla" | "mls"
                ) {
                    let p: Vec<&str> = lops.split(',').map(str::trim).collect();
                    if p.len() == 4
                        && (p[1] == rt || p[2] == rt || p[3] == rt)
                        && (p[0] == rt || (live_after[off + step] & rt_m) == 0)
                    {
                        let na = if p[1] == rt { rs.as_str() } else { p[1] };
                        let nb = if p[2] == rt { rs.as_str() } else { p[2] };
                        let nc = if p[3] == rt { rs.as_str() } else { p[3] };
                        lines[abs + step] = format!("    {lmn} {}, {na}, {nb}, {nc}", p[0]);
                        lines[abs].clear();
                    }
                    break;
                }
                // #503: `mov rT, rS; <alu> rD, rN, rM[, shift]` reading `rT` -> read `rS`.
                if matches!(lmn, "add" | "sub" | "rsb" | "and" | "orr" | "eor" | "bic") {
                    let p: Vec<&str> = lops.split(',').map(str::trim).collect();
                    if (p.len() == 3 || p.len() == 4) && (p[1] == rt || p[2] == rt) {
                        if p.get(3)
                            .is_none_or(|sh| (all_mentioned_mask(sh) & rt_m) == 0)
                            && (p[0] == rt || (live_after[off + step] & rt_m) == 0)
                        {
                            let na = if p[1] == rt { rs.as_str() } else { p[1] };
                            let nb = if p[2] == rt { rs.as_str() } else { p[2] };
                            let tail = p.get(3).map(|sh| format!(", {sh}")).unwrap_or_default();
                            lines[abs + step] = format!("    {lmn} {}, {na}, {nb}{tail}", p[0]);
                            lines[abs].clear();
                        }
                        break;
                    }
                }
                if matches!(lmn, "cmp" | "cmn" | "tst") {
                    let p: Vec<&str> = lops.split(',').map(str::trim).collect();
                    if p.len() == 2
                        && (p[0] == rt || p[1] == rt)
                        && (live_after[off + step] & rt_m) == 0
                    {
                        let na = if p[0] == rt { rs.as_str() } else { p[0] };
                        let nb = if p[1] == rt { rs.as_str() } else { p[1] };
                        lines[abs + step] = format!("    {lmn} {na}, {nb}");
                        lines[abs].clear();
                    }
                    break;
                }
                // #503: `mov rT, rS; ldr*/str* rX, [rT, ...]` -> address `rS` directly.
                if matches!(
                    lmn,
                    "ldr" | "ldrh" | "ldrsh" | "ldrb" | "ldrsb" | "str" | "strh" | "strb"
                ) && let Some((val, addr)) = lops.split_once(',')
                    && let Some(inner) = addr.trim().strip_prefix('[')
                    && let Some(inner) = inner.strip_suffix(']')
                    && !inner.contains('[')
                    && (all_mentioned_mask(inner) & rt_m) != 0
                {
                    let val = val.trim();
                    let is_load = lmn.starts_with("ldr");
                    if (is_load && val == rt) || (val != rt && (live_after[off + step] & rt_m) == 0)
                    {
                        let new_inner = replace_reg_token(inner, &rt, &rs);
                        lines[abs + step] = format!("    {lmn} {val}, [{new_inner}]");
                        lines[abs].clear();
                    }
                    break;
                }
                if lmn.starts_with('b') || lmn.starts_with("it") || lmn == "cbz" || lmn == "cbnz" {
                    break;
                }
                let (u, d) = insn_use_def(lt, false);
                if (u & rt_m) != 0 || (d & (rt_m | rs_m)) != 0 {
                    break;
                }
            }
        }

        off += 1;
    }

    // Pass 1b (#398): Eliminate redundant 2-hop `mov rA, rSrc; <span where rA untouched>; mov rB, rA`
    // copy chains by routing `rSrc` straight into a free scratch register (`r0`/`r12`/`r1`/`r2`/`r3`).
    let (live_before_1b, live_after_1b) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut it_rem_1b = 0usize;
    let mut off1b = 0usize;
    while off1b + 1 < len {
        let abs = fn_start + off1b;
        if in_asm[abs] {
            off1b += 1;
            continue;
        }
        if let Some((mn, _)) = split_insn(&lines[abs]) {
            if it_rem_1b > 0 {
                it_rem_1b -= 1;
                off1b += 1;
                continue;
            }
            if mn.starts_with("it")
                && mn.len() <= 4
                && mn[1..].bytes().all(|b| b == b't' || b == b'e')
            {
                it_rem_1b = mn.len() - 1;
                off1b += 1;
                continue;
            }
        }
        if let Some((ra, rsrc)) = parse_mov_rr(&lines[abs])
            && matches!(ra, "r0" | "r1" | "r2" | "r3" | "r12")
            && ra != rsrc
            && reg_bit(rsrc).is_some()
        {
            let (ra, rsrc) = (ra.to_string(), rsrc.to_string());
            let ra_m = reg_mask(&ra);
            let mut mov2_off: Option<(usize, String)> = None;
            let mut span1_touched = 0u16;
            for step in 1..=6usize {
                if off1b + step >= len {
                    break;
                }
                let lt = lines[abs + step].trim();
                if lt.is_empty() || lt.starts_with("//") {
                    continue;
                }
                if lt.ends_with(':') || lt.starts_with('.') {
                    break;
                }
                if let Some((rb, rs2)) = parse_mov_rr(lt)
                    && rs2 == ra
                    && rb != ra
                    && matches!(rb, "r0" | "r1" | "r2" | "r3" | "r12")
                    && (live_after_1b[off1b + step] & ra_m) == 0
                {
                    mov2_off = Some((off1b + step, rb.to_string()));
                    break;
                }
                let Some((lmn, _)) = split_insn(lt) else {
                    break;
                };
                if lmn.starts_with('b')
                    || lmn.starts_with("it")
                    || lmn == "cbz"
                    || lmn == "cbnz"
                    || lmn == "push"
                    || lmn == "pop"
                {
                    break;
                }
                let (u, d) = insn_use_def(lt, false);
                if ((u | d) & ra_m) != 0 {
                    break;
                }
                span1_touched |= u | d;
            }
            if let Some((m2_off, rb)) = mov2_off {
                let rb_m = reg_mask(&rb);
                let mut end_off: Option<usize> = None;
                let mut span2_touched = 0u16;
                for cur in (m2_off + 1)..len {
                    let lt = lines[fn_start + cur].trim();
                    if lt.is_empty() || lt.starts_with("//") {
                        continue;
                    }
                    if lt.ends_with(':') || lt.starts_with('.') {
                        break;
                    }
                    let Some((lmn, lops)) = split_insn(lt) else {
                        break;
                    };
                    if lmn.starts_with('b')
                        || lmn.starts_with("it")
                        || lmn == "cbz"
                        || lmn == "cbnz"
                        || lmn == "push"
                        || lmn == "pop"
                        || lmn == "smull"
                        || lmn == "umull"
                        || lmn == "smlal"
                        || lmn == "umlal"
                        || lops.contains("],")
                        || lops.contains("]!")
                    {
                        break;
                    }
                    let (u, d) = insn_use_def(lt, false);
                    span2_touched |= u | d;
                    if (d & rb_m) != 0 || (live_after_1b[cur] & rb_m) == 0 {
                        end_off = Some(cur);
                        break;
                    }
                }
                if let Some(e_off) = end_off
                    && !((m2_off + 1)..=e_off).any(|cur| in_asm[fn_start + cur])
                {
                    let total_touched = span1_touched | span2_touched;
                    let free_reg = ["r0", "r12", "r1", "r2", "r3"].into_iter().find(|&cand| {
                        let cm = reg_mask(cand);
                        cand != rsrc
                            && (total_touched & cm) == 0
                            && (live_before_1b[off1b] & cm) == 0
                            && (live_after_1b[e_off] & cm) == 0
                    });
                    if let Some(rfree) = free_reg {
                        lines[abs] = format!("    mov {rfree}, {rsrc}");
                        lines[fn_start + m2_off].clear();
                        for cur in (m2_off + 1)..=e_off {
                            let idx = fn_start + cur;
                            if let Some((cmn, cops)) = split_insn(&lines[idx]) {
                                if matches!(cmn, "str" | "strh" | "strb" | "cmp" | "cmn" | "tst") {
                                    let new_ops = replace_reg_token(cops, &rb, rfree);
                                    lines[idx] = format!("    {cmn} {new_ops}");
                                } else if let Some((dst, rhs)) = cops.split_once(',') {
                                    let new_rhs = replace_reg_token(rhs, &rb, rfree);
                                    lines[idx] = format!("    {cmn} {},{new_rhs}", dst.trim());
                                }
                            }
                        }
                        off1b = e_off + 1;
                        continue;
                    }
                }
            }
        }
        off1b += 1;
    }

    // Pass 2 (#388 item 2 & #399): rematerialize pure 1-insn ALU spills or promote BB-local
    // private `[r9, #off]` spill+reload pairs into a free scratch register.
    let (mut live_before, mut live_after) = compute_fn_liveness(lines, fn_start, fn_end);
    if let Some((v_lo, v_hi)) = parse_r9_vals_range(&lines[fn_start])
        && v_lo < v_hi
    {
        let mut slot_refs: HashMap<u32, usize> = HashMap::new();
        for l in &lines[fn_start..fn_end] {
            if let Some((_, _, slot_off)) = parse_r9_word_mem(l)
                && slot_off >= v_lo
                && slot_off < v_hi
            {
                *slot_refs.entry(slot_off).or_insert(0) += 1;
            }
        }
        let mut pairs: Vec<(usize, usize, String, String, u32)> = Vec::new();
        let mut matched_refs: HashMap<u32, usize> = HashMap::new();
        let mut i = fn_start;
        while i < fn_end {
            if !in_asm[i]
                && let Some(("str", rsrc, soff)) = parse_r9_word_mem(&lines[i])
                && soff >= v_lo
                && soff < v_hi
            {
                let rsrc = rsrc.to_string();
                let mut load_hit: Option<(usize, String)> = None;
                let mut j = i + 1;
                while j < fn_end {
                    if in_asm[j] {
                        break;
                    }
                    let tj = lines[j].trim();
                    if tj.is_empty() || tj.starts_with("//") {
                        j += 1;
                        continue;
                    }
                    if tj.ends_with(':') || tj.starts_with('.') {
                        break;
                    }
                    let Some((jmn, _)) = split_insn(tj) else {
                        break;
                    };
                    if jmn.starts_with('b')
                        || jmn.starts_with("it")
                        || jmn == "cbz"
                        || jmn == "cbnz"
                        || jmn == "push"
                        || jmn == "pop"
                    {
                        break;
                    }
                    if let Some((mmn, rdst, loff)) = parse_r9_word_mem(tj)
                        && loff == soff
                    {
                        if mmn == "ldr" {
                            load_hit = Some((j, rdst.to_string()));
                        }
                        break;
                    }
                    j += 1;
                }
                if let Some((li, rdst)) = load_hit {
                    // Keep scanning from `i + 1`: another slot's spill can start inside this
                    // pair's range (interleaved spills, #502).
                    *matched_refs.entry(soff).or_insert(0) += 2;
                    pairs.push((i, li, rsrc, rdst, soff));
                }
            }
            i += 1;
        }
        for (si, li, rsrc, rdst, soff) in pairs {
            if matched_refs.get(&soff) != slot_refs.get(&soff)
                || lines[si].is_empty()
                || lines[li].is_empty()
            {
                continue;
            }
            let s_off = si - fn_start;
            let l_off = li - fn_start;

            // #399: Rematerialize pure 1-instruction ALU shift/imm op (e.g. `lsr r3, r6, #17`)
            // across `[r9, #off]` spill+reload when `rsrc` is dead after `str` and source `r6`
            // is untouched through `ldr`. Eliminates both `str` and `ldr` (4c) with 0 regs.
            let rsrc_m = reg_mask(&rsrc);
            let mut remat_done = false;
            if (live_after[s_off] & rsrc_m) == 0 {
                let mut di = si;
                while di > fn_start {
                    di -= 1;
                    if in_asm[di] {
                        break;
                    }
                    let dt = lines[di].trim();
                    if dt.is_empty() || dt.starts_with("//") {
                        continue;
                    }
                    if dt.ends_with(':') || dt.starts_with('.') {
                        break;
                    }
                    let Some((dmn, dops)) = split_insn(dt) else {
                        break;
                    };
                    if dmn.starts_with('b')
                        || dmn.starts_with("it")
                        || dmn == "cbz"
                        || dmn == "cbnz"
                        || dmn == "push"
                        || dmn == "pop"
                    {
                        break;
                    }
                    let (du, dd) = insn_use_def(dt, false);
                    if (dd & rsrc_m) != 0 {
                        if matches!(
                            dmn,
                            "lsr"
                                | "lsl"
                                | "asr"
                                | "add"
                                | "sub"
                                | "rsb"
                                | "and"
                                | "orr"
                                | "eor"
                                | "bic"
                        ) {
                            let dp: Vec<&str> = dops.split(',').map(str::trim).collect();
                            if dp.len() == 3
                                && dp[0] == rsrc
                                && dp[1] != rsrc
                                && reg_bit(dp[1]).is_some()
                                && parse_imm_u32(dp[2]).is_some()
                            {
                                let src_m = reg_mask(dp[1]);
                                let src_clobbered = lines[di + 1..li]
                                    .iter()
                                    .any(|l| (insn_use_def(l, false).1 & src_m) != 0);
                                if !src_clobbered {
                                    let new_insn =
                                        format!("    {dmn} {rdst}, {}, {}", dp[1], dp[2]);
                                    lines[di].clear();
                                    lines[si].clear();
                                    lines[li] = new_insn;
                                    remat_done = true;
                                }
                            }
                        }
                        break;
                    }
                    if (du & rsrc_m) != 0 {
                        break;
                    }
                }
            }
            if remat_done {
                // Recompute CFG liveness so later interleaved pairs see the extended live
                // range of the rematerialized source register `dp[1]` (#635).
                (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
                continue;
            }

            let mut mid_touched = 0u16;
            for line in &lines[si + 1..li] {
                let (u, d) = insn_use_def(line, false);
                mid_touched |= u | d;
            }
            let free_cand = ["r1", "r12", "r2", "r3", "r0"].into_iter().find(|&r| {
                let m = reg_mask(r);
                (mid_touched & m) == 0
                    && (live_before[s_off] & m) == 0
                    && (r == rdst || (live_after[l_off] & m) == 0)
            });
            if let Some(rfree) = free_cand {
                lines[si] = format!("    mov {rfree}, {rsrc}");
                if rfree == rdst {
                    lines[li].clear();
                } else {
                    // #615: If the immediately following instruction is a register ALU/MAC op
                    // consuming `rdst` and `rdst` is dead afterwards (or redefined by it),
                    // forward `rfree` directly and elide `mov rdst, rfree`.
                    let mut forwarded = false;
                    if li + 1 < fn_end
                        && !in_asm[li + 1]
                        && let Some((nmn, nops)) = split_insn(&lines[li + 1])
                        && matches!(
                            nmn,
                            "smlawb"
                                | "smlawt"
                                | "smulwb"
                                | "smulwt"
                                | "smmul"
                                | "smmla"
                                | "mla"
                                | "mls"
                                | "add"
                                | "sub"
                                | "rsb"
                                | "and"
                                | "orr"
                                | "eor"
                                | "bic"
                                | "mul"
                        )
                        && let Some((ndst, nrhs)) = nops.split_once(',')
                        && nrhs.contains(',')
                        && (all_mentioned_mask(nrhs) & reg_mask(&rdst)) != 0
                        && (ndst.trim() == rdst || (live_after[l_off + 1] & reg_mask(&rdst)) == 0)
                    {
                        let new_rhs = replace_reg_token(nrhs, &rdst, rfree);
                        lines[li + 1] = format!("    {nmn} {},{new_rhs}", ndst.trim());
                        lines[li].clear();
                        forwarded = true;
                    }
                    if !forwarded {
                        lines[li] = format!("    mov {rdst}, {rfree}");
                    }
                }
                // Recompute CFG liveness so overlapping promotions/remats see `rfree` live (#615, #635).
                (live_before, live_after) = compute_fn_liveness(lines, fn_start, fn_end);
            }
        }
    }

    // Pass 3 (#389): BB-local repeated `[r9, #off]` load caching into a free scratch register
    // when a BB reloads the same `[r9, #off]` >= 2 times (e.g. `bb14` `[r9, #276]`, `bb11` `[r9, #256]`).
    let (live_before2, live_after2) = compute_fn_liveness(lines, fn_start, fn_end);
    let mut pushed_cs: Vec<&'static str> = Vec::new();
    for l in &lines[fn_start..fn_end] {
        let t = l.trim();
        if let Some(rest) = t.strip_prefix("push {")
            && let Some(inner) = rest.strip_suffix('}')
        {
            for &cand in &["r4", "r5", "r6", "r7", "r8", "r10", "r11"] {
                if (all_mentioned_mask(inner) & reg_mask(cand)) != 0 {
                    pushed_cs.push(cand);
                }
            }
            break;
        }
    }
    let mut b_off = 0usize;
    while b_off < len {
        // Find single straight-line BB chunk `b_off..b_end`.
        let mut b_end = b_off + 1;
        while b_end < len {
            let t = lines[fn_start + b_end].trim();
            if t.ends_with(':') || t.starts_with('.') {
                break;
            }
            if let Some((mn, _)) = split_insn(t)
                && (mn.starts_with('b')
                    || mn.starts_with("it")
                    || mn == "cbz"
                    || mn == "cbnz"
                    || mn == "push"
                    || mn == "pop")
            {
                break;
            }
            b_end += 1;
        }
        let mut loads_by_off: HashMap<u32, Vec<(usize, String)>> = HashMap::new();
        let mut stored_offs: Vec<u32> = Vec::new();
        for o in b_off..b_end {
            if let Some((mn, reg, r9off)) = parse_r9_word_mem(&lines[fn_start + o]) {
                if mn == "str" {
                    stored_offs.push(r9off);
                } else {
                    loads_by_off
                        .entry(r9off)
                        .or_default()
                        .push((o, reg.to_string()));
                }
            }
        }
        let mut used_cache_regs = 0u16;
        for (r9off, sites) in loads_by_off {
            if sites.len() < 2 || stored_offs.contains(&r9off) {
                continue;
            }
            let first_o = sites[0].0;
            let last_o = sites.last().unwrap().0;
            let mut span_touched = used_cache_regs;
            for o in first_o..=last_o {
                let (u, d) = insn_use_def(&lines[fn_start + o], false);
                span_touched |= u | d;
            }
            let cand = pushed_cs
                .iter()
                .copied()
                .chain(["r12", "r1", "r2", "r3"])
                .find(|&r| {
                    let m = reg_mask(r);
                    (span_touched & m) == 0
                        && (live_before2[first_o] & m) == 0
                        && (live_after2[last_o] & m) == 0
                });
            if let Some(rcache) = cand {
                used_cache_regs |= reg_mask(rcache);
                let first_reg = &sites[0].1;
                lines[fn_start + first_o] =
                    format!("    ldr {rcache}, [r9, #{r9off}]\n    mov {first_reg}, {rcache}");
                for &(so, ref sreg) in &sites[1..] {
                    lines[fn_start + so] = format!("    mov {sreg}, {rcache}");
                }
            }
        }
        b_off = b_end;
    }
}

#[cfg(test)]
#[path = "peephole_cfg_tests.rs"]
mod tests;
