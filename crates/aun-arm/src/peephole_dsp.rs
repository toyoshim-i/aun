//! Cortex-M33 Thumb-2 DSP peephole fusions (#298):
//! - `smulwb rT, rN, rM` + `add rD, rA, rT` (or `add rD, rT, rA`) -> `smlawb rD, rN, rM, rA`
//!   (and `smulwt` -> `smlawt`), including across an intervening independent `ldr rA, [...]`.
//! - `asr rT, rN, #k` / `lsl rT, rN, #k` + `ssat/usat rD, #imm, rT` -> `ssat/usat rD, #imm, rN, asr/lsl #k`.
//! - `movw rTmp, #65535` + `and rA, rN, rTmp` -> `uxth rA, rN`.
//! - `uxth rA, rN` + `orr rD, rA, rM, lsl #16` -> `pkhbt rD, rN, rM, lsl #16`.
//! - `lsl/lsr/asr rT, rM, #k` + `sub rD, rT, rN` -> `rsb rD, rN, rM, lsl/lsr/asr #k`.
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass scoped to Cortex-M33 DSP instruction
//! fusions; put target-independent optimizations in `aun-ir`.

#[path = "dual_mul.rs"]
pub(crate) mod dual_mul;

fn is_arm_reg(s: &str) -> bool {
    matches!(
        s.trim(),
        "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" | "r8" | "r9" | "r10" | "r11" | "r12"
    )
}

fn parse_imm_u32(s: &str) -> Option<u32> {
    let t = s.trim().strip_prefix('#')?;
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

/// Returns `true` if `reg` is guaranteed dead immediately after `lines[after_idx]`:
/// either `reg == overwritten_reg`, or `reg` is overwritten before being read in the same BB.
pub(crate) fn is_reg_dead_after(
    lines: &[String],
    after_idx: usize,
    reg: &str,
    overwritten_reg: &str,
) -> bool {
    if reg == overwritten_reg {
        return true;
    }
    let ret_none = lines.first().is_some_and(|h| h.contains("[ret: none]"));
    let dead_on_ret = matches!(reg, "r1" | "r2" | "r3" | "r12") || (ret_none && reg == "r0");
    let is_scratch = matches!(reg, "r0" | "r1" | "r2" | "r3");
    let (mut it_rem, mut it_writes, mut it_len, mut it_full) = (0usize, 0usize, 0usize, false);
    for line in lines.iter().skip(after_idx + 1) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('@') || t.starts_with('.') {
            continue;
        }
        // Predicated instructions inside an IT block (#502): reading `reg` keeps it live; a
        // conditional write only kills it when every arm of an `ite` writes it.
        if it_rem > 0 {
            it_rem -= 1;
            let rest = t.split_once(' ').map_or("", |(_, r)| r.trim());
            let (dst, srcs) = rest.split_once(',').unwrap_or((rest, ""));
            if mentions_reg(srcs, reg) {
                return false;
            }
            if dst.trim() == reg {
                it_writes += 1;
            } else if mentions_reg(dst, reg) {
                return false;
            }
            if it_rem == 0 && it_full && it_writes == it_len {
                return true;
            }
            continue;
        }
        if let Some(mask) = t.strip_prefix("it")
            && let Some((m, _)) = mask.split_once(' ')
            && m.len() <= 3
            && m.bytes().all(|b| b == b't' || b == b'e')
        {
            it_rem = m.len() + 1;
            it_len = it_rem;
            it_writes = 0;
            // Both condition arms are covered only when the block has a `t` and an `e` slot.
            it_full = m.contains('e');
            continue;
        }
        if t.ends_with(':') {
            // `cse_frame_loads` (#723) can keep `r0..r3` live across fallthrough-only `__bb`
            // labels; keep scanning the fallthrough block instead of assuming dead (#753).
            if is_scratch && t.contains("__bb") {
                continue;
            }
            return false;
        }
        let (mn, rest) = t.split_once(' ').map_or((t, ""), |(m, r)| (m, r.trim()));
        if mn == "pop" {
            return mentions_reg(rest, reg) || (mentions_reg(rest, "pc") && dead_on_ret);
        }
        if mn == "bx" && rest.trim() == "lr" {
            return dead_on_ret;
        }
        // Taken `__bb` targets clear `cse_frame_loads`, so `r0..r3` are dead on `b __bb...` (#300).
        // Conditional `__bb` branches also fall through where `r0..r3` may stay live (#753).
        if mn == "b" {
            return is_scratch && rest.contains("__bb");
        }
        if matches!(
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
                | "bcc"
                | "bcs"
        ) {
            if is_scratch && rest.contains("__bb") {
                continue;
            }
            return false;
        }
        if matches!(
            mn,
            "bl" | "bx" | "blx" | "it" | "ite" | "itt" | "push" | "cbz" | "cbnz"
        ) {
            return false;
        }
        // Store instructions read all register operands.
        if matches!(mn, "str" | "strb" | "strh" | "cmp" | "tst") {
            if mentions_reg(rest, reg) {
                return false;
            }
            continue;
        }
        // Standard `op dst, src...`: if `src...` reads `reg`, it's live; else if `dst == reg`, dead!
        if let Some((dst, srcs)) = rest.split_once(',') {
            if mentions_reg(srcs, reg) {
                return false;
            }
            if dst.trim() == reg {
                return true;
            }
        } else if mentions_reg(rest, reg) {
            return false;
        }
    }
    false
}

fn mentions_reg(s: &str, reg: &str) -> bool {
    s.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == reg)
}

fn parse_3reg<'a>(line: &'a str, expected_mn: &str) -> Option<(&'a str, &'a str, &'a str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != expected_mn {
        return None;
    }
    let mut parts = rest.split(',').map(str::trim);
    let r0 = parts.next()?;
    let r1 = parts.next()?;
    let r2 = parts.next()?;
    if parts.next().is_some() || !is_arm_reg(r0) || !is_arm_reg(r1) || !is_arm_reg(r2) {
        return None;
    }
    Some((r0, r1, r2))
}

fn parse_shift_imm(line: &str) -> Option<(&str, &str, &str, u32)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "lsl" | "lsr" | "asr") {
        return None;
    }
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let rn = parts.next()?;
    let imm_s = parts.next()?;
    if parts.next().is_some() || !is_arm_reg(rd) || !is_arm_reg(rn) {
        return None;
    }
    let k = parse_imm_u32(imm_s)?;
    Some((mn, rd, rn, k))
}

fn parse_add_imm_gpr(line: &str) -> Option<(&str, &str, u32)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != "add" {
        return None;
    }
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let rn = parts.next()?;
    let imm_s = parts.next()?;
    if parts.next().is_some() || !is_arm_reg(rd) || !is_arm_reg(rn) || rd == "r9" || rn == "r9" {
        return None;
    }
    let k = parse_imm_u32(imm_s)?;
    Some((rd, rn, k))
}

fn parse_sat_plain(line: &str) -> Option<(&str, &str, u32, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "ssat" | "usat") {
        return None;
    }
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let imm_s = parts.next()?;
    let rn = parts.next()?;
    if parts.next().is_some() || !is_arm_reg(rd) || !is_arm_reg(rn) {
        return None;
    }
    let bits = parse_imm_u32(imm_s)?;
    Some((mn, rd, bits, rn))
}

fn parse_uxth(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != "uxth" {
        return None;
    }
    let (rd, rn) = rest.split_once(',')?;
    let rd = rd.trim();
    let rn = rn.trim();
    if is_arm_reg(rd) && is_arm_reg(rn) {
        Some((rd, rn))
    } else {
        None
    }
}

fn parse_orr_lsl16(line: &str) -> Option<(&str, &str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != "orr" {
        return None;
    }
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let rn = parts.next()?;
    let rm = parts.next()?;
    let sh = parts.next()?;
    if parts.next().is_some() || !is_arm_reg(rd) || !is_arm_reg(rn) || !is_arm_reg(rm) {
        return None;
    }
    if sh.eq_ignore_ascii_case("lsl #16") {
        Some((rd, rn, rm))
    } else {
        None
    }
}

fn parse_ldr_dst(line: &str) -> Option<&str> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb") {
        return None;
    }
    let (rt, _) = rest.split_once(',')?;
    let rt = rt.trim();
    is_arm_reg(rt).then_some(rt)
}

fn parse_movw_imm(line: &str) -> Option<(&str, u32)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != "movw" && mn != "movs" {
        return None;
    }
    let (rd, imm) = rest.split_once(',')?;
    let rd = rd.trim();
    if is_arm_reg(rd) {
        Some((rd, parse_imm_u32(imm)?))
    } else {
        None
    }
}

fn parse_and_imm_or_reg(line: &str) -> Option<(&str, &str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("and ")?;
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let rn = parts.next()?;
    let op2 = parts.next()?;
    if parts.next().is_some() || !is_arm_reg(rd) || !is_arm_reg(rn) {
        return None;
    }
    if is_arm_reg(op2) || parse_imm_u32(op2).is_some() {
        Some((rd, rn, op2))
    } else {
        None
    }
}

fn parse_ubfx(line: &str) -> Option<(&str, &str, u32, u32)> {
    let rest = line.trim().strip_prefix("ubfx ")?;
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let rn = parts.next()?;
    let lsb = parse_imm_u32(parts.next()?)?;
    let width = parse_imm_u32(parts.next()?)?;
    if parts.next().is_some() || !is_arm_reg(rd) || !is_arm_reg(rn) {
        return None;
    }
    Some((rd, rn, lsb, width))
}

fn reg_idx(r: &str) -> Option<usize> {
    match r.trim() {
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

pub(crate) fn fuse_cortex_m33_dsp(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(String::from).collect();
    // Run up to 3 passes so `movw #mask; and -> ubfx/uxth` feeds `pkhbt`, `tst`, and `uxt` elision.
    for _ in 0..3 {
        let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(&lines);
        let mut out: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        let mut changed = false;
        while i < lines.len() {
            if in_asm[i] || (i + 1 < lines.len() && in_asm[i + 1]) {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            // 1. `movw rTmp, #mask` + `and rD, rN, rTmp` (where mask = 2^w - 1, 1 <= w <= 16)
            //    -> `uxth` (w=16), `uxtb` (w=8), or `ubfx rD, rN, #0, #w` (#298, #301).
            if i + 1 < lines.len()
                && let Some((rtmp, mask)) = parse_movw_imm(&lines[i])
                && (1..=0xFFFF).contains(&mask)
                && (mask + 1).is_power_of_two()
                && let Some((rd, ra, rb)) = parse_3reg(&lines[i + 1], "and")
            {
                let rn_opt = if rb == rtmp && ra != rtmp {
                    Some(ra)
                } else if ra == rtmp && rb != rtmp {
                    Some(rb)
                } else {
                    None
                };
                if let Some(rn) = rn_opt
                    && is_reg_dead_after(&lines, i + 1, rtmp, rd)
                {
                    let w = (mask + 1).trailing_zeros();
                    if w == 16 {
                        out.push(format!("    uxth {rd}, {rn}"));
                    } else if w == 8 {
                        out.push(format!("    uxtb {rd}, {rn}"));
                    } else {
                        out.push(format!("    ubfx {rd}, {rn}, #0, #{w}"));
                    }
                    i += 2;
                    changed = true;
                    continue;
                }
            }

            // 1b. `lsr rT, rN, #lsb` + `ubfx rD, rT, #0, #w` -> `ubfx rD, rN, #lsb, #w` (#301).
            if i + 1 < lines.len()
                && let Some(("lsr", rt, rn, lsb)) = parse_shift_imm(&lines[i])
                && let Some((rd, u_rn, 0, w)) = parse_ubfx(&lines[i + 1])
                && u_rn == rt
                && lsb + w <= 32
                && is_reg_dead_after(&lines, i + 1, rt, rd)
            {
                out.push(format!("    ubfx {rd}, {rn}, #{lsb}, #{w}"));
                i += 2;
                changed = true;
                continue;
            }

            // 1c. `and rT, rN, #imm|rM` + `cmp rT, #0` -> `tst rN, #imm|rM` when `rT` is dead (#301).
            if i + 1 < lines.len()
                && let Some((rt, rn, op2)) = parse_and_imm_or_reg(&lines[i])
                && lines[i + 1].trim() == format!("cmp {rt}, #0")
                && is_reg_dead_after(&lines, i + 1, rt, "")
            {
                out.push(format!("    tst {rn}, {op2}"));
                i += 2;
                changed = true;
                continue;
            }

            // 1d. Collapse materialized bit-test bool when tested by `cmp rD, #0; beq/bne L`
            //     immediately or after independent instructions in the same BB (#301):
            //     `tst rN, op2; ite eq|ne; mov(eq|ne) rD, #1; mov(ne|eq) rD, #0; ...; cmp rD, #0; beq|bne L`
            if i + 5 < lines.len()
                && let Some(tst_rest) = lines[i].trim().strip_prefix("tst ")
                && let Some((tst_rn, tst_op2)) = tst_rest.split_once(',')
                && let Some(ite_cc) = lines[i + 1].trim().strip_prefix("ite ")
                && matches!(ite_cc, "eq" | "ne")
            {
                let tst_rn = tst_rn.trim();
                let tst_op2 = tst_op2.trim();
                let inv_cc = if ite_cc == "eq" { "ne" } else { "eq" };
                if let Some(m1) = lines[i + 2].trim().strip_prefix(&format!("mov{ite_cc} "))
                    && let Some((rd1, v1)) = m1.split_once(',')
                    && parse_imm_u32(v1) == Some(1)
                    && let Some(m0) = lines[i + 3].trim().strip_prefix(&format!("mov{inv_cc} "))
                    && let Some((rd0, v0)) = m0.split_once(',')
                    && rd1.trim() == rd0.trim()
                    && parse_imm_u32(v0) == Some(0)
                {
                    let rd = rd1.trim();
                    // Scan forward in the same BB for `cmp rd, #0; beq|bne L` without intervening
                    // writes to `tst_rn`, `tst_op2`, or reads/writes of `rd`.
                    let mut found_cmp = None;
                    let mut scan = i + 4;
                    while scan + 1 < lines.len() {
                        let st = lines[scan].trim();
                        if st == format!("cmp {rd}, #0") {
                            let bt = lines[scan + 1].trim();
                            if let Some((bmn, blbl)) = bt.split_once(' ')
                                && matches!(bmn, "beq" | "bne")
                                && is_reg_dead_after(&lines, scan + 1, rd, "")
                            {
                                found_cmp = Some((scan, bmn, blbl.trim()));
                            }
                            break;
                        }
                        if st.ends_with(':')
                            || st.starts_with("b ")
                            || st.starts_with("bl")
                            || st.starts_with("bx")
                            || st.starts_with("beq")
                            || st.starts_with("bne")
                            || st.starts_with("bge")
                            || st.starts_with("bgt")
                            || st.starts_with("ble")
                            || st.starts_with("blo")
                            || st.starts_with("bhs")
                            || st.starts_with("bhi")
                            || st.starts_with("pop")
                            || mentions_reg(st, rd)
                        {
                            break;
                        }
                        // Ensure intervening inst does not clobber `tst_rn` or `tst_op2`.
                        if let Some((imn, rest)) = st.split_once(' ')
                            && !matches!(
                                imn,
                                "cmp" | "tst" | "str" | "strb" | "strh" | "it" | "ite" | "itt"
                            )
                            && let Some((dst, _)) = rest.split_once(',')
                        {
                            let dst = dst.trim();
                            if dst == tst_rn || (is_arm_reg(tst_op2) && dst == tst_op2) {
                                break;
                            }
                        }
                        scan += 1;
                    }
                    if let Some((cmp_idx, bmn, blbl)) = found_cmp {
                        // Emit the intervening instructions first, then `tst` + folded branch!
                        for mid in &lines[i + 4..cmp_idx] {
                            out.push(mid.clone());
                        }
                        // If `ite eq` (rd = 1 iff Z==1) and `beq L` (branch if rd==0, i.e. Z==0) -> `bne L`.
                        // If `ite eq` and `bne L` (branch if rd==1, i.e. Z==1) -> `beq L`.
                        // If `ite ne` (rd = 1 iff Z==0) and `beq L` (branch if rd==0, i.e. Z==1) -> `beq L`.
                        // If `ite ne` and `bne L` (branch if rd==1, i.e. Z==0) -> `bne L`.
                        let new_bmn = match (ite_cc, bmn) {
                            ("eq", "beq") | ("ne", "bne") => "bne",
                            _ => "beq",
                        };
                        out.push(format!("    tst {tst_rn}, {tst_op2}"));
                        out.push(format!("    {new_bmn} {blbl}"));
                        i = cmp_idx + 2;
                        changed = true;
                        continue;
                    }
                }
            }

            // 2. `smulwb`/`smulwt` + `add` -> `smlawb`/`smlawt` (direct or across 1 independent `ldr`).
            if let Some((smul_mn, rt, rn, rm)) = parse_3reg(&lines[i], "smulwb")
                .map(|(d, n, m)| ("smlawb", d, n, m))
                .or_else(|| parse_3reg(&lines[i], "smulwt").map(|(d, n, m)| ("smlawt", d, n, m)))
                .or_else(|| parse_3reg(&lines[i], "smmul").map(|(d, n, m)| ("smmla", d, n, m)))
            {
                if i + 1 < lines.len()
                    && let Some((rd, a0, a1)) = parse_3reg(&lines[i + 1], "add")
                {
                    let ra_opt = if a1 == rt && a0 != rt {
                        Some(a0)
                    } else if a0 == rt && a1 != rt {
                        Some(a1)
                    } else {
                        None
                    };
                    if let Some(ra) = ra_opt
                        && is_reg_dead_after(&lines, i + 1, rt, rd)
                    {
                        out.push(format!("    {smul_mn} {rd}, {rn}, {rm}, {ra}"));
                        i += 2;
                        changed = true;
                        continue;
                    }
                }
                if i + 2 < lines.len()
                    && let Some(ldr_dst) = parse_ldr_dst(&lines[i + 1])
                    && ldr_dst != rt
                    && ldr_dst != rn
                    && ldr_dst != rm
                    && !mentions_reg(&lines[i + 1], rt)
                    && let Some((rd, a0, a1)) = parse_3reg(&lines[i + 2], "add")
                {
                    let ra_opt = if a1 == rt && a0 == ldr_dst {
                        Some(a0)
                    } else if a0 == rt && a1 == ldr_dst {
                        Some(a1)
                    } else {
                        None
                    };
                    if let Some(ra) = ra_opt
                        && is_reg_dead_after(&lines, i + 2, rt, rd)
                    {
                        out.push(lines[i + 1].clone());
                        out.push(format!("    {smul_mn} {rd}, {rn}, {rm}, {ra}"));
                        i += 3;
                        changed = true;
                        continue;
                    }
                }
            }

            // 3. `asr`/`lsl` + `ssat`/`usat` -> `ssat/usat rD, #imm, rN, asr/lsl #k`
            //    (also across an intervening dead `mov rM, rT`, #330).
            if let Some((sh_mn, rt, rn, k)) = parse_shift_imm(&lines[i])
                && ((sh_mn == "asr" && (1..=32).contains(&k))
                    || (sh_mn == "lsl" && (1..=31).contains(&k)))
            {
                if i + 1 < lines.len()
                    && let Some((sat_mn, rd, bits, sat_rn)) = parse_sat_plain(&lines[i + 1])
                    && sat_rn == rt
                    && is_reg_dead_after(&lines, i + 1, rt, rd)
                {
                    out.push(format!("    {sat_mn} {rd}, #{bits}, {rn}, {sh_mn} #{k}"));
                    i += 2;
                    changed = true;
                    continue;
                }
                if i + 2 < lines.len()
                    && let Some((rm, mov_src)) = parse_mov_rr(&lines[i + 1])
                    && mov_src == rt
                    && let Some((sat_mn, rd, bits, sat_rn)) = parse_sat_plain(&lines[i + 2])
                    && sat_rn == rm
                    && is_reg_dead_after(&lines, i + 2, rt, rd)
                    && is_reg_dead_after(&lines, i + 2, rm, rd)
                {
                    out.push(format!("    {sat_mn} {rd}, #{bits}, {rn}, {sh_mn} #{k}"));
                    i += 3;
                    changed = true;
                    continue;
                }
            }

            // 4a. `uxth rA, rN` + `orr rD, rA, rM, lsl #16` -> `pkhbt rD, rN, rM, lsl #16`.
            if i + 1 < lines.len()
                && let Some((ra, rn)) = parse_uxth(&lines[i])
                && let Some((rd, orr_rn, rm)) = parse_orr_lsl16(&lines[i + 1])
                && orr_rn == ra
                && ra != rm
                && is_reg_dead_after(&lines, i + 1, ra, rd)
            {
                out.push(format!("    pkhbt {rd}, {rn}, {rm}, lsl #16"));
                i += 2;
                changed = true;
                continue;
            }

            // 4b. `uxth rA, rN` + `lsl rB, rM, #16` + `orr rD, rA, rB` (or `rB, rA`)
            //     -> `pkhbt rD, rN, rM, lsl #16`.
            if i + 2 < lines.len()
                && let Some((ra, rn)) = parse_uxth(&lines[i])
                && let Some(("lsl", rb, rm, 16)) = parse_shift_imm(&lines[i + 1])
                && ra != rm
                && rb != rn
                && ra != rb
                && let Some((rd, o0, o1)) = parse_3reg(&lines[i + 2], "orr")
                && ((o0 == ra && o1 == rb) || (o0 == rb && o1 == ra))
                && is_reg_dead_after(&lines, i + 2, ra, rd)
                && is_reg_dead_after(&lines, i + 2, rb, rd)
            {
                out.push(format!("    pkhbt {rd}, {rn}, {rm}, lsl #16"));
                i += 3;
                changed = true;
                continue;
            }

            // 5. `lsl`/`lsr`/`asr rT, rM, #k` + `sub rD, rT, rN` -> `rsb rD, rN, rM, lsl/lsr/asr #k`.
            if i + 1 < lines.len()
                && let Some((sh_mn, rt, rm, k)) = parse_shift_imm(&lines[i])
                && (1..=31).contains(&k)
                && let Some((rd, sub_lhs, rn)) = parse_3reg(&lines[i + 1], "sub")
                && sub_lhs == rt
                && rt != rn
                && is_reg_dead_after(&lines, i + 1, rt, rd)
            {
                out.push(format!("    rsb {rd}, {rn}, {rm}, {sh_mn} #{k}"));
                i += 2;
                changed = true;
                continue;
            }

            // 6. `add rP, rBase, #k` + span of `[rP, #0]` scalar loads/stores where `rP` is
            //    dead afterward -> fold `#k` into `[rBase, #k]` (#329).
            if let Some((rp, rbase, k)) = parse_add_imm_gpr(&lines[i])
                && (1..=4095).contains(&k)
            {
                let target_mem = format!("[{rp}, #0]");
                let repl_mem = format!("[{rbase}, #{k}]");
                let mut last_use: Option<(usize, bool)> = None;
                let mut aborted = false;
                let max_j = (i + 5).min(lines.len());
                for (j, lj) in lines.iter().enumerate().take(max_j).skip(i + 1) {
                    let tj = lj.trim();
                    if tj.is_empty()
                        || tj.ends_with(':')
                        || tj.starts_with("//")
                        || tj.starts_with('@')
                        || tj.starts_with('.')
                    {
                        break;
                    }
                    let (mn, rest) = match tj.split_once(' ') {
                        Some((m, r)) => (m, r.trim()),
                        None => (tj, ""),
                    };
                    if matches!(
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
                            | "cbz"
                            | "cbnz"
                            | "pop"
                            | "bx"
                            | "it"
                            | "ite"
                            | "itt"
                    ) {
                        break;
                    }
                    if matches!(
                        mn,
                        "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh" | "str" | "strb" | "strh"
                    ) && let Some((op0, addr)) = rest.split_once(',')
                        && addr.trim() == target_mem
                    {
                        let op0 = op0.trim();
                        let is_load = mn.starts_with("ldr");
                        if !is_load && op0 == rp {
                            aborted = true;
                            break;
                        }
                        let overwrites_rp = is_load && op0 == rp;
                        last_use = Some((j, overwrites_rp));
                        if overwrites_rp || (is_load && op0 == rbase) {
                            break;
                        }
                        continue;
                    }
                    if mentions_reg(lj, rp) {
                        aborted = true;
                        break;
                    }
                    // Stop if `rbase` is written by this instruction (destination is first operand
                    // for non-store, non-cmp instructions).
                    if !matches!(mn, "str" | "strb" | "strh" | "cmp" | "cmn" | "tst" | "teq")
                        && let Some((op0, _)) = rest.split_once(',')
                        && op0.trim() == rbase
                    {
                        break;
                    }
                }
                if !aborted
                    && let Some((lu, overwrites_rp)) = last_use
                    && (overwrites_rp || is_reg_dead_after(&lines, lu, rp, ""))
                {
                    for lj in &lines[i + 1..=lu] {
                        if lj.contains(&target_mem) {
                            out.push(lj.replace(&target_mem, &repl_mem));
                        } else {
                            out.push(lj.clone());
                        }
                    }
                    i = lu + 1;
                    changed = true;
                    continue;
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
        lines = out;
        if !changed {
            break;
        }
    }
    let lines = strip_redundant_uxt_by_bits(lines);
    let mut lines = elide_ping_pong_and_dead_movs(lines);
    // Second pass of DSP fusion after dead-mov elision (#335, #336): catches `smulwb+add` ->
    // `smlawb` and `asr/lsl+ssat` -> `ssat ..., asr/lsl #k` that were separated by dead `mov`s.
    {
        let mut out: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        let mut changed2 = false;
        while i < lines.len() {
            if let Some((smul_mn, rt, rn, rm)) = parse_3reg(&lines[i], "smulwb")
                .map(|(d, n, m)| ("smlawb", d, n, m))
                .or_else(|| parse_3reg(&lines[i], "smulwt").map(|(d, n, m)| ("smlawt", d, n, m)))
                .or_else(|| parse_3reg(&lines[i], "smmul").map(|(d, n, m)| ("smmla", d, n, m)))
                && i + 1 < lines.len()
                && let Some((rd, a0, a1)) = parse_3reg(&lines[i + 1], "add")
            {
                let ra_opt = if a1 == rt && a0 != rt {
                    Some(a0)
                } else if a0 == rt && a1 != rt {
                    Some(a1)
                } else {
                    None
                };
                if let Some(ra) = ra_opt
                    && is_reg_dead_after(&lines, i + 1, rt, rd)
                {
                    out.push(format!("    {smul_mn} {rd}, {rn}, {rm}, {ra}"));
                    i += 2;
                    changed2 = true;
                    continue;
                }
            }
            if i + 1 < lines.len()
                && let Some((sh_mn, rt, rn, k)) = parse_shift_imm(&lines[i])
                && ((sh_mn == "asr" && (1..=32).contains(&k))
                    || (sh_mn == "lsl" && (1..=31).contains(&k)))
                && let Some((sat_mn, rd, bits, sat_rn)) = parse_sat_plain(&lines[i + 1])
                && sat_rn == rt
                && is_reg_dead_after(&lines, i + 1, rt, rd)
            {
                out.push(format!("    {sat_mn} {rd}, #{bits}, {rn}, {sh_mn} #{k}"));
                i += 2;
                changed2 = true;
                continue;
            }
            out.push(lines[i].clone());
            i += 1;
        }
        if changed2 {
            lines = elide_ping_pong_and_dead_movs(out);
        }
    }
    let mut s = lines.join("\n");
    if asm.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// Range-aware per-BB `uxtb`/`uxth` elision (#301): tracks an upper bound on active low bits
/// (`max_bits[0..13]`) across `ldrb`/`ldrh`/`ubfx`/`and`/`lsr`/`add #small`/`mov`, replacing
/// redundant `uxth`/`uxtb` with `mov` (or dropping self-`uxth`/`uxtb`) and folding dead
/// `mov rTmp, rSrc; <use rTmp>` chains.
fn strip_redundant_uxt_by_bits(lines: Vec<String>) -> Vec<String> {
    let mut max_bits = [32u8; 13];
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut in_asm = false;
    for line in lines {
        if crate::codegen::inline_asm::step_inline_asm_state(&line, &mut in_asm) {
            max_bits = [32u8; 13];
            out.push(line);
            continue;
        }
        let t = line.trim();
        if t.is_empty() || t.starts_with('@') || t.starts_with('.') || t.starts_with("//") {
            out.push(line);
            continue;
        }
        if t.ends_with(':') {
            max_bits = [32u8; 13];
            out.push(line);
            continue;
        }
        let (mn, rest) = match t.split_once(' ') {
            Some((m, r)) => (m, r.trim()),
            None => (t, ""),
        };
        if matches!(
            mn,
            "bl" | "blx"
                | "it"
                | "ite"
                | "itt"
                | "pop"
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
        ) {
            if matches!(mn, "bl" | "blx" | "it" | "ite" | "itt" | "pop") {
                max_bits = [32u8; 13];
            }
            out.push(line);
            continue;
        }

        // Check redundant `uxth rD, rS` (when max_bits[rS] <= 16) or `uxtb rD, rS` (<= 8).
        if (mn == "uxth" || mn == "uxtb")
            && let Some((rd_s, rs_s)) = rest.split_once(',')
            && let (Some(rd), Some(rs)) = (reg_idx(rd_s), reg_idx(rs_s))
        {
            let lim = if mn == "uxth" { 16 } else { 8 };
            if max_bits[rs] <= lim {
                max_bits[rd] = max_bits[rs];
                if rd != rs {
                    out.push(format!("    mov {}, {}", rd_s.trim(), rs_s.trim()));
                }
                continue;
            }
            max_bits[rd] = lim;
            out.push(line);
            continue;
        }

        // Track `max_bits` updates for known width-producing instructions.
        if mn == "mov"
            && let Some((rd_s, rs_s)) = rest.split_once(',')
            && let (Some(rd), Some(rs)) = (reg_idx(rd_s), reg_idx(rs_s))
        {
            if rd == rs {
                continue;
            }
            max_bits[rd] = max_bits[rs];
            out.push(line);
            continue;
        }
        if (mn == "movs" || mn == "movw")
            && let Some((rd_s, imm_s)) = rest.split_once(',')
            && let Some(rd) = reg_idx(rd_s)
        {
            if let Some(v) = parse_imm_u32(imm_s) {
                max_bits[rd] = if v == 0 {
                    1
                } else {
                    (32 - v.leading_zeros()) as u8
                };
            } else {
                max_bits[rd] = 16;
            }
            out.push(line);
            continue;
        }
        if (mn == "ldrb" || mn == "ldrh")
            && let Some((rd_s, _)) = rest.split_once(',')
            && let Some(rd) = reg_idx(rd_s)
        {
            max_bits[rd] = if mn == "ldrb" { 8 } else { 16 };
            out.push(line);
            continue;
        }
        if let Some((rd_s, _, _, w)) = parse_ubfx(&line)
            && let Some(rd) = reg_idx(rd_s)
        {
            max_bits[rd] = w as u8;
            out.push(line);
            continue;
        }
        if let Some(("lsr", rd_s, rn_s, k)) = parse_shift_imm(&line)
            && let (Some(rd), Some(rn)) = (reg_idx(rd_s), reg_idx(rn_s))
        {
            max_bits[rd] = max_bits[rn].saturating_sub(k as u8).max(1);
            out.push(line);
            continue;
        }
        if let Some((rd_s, rn_s, op2)) = parse_and_imm_or_reg(&line)
            && let (Some(rd), Some(rn)) = (reg_idx(rd_s), reg_idx(rn_s))
        {
            if let Some(imm) = parse_imm_u32(op2) {
                let ib = if imm == 0 {
                    1
                } else {
                    (32 - imm.leading_zeros()) as u8
                };
                max_bits[rd] = max_bits[rn].min(ib);
            } else if let Some(rm) = reg_idx(op2) {
                max_bits[rd] = max_bits[rn].min(max_bits[rm]);
            } else {
                max_bits[rd] = 32;
            }
            out.push(line);
            continue;
        }
        if mn == "add"
            && let Some((rd_s, rest2)) = rest.split_once(',')
            && let Some((rn_s, imm_s)) = rest2.split_once(',')
            && let (Some(rd), Some(rn), Some(imm)) =
                (reg_idx(rd_s), reg_idx(rn_s), parse_imm_u32(imm_s))
        {
            if max_bits[rn] <= 7 && imm <= 127 {
                let max_val = ((1u32 << max_bits[rn]) - 1).saturating_add(imm);
                max_bits[rd] = (32 - max_val.leading_zeros()).max(1) as u8;
            } else {
                max_bits[rd] = 32;
            }
            out.push(line);
            continue;
        }

        // Default: conservatively mark destination register as 32-bit unknown.
        if !matches!(mn, "str" | "strb" | "strh" | "cmp" | "tst")
            && let Some((dst_s, _)) = rest.split_once(',')
            && let Some(rd) = reg_idx(dst_s)
        {
            max_bits[rd] = 32;
        }
        out.push(line);
    }
    out
}

fn parse_mov_rr(line: &str) -> Option<(&str, &str)> {
    let rest = line.trim().strip_prefix("mov ")?;
    let (rd, rs) = rest.split_once(',')?;
    let rd = rd.trim();
    let rs = rs.trim();
    if is_arm_reg(rd) && is_arm_reg(rs) {
        Some((rd, rs))
    } else {
        None
    }
}

/// Cleans up back-to-back identity/ping-pong `mov` chains left after `uxth`/`uxtb` elision
/// (`mov r0, r3; mov r3, r0; mov r0, r3` -> `mov r0, r3` or eliminated) and forwards a dead
/// `mov rA, rB` directly into the immediately following instruction's source operand (#302).
fn elide_ping_pong_and_dead_movs(mut lines: Vec<String>) -> Vec<String> {
    for _ in 0..4 {
        let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(&lines);
        let mut out: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        let mut changed = false;
        while i < lines.len() {
            if in_asm[i] {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            if let Some((ra, rb)) = parse_mov_rr(&lines[i]) {
                if ra == rb {
                    i += 1;
                    changed = true;
                    continue;
                }
                // Ping-pong: `mov rA, rB; mov rB, rA`
                if i + 1 < lines.len()
                    && let Some((rc, rd)) = parse_mov_rr(&lines[i + 1])
                    && rc == rb
                    && rd == ra
                {
                    if is_reg_dead_after(&lines, i + 1, ra, "") {
                        // Both cancel out completely!
                        i += 2;
                    } else {
                        out.push(lines[i].clone());
                        i += 2;
                    }
                    changed = true;
                    continue;
                }
                // Forward dead `mov rA, rB` into a following instruction's source operand(s),
                // including `smull`/`smlal`/`umull`/`umlal` across up to 2 independent
                // intervening instructions (#302, #345):
                // e.g. `mov r1, r4; mov r2, r7; smull r12, r0, r0, r1; smlal r12, r0, r2, r3`
                //   -> `smull r12, r0, r0, r4; smlal r12, r0, r7, r3`.
                let mut forwarded = false;
                let max_k = (i + 4).min(lines.len());
                for k in (i + 1)..max_k {
                    if in_asm[k] {
                        break;
                    }
                    let tk = lines[k].trim();
                    if tk.is_empty() || tk.ends_with(':') || tk.starts_with('.') {
                        break;
                    }
                    let Some((mn, rest)) = tk.split_once(' ') else {
                        break;
                    };
                    if matches!(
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
                            | "cbz"
                            | "cbnz"
                            | "it"
                            | "ite"
                            | "itt"
                            | "pop"
                            | "push"
                            | "bx"
                    ) {
                        break;
                    }
                    // 4-operand long multiplies: `RdLo, RdHi, Rn, Rm` (only `Rn, Rm` are pure inputs).
                    if matches!(mn, "smull" | "smlal" | "umull" | "umlal") {
                        let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
                        if ops.len() == 4 {
                            let (rdlo, rdhi, rn, rm) = (ops[0], ops[1], ops[2], ops[3]);
                            if rdlo != ra
                                && rdhi != ra
                                && (rn == ra || rm == ra)
                                && is_reg_dead_after(&lines, k, ra, "")
                            {
                                let new_rn = if rn == ra { rb } else { rn };
                                let new_rm = if rm == ra { rb } else { rm };
                                for mid in &lines[i + 1..k] {
                                    out.push(mid.clone());
                                }
                                out.push(format!("    {mn} {rdlo}, {rdhi}, {new_rn}, {new_rm}"));
                                i = k + 1;
                                changed = true;
                                forwarded = true;
                                break;
                            }
                        }
                    } else if k == i + 1
                        && matches!(
                            mn,
                            "add"
                                | "sub"
                                | "rsb"
                                | "and"
                                | "orr"
                                | "eor"
                                | "lsl"
                                | "lsr"
                                | "asr"
                                | "ubfx"
                                | "sbfx"
                                | "uxth"
                                | "uxtb"
                                | "sxth"
                                | "sxtb"
                                | "ldr"
                                | "ldrh"
                                | "ldrb"
                                | "ldrsh"
                                | "ldrsb"
                                | "mul"
                                | "mla"
                                | "mls"
                                | "smulwb"
                                | "smulwt"
                                | "smmul"
                                | "smlawb"
                                | "smlawt"
                                | "smmla"
                        )
                        && let Some((dst_s, srcs)) = rest.split_once(',')
                    {
                        let dst_t = dst_s.trim();
                        if mentions_reg(srcs, ra) && is_reg_dead_after(&lines, k, ra, dst_t) {
                            let new_srcs = replace_reg_token(srcs, ra, rb);
                            out.push(format!("    {mn} {dst_t},{new_srcs}"));
                            i = k + 1;
                            changed = true;
                            forwarded = true;
                            break;
                        }
                    }
                    // Cannot look past an instruction that reads/writes `ra` or writes `rb`.
                    if mentions_reg(rest, ra) {
                        break;
                    }
                    if !matches!(mn, "str" | "strb" | "strh" | "cmp" | "tst") {
                        if matches!(mn, "smull" | "smlal" | "umull" | "umlal") {
                            let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
                            if ops.len() == 4 && (ops[0] == rb || ops[1] == rb) {
                                break;
                            }
                        } else if let Some((dst_s, _)) = rest.split_once(',')
                            && dst_s.trim() == rb
                        {
                            break;
                        }
                    }
                }
                if forwarded {
                    continue;
                }
            } else if i + 1 < lines.len()
                && let Some((rd, rt)) = parse_mov_rr(&lines[i + 1])
                && rd != rt
                && rd != "r9"
                && let Some((mn, rest)) = lines[i].trim().split_once(' ')
                && (matches!(
                    mn,
                    "uxth"
                        | "uxtb"
                        | "sxth"
                        | "sxtb"
                        | "ubfx"
                        | "sbfx"
                        | "lsr"
                        | "lsl"
                        | "asr"
                        | "add"
                        | "sub"
                        | "rsb"
                        | "and"
                        | "orr"
                        | "eor"
                        | "ssat"
                        | "usat"
                        | "smulwb"
                        | "smulwt"
                        | "smmul"
                        | "smlawb"
                        | "smlawt"
                        | "smmla"
                        | "pkhbt"
                        | "pkhtb"
                ) || matches!(mn, "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb"))
                && let Some((op_dst, srcs)) = rest.split_once(',')
                && op_dst.trim() == rt
                && (!mn.starts_with("ldr") || (!srcs.contains('!') && !srcs.contains("],")))
                && is_reg_dead_after(&lines, i + 1, rt, rd)
            {
                // Retarget destination of `<op> rT, ...; mov rD, rT` directly to `rD` (#338).
                out.push(format!("    {mn} {rd},{srcs}"));
                i += 2;
                changed = true;
                continue;
            }
            out.push(lines[i].clone());
            i += 1;
        }
        lines = out;
        if !changed {
            break;
        }
    }
    lines
}

fn replace_reg_token(s: &str, from: &str, to: &str) -> String {
    let mut res = String::with_capacity(s.len());
    let mut tok = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            tok.push(ch);
        } else {
            if !tok.is_empty() {
                if tok == from {
                    res.push_str(to);
                } else {
                    res.push_str(&tok);
                }
                tok.clear();
            }
            res.push(ch);
        }
    }
    if !tok.is_empty() {
        if tok == from {
            res.push_str(to);
        } else {
            res.push_str(&tok);
        }
    }
    res
}

/// Merges single-predecessor basic blocks reached exclusively via an unconditional `b L`
/// (such as `ssat r5, #31, r5; b __bb9` after out-of-order clamp collapse, #299).
pub(crate) fn merge_single_pred_blocks(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(String::from).collect();
    for _ in 0..8 {
        let n = lines.len();
        let mut ref_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut label_pos: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();

        for (i, line) in lines.iter().enumerate() {
            let t = line.trim();
            if let Some(lbl) = t.strip_suffix(':')
                && !lbl.is_empty()
                && !lbl.contains(' ')
            {
                label_pos.insert(lbl.to_string(), i);
                continue;
            }
            if let Some((mn, rest)) = t.split_once(' ') {
                let tgt = rest.trim();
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
                ) {
                    *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
                } else if matches!(mn, "cbz" | "cbnz")
                    && let Some((_, lbl)) = rest.split_once(',')
                {
                    *ref_counts.entry(lbl.trim().to_string()).or_insert(0) += 1;
                }
            }
        }

        let is_uncond_term = |s: &str| {
            let t = s.trim();
            t.starts_with("b ")
                || t == "bx lr"
                || t == "pop {pc}"
                || (t.starts_with("pop {") && t.ends_with(", pc}"))
        };

        // Find the first `b L` where `L` is an internal `__bb` label with ref_count == 1
        // and no fallthrough into `L:` (preceded by an unconditional terminator).
        let mut splice: Option<(usize, usize, usize)> = None;
        for (i, line) in lines.iter().enumerate() {
            let t = line.trim();
            let Some(tgt) = t.strip_prefix("b ").map(str::trim) else {
                continue;
            };
            if !tgt.contains("__bb") {
                continue;
            }
            if ref_counts.get(tgt).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(&lpos) = label_pos.get(tgt) else {
                continue;
            };
            if lpos == i + 1 {
                // Already adjacent; will be dropped by fallthrough cleanup.
                continue;
            }
            // Verify no fallthrough into `lpos`: previous non-empty/comment line must be an uncond term.
            let mut prev = lpos;
            let mut no_fallthrough = false;
            while prev > 0 {
                prev -= 1;
                let pt = lines[prev].trim();
                if pt.is_empty() || pt.starts_with('@') {
                    continue;
                }
                no_fallthrough = is_uncond_term(pt);
                break;
            }
            if !no_fallthrough {
                continue;
            }
            // Find end of `L:`'s basic block (up to next label / directive / fn comment),
            // and require `L:`'s block to end with an unconditional terminator so moving it
            // does not break fallthrough of the block following `L:`.
            let mut end = lpos + 1;
            let mut last_inst = "";
            while end < n {
                let et = lines[end].trim();
                if et.ends_with(':') || et.starts_with("// fn ") || et.starts_with(".align") {
                    break;
                }
                if !et.is_empty() && !et.starts_with('@') {
                    last_inst = et;
                }
                end += 1;
            }
            if !is_uncond_term(last_inst) || (i >= lpos && i < end) {
                continue;
            }
            splice = Some((i, lpos, end));
            break;
        }

        let Some((br_idx, blk_start, blk_end)) = splice else {
            break;
        };
        let body: Vec<String> = lines[blk_start + 1..blk_end].to_vec();
        let mut next = Vec::with_capacity(lines.len());
        for (idx, line) in lines.into_iter().enumerate() {
            if idx >= blk_start && idx < blk_end {
                continue;
            }
            if idx == br_idx {
                next.extend(body.iter().cloned());
                continue;
            }
            next.push(line);
        }
        lines = next;
    }

    let mut s = lines.join("\n");
    if asm.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// Rotates constant-trip count-up loops whose counter `rX` is unused in the loop body
/// (`movs rX, #0; L_hdr: cmp rX, #N; bhs/bge L_exit; L_body: ...; add rX, rX, #1; b L_hdr; L_exit:`)
/// into bottom-tested countdown loops (`movs rX, #N; L_body: ...; subs rX, rX, #1; bne L_body; L_exit:`) (#299).
pub(crate) fn rotate_countup_loops_arm(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(String::from).collect();
    let n = lines.len();
    let mut ref_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for line in &lines {
        let t = line.trim();
        if let Some((mn, rest)) = t.split_once(' ')
            && matches!(
                mn,
                "b" | "beq" | "bne" | "blt" | "bge" | "ble" | "bgt" | "blo" | "bhs" | "bls" | "bhi"
            )
        {
            *ref_counts.entry(rest.trim().to_string()).or_insert(0) += 1;
        }
    }

    fn parse_mov_zero(s: &str) -> Option<&str> {
        let t = s.trim();
        let rest = t
            .strip_prefix("movs ")
            .or_else(|| t.strip_prefix("movw "))?;
        let (rd, imm) = rest.split_once(',')?;
        let rd = rd.trim();
        if is_arm_reg(rd) && parse_imm_u32(imm) == Some(0) {
            Some(rd)
        } else {
            None
        }
    }
    fn parse_cmp_imm(s: &str) -> Option<(&str, u32)> {
        let rest = s.trim().strip_prefix("cmp ")?;
        let (rn, imm) = rest.split_once(',')?;
        let rn = rn.trim();
        if is_arm_reg(rn) {
            Some((rn, parse_imm_u32(imm)?))
        } else {
            None
        }
    }
    fn parse_add1(s: &str) -> Option<(&str, &str)> {
        let rest = s.trim().strip_prefix("add ")?;
        let mut p = rest.split(',').map(str::trim);
        let rd = p.next()?;
        let rn = p.next()?;
        let imm = p.next()?;
        if p.next().is_none() && is_arm_reg(rd) && is_arm_reg(rn) && parse_imm_u32(imm) == Some(1) {
            Some((rd, rn))
        } else {
            None
        }
    }

    let mut out: Vec<String> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        // Match `L_hdr: [0..=4 leading phi movs not touching rX] cmp rX, #N; bhs/bge L_exit; L_body: ...`
        // where `movs/movw rX, #0` appears in the immediately preceding preheader block (#299, #300).
        if let Some(hdr_lbl) = lines[i].trim().strip_suffix(':')
            && ref_counts.get(hdr_lbl).copied().unwrap_or(0) == 1
        {
            // Skip up to 4 leading `mov` phi copies at the top of `L_hdr:`.
            let mut cmp_i = i + 1;
            while cmp_i < n && cmp_i < i + 5 && lines[cmp_i].trim().starts_with("mov ") {
                cmp_i += 1;
            }
            if cmp_i + 2 < n
                && let Some((rx, trip)) = parse_cmp_imm(&lines[cmp_i])
                && (1..=65535).contains(&trip)
                && let Some((br_mn, exit_lbl)) = lines[cmp_i + 1].trim().split_once(' ')
                && matches!(br_mn, "bhs" | "bge")
                && let Some(body_lbl) = lines[cmp_i + 2].trim().strip_suffix(':')
                && !lines[i + 1..cmp_i].iter().any(|l| mentions_reg(l, rx))
            {
                let exit_lbl = exit_lbl.trim();
                // Look back in `out` (current preheader BB) for `movs/movw rx, #0`.
                let mut init_out_idx = None;
                let mut bscan = out.len();
                while bscan > 0 && out.len() - bscan <= 8 {
                    bscan -= 1;
                    let ot = out[bscan].trim();
                    if ot.ends_with(':') || ot.starts_with('b') || ot.starts_with("pop") {
                        break;
                    }
                    if parse_mov_zero(ot) == Some(rx) {
                        init_out_idx = Some(bscan);
                        break;
                    }
                    if mentions_reg(ot, rx) {
                        break;
                    }
                }
                if let Some(init_idx) = init_out_idx {
                    let body_start = cmp_i + 3;
                    let mut back_idx = None;
                    let mut scan = body_start;
                    while scan < n {
                        let st = lines[scan].trim();
                        if st == format!("b {hdr_lbl}") {
                            if scan + 1 < n
                                && lines[scan + 1].trim().strip_suffix(':') == Some(exit_lbl)
                            {
                                back_idx = Some(scan);
                            }
                            break;
                        }
                        if st.strip_suffix(':') == Some(exit_lbl) {
                            break;
                        }
                        scan += 1;
                    }
                    if let Some(b_idx) = back_idx {
                        let mut k = b_idx;
                        while k > body_start && lines[k - 1].trim().starts_with("mov ") {
                            k -= 1;
                        }
                        if k > body_start
                            && let Some((add_d, add_n)) = parse_add1(&lines[k - 1])
                            && add_n == rx
                        {
                            let body_uses_rx =
                                lines[body_start..k - 1].iter().any(|l| mentions_reg(l, rx));
                            let mut saw_rx_copy = add_d == rx;
                            let mut other_movs: Vec<String> = Vec::new();
                            let mut ok = !body_uses_rx;
                            if ok {
                                for ml in &lines[k..b_idx] {
                                    if let Some(rest) = ml.trim().strip_prefix("mov ")
                                        && let Some((md, ms)) = rest.split_once(',')
                                    {
                                        let md = md.trim();
                                        let ms = ms.trim();
                                        if md == rx && ms == add_d && !saw_rx_copy {
                                            saw_rx_copy = true;
                                            continue;
                                        }
                                        if md == rx
                                            || ms == rx
                                            || (add_d != rx && (md == add_d || ms == add_d))
                                        {
                                            ok = false;
                                            break;
                                        }
                                        other_movs.push(ml.clone());
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok && saw_rx_copy && is_reg_dead_after(&lines, b_idx + 1, rx, "") {
                                out[init_idx] = if trip <= 255
                                    && matches!(
                                        rx,
                                        "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7"
                                    ) {
                                    format!("    movs {rx}, #{trip}")
                                } else {
                                    format!("    movw {rx}, #{trip}")
                                };
                                out.push(lines[cmp_i + 2].clone()); // body_lbl:
                                for l in &lines[i + 1..cmp_i] {
                                    out.push(l.clone());
                                }
                                for l in &lines[body_start..k - 1] {
                                    out.push(l.clone());
                                }
                                for ml in other_movs {
                                    out.push(ml);
                                }
                                out.push(format!("    subs {rx}, {rx}, #1"));
                                out.push(format!("    bne {body_lbl}"));
                                i = b_idx + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push(lines[i].clone());
        i += 1;
    }

    let mut s = out.join("\n");
    if asm.ends_with('\n') {
        s.push('\n');
    }
    s
}

pub(crate) fn parse_frame_r9_mem(line: &str) -> Option<(&str, &str, &str, u32)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(
        mn,
        "str" | "strb" | "strh" | "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh"
    ) {
        return None;
    }
    let (reg, addr) = rest.split_once(',')?;
    let reg = reg.trim();
    let addr = addr.trim();
    let inner = addr.strip_prefix("[r9")?.strip_suffix(']')?;
    let off = if inner.is_empty() {
        0
    } else {
        inner
            .trim()
            .strip_prefix(',')?
            .trim()
            .strip_prefix('#')?
            .parse::<u32>()
            .ok()?
    };
    Some((mn, reg, addr, off))
}

fn arm_reg_name_by_idx(idx: usize) -> &'static str {
    const NAMES: [&str; 13] = [
        "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12",
    ];
    NAMES[idx]
}

/// Same-BB `[r9, #off]` frame-load CSE (#305).
///
/// Tracks which general-purpose registers currently hold the value of each `[r9, #off]`
/// Uchiguri frame slot within a basic block. When a subsequent `ldr* rD, [r9, #off]`
/// reloads a slot already live in `rD`, the load is elided; when live in another register
/// `rK`, it is replaced with a 1-cycle `mov rD, rK`.
pub(crate) fn cse_frame_loads(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out = String::with_capacity(asm.len());
    let mut start = 0usize;
    let n = lines.len();

    let flush_chunk = |chunk: &[&str], out: &mut String| {
        let has_r9_escape = chunk.iter().any(|&l| {
            let t = l.trim();
            !t.starts_with("//")
                && !t.starts_with('@')
                && t.contains("r9")
                && parse_frame_r9_mem(l).is_none()
                && !t.starts_with("movw r9,")
                && !t.starts_with("movt r9,")
        });

        let referenced_labels = crate::peephole_post::collect_referenced_bb_labels(chunk);
        let mut cache: [Option<(&str, &str, u32)>; 13] = [None; 13];
        let mut it_skip = 0usize;
        let mut prev_was_uncond_term = true;

        for &line in chunk {
            let t = line.trim();
            if t.is_empty() || t.starts_with('@') || t.starts_with(';') || t.starts_with("//") {
                out.push_str(line);
                out.push('\n');
                continue;
            }
            if t.ends_with(':') || t.starts_with('.') {
                let fallthrough_only = t.strip_suffix(':').is_some_and(|lbl| {
                    lbl.contains("__bb")
                        && !prev_was_uncond_term
                        && !referenced_labels.contains(lbl)
                });
                if !fallthrough_only {
                    cache = [None; 13];
                }
                it_skip = 0;
                out.push_str(line);
                out.push('\n');
                continue;
            }
            prev_was_uncond_term = crate::peephole_post::is_arm_uncond_term(t);
            if it_skip > 0 {
                it_skip -= 1;
                // Only invalidate the destination register of conditional ALU/mov ops inside IT
                // blocks so untouched cached `[r9, #off]` regs survive (#715).
                let cond_dest = t.split_once(' ').and_then(|(mn, rest)| {
                    if mn.starts_with("str") || mn.starts_with('b') || mn.starts_with("cb") {
                        None
                    } else if let Some((rd, _)) = rest.split_once(',') {
                        reg_idx(rd.trim())
                    } else {
                        None
                    }
                });
                if let Some(rd_idx) = cond_dest {
                    cache[rd_idx] = None;
                } else {
                    cache = [None; 13];
                }
                out.push_str(line);
                out.push('\n');
                continue;
            }
            if let Some(mn) = t.split_whitespace().next()
                && mn.starts_with("it")
                && mn.len() <= 4
                && mn[1..].bytes().all(|b| b == b't' || b == b'e')
            {
                it_skip = mn.len() - 1;
                out.push_str(line);
                out.push('\n');
                continue;
            }

            if let Some((mn, reg, addr, off)) = parse_frame_r9_mem(line) {
                if matches!(mn, "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh") {
                    if let Some(rd_idx) = reg_idx(reg) {
                        if cache[rd_idx] == Some((mn, addr, off)) {
                            // Redundant reload into same register: elide completely!
                            continue;
                        }
                        if let Some(rk_idx) = cache.iter().position(|&c| c == Some((mn, addr, off)))
                        {
                            let rk = arm_reg_name_by_idx(rk_idx);
                            let _ = std::fmt::Write::write_fmt(
                                out,
                                format_args!("    mov {reg}, {rk}\n"),
                            );
                            cache[rd_idx] = Some((mn, addr, off));
                            continue;
                        }
                        cache[rd_idx] = Some((mn, addr, off));
                    }
                    out.push_str(line);
                    out.push('\n');
                    continue;
                } else {
                    // Direct store to `[r9, #off]` only aliases overlapping offsets `[off-3..off+3]`,
                    // even when `r9` escapes elsewhere (#715).
                    for entry in &mut cache {
                        if let Some((_, _, coff)) = *entry
                            && coff.abs_diff(off) < 4
                        {
                            *entry = None;
                        }
                    }
                    if mn == "str"
                        && let Some(rs_idx) = reg_idx(reg)
                    {
                        cache[rs_idx] = Some(("ldr", addr, off));
                    }
                    out.push_str(line);
                    out.push('\n');
                    continue;
                }
            }

            let Some((mn, rest)) = t.split_once(' ') else {
                cache = [None; 13];
                out.push_str(line);
                out.push('\n');
                continue;
            };
            match mn {
                "cmp" | "cmn" | "tst" | "teq" | "beq" | "bne" | "blt" | "bge" | "bgt" | "ble"
                | "blo" | "bhs" | "bhi" | "bls" | "bmi" | "bpl" | "bcc" | "bcs" | "cbz"
                | "cbnz" => {}
                "str" | "strb" | "strh" => {
                    if has_r9_escape {
                        cache = [None; 13];
                    }
                    // Post-increment store `str rX, [rBase], #imm` also updates rBase.
                    if let Some((_, addr_part)) = rest.split_once(',')
                        && let Some(br) = addr_part
                            .trim()
                            .strip_prefix('[')
                            .and_then(|s| s.split(']').next())
                        && addr_part.contains("],")
                        && let Some(bi) = reg_idx(br.trim())
                    {
                        cache[bi] = None;
                    }
                }
                "smull" | "umull" | "smlal" | "umlal" => {
                    let mut parts = rest.split(',');
                    if let Some(r0) = parts.next().and_then(|s| reg_idx(s.trim())) {
                        cache[r0] = None;
                    }
                    if let Some(r1) = parts.next().and_then(|s| reg_idx(s.trim())) {
                        cache[r1] = None;
                    }
                }
                "mov" | "movs" | "movw" | "movt" | "mvn" | "add" | "adds" | "sub" | "subs"
                | "rsb" | "rsbs" | "and" | "ands" | "orr" | "orrs" | "eor" | "eors" | "lsl"
                | "lsr" | "asr" | "mul" | "mla" | "mls" | "sdiv" | "udiv" | "smulwb" | "smulwt"
                | "smlawb" | "smlawt" | "smmul" | "smmla" | "pkhbt" | "pkhtb" | "ssat" | "usat"
                | "ubfx" | "sbfx" | "uxtb" | "uxth" | "sxtb" | "sxth" | "rev" | "rev16"
                | "rbit" | "clz" | "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh" => {
                    if let Some((rd, rhs)) = rest.split_once(',')
                        && let Some(rd_idx) = reg_idx(rd.trim())
                    {
                        if mn == "mov"
                            && let Some(rs_idx) = reg_idx(rhs.trim())
                        {
                            cache[rd_idx] = cache[rs_idx];
                        } else {
                            cache[rd_idx] = None;
                        }
                        if mn.starts_with("ldr")
                            && rhs.contains("],")
                            && let Some(br) = rhs
                                .trim()
                                .strip_prefix('[')
                                .and_then(|s| s.split(']').next())
                            && let Some(bi) = reg_idx(br.trim())
                        {
                            cache[bi] = None;
                        }
                    } else {
                        cache = [None; 13];
                    }
                }
                _ => {
                    cache = [None; 13];
                }
            }
            out.push_str(line);
            out.push('\n');
        }
    };

    for i in 0..n {
        if i > start && lines[i].trim().starts_with("// fn ") {
            flush_chunk(&lines[start..i], &mut out);
            start = i;
        }
    }
    if start < n {
        flush_chunk(&lines[start..n], &mut out);
    }
    out
}

fn invert_arm_cc(cc: &str) -> Option<&'static str> {
    match cc {
        "eq" => Some("ne"),
        "ne" => Some("eq"),
        "lt" => Some("ge"),
        "ge" => Some("lt"),
        "le" => Some("gt"),
        "gt" => Some("le"),
        "lo" | "cc" => Some("hs"),
        "hs" | "cs" => Some("lo"),
        "ls" => Some("hi"),
        "hi" => Some("ls"),
        _ => None,
    }
}

fn parse_arm_branch(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let (mn, tgt) = t.split_once(' ')?;
    let tgt = tgt.trim();
    if tgt.contains(',') || tgt.contains(' ') || tgt.is_empty() {
        return None;
    }
    if mn == "b" || (mn.starts_with('b') && invert_arm_cc(&mn[1..]).is_some()) {
        Some((mn, tgt))
    } else {
        None
    }
}

/// Threads jumps past empty `L1: b L2` trampoline blocks, drops redundant `b L` before `L:`,
/// and inverts `b<cc> L1; b L2; L1:` into `b<!cc> L2; L1:` so the hot continuation falls
/// through with zero taken branches (#318).
pub(crate) fn thread_trampolines_and_invert_fallthrough(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();

    for _ in 0..4 {
        let mut changed = false;

        // 1. Collect empty jump-only trampolines: `L1:` immediately followed by `b L2` (ignoring
        //    blank/comment lines) before the next label/directive.
        let mut tramp: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let n = lines.len();
        for i in 0..n {
            let t = lines[i].trim();
            let Some(lbl) = t.strip_suffix(':') else {
                continue;
            };
            if lbl.is_empty() || lbl.contains(' ') || !lbl.contains("__bb") {
                continue;
            }
            let mut j = i + 1;
            while j < n {
                let tj = lines[j].trim();
                if tj.is_empty() || tj.starts_with('@') || tj.starts_with(';') {
                    j += 1;
                    continue;
                }
                if let Some(("b", tgt)) = parse_arm_branch(tj)
                    && tgt != lbl
                {
                    tramp.insert(lbl.to_string(), tgt.to_string());
                }
                break;
            }
        }
        if !tramp.is_empty() {
            // Resolve transitive chains `L1 -> L2 -> L3`.
            let keys: Vec<String> = tramp.keys().cloned().collect();
            for k in keys {
                let mut cur = tramp[&k].clone();
                for _ in 0..16 {
                    if let Some(next) = tramp.get(&cur)
                        && next != &k
                    {
                        cur = next.clone();
                    } else {
                        break;
                    }
                }
                tramp.insert(k, cur);
            }
            for line in &mut lines {
                if let Some((mn, tgt)) = parse_arm_branch(line)
                    && let Some(final_tgt) = tramp.get(tgt)
                {
                    *line = format!("    {mn} {final_tgt}");
                    changed = true;
                }
            }
        }

        // 2. Invert `b<cc> L1; b L2` when immediately followed by `L1:` -> `b<!cc> L2`,
        //    invert self-loop `L_self: ...; b<cc> L_exit; b L_self` -> `b<!cc> L_self; b L_exit` (#339),
        //    and drop redundant `b L` immediately before `L:`.
        let mut next_lines: Vec<String> = Vec::with_capacity(lines.len());
        let mut cur_bb_lbl: Option<String> = None;
        let mut i = 0usize;
        while i < lines.len() {
            // Look ahead to the next non-blank/non-comment line.
            let next_sig = |start: usize, ls: &[String]| -> Option<usize> {
                let mut k = start;
                while k < ls.len() {
                    let tk = ls[k].trim();
                    if !tk.is_empty() && !tk.starts_with('@') && !tk.starts_with(';') {
                        return Some(k);
                    }
                    k += 1;
                }
                None
            };

            let ti_trim = lines[i].trim();
            if let Some(lbl) = ti_trim.strip_suffix(':')
                && !lbl.contains(' ')
            {
                cur_bb_lbl = Some(lbl.to_string());
            }

            if let Some((mn, tgt)) = parse_arm_branch(&lines[i]) {
                if mn == "b" {
                    if let Some(ni) = next_sig(i + 1, &lines)
                        && lines[ni].trim().strip_suffix(':') == Some(tgt)
                    {
                        changed = true;
                        i += 1;
                        continue;
                    }
                } else if let Some(inv_cc) = invert_arm_cc(&mn[1..])
                    && let Some(ni) = next_sig(i + 1, &lines)
                    && let Some(("b", else_tgt)) = parse_arm_branch(&lines[ni])
                {
                    if let Some(li) = next_sig(ni + 1, &lines)
                        && lines[li].trim().strip_suffix(':') == Some(tgt)
                    {
                        next_lines.push(format!("    b{inv_cc} {else_tgt}"));
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                    if cur_bb_lbl.as_deref() == Some(else_tgt) && tgt != else_tgt {
                        next_lines.push(format!("    b{inv_cc} {else_tgt}"));
                        next_lines.push(format!("    b {tgt}"));
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                }
            }
            next_lines.push(lines[i].clone());
            i += 1;
        }
        lines = next_lines;

        // 3. Remove now-unreferenced dead trampoline blocks `L1:\n    b L2` preceded by an
        //    unconditional branch / return / pop {..., pc}.
        let mut referenced: std::collections::HashSet<String> = std::collections::HashSet::new();
        for line in &lines {
            if let Some((_, tgt)) = parse_arm_branch(line) {
                referenced.insert(tgt.to_string());
            } else {
                let t = line.trim();
                if let Some((_, rest)) = t.split_once(' ')
                    && (t.starts_with("cbz ") || t.starts_with("cbnz "))
                    && let Some((_, tgt)) = rest.split_once(',')
                {
                    referenced.insert(tgt.trim().to_string());
                }
            }
        }
        let mut pruned: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        let mut prev_uncond = false;
        while i < lines.len() {
            let t = lines[i].trim();
            if prev_uncond
                && let Some(lbl) = t.strip_suffix(':')
                && lbl.contains("__bb")
                && !referenced.contains(lbl)
                && i + 1 < lines.len()
                && parse_arm_branch(&lines[i + 1]).is_some_and(|(m, _)| m == "b")
            {
                changed = true;
                i += 2;
                continue;
            }
            if !t.is_empty() && !t.starts_with('@') && !t.starts_with(';') {
                prev_uncond = parse_arm_branch(t).is_some_and(|(m, _)| m == "b")
                    || t == "bx lr"
                    || (t.starts_with("pop {") && t.contains("pc}"));
            }
            pruned.push(lines[i].clone());
            i += 1;
        }
        lines = pruned;

        if !changed {
            break;
        }
    }

    let mut s = lines.join("\n");
    if asm.ends_with('\n') {
        s.push('\n');
    }
    s
}

/// CFG-aware dead Uchiguri `[r9, #off]` frame-store elimination + same-BB store-to-copy
/// coalescing (#336, #337).
///
/// Uses per-function backward byte-level liveness across basic blocks so dead private SSA
/// spills (`[r9_vals: lo..hi]`) are eliminated even when another SSA value reuses the same
/// `[r9, #off]` slot in a different block or later in the same block.
pub(crate) fn eliminate_dead_frame_stores_cfg(asm: &str) -> String {
    fn parse_r9_vals_range(line: &str) -> Option<(u32, u32)> {
        let rest = line.split("[r9_vals: ").nth(1)?;
        let inner = rest.strip_suffix(']')?;
        let (lo_s, hi_s) = inner.split_once("..")?;
        Some((lo_s.parse().ok()?, hi_s.parse().ok()?))
    }
    fn mem_width(mn: &str) -> u32 {
        match mn {
            "strb" | "ldrb" | "ldrsb" => 1,
            "strh" | "ldrh" | "ldrsh" => 2,
            _ => 4,
        }
    }
    let is_store_mn = |mn: &str| matches!(mn, "str" | "strh" | "strb");
    let is_load_mn = |mn: &str| matches!(mn, "ldr" | "ldrh" | "ldrsh" | "ldrb" | "ldrsb");

    let lines: Vec<&str> = asm.lines().collect();
    let mut out = String::with_capacity(asm.len());
    let mut start = 0usize;
    let n = lines.len();

    let flush_chunk = |chunk: &[&str], out: &mut String| {
        let priv_val_range = chunk.first().and_then(|l| parse_r9_vals_range(l.trim()));
        let mut has_call = false;
        let mut has_r9_escape = false;
        for &l in chunk {
            let t = l.trim();
            if t.starts_with("//") || t.starts_with('@') {
                continue;
            }
            if t.starts_with("bl ") || t.starts_with("blx ") {
                has_call = true;
            } else if t.contains("r9")
                && parse_frame_r9_mem(l).is_none()
                && !t.starts_with("movw r9,")
                && !t.starts_with("movt r9,")
            {
                has_r9_escape = true;
            }
        }
        let can_drop = |off: u32, w: u32| -> bool {
            match priv_val_range {
                Some((lo, hi)) => off >= lo && off.saturating_add(w) <= hi,
                None => !has_call && !has_r9_escape,
            }
        };

        use std::collections::{HashMap, HashSet};
        // Split chunk into basic blocks: each label starts a new block.
        let mut bb_ranges: Vec<(usize, usize)> = Vec::new();
        let mut lbl_to_bb: HashMap<&str, usize> = HashMap::new();
        let mut bb_start = 0usize;
        for (idx, &l) in chunk.iter().enumerate() {
            let t = l.trim();
            if let Some(lbl) = t.strip_suffix(':')
                && !lbl.is_empty()
                && !lbl.contains(' ')
            {
                if idx > bb_start {
                    bb_ranges.push((bb_start, idx));
                }
                lbl_to_bb.insert(lbl, bb_ranges.len());
                bb_start = idx;
            }
        }
        if bb_start < chunk.len() {
            bb_ranges.push((bb_start, chunk.len()));
        }
        let n_bbs = bb_ranges.len();
        if n_bbs == 0 {
            return;
        }

        // Build CFG successors and per-BB byte-level gen/kill sets.
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
        let mut use_set: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];
        let mut kill: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];

        for (bi, &(s, e)) in bb_ranges.iter().enumerate() {
            let mut falls_through = true;
            for &l in &chunk[s..e] {
                let t = l.trim();
                if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.starts_with('.') {
                    continue;
                }
                if let Some((mn, _, _, off)) = parse_frame_r9_mem(l) {
                    let w = mem_width(mn);
                    if is_load_mn(mn) {
                        for b in off..off + w {
                            if !kill[bi].contains(&b) {
                                use_set[bi].insert(b);
                            }
                        }
                    } else if is_store_mn(mn) {
                        for b in off..off + w {
                            kill[bi].insert(b);
                        }
                    }
                    continue;
                }
                if let Some((mn, tgt)) = parse_arm_branch(t) {
                    if let Some(&ti) = lbl_to_bb.get(tgt)
                        && !succs[bi].contains(&ti)
                    {
                        succs[bi].push(ti);
                    }
                    if mn == "b" {
                        falls_through = false;
                    }
                } else if (t.starts_with("cbz ") || t.starts_with("cbnz "))
                    && let Some((_, rest)) = t.split_once(' ')
                    && let Some((_, tgt)) = rest.split_once(',')
                    && let Some(&ti) = lbl_to_bb.get(tgt.trim())
                    && !succs[bi].contains(&ti)
                {
                    succs[bi].push(ti);
                } else if t == "bx lr" || (t.starts_with("pop {") && t.contains("pc}")) {
                    falls_through = false;
                } else if t.starts_with("tbb ") || t.starts_with("tbh ") {
                    falls_through = false;
                    if let Some(&(ts, te)) = bb_ranges.get(bi + 1) {
                        for &tl in &chunk[ts..te] {
                            if let Some(tgt) = crate::peephole_cfg_ext::parse_tbb_table_target(tl)
                                && let Some(&ti) = lbl_to_bb.get(tgt)
                                && !succs[bi].contains(&ti)
                            {
                                succs[bi].push(ti);
                            }
                        }
                    }
                }
            }
            if falls_through && bi + 1 < n_bbs && !succs[bi].contains(&(bi + 1)) {
                succs[bi].push(bi + 1);
            }
        }

        // Fixed-point backward liveness over `[r9, #off]` bytes.
        let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];
        let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];
        for _ in 0..32 {
            let mut changed = false;
            for bi in (0..n_bbs).rev() {
                let mut new_out = HashSet::new();
                for &si in &succs[bi] {
                    new_out.extend(live_in[si].iter().copied());
                }
                let mut new_in = use_set[bi].clone();
                for &b in &new_out {
                    if !kill[bi].contains(&b) {
                        new_in.insert(b);
                    }
                }
                if new_out != live_out[bi] || new_in != live_in[bi] {
                    live_out[bi] = new_out;
                    live_in[bi] = new_in;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Eliminate dead stores backward in each BB, then coalesce same-BB `[r9]` store->copy.
        for (bi, &(s, e)) in bb_ranges.iter().enumerate() {
            let mut live = live_out[bi].clone();
            let mut keep = vec![true; e - s];
            for idx in (s..e).rev() {
                if let Some((mn, _, _, off)) = parse_frame_r9_mem(chunk[idx]) {
                    let w = mem_width(mn);
                    if is_store_mn(mn) {
                        let any_live = (off..off + w).any(|b| live.contains(&b));
                        if !any_live && can_drop(off, w) {
                            keep[idx - s] = false;
                        } else {
                            for b in off..off + w {
                                live.remove(&b);
                            }
                        }
                    } else if is_load_mn(mn) {
                        for b in off..off + w {
                            live.insert(b);
                        }
                    }
                }
            }

            let mut bb_lines: Vec<String> = chunk[s..e]
                .iter()
                .enumerate()
                .filter(|&(k, _)| keep[k])
                .map(|(_, &l)| l.to_string())
                .collect();

            // Same-BB `[r9]` store-to-copy coalescing (#337):
            // `str rA, [r9, #X]; ...; ldr rT, [r9, #X]; str rT, [r9, #Y]` -> `str rA, [r9, #Y]`.
            let mut changed_coal = true;
            while changed_coal {
                changed_coal = false;
                let m = bb_lines.len();
                'outer: for p in 0..m {
                    let Some(("str", ra_s, addr_x_s, off_x)) = parse_frame_r9_mem(&bb_lines[p])
                    else {
                        continue;
                    };
                    if !can_drop(off_x, 4) {
                        continue;
                    }
                    let ra = ra_s.to_string();
                    let addr_x = addr_x_s.to_string();
                    let _ = addr_x;
                    for q in (p + 1)..m.saturating_sub(1) {
                        let tq = bb_lines[q].trim();
                        if tq.starts_with("bl ") || tq.starts_with("blx ") || tq.starts_with("it") {
                            break;
                        }
                        if let Some(("ldr", rt_s, _, loff)) = parse_frame_r9_mem(&bb_lines[q])
                            && loff == off_x
                            && let Some(("str", st_s, addr_y_s, off_y)) =
                                parse_frame_r9_mem(&bb_lines[q + 1])
                            && st_s == rt_s
                            && off_y.abs_diff(off_x) >= 4
                        {
                            let rt = rt_s.to_string();
                            let addr_y = addr_y_s.to_string();
                            // Verify no intervening access to `[r9, #X]` or `[r9, #Y]` in `p+1..q`.
                            let inter_conflict = bb_lines[p + 1..q].iter().any(|mid| {
                                parse_frame_r9_mem(mid).is_some_and(|(mmn, _, _, moff)| {
                                    let mw = mem_width(mmn);
                                    (moff < off_x + 4 && off_x < moff + mw)
                                        || (moff < off_y + 4 && off_y < moff + mw)
                                })
                            });
                            if inter_conflict {
                                break;
                            }
                            // Verify `off_x` is dead after `q` (either overwritten before any load
                            // in `q+2..m`, or not live in `live_out[bi]`) and `rt` is dead after `q+1`.
                            let mut x_reloaded = false;
                            let mut x_overwritten = false;
                            for tail in &bb_lines[q + 2..] {
                                if let Some((tmn, _, _, toff)) = parse_frame_r9_mem(tail) {
                                    let tw = mem_width(tmn);
                                    if toff < off_x + 4 && off_x < toff + tw {
                                        if is_load_mn(tmn) {
                                            x_reloaded = true;
                                            break;
                                        }
                                        if tmn == "str" && toff == off_x {
                                            x_overwritten = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            let x_dead = !x_reloaded
                                && (x_overwritten
                                    || !(off_x..off_x + 4).any(|b| live_out[bi].contains(&b)));
                            let rt_dead = is_reg_dead_after(&bb_lines, q + 1, &rt, "")
                                || (bi + 1 < n_bbs
                                    && matches!(rt.as_str(), "r0" | "r1" | "r2" | "r3")
                                    && bb_lines[q + 2..].iter().all(|l| !mentions_reg(l, &rt)));
                            if x_dead && rt_dead {
                                bb_lines[p] = format!("    str {ra}, {addr_y}");
                                bb_lines.remove(q + 1);
                                bb_lines.remove(q);
                                changed_coal = true;
                                break 'outer;
                            }
                        }
                        if let Some((mmn, _, _, moff)) = parse_frame_r9_mem(&bb_lines[q]) {
                            let mw = mem_width(mmn);
                            if moff < off_x + 4 && off_x < moff + mw {
                                break;
                            }
                        }
                    }
                }
            }

            for l in bb_lines {
                out.push_str(&l);
                out.push('\n');
            }
        }
    };

    for i in 0..n {
        if i > start && lines[i].trim().starts_with("// fn ") {
            flush_chunk(&lines[start..i], &mut out);
            start = i;
        }
    }
    if start < n {
        flush_chunk(&lines[start..n], &mut out);
    }
    out
}

/// Follow-up to #344 (#348): handles two-step SDM clamps (`if q < lo { q = lo } else if q > hi
/// { q = hi }`) whose `else if` block was placed out-of-line after `L_join` by #327:
///
/// 1. Converts tail-jumping single-sided clamps (`b<inv_cc> L_join; [L_arm:] <assign>; b L_join`,
///    where `<assign>` may be 1 or 2 insns like `movs r0, #imm; mov r4, r0`) into
///    `it <cc>; mov<cc> rd, rhs; b L_join`.
/// 2. Inlines single-ref out-of-line second-stage clamps (`cmp rX, #lo; bge L_hi; [L_lo:]
///    <rX = #lo>; [b L_join]; L_join: ... L_hi: cmp rX, #hi; it gt; movgt rX, #hi; b L_join`,
///    and the symmetric upper-then-lower form) into straight-line 6-insn `cmp/it/mov/cmp/it/mov`.
pub(super) fn if_convert_out_of_line_clamps(asm: &str) -> String {
    use crate::peephole::{
        invert_cond, parse_cmp_reg_imm, parse_cond_branch, parse_label_def,
        parse_simple_reg_assign, parse_uncond_branch,
    };
    use std::collections::HashMap;

    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();

    // Pass 1: tail-jumping single-sided clamps `b<inv_cc> L_join; [L_arm:] <assign>; b L_join`.
    {
        let mut ref_counts: HashMap<String, usize> = HashMap::new();
        for l in &lines {
            if let Some((_, tgt)) = parse_cond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            } else if let Some(tgt) = parse_uncond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }
        let n = lines.len();
        let mut next: Vec<String> = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            if let Some((inv_cc, join_lbl)) = parse_cond_branch(&lines[i])
                && let Some(cc) = invert_cond(inv_cc)
            {
                let mut j = i + 1;
                let mut arm_ok = true;
                if j < n
                    && let Some(lbl) = parse_label_def(&lines[j])
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        arm_ok = false;
                    } else {
                        j += 1;
                    }
                }
                if arm_ok && j < n {
                    let sl: Vec<&str> = lines[j..n.min(j + 2)].iter().map(String::as_str).collect();
                    if let Some((rd, rhs, consumed, _)) = parse_simple_reg_assign(&sl)
                        && j + consumed < n
                        && parse_uncond_branch(&lines[j + consumed]) == Some(join_lbl)
                    {
                        next.push(format!("    it {cc}"));
                        next.push(format!("    mov{cc} {rd}, {rhs}"));
                        next.push(format!("    b {join_lbl}"));
                        i = j + consumed + 1;
                        continue;
                    }
                }
            }
            next.push(lines[i].clone());
            i += 1;
        }
        lines = next;
    }

    // Pass 2: inline single-ref out-of-line second-stage clamp blocks.
    {
        let mut ref_counts: HashMap<String, usize> = HashMap::new();
        let mut lbl_pos: HashMap<String, usize> = HashMap::new();
        for (idx, l) in lines.iter().enumerate() {
            if let Some(lbl) = parse_label_def(l) {
                lbl_pos.insert(lbl.to_string(), idx);
            } else if let Some((_, tgt)) = parse_cond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            } else if let Some(tgt) = parse_uncond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }
        let n = lines.len();
        let mut dead = vec![false; n];
        let mut next: Vec<String> = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            if dead[i] {
                i += 1;
                continue;
            }
            if i + 2 < n
                && let Some((rx, imm1)) = parse_cmp_reg_imm(&lines[i])
                && let Some((b1_cc, hi_lbl)) = parse_cond_branch(&lines[i + 1])
                && let Some(cc1) = invert_cond(b1_cc)
                && matches!(b1_cc, "ge" | "hs" | "le" | "ls")
                && ref_counts.get(hi_lbl).copied().unwrap_or(0) == 1
                && let Some(&hpos) = lbl_pos.get(hi_lbl)
                && hpos > i + 1
                && hpos + 4 < n
                && !dead[hpos]
            {
                let mut j = i + 2;
                let mut arm_ok = true;
                if j < n
                    && let Some(lbl) = parse_label_def(&lines[j])
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        arm_ok = false;
                    } else {
                        j += 1;
                    }
                }
                if arm_ok && j < n {
                    let sl: Vec<&str> = lines[j..n.min(j + 2)].iter().map(String::as_str).collect();
                    if let Some((rd1, rhs1, consumed, Some(v1))) = parse_simple_reg_assign(&sl)
                        && rd1 == rx
                        && v1 == imm1
                    {
                        let mut k = j + consumed;
                        let opt_b = if k < n {
                            parse_uncond_branch(&lines[k]).map(str::to_string)
                        } else {
                            None
                        };
                        if opt_b.is_some() {
                            k += 1;
                        }
                        let join_lbl = opt_b.or_else(|| {
                            (k < n)
                                .then(|| parse_label_def(&lines[k]).map(str::to_string))
                                .flatten()
                        });
                        if let Some(jl) = join_lbl
                            && let Some((rx2, imm2)) = parse_cmp_reg_imm(&lines[hpos + 1])
                            && rx2 == rx
                            && let Some(cc2) = lines[hpos + 2].trim().strip_prefix("it ")
                            && let Some(mov2_rest) =
                                lines[hpos + 3].trim().strip_prefix(&format!("mov{cc2} "))
                            && let Some((rd2, rhs2)) = mov2_rest.split_once(',')
                            && rd2.trim() == rx
                            && rhs2.trim() == format!("#{imm2}")
                            && parse_uncond_branch(&lines[hpos + 4]) == Some(jl.as_str())
                        {
                            let order_ok = match (b1_cc, cc2) {
                                ("ge", "gt") => (imm1 as i32) <= (imm2 as i32),
                                ("hs", "hi") => imm1 <= imm2,
                                ("le", "lt") => (imm2 as i32) <= (imm1 as i32),
                                ("ls", "lo") => imm2 <= imm1,
                                _ => false,
                            };
                            if order_ok {
                                next.push(lines[i].clone());
                                next.push(format!("    it {cc1}"));
                                next.push(format!("    mov{cc1} {rx}, {rhs1}"));
                                next.push(lines[hpos + 1].clone());
                                next.push(lines[hpos + 2].clone());
                                next.push(lines[hpos + 3].clone());
                                if opt_b_present(&lines, j + consumed) {
                                    next.push(format!("    b {jl}"));
                                }
                                for d in &mut dead[hpos..=hpos + 4] {
                                    *d = true;
                                }
                                i = k;
                                continue;
                            }
                        }
                    }
                }
            }
            next.push(lines[i].clone());
            i += 1;
        }
        lines = next;
    }

    let mut res = lines.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

fn opt_b_present(lines: &[String], idx: usize) -> bool {
    idx < lines.len() && crate::peephole::parse_uncond_branch(&lines[idx]).is_some()
}

#[cfg(test)]
#[path = "peephole_dsp_tests.rs"]
mod tests;
