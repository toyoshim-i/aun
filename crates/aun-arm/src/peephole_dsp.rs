//! Cortex-M33 Thumb-2 DSP peephole fusions (#298):
//! - `smulwb rT, rN, rM` + `add rD, rA, rT` (or `add rD, rT, rA`) -> `smlawb rD, rN, rM, rA`
//!   (and `smulwt` -> `smlawt`), including across an intervening independent `ldr rA, [...]`.
//! - `asr rT, rN, #k` / `lsl rT, rN, #k` + `ssat/usat rD, #imm, rT` -> `ssat/usat rD, #imm, rN, asr/lsl #k`.
//! - `movw rTmp, #65535` + `and rA, rN, rTmp` -> `uxth rA, rN`.
//! - `uxth rA, rN` + `orr rD, rA, rM, lsl #16` -> `pkhbt rD, rN, rM, lsl #16`.
//! - `lsl/lsr/asr rT, rM, #k` + `sub rD, rT, rN` -> `rsb rD, rN, rM, lsl/lsr/asr #k`.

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
fn is_reg_dead_after(lines: &[String], after_idx: usize, reg: &str, overwritten_reg: &str) -> bool {
    if reg == overwritten_reg {
        return true;
    }
    for line in lines.iter().skip(after_idx + 1) {
        let t = line.trim();
        if t.is_empty() || t.starts_with('@') || t.starts_with('.') {
            continue;
        }
        if t.ends_with(':') {
            return false;
        }
        let (mn, rest) = match t.split_once(' ') {
            Some((m, r)) => (m, r.trim()),
            None => (t, ""),
        };
        if mn == "pop" {
            // `pop {..., reg, ...}` overwrites `reg`; if it also pops `pc`, caller-saved
            // non-return registers (`r1`, `r2`, `r3`, `r12`) are dead on function return.
            if mentions_reg(rest, reg) {
                return true;
            }
            if mentions_reg(rest, "pc") && matches!(reg, "r1" | "r2" | "r3" | "r12") {
                return true;
            }
            return false;
        }
        if mn == "bx" && rest.trim() == "lr" {
            return matches!(reg, "r1" | "r2" | "r3" | "r12");
        }
        if matches!(
            mn,
            "b" | "bl"
                | "bx"
                | "blx"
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
                | "it"
                | "ite"
                | "itt"
                | "push"
                | "cbz"
                | "cbnz"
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

fn parse_movw_65535(line: &str) -> Option<&str> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != "movw" {
        return None;
    }
    let (rd, imm) = rest.split_once(',')?;
    let rd = rd.trim();
    if is_arm_reg(rd) && parse_imm_u32(imm) == Some(0xFFFF) {
        Some(rd)
    } else {
        None
    }
}

pub(crate) fn fuse_cortex_m33_dsp(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(String::from).collect();
    // Run up to 2 passes so `movw #0xFFFF; and -> uxth` feeds `uxth + orr lsl #16 -> pkhbt`.
    for _ in 0..2 {
        let mut out: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        let mut changed = false;
        while i < lines.len() {
            // 1. `movw rTmp, #65535` + `and rD, rN, rTmp` (or `rTmp, rN`) -> `uxth rD, rN`.
            if i + 1 < lines.len()
                && let Some(rtmp) = parse_movw_65535(&lines[i])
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
                    out.push(format!("    uxth {rd}, {rn}"));
                    i += 2;
                    changed = true;
                    continue;
                }
            }

            // 2. `smulwb`/`smulwt` + `add` -> `smlawb`/`smlawt` (direct or across 1 independent `ldr`).
            if let Some((smul_mn, rt, rn, rm)) = parse_3reg(&lines[i], "smulwb")
                .map(|(d, n, m)| ("smlawb", d, n, m))
                .or_else(|| parse_3reg(&lines[i], "smulwt").map(|(d, n, m)| ("smlawt", d, n, m)))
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

            // 3. `asr`/`lsl` + `ssat`/`usat` -> `ssat/usat rD, #imm, rN, asr/lsl #k`.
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
                changed = true;
                continue;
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

            out.push(lines[i].clone());
            i += 1;
        }
        lines = out;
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
