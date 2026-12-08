//! Lightweight ARM32 Thumb-2 assembly peephole optimizer (#267, #275, #281).

fn parse_arm_reg_idx(reg: &str) -> Option<usize> {
    match reg.trim() {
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

fn arm_reg_name(idx: usize) -> &'static str {
    const NAMES: [&str; 13] = [
        "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12",
    ];
    NAMES[idx]
}

fn is_low_arm_reg(reg: &str) -> bool {
    matches!(reg, "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7")
}

fn parse_imm_u32(s: &str) -> Option<u32> {
    let t = s.trim().strip_prefix('#')?;
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_mov_reg(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("mov ")?;
    let (dst, src) = rest.split_once(',')?;
    let dst = dst.trim();
    let src = src.trim();
    if parse_arm_reg_idx(dst).is_some() && parse_arm_reg_idx(src).is_some() {
        Some((dst, src))
    } else {
        None
    }
}

fn parse_frame_mem(line: &str) -> Option<(&str, &str, &str)> {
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
    if addr.starts_with("[r9, #") && addr.ends_with(']') {
        Some((mn, reg, addr))
    } else {
        None
    }
}

fn parse_movw_movt(line: &str) -> Option<(&str, usize, u32)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != "movw" && mn != "movt" {
        return None;
    }
    let (dst, imm) = rest.split_once(',')?;
    let r = parse_arm_reg_idx(dst)?;
    let v = parse_imm_u32(imm)?;
    Some((mn, r, v))
}

fn parse_two_reg_op<'a>(
    line: &'a str,
    expected_mn: &str,
) -> Option<(usize, usize, &'a str, &'a str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != expected_mn {
        return None;
    }
    let (dst, src) = rest.split_once(',')?;
    let dst = dst.trim();
    let src = src.trim();
    Some((parse_arm_reg_idx(dst)?, parse_arm_reg_idx(src)?, dst, src))
}

/// Peephole optimizer (#267, #275, #281):
/// - Drops self-moves (`mov rA, rA`) and back-to-back ping-pong moves (`mov rB, rA; mov rA, rB`).
/// - Eliminates redundant immediate store-to-reload on Uchiguri frame slots (`[r9, #off]`).
/// - Tracks per-BB zero-extension widths (`ldrb`/`ldrh`/`uxtb`/`uxth`/`movs`) and strips dead `uxtb`/`uxth`.
/// - CSEs repeated 32-bit `movw`/`movt` constants within a basic block.
/// - Fuses `lsl rA, rB, #k` + `orr rA, rC, rA` (or `orr rA, rA, rC`) into `orr rA, rC, rB, lsl #k`.
pub(crate) fn peephole_arm(asm: &str) -> String {
    // Pass 1: store-to-reload folding + self/ping-pong move elision.
    let mut pass1: Vec<String> = Vec::with_capacity(asm.lines().count());
    let mut prev_mov: Option<(&str, &str)> = None;
    let mut prev_store: Option<(&str, &str, &str)> = None;
    for line in asm.lines() {
        if let Some((mn, reg, addr)) = parse_frame_mem(line) {
            if matches!(mn, "str" | "strb" | "strh") {
                prev_store = Some((mn, reg, addr));
                prev_mov = None;
                pass1.push(line.to_string());
                continue;
            }
            if let Some((smn, sreg, saddr)) = prev_store
                && saddr == addr
            {
                let folded: Option<Option<String>> = match (smn, mn) {
                    ("str", "ldr") => {
                        if sreg == reg {
                            Some(None)
                        } else {
                            Some(Some(format!("    mov {reg}, {sreg}")))
                        }
                    }
                    ("strb", "ldrb") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    uxtb {reg}, {sreg}")))
                    }
                    ("strb", "ldrsb") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    sxtb {reg}, {sreg}")))
                    }
                    ("strh", "ldrh") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    uxth {reg}, {sreg}")))
                    }
                    ("strh", "ldrsh") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    sxth {reg}, {sreg}")))
                    }
                    _ => None,
                };
                if let Some(repl) = folded {
                    if reg == sreg {
                        prev_store = None;
                    }
                    prev_mov = None;
                    if let Some(new_line) = repl {
                        pass1.push(new_line);
                    }
                    continue;
                }
            }
            prev_store = None;
            prev_mov = None;
            pass1.push(line.to_string());
            continue;
        }

        prev_store = None;
        if let Some((dst, src)) = parse_mov_reg(line) {
            if dst == src {
                continue;
            }
            if let Some((pdst, psrc)) = prev_mov
                && pdst == src
                && psrc == dst
            {
                continue;
            }
            prev_mov = Some((dst, src));
        } else {
            prev_mov = None;
        }
        pass1.push(line.to_string());
    }

    // Pass 2: intra-BB `movw`/`movt` constant CSE, redundant `uxtb`/`uxth` elimination,
    // and `lsl` + `orr` shifted-operand fusion (#281).
    let mut out = String::with_capacity(asm.len());
    let mut zext_bits = [32u8; 13];
    let mut known_const: [Option<u32>; 13] = [None; 13];

    let reset = |zext: &mut [u8; 13], kc: &mut [Option<u32>; 13]| {
        *zext = [32u8; 13];
        *kc = [None; 13];
    };

    let n = pass1.len();
    let mut i = 0usize;
    while i < n {
        let line = &pass1[i];
        let t = line.trim();

        // Preserve empty lines and comments without disturbing BB state.
        if t.is_empty() || t.starts_with('@') || t.starts_with(';') {
            out.push_str(line);
            out.push('\n');
            i += 1;
            continue;
        }

        // Labels and directives reset BB state.
        if t.ends_with(':') || t.starts_with('.') {
            reset(&mut zext_bits, &mut known_const);
            out.push_str(line);
            out.push('\n');
            i += 1;
            continue;
        }

        // 1. CSE `movw rd, #lo` + `movt rd, #hi` pairs (and standalone `movw rd, #lo`).
        if let Some(("movw", rd, lo)) = parse_movw_movt(line) {
            if i + 1 < n
                && let Some(("movt", rd2, hi)) = parse_movw_movt(&pass1[i + 1])
                && rd2 == rd
            {
                let full = (hi << 16) | (lo & 0xFFFF);
                if known_const[rd] == Some(full) {
                    i += 2;
                    continue;
                }
                if let Some(rk) = known_const.iter().position(|&c| c == Some(full)) {
                    let _ = std::fmt::Write::write_fmt(
                        &mut out,
                        format_args!("    mov {}, {}\n", arm_reg_name(rd), arm_reg_name(rk)),
                    );
                    known_const[rd] = Some(full);
                    zext_bits[rd] = zext_bits[rk];
                    i += 2;
                    continue;
                }
                out.push_str(line);
                out.push('\n');
                out.push_str(&pass1[i + 1]);
                out.push('\n');
                known_const[rd] = Some(full);
                zext_bits[rd] = if full <= 0xFF {
                    8
                } else if full <= 0xFFFF {
                    16
                } else {
                    32
                };
                i += 2;
                continue;
            }
            let val = lo & 0xFFFF;
            if known_const[rd] == Some(val) {
                i += 1;
                continue;
            }
            out.push_str(line);
            out.push('\n');
            known_const[rd] = Some(val);
            zext_bits[rd] = if val <= 0xFF { 8 } else { 16 };
            i += 1;
            continue;
        }

        // 2. Strip redundant `uxtb rd, rm` / `uxth rd, rm`.
        if let Some((rd, rm, rd_s, rm_s)) = parse_two_reg_op(line, "uxtb") {
            if zext_bits[rm] <= 8 {
                if rd != rm {
                    out.push_str("    mov ");
                    out.push_str(rd_s);
                    out.push_str(", ");
                    out.push_str(rm_s);
                    out.push('\n');
                    known_const[rd] = known_const[rm];
                    zext_bits[rd] = zext_bits[rm];
                }
                i += 1;
                continue;
            }
            known_const[rd] = known_const[rm].map(|v| v & 0xFF);
            zext_bits[rd] = 8;
            out.push_str(line);
            out.push('\n');
            i += 1;
            continue;
        }
        if let Some((rd, rm, rd_s, rm_s)) = parse_two_reg_op(line, "uxth") {
            if zext_bits[rm] <= 16 {
                if rd != rm {
                    out.push_str("    mov ");
                    out.push_str(rd_s);
                    out.push_str(", ");
                    out.push_str(rm_s);
                    out.push('\n');
                    known_const[rd] = known_const[rm];
                    zext_bits[rd] = zext_bits[rm];
                }
                i += 1;
                continue;
            }
            known_const[rd] = known_const[rm].map(|v| v & 0xFFFF);
            zext_bits[rd] = 16;
            out.push_str(line);
            out.push('\n');
            i += 1;
            continue;
        }

        // 3. Fuse `lsl rA, rB, #k` + `add|sub|and|orr|eor rA, rC, rA` into shifted-operand DP (#281, #289).
        if i + 1 < n
            && let Some(rest_lsl) = t.strip_prefix("lsl ")
            && let Some((dp_mn, rest_dp)) = pass1[i + 1].trim().split_once(' ')
            && matches!(dp_mn, "add" | "sub" | "and" | "orr" | "eor")
        {
            let lp: Vec<&str> = rest_lsl.split(',').map(str::trim).collect();
            let op: Vec<&str> = rest_dp.split(',').map(str::trim).collect();
            let commutative = dp_mn != "sub";
            if lp.len() == 3
                && op.len() == 3
                && let (Some(ra), Some(rb), Some(sh)) = (
                    parse_arm_reg_idx(lp[0]),
                    parse_arm_reg_idx(lp[1]),
                    parse_imm_u32(lp[2]),
                )
                && sh > 0
                && sh <= 31
                && let (Some(od), Some(on), Some(om)) = (
                    parse_arm_reg_idx(op[0]),
                    parse_arm_reg_idx(op[1]),
                    parse_arm_reg_idx(op[2]),
                )
                && od == ra
                && ((om == ra && on != ra) || (commutative && on == ra && om != ra))
            {
                let other = if om == ra { on } else { om };
                let _ = std::fmt::Write::write_fmt(
                    &mut out,
                    format_args!(
                        "    {dp_mn} {}, {}, {}, lsl #{sh}\n",
                        arm_reg_name(od),
                        arm_reg_name(other),
                        arm_reg_name(rb)
                    ),
                );
                known_const[od] = None;
                zext_bits[od] =
                    if dp_mn == "orr" && zext_bits[rb] <= 8 && sh <= 8 && zext_bits[other] <= 16 {
                        16
                    } else {
                        32
                    };
                i += 2;
                continue;
            }
        }

        // Update tracked register state on known pure data/memory instructions; reset on control flow / asm.
        let (mn, rest) = t.split_once(' ').unwrap_or((t, ""));
        match mn {
            "mov" => {
                if let Some((dst, src)) = rest.split_once(',') {
                    if let (Some(rd), Some(rs)) = (parse_arm_reg_idx(dst), parse_arm_reg_idx(src)) {
                        if rd == rs {
                            i += 1;
                            continue;
                        }
                        known_const[rd] = known_const[rs];
                        zext_bits[rd] = zext_bits[rs];
                    } else if let (Some(rd), Some(imm)) =
                        (parse_arm_reg_idx(dst), parse_imm_u32(src))
                    {
                        known_const[rd] = Some(imm);
                        zext_bits[rd] = if imm <= 0xFF {
                            8
                        } else if imm <= 0xFFFF {
                            16
                        } else {
                            32
                        };
                    } else {
                        reset(&mut zext_bits, &mut known_const);
                    }
                } else {
                    reset(&mut zext_bits, &mut known_const);
                }
            }
            "movs" => {
                if let Some((dst, src)) = rest.split_once(',')
                    && let (Some(rd), Some(imm)) = (parse_arm_reg_idx(dst), parse_imm_u32(src))
                {
                    known_const[rd] = Some(imm);
                    zext_bits[rd] = if imm <= 0xFF {
                        8
                    } else if imm <= 0xFFFF {
                        16
                    } else {
                        32
                    };
                } else {
                    reset(&mut zext_bits, &mut known_const);
                }
            }
            "ldrb" => {
                if let Some((dst, _)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 8;
                } else {
                    reset(&mut zext_bits, &mut known_const);
                }
            }
            "ldrh" => {
                if let Some((dst, _)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 16;
                } else {
                    reset(&mut zext_bits, &mut known_const);
                }
            }
            "ldr" | "ldrsb" | "ldrsh" | "sxtb" | "sxth" | "mvn" | "rsb" | "add" | "sub" | "and"
            | "orr" | "eor" | "lsl" | "lsr" | "asr" | "mul" | "sdiv" | "udiv" | "mls" | "ssat"
            | "usat" | "movt" => {
                if let Some((dst, tail)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 32;
                    if mn == "and"
                        && let Some((_, op2)) = tail.split_once(',')
                        && let Some(mask) = parse_imm_u32(op2)
                    {
                        if mask <= 0xFF {
                            zext_bits[rd] = 8;
                        } else if mask <= 0xFFFF {
                            zext_bits[rd] = 16;
                        }
                    } else if mn == "lsl"
                        && let Some((rn_s, sh_s)) = tail.split_once(',')
                        && let (Some(rn), Some(sh)) = (parse_arm_reg_idx(rn_s), parse_imm_u32(sh_s))
                        && zext_bits[rn] <= 8
                        && sh <= 8
                    {
                        zext_bits[rd] = 16;
                    } else if mn == "orr"
                        && let Some((rn_s, rm_s)) = tail.split_once(',')
                        && let (Some(rn), Some(rm)) =
                            (parse_arm_reg_idx(rn_s), parse_arm_reg_idx(rm_s))
                    {
                        zext_bits[rd] = zext_bits[rn].max(zext_bits[rm]);
                    }
                } else {
                    reset(&mut zext_bits, &mut known_const);
                }
            }
            "str" | "strb" | "strh" | "cmp" | "tst" => {
                // Does not write any general-purpose register.
            }
            _ => {
                // Branches, calls, IT blocks, push/pop, inline asm, etc.: conservatively reset.
                reset(&mut zext_bits, &mut known_const);
            }
        }

        out.push_str(line);
        out.push('\n');
        i += 1;
    }
    // Pass 3: branchless Thumb-2 `IT` if-conversion for conditional moves and range clamps (#282).
    if_convert_it_clamps(&out)
}

fn invert_cond(cc: &str) -> Option<&'static str> {
    match cc {
        "eq" => Some("ne"),
        "ne" => Some("eq"),
        "lt" => Some("ge"),
        "ge" => Some("lt"),
        "le" => Some("gt"),
        "gt" => Some("le"),
        "lo" => Some("hs"),
        "hs" => Some("lo"),
        "ls" => Some("hi"),
        "hi" => Some("ls"),
        _ => None,
    }
}

fn parse_cond_branch(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let (mn, target) = t.split_once(' ')?;
    let cc = mn.strip_prefix('b')?;
    if invert_cond(cc).is_some() {
        Some((cc, target.trim()))
    } else {
        None
    }
}

fn parse_uncond_branch(line: &str) -> Option<&str> {
    let t = line.trim();
    let target = t.strip_prefix("b ")?;
    Some(target.trim())
}

fn parse_label_def(line: &str) -> Option<&str> {
    let t = line.trim();
    t.strip_suffix(':')
}

/// Parses a 1- or 2-instruction constant/register assignment to a register `rd`:
/// - `mov rd, rm` or `movs rd, #imm` or `movw rd, #imm` (1 line)
/// - `movs r0, #imm` / `movw r0, #imm` followed by `mov rd, r0` (2 lines, where `r0` is scratch)
///
/// Returns `(rd, rhs_text, lines_consumed, optional_imm_u32)`.
fn parse_simple_reg_assign(lines: &[&str]) -> Option<(String, String, usize, Option<u32>)> {
    let l0 = lines.first()?.trim();
    // 2-line pattern: `movs r0, #imm` / `movw r0, #imm` followed by `mov rd, r0`.
    if lines.len() >= 2
        && let Some((rd, rs)) = parse_mov_reg(lines[1])
        && rs == "r0"
        && rd != "r0"
        && let Some(rest) = l0
            .strip_prefix("movs ")
            .or_else(|| l0.strip_prefix("movw "))
        && let Some((d0, imm_s)) = rest.split_once(',')
        && d0.trim() == "r0"
        && let Some(imm) = parse_imm_u32(imm_s)
        && imm <= 0xFFFF
    {
        return Some((rd.to_string(), format!("#{imm}"), 2, Some(imm)));
    }
    // 1-line patterns: `movs rd, #imm`, `movw rd, #imm`, `mov rd, rm`.
    if let Some((rd, rs)) = parse_mov_reg(l0) {
        return Some((rd.to_string(), rs.to_string(), 1, None));
    }
    if let Some(rest) = l0
        .strip_prefix("movs ")
        .or_else(|| l0.strip_prefix("movw "))
        && let Some((rd, imm_s)) = rest.split_once(',')
        && parse_arm_reg_idx(rd).is_some()
        && let Some(imm) = parse_imm_u32(imm_s)
        && imm <= 0xFFFF
    {
        return Some((rd.trim().to_string(), format!("#{imm}"), 1, Some(imm)));
    }
    None
}

fn parse_cmp_reg_imm(line: &str) -> Option<(&str, u32)> {
    let t = line.trim();
    let rest = t.strip_prefix("cmp ")?;
    let (rn, imm_s) = rest.split_once(',')?;
    let rn = rn.trim();
    parse_arm_reg_idx(rn)?;
    let imm = parse_imm_u32(imm_s)?;
    Some((rn, imm))
}

fn if_convert_it_clamps(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();

    // Run up to 2 iterations so inner clamp arm collapses first, then outer clamp arm merges.
    for _round in 0..2 {
        let mut ref_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for l in &lines {
            if let Some((_, tgt)) = parse_cond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            } else if let Some(tgt) = parse_uncond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }

        let mut next_lines: Vec<String> = Vec::with_capacity(lines.len());
        let mut changed = false;
        let n = lines.len();
        let mut i = 0usize;
        while i < n {
            // Pattern A: single-sided conditional move:
            //   b<inv_cc> L_skip
            //   [L_arm:]  (0 refs)
            //   <simple reg assign: rd = rhs>
            //   [b L_join]  (where L_skip falls through directly to L_join)
            //   L_skip:
            if let Some((inv_cc, skip_lbl)) = parse_cond_branch(&lines[i])
                && let Some(cc) = invert_cond(inv_cc)
            {
                let mut j = i + 1;
                let mut arm_lbl_ok = true;
                if j < n
                    && let Some(lbl) = parse_label_def(&lines[j])
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        arm_lbl_ok = false;
                    } else {
                        j += 1;
                    }
                }
                if arm_lbl_ok && j < n {
                    let slice: Vec<&str> =
                        lines[j..n.min(j + 2)].iter().map(String::as_str).collect();
                    if let Some((rd, rhs, consumed, _)) = parse_simple_reg_assign(&slice) {
                        let mut k = j + consumed;
                        let opt_join = if k < n {
                            parse_uncond_branch(&lines[k]).map(str::to_string)
                        } else {
                            None
                        };
                        if opt_join.is_some() {
                            k += 1;
                        }
                        if k < n && parse_label_def(&lines[k]) == Some(skip_lbl) {
                            // Verify optional `b L_join` jumps to a label right at or right after `L_skip:`.
                            let join_ok = match &opt_join {
                                None => true,
                                Some(jl) => {
                                    jl == skip_lbl
                                        || (k + 1 < n
                                            && parse_label_def(&lines[k + 1]) == Some(jl.as_str()))
                                }
                            };
                            if join_ok {
                                next_lines.push(format!("    it {cc}"));
                                next_lines.push(format!("    mov{cc} {rd}, {rhs}"));
                                // Keep `L_skip:` if anything else still jumps to it.
                                if ref_counts.get(skip_lbl).copied().unwrap_or(0) > 1 {
                                    next_lines.push(lines[k].clone());
                                }
                                i = k + 1;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }

            // Pattern B: outer clamp arm wrapping an already-collapsed inner IT clamp:
            //   cmp rX, #lo
            //   bge/bhs L_hi
            //   [L_lo:]  (0 refs)
            //   <assign rX = #lo>
            //   b L_join
            //   L_hi:    (ref_count == 1)
            //   cmp rX, #hi
            //   it gt/hi
            //   movgt/movhi rX, #hi
            //   [L_end:]
            //   L_join:
            if i + 7 < n
                && let Some((rx, lo_val)) = parse_cmp_reg_imm(&lines[i])
                && let Some((inv_cc, hi_lbl)) = parse_cond_branch(&lines[i + 1])
                && matches!(inv_cc, "ge" | "hs")
                && let Some(lo_cc) = invert_cond(inv_cc)
                && ref_counts.get(hi_lbl).copied().unwrap_or(0) == 1
            {
                let mut j = i + 2;
                let mut ok = true;
                if j < n
                    && let Some(lbl) = parse_label_def(&lines[j])
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        ok = false;
                    } else {
                        j += 1;
                    }
                }
                if ok && j < n {
                    let slice: Vec<&str> =
                        lines[j..n.min(j + 2)].iter().map(String::as_str).collect();
                    if let Some((rd, rhs, consumed, Some(assign_lo))) =
                        parse_simple_reg_assign(&slice)
                        && rd == rx
                        && assign_lo == lo_val
                    {
                        let k = j + consumed;
                        if k + 4 < n
                            && let Some(join_lbl) = parse_uncond_branch(&lines[k])
                            && parse_label_def(&lines[k + 1]) == Some(hi_lbl)
                            && let Some((rx2, hi_val)) = parse_cmp_reg_imm(&lines[k + 2])
                            && rx2 == rx
                            && lo_val <= hi_val
                            && lines[k + 3].trim()
                                == (if inv_cc == "ge" { "it gt" } else { "it hi" })
                        {
                            let mut m = k + 5;
                            let mut found_join = false;
                            while m < n && parse_label_def(&lines[m]).is_some() {
                                if parse_label_def(&lines[m]) == Some(join_lbl) {
                                    found_join = true;
                                    break;
                                }
                                m += 1;
                            }
                            if found_join {
                                next_lines.push(lines[i].clone());
                                next_lines.push(format!("    it {lo_cc}"));
                                next_lines.push(format!("    mov{lo_cc} {rd}, {rhs}"));
                                next_lines.push(lines[k + 2].clone());
                                next_lines.push(lines[k + 3].clone());
                                next_lines.push(lines[k + 4].clone());
                                i = k + 5;
                                changed = true;
                                continue;
                            }
                        }
                    }
                }
            }

            next_lines.push(lines[i].clone());
            i += 1;
        }
        lines = next_lines;
        if !changed {
            break;
        }
    }

    let mut res = String::with_capacity(asm.len());
    for l in lines {
        res.push_str(&l);
        res.push('\n');
    }
    res
}

#[cfg(test)]
mod tests {
    use super::peephole_arm;

    #[test]
    fn issue281_cse_movw_movt_and_strip_redundant_uxtb_uxth_and_fuse_lsl_orr() {
        let asm = "\
    movw r1, #0xFFFE\n\
    movt r1, #0x0003\n\
    and r10, r10, r1\n\
    add r11, r10, #2\n\
    movw r1, #0xFFFE\n\
    movt r1, #0x0003\n\
    and r11, r11, r1\n\
    ldrb r0, [r5, r2]\n\
    uxtb r0, r0\n\
    uxth r0, r0\n\
    ldrb r1, [r5, r3]\n\
    lsl r1, r1, #8\n\
    orr r1, r0, r1\n\
    uxth r1, r1\n";
        let opt = peephole_arm(asm);
        assert_eq!(opt.matches("movw r1, #0xFFFE").count(), 1, "opt:\n{opt}");
        assert!(!opt.contains("uxtb"), "opt:\n{opt}");
        assert!(!opt.contains("uxth"), "opt:\n{opt}");
        assert!(opt.contains("orr r1, r0, r1, lsl #8"), "opt:\n{opt}");
    }

    #[test]
    fn issue282_if_converts_range_clamp_to_branchless_it() {
        let asm = "\
    cmp r4, #1\n\
    bge __bb10\n\
__bb9:\n\
    movs r0, #1\n\
    mov r4, r0\n\
    b __bb13\n\
__bb10:\n\
    cmp r4, #123\n\
    ble __bb12\n\
__bb11:\n\
    movs r0, #123\n\
    mov r4, r0\n\
    b __bb13\n\
__bb12:\n\
__bb13:\n";
        let opt = peephole_arm(asm);
        assert!(opt.contains("it lt\n    movlt r4, #1"), "opt:\n{opt}");
        assert!(opt.contains("it gt\n    movgt r4, #123"), "opt:\n{opt}");
        assert!(!opt.contains("bge "), "opt:\n{opt}");
        assert!(!opt.contains("ble "), "opt:\n{opt}");
        assert!(!opt.contains("b __bb13"), "opt:\n{opt}");
    }
}
