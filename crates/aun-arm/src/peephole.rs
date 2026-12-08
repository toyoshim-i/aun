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

        // 3. Fuse `lsl rA, rB, #k` + `orr rA, rC, rA` (or `orr rA, rA, rC`) into `orr rA, rC, rB, lsl #k`.
        if i + 1 < n
            && let Some(rest_lsl) = t.strip_prefix("lsl ")
            && let Some(rest_orr) = pass1[i + 1].trim().strip_prefix("orr ")
        {
            let lp: Vec<&str> = rest_lsl.split(',').map(str::trim).collect();
            let op: Vec<&str> = rest_orr.split(',').map(str::trim).collect();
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
                && ((om == ra && on != ra) || (on == ra && om != ra))
            {
                let other = if om == ra { on } else { om };
                let _ = std::fmt::Write::write_fmt(
                    &mut out,
                    format_args!(
                        "    orr {}, {}, {}, lsl #{sh}\n",
                        arm_reg_name(od),
                        arm_reg_name(other),
                        arm_reg_name(rb)
                    ),
                );
                known_const[od] = None;
                zext_bits[od] = if zext_bits[rb] <= 8 && sh <= 8 && zext_bits[other] <= 16 {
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
    out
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
}
