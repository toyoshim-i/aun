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
    // Pass 1: store-to-reload folding (including across intervening register `mov`s)
    // + self/ping-pong move elision + redundant `b L` right before `L:` (#267, #296).
    let raw_lines: Vec<&str> = asm.lines().collect();
    let mut pass1: Vec<String> = Vec::with_capacity(raw_lines.len());
    let mut prev_mov: Option<(&str, &str)> = None;
    let mut slot_cache: std::collections::HashMap<String, (&str, &str)> =
        std::collections::HashMap::new();
    for (idx, &line) in raw_lines.iter().enumerate() {
        // Drop redundant unconditional branch to the immediately following label.
        if let Some(tgt) = parse_uncond_branch(line)
            && idx + 1 < raw_lines.len()
            && parse_label_def(raw_lines[idx + 1]) == Some(tgt)
        {
            slot_cache.clear();
            prev_mov = None;
            continue;
        }

        if let Some((mn, reg, addr)) = parse_frame_mem(line) {
            if matches!(mn, "str" | "strb" | "strh") {
                slot_cache.insert(addr.to_string(), (mn, reg));
                prev_mov = None;
                pass1.push(line.to_string());
                continue;
            }
            if let Some(&(smn, sreg)) = slot_cache.get(addr) {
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
                    if repl.is_some() {
                        slot_cache.retain(|_, &mut (_, sr)| sr != reg);
                    }
                    prev_mov = None;
                    if let Some(new_line) = repl {
                        pass1.push(new_line);
                    }
                    continue;
                }
            }
            slot_cache.retain(|_, &mut (_, sr)| sr != reg);
            prev_mov = None;
            pass1.push(line.to_string());
            continue;
        }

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
            slot_cache.retain(|_, &mut (_, sr)| sr != dst);
            prev_mov = Some((dst, src));
        } else {
            slot_cache.clear();
            prev_mov = None;
        }
        pass1.push(line.to_string());
    }

    // Pass 2: intra-BB `movw`/`movt` constant CSE, redundant `uxtb`/`uxth`/`sxtb`/`sxth`
    // elimination, and `lsl` + `add|sub|and|orr|eor` shifted-operand fusion (#281, #289, #292).
    let mut out = String::with_capacity(asm.len());
    let mut zext_bits = [32u8; 13];
    let mut sext_bits = [32u8; 13];
    let mut known_const: [Option<u32>; 13] = [None; 13];

    let reset = |zext: &mut [u8; 13], sext: &mut [u8; 13], kc: &mut [Option<u32>; 13]| {
        *zext = [32u8; 13];
        *sext = [32u8; 13];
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
            reset(&mut zext_bits, &mut sext_bits, &mut known_const);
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
                    sext_bits[rd] = sext_bits[rk];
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
                let sfull = full as i32;
                sext_bits[rd] = if (-128..=127).contains(&sfull) {
                    8
                } else if (-32768..=32767).contains(&sfull) {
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
            sext_bits[rd] = if val <= 0x7F {
                8
            } else if val <= 0x7FFF {
                16
            } else {
                32
            };
            i += 1;
            continue;
        }

        // 2. Strip redundant `uxtb`/`uxth`/`sxtb`/`sxth`.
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
                    sext_bits[rd] = sext_bits[rm];
                }
                i += 1;
                continue;
            }
            known_const[rd] = known_const[rm].map(|v| v & 0xFF);
            zext_bits[rd] = 8;
            sext_bits[rd] = 16;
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
                    sext_bits[rd] = sext_bits[rm];
                }
                i += 1;
                continue;
            }
            known_const[rd] = known_const[rm].map(|v| v & 0xFFFF);
            zext_bits[rd] = 16;
            sext_bits[rd] = 32;
            out.push_str(line);
            out.push('\n');
            i += 1;
            continue;
        }
        if let Some((rd, rm, rd_s, rm_s)) = parse_two_reg_op(line, "sxtb") {
            if sext_bits[rm] <= 8 {
                if rd != rm {
                    out.push_str("    mov ");
                    out.push_str(rd_s);
                    out.push_str(", ");
                    out.push_str(rm_s);
                    out.push('\n');
                    known_const[rd] = known_const[rm];
                    zext_bits[rd] = zext_bits[rm];
                    sext_bits[rd] = sext_bits[rm];
                }
                i += 1;
                continue;
            }
            known_const[rd] = known_const[rm].map(|v| (v as i8) as i32 as u32);
            zext_bits[rd] = 32;
            sext_bits[rd] = 8;
            out.push_str(line);
            out.push('\n');
            i += 1;
            continue;
        }
        if let Some((rd, rm, rd_s, rm_s)) = parse_two_reg_op(line, "sxth") {
            if sext_bits[rm] <= 16 || zext_bits[rm] <= 8 {
                if rd != rm {
                    out.push_str("    mov ");
                    out.push_str(rd_s);
                    out.push_str(", ");
                    out.push_str(rm_s);
                    out.push('\n');
                    known_const[rd] = known_const[rm];
                    zext_bits[rd] = zext_bits[rm];
                    sext_bits[rd] = sext_bits[rm];
                }
                i += 1;
                continue;
            }
            known_const[rd] = known_const[rm].map(|v| (v as i16) as i32 as u32);
            zext_bits[rd] = 32;
            sext_bits[rd] = 16;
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
                sext_bits[od] = 32;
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
                        sext_bits[rd] = sext_bits[rs];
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
                        sext_bits[rd] = if imm <= 0x7F {
                            8
                        } else if imm <= 0x7FFF {
                            16
                        } else {
                            32
                        };
                    } else {
                        reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                    }
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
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
                    sext_bits[rd] = if imm <= 0x7F {
                        8
                    } else if imm <= 0x7FFF {
                        16
                    } else {
                        32
                    };
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                }
            }
            "ldrb" => {
                if let Some((dst, _)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 8;
                    sext_bits[rd] = 16;
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                }
            }
            "ldrh" => {
                if let Some((dst, _)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 16;
                    sext_bits[rd] = 32;
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                }
            }
            "ldrsb" => {
                if let Some((dst, _)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 32;
                    sext_bits[rd] = 8;
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                }
            }
            "ldrsh" => {
                if let Some((dst, _)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 32;
                    sext_bits[rd] = 16;
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                }
            }
            "ldr" | "mvn" | "rsb" | "add" | "sub" | "subs" | "and" | "orr" | "eor" | "lsl"
            | "lsr" | "asr" | "mul" | "sdiv" | "udiv" | "mls" | "ssat" | "usat" | "movt" => {
                if let Some((dst, tail)) = rest.split_once(',')
                    && let Some(rd) = parse_arm_reg_idx(dst)
                {
                    known_const[rd] = None;
                    zext_bits[rd] = 32;
                    sext_bits[rd] = 32;
                    if mn == "and"
                        && let Some((_, op2)) = tail.split_once(',')
                        && let Some(mask) = parse_imm_u32(op2)
                    {
                        if mask <= 0xFF {
                            zext_bits[rd] = 8;
                            sext_bits[rd] = 16;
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
                    } else if mn == "ssat"
                        && let Some((w_s, _)) = tail.split_once(',')
                        && let Some(w) = parse_imm_u32(w_s)
                    {
                        sext_bits[rd] = if w <= 8 {
                            8
                        } else if w <= 16 {
                            16
                        } else {
                            32
                        };
                    } else if mn == "usat"
                        && let Some((w_s, _)) = tail.split_once(',')
                        && let Some(w) = parse_imm_u32(w_s)
                    {
                        zext_bits[rd] = if w <= 8 {
                            8
                        } else if w <= 16 {
                            16
                        } else {
                            32
                        };
                        sext_bits[rd] = if w <= 7 {
                            8
                        } else if w <= 15 {
                            16
                        } else {
                            32
                        };
                    }
                } else {
                    reset(&mut zext_bits, &mut sext_bits, &mut known_const);
                }
            }
            "str" | "strb" | "strh" | "cmp" | "tst" => {
                // Does not write any general-purpose register.
            }
            _ => {
                // Branches, calls, IT blocks, push/pop, inline asm, etc.: conservatively reset.
                reset(&mut zext_bits, &mut sext_bits, &mut known_const);
            }
        }

        out.push_str(line);
        out.push('\n');
        i += 1;
    }
    // Pass 3: collapse power-of-2 range clamps to single-cycle `ssat`/`usat` (#292, #296, #297),
    // then branchless Thumb-2 `IT` if-conversion for remaining clamps (#282),
    // then dead `[r9]` store elimination, in-place phi add/sub folding,
    // countdown loop rotation, and post-increment / `subs`/`bne` fusion (#291, #297).
    let sat = collapse_power_of_2_sat_clamps(&out);
    let sat_ooo = collapse_out_of_order_sat_clamps(&sat);
    let merged = crate::peephole_dsp::merge_single_pred_blocks(&sat_ooo);
    let it = crate::peephole_dsp::if_convert_out_of_line_clamps(&if_convert_it_clamps(&merged));
    let sat2 = collapse_it_sat_clamps(&it);
    let cse = crate::peephole_dsp::cse_frame_loads(&sat2);
    let dead_cleaned = crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&cse);
    let phi_folded = fold_in_place_phi_add_sub(&dead_cleaned);
    let rot = rotate_countdown_loops_arm(&phi_folded);
    let rot2 = crate::peephole_dsp::rotate_countup_loops_arm(&rot);
    let post = fold_post_inc_and_subs_bne(&rot2);
    let dsp = crate::peephole_dsp::fuse_cortex_m33_dsp(&post);
    // Thread trampolines BEFORE the second IT if-conversion pass (#344) so clamp arms whose
    // join went through a trampoline or were placed out-of-line by #327 convert to `IT` blocks.
    let threaded = crate::peephole_dsp::thread_trampolines_and_invert_fallthrough(&dsp);
    crate::peephole_dsp::if_convert_out_of_line_clamps(&if_convert_it_clamps(&threaded))
}

pub(crate) fn invert_cond(cc: &str) -> Option<&'static str> {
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

pub(crate) fn parse_cond_branch(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let (mn, target) = t.split_once(' ')?;
    let cc = mn.strip_prefix('b')?;
    if invert_cond(cc).is_some() {
        Some((cc, target.trim()))
    } else {
        None
    }
}

pub(crate) fn parse_uncond_branch(line: &str) -> Option<&str> {
    let t = line.trim();
    let target = t.strip_prefix("b ")?;
    Some(target.trim())
}

pub(crate) fn parse_label_def(line: &str) -> Option<&str> {
    let t = line.trim();
    t.strip_suffix(':')
}

/// Parses a 1- or 2-instruction constant/register assignment to a register `rd`:
/// - `mov rd, rm` or `movs rd, #imm` or `movw rd, #imm` (1 line)
/// - `movs r0, #imm` / `movw r0, #imm` followed by `mov rd, r0` (2 lines, where `r0` is scratch)
///
/// Returns `(rd, rhs_text, lines_consumed, optional_imm_u32)`.
pub(crate) fn parse_simple_reg_assign(
    lines: &[&str],
) -> Option<(String, String, usize, Option<u32>)> {
    let l0 = lines.first()?.trim();
    // 2-line pattern: `movs rT, #imm` / `movw rT, #imm` followed by `mov rd, rT` (`rT` in r0..r3).
    if lines.len() >= 2
        && let Some((rd, rs)) = parse_mov_reg(lines[1])
        && is_caller_saved_temp(rs)
        && rd != rs
        && let Some(rest) = l0
            .strip_prefix("movs ")
            .or_else(|| l0.strip_prefix("movw "))
        && let Some((d0, imm_s)) = rest.split_once(',')
        && d0.trim() == rs
        && let Some(imm) = parse_imm_u32(imm_s)
        && imm <= 0xFFFF
    {
        return Some((rd.to_string(), format!("#{imm}"), 2, Some(imm)));
    }
    // 1-line patterns: `movs rd, #imm`, `movw rd, #imm`, `mov rd, #imm`, `mov rd, rm`.
    if let Some((rd, rs)) = parse_mov_reg(l0) {
        return Some((rd.to_string(), rs.to_string(), 1, None));
    }
    if let Some(rest) = l0
        .strip_prefix("movs ")
        .or_else(|| l0.strip_prefix("movw "))
        .or_else(|| l0.strip_prefix("mov "))
        && let Some((rd, imm_s)) = rest.split_once(',')
        && parse_arm_reg_idx(rd).is_some()
        && let Some(imm) = parse_imm_u32(imm_s)
        && imm <= 0xFFFF
    {
        return Some((rd.trim().to_string(), format!("#{imm}"), 1, Some(imm)));
    }
    None
}

pub(crate) fn parse_cmp_reg_imm(line: &str) -> Option<(&str, u32)> {
    let t = line.trim();
    let rest = t.strip_prefix("cmp ")?;
    let (rn, imm_s) = rest.split_once(',')?;
    let rn = rn.trim();
    parse_arm_reg_idx(rn)?;
    let imm = parse_imm_u32(imm_s)?;
    Some((rn, imm))
}

fn parse_cmp_reg_reg(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("cmp ")?;
    let (rn, rm) = rest.split_once(',')?;
    let rn = rn.trim();
    let rm = rm.trim();
    parse_arm_reg_idx(rn)?;
    parse_arm_reg_idx(rm)?;
    Some((rn, rm))
}

fn parse_const_load_u32(lines: &[&str]) -> Option<(String, u32, usize)> {
    let l0 = lines.first()?.trim();
    if let Some(("movw", rd, lo)) = parse_movw_movt(l0) {
        if lines.len() >= 2
            && let Some(("movt", rd2, hi)) = parse_movw_movt(lines[1])
            && rd2 == rd
        {
            return Some((arm_reg_name(rd).to_string(), (hi << 16) | (lo & 0xFFFF), 2));
        }
        return Some((arm_reg_name(rd).to_string(), lo & 0xFFFF, 1));
    }
    if let Some(rest) = l0.strip_prefix("movs ").or_else(|| l0.strip_prefix("mov "))
        && let Some((rd_s, imm_s)) = rest.split_once(',')
        && let Some(rd) = parse_arm_reg_idx(rd_s)
        && let Some(imm) = parse_imm_u32(imm_s)
    {
        return Some((arm_reg_name(rd).to_string(), imm, 1));
    }
    None
}

type ParsedCmpConst = (String, i32, usize, Option<(String, u32)>);

/// Parses either `cmp rX, #imm` or `<const load rT = val>; cmp rX, rT`.
fn parse_cmp_with_const(lines: &[&str]) -> Option<ParsedCmpConst> {
    if let Some((rx, imm)) = parse_cmp_reg_imm(lines.first()?) {
        return Some((rx.to_string(), imm as i32, 1, None));
    }
    if let Some((rt, val, n_ld)) = parse_const_load_u32(lines)
        && lines.len() > n_ld
        && let Some((rx, rm)) = parse_cmp_reg_reg(lines[n_ld])
        && rm == rt
        && rx != rt
    {
        return Some((rx.to_string(), val as i32, n_ld + 1, Some((rt, val))));
    }
    None
}

#[derive(Clone, PartialEq, Eq)]
enum ClampTarget {
    Reg(String),
    FrameSlot(String, String), // (store_mn, "[r9, #off]")
}

/// Parses a constant assignment inside a clamp arm, either writing to a register `rd`
/// or storing to a frame slot `[r9, #off]`.
fn parse_clamp_arm_const_assign(
    lines: &[&str],
    known_reg_const: Option<(&str, u32)>,
) -> Option<(ClampTarget, i32, usize)> {
    // 1. `<const load rA = val>` optionally followed by `mov rB, rA` and/or `str* rA/rB, [r9, #off]`.
    if let Some((ra, val, n_ld)) = parse_const_load_u32(lines) {
        if lines.len() > n_ld {
            if let Some((rd, rs)) = parse_mov_reg(lines[n_ld])
                && rs == ra
            {
                if lines.len() > n_ld + 1
                    && let Some((smn, sreg, addr)) = parse_frame_mem(lines[n_ld + 1])
                    && matches!(smn, "str" | "strh" | "strb")
                    && sreg == rd
                {
                    return Some((
                        ClampTarget::FrameSlot(smn.to_string(), addr.to_string()),
                        val as i32,
                        n_ld + 2,
                    ));
                }
                return Some((ClampTarget::Reg(rd.to_string()), val as i32, n_ld + 1));
            }
            if let Some((smn, sreg, addr)) = parse_frame_mem(lines[n_ld])
                && matches!(smn, "str" | "strh" | "strb")
                && sreg == ra
            {
                return Some((
                    ClampTarget::FrameSlot(smn.to_string(), addr.to_string()),
                    val as i32,
                    n_ld + 1,
                ));
            }
        }
        return Some((ClampTarget::Reg(ra), val as i32, n_ld));
    }
    // 2. `mov rd, rT` or `str* rT, [r9, #off]` where `rT` still holds the compared constant.
    if let Some((rt, val)) = known_reg_const {
        if let Some((rd, rs)) = parse_mov_reg(lines.first()?)
            && rs == rt
        {
            return Some((ClampTarget::Reg(rd.to_string()), val as i32, 1));
        }
        if let Some((smn, sreg, addr)) = parse_frame_mem(lines.first()?)
            && matches!(smn, "str" | "strh" | "strb")
            && sreg == rt
        {
            return Some((
                ClampTarget::FrameSlot(smn.to_string(), addr.to_string()),
                val as i32,
                1,
            ));
        }
    }
    None
}

/// Returns `Some(("ssat" | "usat", width))` if signed range `[lo, hi]` matches a single-cycle
/// Thumb-2 `ssat`/`usat` saturation instruction (#292).
fn sat_op_for_bounds(lo: i32, hi: i32) -> Option<(&'static str, u32)> {
    if lo == 0 && hi >= 0 {
        let span = (hi as u32).wrapping_add(1);
        if span.is_power_of_two() {
            let k = span.trailing_zeros();
            if k <= 31 {
                return Some(("usat", k));
            }
        }
    }
    if lo < 0 && hi > 0 && lo == -(hi + 1) {
        let half = (hi as u32).wrapping_add(1);
        if half.is_power_of_two() {
            let k = half.trailing_zeros() + 1;
            if (2..=31).contains(&k) {
                return Some(("ssat", k));
            }
        }
    }
    None
}

fn clamp_bound_matches(val: i32, bound: i32) -> bool {
    val == bound || (bound == -32768 && val == 0x8000) || (bound == -128 && val == 0x80)
}

fn is_arm_return_line(line: &str) -> bool {
    let t = line.trim();
    t == "bx lr" || (t.starts_with("pop {") && t.ends_with(", pc}")) || t == "pop {pc}"
}

/// Matches the fallthrough/else transfer of an unclamped value `rx` into `tgt` (`Reg` or
/// `FrameSlot`), allowing up to 2 optional `mov`/`uxth`/`uxtb`/`sxth`/`sxtb` narrowing/copy
/// instructions emitted by inlined `as| i16` / `as| u8` (#297).
fn match_clamp_else_transfer(
    lines: &[String],
    idx: &mut usize,
    rx: &str,
    tgt: &ClampTarget,
    spill_slot: Option<&str>,
) -> bool {
    let n = lines.len();
    let mut e = *idx;
    let mut cur_reg = rx;
    // Allow an optional reload of the spilled `rx` from `[r9, #off]` at the top of `else_lbl` (#302).
    if e < n
        && let Some(slot) = spill_slot
        && let Some((lmn, lreg, laddr)) = parse_frame_mem(&lines[e])
        && matches!(lmn, "ldr" | "ldrsh" | "ldrh" | "ldrsb" | "ldrb")
        && laddr == slot
    {
        cur_reg = lreg;
        e += 1;
    }
    for _ in 0..2 {
        if e >= n {
            break;
        }
        if let ClampTarget::Reg(rd) = tgt
            && cur_reg == rd.as_str()
        {
            *idx = e;
            return true;
        }
        if let ClampTarget::FrameSlot(smn, addr) = tgt
            && parse_frame_mem(&lines[e]) == Some((smn.as_str(), cur_reg, addr.as_str()))
        {
            *idx = e + 1;
            return true;
        }
        if let Some((m_d, m_s)) = parse_mov_reg(&lines[e])
            && m_s == cur_reg
        {
            cur_reg = m_d;
            e += 1;
            continue;
        }
        if let Some((_, _, d_s, s_s)) = parse_two_reg_op(&lines[e], "uxth")
            .or_else(|| parse_two_reg_op(&lines[e], "uxtb"))
            .or_else(|| parse_two_reg_op(&lines[e], "sxth"))
            .or_else(|| parse_two_reg_op(&lines[e], "sxtb"))
            && s_s == cur_reg
        {
            cur_reg = d_s;
            e += 1;
            continue;
        }
        break;
    }
    match tgt {
        ClampTarget::Reg(rd) => {
            if cur_reg == rd.as_str() {
                *idx = e;
                true
            } else {
                false
            }
        }
        ClampTarget::FrameSlot(smn, addr) => {
            if e < n && parse_frame_mem(&lines[e]) == Some((smn.as_str(), cur_reg, addr.as_str())) {
                *idx = e + 1;
                true
            } else {
                false
            }
        }
    }
}

/// Collapses 2-sided power-of-2 signed clamp diamonds (including 32-bit `movw`/`movt`
/// constants emitted for `as| i16`, `as| i8`, `as| u16`, `as| u8`, and `-2^30..=2^30-1`)
/// into single-cycle `ssat`/`usat` instructions (#292).
fn collapse_power_of_2_sat_clamps(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut ref_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for l in &lines {
        if let Some((_, tgt)) = parse_cond_branch(l) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        } else if let Some(tgt) = parse_uncond_branch(l) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        }
    }

    let n = lines.len();
    let mut out = String::with_capacity(asm.len());
    let mut i = 0usize;
    while i < n {
        let slice0: Vec<&str> = lines[i..n.min(i + 3)].iter().map(String::as_str).collect();
        if let Some((rx, bound1, n1, kc1)) = parse_cmp_with_const(&slice0)
            && i + n1 < n
            && let Some((br1_cc, arm2_lbl)) = parse_cond_branch(&lines[i + n1])
            && matches!(br1_cc, "ge" | "le")
            && ref_counts.get(arm2_lbl).copied().unwrap_or(0) == 1
        {
            let mut j = i + n1 + 1;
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
                let s1: Vec<&str> = lines[j..n.min(j + 3)].iter().map(String::as_str).collect();
                let kc1_ref = kc1.as_ref().map(|(r, v)| (r.as_str(), *v));
                if let Some((tgt1, val1, na1)) = parse_clamp_arm_const_assign(&s1, kc1_ref)
                    && clamp_bound_matches(val1, bound1)
                {
                    let k = j + na1;
                    // Arm 1 ends with either `b L_join` OR a function return (`pop {..., pc}` / `bx lr`).
                    let arm1_join = if k < n {
                        parse_uncond_branch(&lines[k])
                    } else {
                        None
                    };
                    let arm1_ret = if arm1_join.is_none() && k < n && is_arm_return_line(&lines[k])
                    {
                        Some(lines[k].trim())
                    } else {
                        None
                    };
                    if (arm1_join.is_some() || arm1_ret.is_some())
                        && k + 2 < n
                        && parse_label_def(&lines[k + 1]) == Some(arm2_lbl)
                    {
                        let spill_slot = if i > 0
                            && let Some((smn, sreg, saddr)) = parse_frame_mem(&lines[i - 1])
                            && matches!(smn, "str" | "strh" | "strb")
                            && sreg == rx
                        {
                            Some(saddr)
                        } else {
                            None
                        };
                        let mut p2 = k + 2;
                        let mut rx_arm2 = rx.as_str();
                        if p2 < n
                            && let Some(slot) = spill_slot
                            && let Some((lmn, lreg, laddr)) = parse_frame_mem(&lines[p2])
                            && matches!(lmn, "ldr" | "ldrsh" | "ldrh" | "ldrsb" | "ldrb")
                            && laddr == slot
                        {
                            rx_arm2 = lreg;
                            p2 += 1;
                        }
                        let s2: Vec<&str> = lines[p2..n.min(p2 + 3)]
                            .iter()
                            .map(String::as_str)
                            .collect();
                        let expected_br2 = if br1_cc == "ge" { "le" } else { "ge" };
                        if let Some((rx2, bound2, n2, kc2)) = parse_cmp_with_const(&s2)
                            && rx2 == rx_arm2
                            && p2 + n2 < n
                            && let Some((br2_cc, else_lbl)) = parse_cond_branch(&lines[p2 + n2])
                            && br2_cc == expected_br2
                        {
                            let (lo, hi) = if br1_cc == "ge" {
                                (bound1, bound2)
                            } else {
                                (bound2, bound1)
                            };
                            if let Some((sat_mn, sat_w)) = sat_op_for_bounds(lo, hi) {
                                let mut q = p2 + n2 + 1;
                                let mut ok2 = true;
                                if q < n
                                    && let Some(lbl) = parse_label_def(&lines[q])
                                {
                                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                                        ok2 = false;
                                    } else {
                                        q += 1;
                                    }
                                }
                                if ok2 && q < n {
                                    let s2a: Vec<&str> =
                                        lines[q..n.min(q + 3)].iter().map(String::as_str).collect();
                                    let kc2_ref = kc2.as_ref().map(|(r, v)| (r.as_str(), *v));
                                    if let Some((tgt2, val2, na2)) =
                                        parse_clamp_arm_const_assign(&s2a, kc2_ref)
                                        && tgt2 == tgt1
                                        && clamp_bound_matches(val2, bound2)
                                    {
                                        let mut r = q + na2;
                                        if let Some(ret_line) = arm1_ret {
                                            // Direct-return clamp diamond: arm2 and else must end with the same return.
                                            if r + 1 < n
                                                && lines[r].trim() == ret_line
                                                && parse_label_def(&lines[r + 1]) == Some(else_lbl)
                                                && ref_counts.get(else_lbl).copied().unwrap_or(0)
                                                    == 1
                                                && let ClampTarget::Reg(rd) = &tgt1
                                            {
                                                let mut e = r + 2;
                                                let mut cur_reg = rx.as_str();
                                                // Skip optional `mov rT, rx` and/or `uxth`/`uxtb`/`sxth`/`sxtb` before return.
                                                for _ in 0..2 {
                                                    if e < n {
                                                        if let Some((m_d, m_s)) =
                                                            parse_mov_reg(&lines[e])
                                                            && m_s == cur_reg
                                                        {
                                                            cur_reg = m_d;
                                                            e += 1;
                                                            continue;
                                                        }
                                                        if let Some((_, _, d_s, s_s)) =
                                                            parse_two_reg_op(&lines[e], "uxth")
                                                                .or_else(|| {
                                                                    parse_two_reg_op(
                                                                        &lines[e], "uxtb",
                                                                    )
                                                                })
                                                                .or_else(|| {
                                                                    parse_two_reg_op(
                                                                        &lines[e], "sxth",
                                                                    )
                                                                })
                                                                .or_else(|| {
                                                                    parse_two_reg_op(
                                                                        &lines[e], "sxtb",
                                                                    )
                                                                })
                                                            && s_s == cur_reg
                                                        {
                                                            cur_reg = d_s;
                                                            e += 1;
                                                            continue;
                                                        }
                                                    }
                                                    break;
                                                }
                                                if e < n
                                                    && cur_reg == rd.as_str()
                                                    && lines[e].trim() == ret_line
                                                {
                                                    let _ = std::fmt::Write::write_fmt(
                                                        &mut out,
                                                        format_args!(
                                                            "    {sat_mn} {rd}, #{sat_w}, {rx}\n    {ret_line}\n"
                                                        ),
                                                    );
                                                    i = e + 1;
                                                    continue;
                                                }
                                            }
                                        } else if let Some(join_lbl) = arm1_join {
                                            if r < n
                                                && parse_uncond_branch(&lines[r]) == Some(join_lbl)
                                            {
                                                r += 1;
                                            }
                                            if r < n && parse_label_def(&lines[r]) == Some(else_lbl)
                                            {
                                                let else_refs =
                                                    ref_counts.get(else_lbl).copied().unwrap_or(0);
                                                if else_refs == 1 || else_lbl == join_lbl {
                                                    let mut end_idx = r + 1;
                                                    let fallthrough_ok = match_clamp_else_transfer(
                                                        &lines,
                                                        &mut end_idx,
                                                        &rx,
                                                        &tgt1,
                                                        spill_slot,
                                                    );
                                                    if fallthrough_ok {
                                                        let mut found_join = else_lbl == join_lbl;
                                                        if !found_join {
                                                            let mut scan = end_idx;
                                                            while scan < n
                                                                && parse_label_def(&lines[scan])
                                                                    .is_some()
                                                            {
                                                                if parse_label_def(&lines[scan])
                                                                    == Some(join_lbl)
                                                                {
                                                                    found_join = true;
                                                                    break;
                                                                }
                                                                scan += 1;
                                                            }
                                                        }
                                                        if found_join {
                                                            match &tgt1 {
                                                                ClampTarget::Reg(rd) => {
                                                                    let _ =
                                                                        std::fmt::Write::write_fmt(
                                                                            &mut out,
                                                                            format_args!(
                                                                                "    {sat_mn} {rd}, #{sat_w}, {rx}\n"
                                                                            ),
                                                                        );
                                                                }
                                                                ClampTarget::FrameSlot(
                                                                    smn,
                                                                    addr,
                                                                ) => {
                                                                    let _ =
                                                                        std::fmt::Write::write_fmt(
                                                                            &mut out,
                                                                            format_args!(
                                                                                "    {sat_mn} r0, #{sat_w}, {rx}\n    {smn} r0, {addr}\n"
                                                                            ),
                                                                        );
                                                                }
                                                            }
                                                            if else_lbl == join_lbl
                                                                && ref_counts
                                                                    .get(join_lbl)
                                                                    .copied()
                                                                    .unwrap_or(0)
                                                                    > 2
                                                            {
                                                                out.push_str(&lines[r]);
                                                                out.push('\n');
                                                            }
                                                            i = end_idx;
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out.push_str(&lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

/// Collapses out-of-order 5-BB power-of-2 clamp diamonds where `cmp rX, bound1; bge L_arm2; b L_arm1`
/// jumps to non-adjacent arm blocks (e.g. `render_voice_svf` clamping to `-2^30..=2^30-1`) (#296).
fn collapse_out_of_order_sat_clamps(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut ref_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut label_pos: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (idx, l) in lines.iter().enumerate() {
        if let Some(lbl) = parse_label_def(l) {
            label_pos.insert(lbl.to_string(), idx);
        } else if let Some((_, tgt)) = parse_cond_branch(l) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        } else if let Some(tgt) = parse_uncond_branch(l) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        }
    }

    let mut replacements: std::collections::HashMap<usize, (usize, Vec<String>)> =
        std::collections::HashMap::new();
    let mut dead_mask = vec![false; n];

    let mut i = 0usize;
    while i < n {
        if dead_mask[i] {
            i += 1;
            continue;
        }
        let slice0: Vec<&str> = lines[i..n.min(i + 3)].iter().map(String::as_str).collect();
        if let Some((rx, bound1, n1, kc1)) = parse_cmp_with_const(&slice0)
            && i + n1 + 1 < n
            && let Some((br1_cc, arm2_lbl)) = parse_cond_branch(&lines[i + n1])
            && matches!(br1_cc, "ge" | "le")
            && let Some(arm1_lbl) = parse_uncond_branch(&lines[i + n1 + 1])
            && arm1_lbl != arm2_lbl
            && ref_counts.get(arm1_lbl).copied().unwrap_or(0) == 1
            && ref_counts.get(arm2_lbl).copied().unwrap_or(0) == 1
            && let (Some(&arm1_pos), Some(&arm2_pos)) =
                (label_pos.get(arm1_lbl), label_pos.get(arm2_lbl))
            && !dead_mask[arm1_pos]
            && !dead_mask[arm2_pos]
        {
            // Inspect arm1 block: `<assign tgt1 = bound1>; b join_lbl` (or fallthrough to join_lbl).
            let a1_body = arm1_pos + 1;
            let s1: Vec<&str> = lines[a1_body..n.min(a1_body + 4)]
                .iter()
                .map(String::as_str)
                .collect();
            let kc1_ref = kc1.as_ref().map(|(r, v)| (r.as_str(), *v));
            if let Some((tgt1, val1, na1)) = parse_clamp_arm_const_assign(&s1, kc1_ref)
                && clamp_bound_matches(val1, bound1)
            {
                let a1_term = a1_body + na1;
                let arm1_join_info = if a1_term < n {
                    if let Some(jl) = parse_uncond_branch(&lines[a1_term]) {
                        Some((jl, a1_term + 1))
                    } else {
                        parse_label_def(&lines[a1_term]).map(|jl| (jl, a1_term))
                    }
                } else {
                    None
                };
                if let Some((join_lbl, arm1_end)) = arm1_join_info {
                    let spill_slot = if i > 0
                        && let Some((smn, sreg, saddr)) = parse_frame_mem(&lines[i - 1])
                        && matches!(smn, "str" | "strh" | "strb")
                        && sreg == rx
                    {
                        Some(saddr)
                    } else {
                        None
                    };
                    // Inspect arm2 block: `[optional ldr reload]; <cmp rx, bound2>; ble/bge else_lbl; [b arm2_body_lbl]`.
                    let mut a2_body = arm2_pos + 1;
                    let mut rx_arm2 = rx.as_str();
                    if a2_body < n
                        && let Some(slot) = spill_slot
                        && let Some((lmn, lreg, laddr)) = parse_frame_mem(&lines[a2_body])
                        && matches!(lmn, "ldr" | "ldrsh" | "ldrh" | "ldrsb" | "ldrb")
                        && laddr == slot
                    {
                        rx_arm2 = lreg;
                        a2_body += 1;
                    }
                    let s2: Vec<&str> = lines[a2_body..n.min(a2_body + 3)]
                        .iter()
                        .map(String::as_str)
                        .collect();
                    let expected_br2 = if br1_cc == "ge" { "le" } else { "ge" };
                    if let Some((rx2, bound2, n2, kc2)) = parse_cmp_with_const(&s2)
                        && rx2 == rx_arm2
                        && a2_body + n2 < n
                        && let Some((br2_cc, else_lbl)) = parse_cond_branch(&lines[a2_body + n2])
                        && br2_cc == expected_br2
                    {
                        let (lo, hi) = if br1_cc == "ge" {
                            (bound1, bound2)
                        } else {
                            (bound2, bound1)
                        };
                        if let Some((sat_mn, sat_w)) = sat_op_for_bounds(lo, hi) {
                            let after_br2 = a2_body + n2 + 1;
                            // Locate arm2's clamp body (either explicit `b arm2_body_lbl` or fallthrough).
                            let (a2b_start, a2b_dead_start, arm2_hdr_end) = if after_br2 < n
                                && let Some(b_lbl) = parse_uncond_branch(&lines[after_br2])
                                && ref_counts.get(b_lbl).copied().unwrap_or(0) == 1
                                && let Some(&b_pos) = label_pos.get(b_lbl)
                            {
                                (b_pos + 1, b_pos, after_br2 + 1)
                            } else if after_br2 < n
                                && let Some(lbl) = parse_label_def(&lines[after_br2])
                                && ref_counts.get(lbl).copied().unwrap_or(0) == 0
                            {
                                (after_br2 + 1, after_br2, after_br2)
                            } else {
                                (after_br2, after_br2, after_br2)
                            };
                            if a2b_start < n && !dead_mask[a2b_dead_start] {
                                let s2a: Vec<&str> = lines[a2b_start..n.min(a2b_start + 4)]
                                    .iter()
                                    .map(String::as_str)
                                    .collect();
                                let kc2_ref = kc2.as_ref().map(|(r, v)| (r.as_str(), *v));
                                if let Some((tgt2, val2, na2)) =
                                    parse_clamp_arm_const_assign(&s2a, kc2_ref)
                                    && tgt2 == tgt1
                                    && clamp_bound_matches(val2, bound2)
                                {
                                    let a2b_term = a2b_start + na2;
                                    let a2b_end = if a2b_term < n
                                        && parse_uncond_branch(&lines[a2b_term]) == Some(join_lbl)
                                    {
                                        Some(a2b_term + 1)
                                    } else if a2b_term < n
                                        && parse_label_def(&lines[a2b_term]) == Some(join_lbl)
                                    {
                                        Some(a2b_term)
                                    } else {
                                        None
                                    };
                                    if let Some(a2b_end) = a2b_end {
                                        // Verify else_lbl path reaches join_lbl with the unclamped `rx`.
                                        let else_dead_range: Option<Option<(usize, usize)>> =
                                            if else_lbl == join_lbl {
                                                match &tgt1 {
                                                    ClampTarget::Reg(rd) if rd == &rx => Some(None),
                                                    _ => None,
                                                }
                                            } else if ref_counts.get(else_lbl).copied().unwrap_or(0)
                                                == 1
                                                && let Some(&epos) = label_pos.get(else_lbl)
                                            {
                                                let mut e = epos + 1;
                                                let ok = match_clamp_else_transfer(
                                                    &lines, &mut e, &rx, &tgt1, spill_slot,
                                                );
                                                if ok && e < n {
                                                    if parse_uncond_branch(&lines[e])
                                                        == Some(join_lbl)
                                                    {
                                                        Some(Some((epos, e + 1)))
                                                    } else if parse_label_def(&lines[e])
                                                        == Some(join_lbl)
                                                    {
                                                        Some(Some((epos, e)))
                                                    } else {
                                                        None
                                                    }
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            };

                                        if let Some(opt_else_range) = else_dead_range {
                                            let mut rep = Vec::new();
                                            match &tgt1 {
                                                ClampTarget::Reg(rd) => {
                                                    rep.push(format!(
                                                        "    {sat_mn} {rd}, #{sat_w}, {rx}"
                                                    ));
                                                }
                                                ClampTarget::FrameSlot(smn, addr) => {
                                                    rep.push(format!(
                                                        "    {sat_mn} r0, #{sat_w}, {rx}"
                                                    ));
                                                    rep.push(format!("    {smn} r0, {addr}"));
                                                }
                                            }
                                            rep.push(format!("    b {join_lbl}"));
                                            replacements.insert(i, (i + n1 + 2, rep));
                                            for d in &mut dead_mask[arm1_pos..arm1_end] {
                                                *d = true;
                                            }
                                            for d in &mut dead_mask[arm2_pos..arm2_hdr_end] {
                                                *d = true;
                                            }
                                            for d in &mut dead_mask[a2b_dead_start..a2b_end] {
                                                *d = true;
                                            }
                                            if let Some((es, ee)) = opt_else_range {
                                                for d in &mut dead_mask[es..ee] {
                                                    *d = true;
                                                }
                                            }
                                            i = i + n1 + 2;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    if replacements.is_empty() {
        return asm.to_string();
    }

    let mut kept: Vec<String> = Vec::with_capacity(n);
    let mut k = 0usize;
    while k < n {
        if let Some((end, rep)) = replacements.get(&k) {
            kept.extend(rep.iter().cloned());
            k = *end;
            continue;
        }
        if !dead_mask[k] {
            kept.push(lines[k].clone());
        }
        k += 1;
    }

    // Final cleanup: drop any `b L` immediately followed by `L:`.
    let mut out = String::with_capacity(asm.len());
    for idx in 0..kept.len() {
        if let Some(tgt) = parse_uncond_branch(&kept[idx])
            && idx + 1 < kept.len()
            && parse_label_def(&kept[idx + 1]) == Some(tgt)
        {
            continue;
        }
        out.push_str(&kept[idx]);
        out.push('\n');
    }
    out
}

/// Collapses already-IT-converted `[0, 2^k - 1]` clamps into `usat rX, #k, rX` (#292).
fn collapse_it_sat_clamps(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let n = lines.len();
    let mut out = String::with_capacity(asm.len());
    let mut i = 0usize;
    while i < n {
        if i + 5 < n
            && let Some((rx, 0)) = parse_cmp_reg_imm(lines[i])
            && lines[i + 1].trim() == "it lt"
            && lines[i + 2].trim() == format!("movlt {rx}, #0")
            && let Some((rx2, hi)) = parse_cmp_reg_imm(lines[i + 3])
            && rx2 == rx
            && lines[i + 4].trim() == "it gt"
            && lines[i + 5].trim() == format!("movgt {rx}, #{hi}")
            && let Some(("usat", k)) = sat_op_for_bounds(0, hi as i32)
        {
            let _ =
                std::fmt::Write::write_fmt(&mut out, format_args!("    usat {rx}, #{k}, {rx}\n"));
            i += 6;
            continue;
        }
        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

fn parse_zero_offset_mem(line: &str) -> Option<(&str, &str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(
        mn,
        "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb" | "str" | "strh" | "strb"
    ) {
        return None;
    }
    let (rt, addr) = rest.split_once(',')?;
    let rt = rt.trim();
    parse_arm_reg_idx(rt)?;
    let inner = addr.trim().strip_prefix('[')?.strip_suffix(']')?;
    let (rn, off) = inner.split_once(',')?;
    let rn = rn.trim();
    parse_arm_reg_idx(rn)?;
    if parse_imm_u32(off)? != 0 {
        return None;
    }
    Some((mn, rt, rn))
}

fn parse_add_sub_imm<'a>(line: &'a str, expected_mn: &str) -> Option<(&'a str, &'a str, u32)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if mn != expected_mn {
        return None;
    }
    let mut parts = rest.split(',').map(str::trim);
    let rd = parts.next()?;
    let rn = parts.next()?;
    let imm_s = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    parse_arm_reg_idx(rd)?;
    parse_arm_reg_idx(rn)?;
    let imm = parse_imm_u32(imm_s)?;
    Some((rd, rn, imm))
}

fn is_caller_saved_temp(reg: &str) -> bool {
    matches!(reg, "r0" | "r1" | "r2" | "r3")
}

/// Folds `add/sub rT, rD, #imm` followed by trailing phi-copy `mov`s (including `mov rD, rT`)
/// before an unconditional branch `b L` into in-place `add/sub rD, rD, #imm` (#297).
fn fold_in_place_phi_add_sub(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut i = 0usize;
    while i < n {
        if parse_uncond_branch(&lines[i]).is_some() {
            // Collect trailing `mov` phi copies immediately before `b L`.
            let mut mov_start = i;
            while mov_start > 0 && parse_mov_reg(&lines[mov_start - 1]).is_some() {
                mov_start -= 1;
            }
            if mov_start < i {
                // Walk backward over immediately preceding `add/sub rT, rD, #imm` instructions.
                let mut add_start = mov_start;
                while add_start > 0
                    && (parse_add_sub_imm(&lines[add_start - 1], "add").is_some()
                        || parse_add_sub_imm(&lines[add_start - 1], "sub").is_some())
                {
                    add_start -= 1;
                }
                for a_idx in add_start..mov_start {
                    let parsed = parse_add_sub_imm(&lines[a_idx], "add")
                        .map(|(d, n, im)| ("add", d.to_string(), n.to_string(), im))
                        .or_else(|| {
                            parse_add_sub_imm(&lines[a_idx], "sub")
                                .map(|(d, n, im)| ("sub", d.to_string(), n.to_string(), im))
                        });
                    let Some((mn, rt, rn, imm)) = parsed else {
                        continue;
                    };
                    if !is_caller_saved_temp(&rt) {
                        continue;
                    }
                    // Find matching `mov md, rt` in `mov_start..i` (supports both in-place
                    // `md == rn` and cross-reg `add r2, r11, #5; ...; mov r7, r2`, #363).
                    let match_info =
                        lines[mov_start..i]
                            .iter()
                            .enumerate()
                            .find_map(|(off, ml)| {
                                let (md, ms) = parse_mov_reg(ml)?;
                                (ms == rt && md != rt).then_some((mov_start + off, md.to_string()))
                            });
                    let Some((m_idx, md)) = match_info else {
                        continue;
                    };
                    let mut safe = true;
                    for (k, ml) in lines.iter().enumerate().take(i).skip(a_idx + 1) {
                        if k < mov_start {
                            let other = parse_add_sub_imm(ml, "add")
                                .or_else(|| parse_add_sub_imm(ml, "sub"));
                            if let Some((od, on, _)) = other {
                                if od == md || on == md || od == rt || on == rt {
                                    safe = false;
                                    break;
                                }
                            } else {
                                safe = false;
                                break;
                            }
                        } else if k < m_idx {
                            if let Some((od, os)) = parse_mov_reg(ml)
                                && (od == md || os == md || od == rt || os == rt)
                            {
                                safe = false;
                                break;
                            }
                        } else if k > m_idx
                            && let Some((_, os)) = parse_mov_reg(ml)
                            && os == rt
                        {
                            safe = false;
                            break;
                        }
                    }
                    if safe {
                        lines[a_idx] = format!("    {mn} {md}, {rn}, #{imm}");
                        lines[m_idx].clear();
                    }
                }
            }
        }
        i += 1;
    }
    let mut out = String::with_capacity(asm.len());
    for l in lines {
        if !l.is_empty() {
            out.push_str(&l);
            out.push('\n');
        }
    }
    out
}

/// Rotates top-tested countdown loops into bottom-tested `subs rX, rX, #imm; bne L_body`
/// loops (#291):
/// ```text
/// L_hdr:                  (ref_count == 1, only from back-edge)
///     cmp rX, #0
///     beq L_exit
/// L_body:
///     ...
///     sub rT, rX, #imm    (or `sub rX, rX, #imm`)
///     [mov rX, rT]        (rT in r0..=r3)
///     [other phi movs not touching rX or rT]
///     b L_hdr
/// L_exit:
/// ```
/// becomes:
/// ```text
/// L_hdr:
///     cmp rX, #0
///     beq L_exit
/// L_body:
///     ...
///     [other phi movs]
///     subs rX, rX, #imm
///     bne L_body
/// L_exit:
/// ```
fn rotate_countdown_loops_arm(asm: &str) -> String {
    let lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut ref_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for l in &lines {
        if let Some((_, tgt)) = parse_cond_branch(l) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        } else if let Some(tgt) = parse_uncond_branch(l) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        }
    }

    let n = lines.len();
    let mut out = String::with_capacity(asm.len());
    let mut i = 0usize;
    while i < n {
        if i + 4 < n
            && let Some(hdr_lbl) = parse_label_def(&lines[i])
            && ref_counts.get(hdr_lbl).copied().unwrap_or(0) == 1
            && let Some((rx, 0)) = parse_cmp_reg_imm(&lines[i + 1])
            && let Some(("eq", exit_lbl)) = parse_cond_branch(&lines[i + 2])
            && let Some(body_lbl) = parse_label_def(&lines[i + 3])
        {
            // Find the single back-edge `b hdr_lbl` followed by `exit_lbl:`.
            let mut back_idx = None;
            let mut scan = i + 4;
            while scan < n {
                if parse_uncond_branch(&lines[scan]) == Some(hdr_lbl) {
                    if scan + 1 < n && parse_label_def(&lines[scan + 1]) == Some(exit_lbl) {
                        back_idx = Some(scan);
                    }
                    break;
                }
                if parse_label_def(&lines[scan]) == Some(exit_lbl) {
                    break;
                }
                scan += 1;
            }
            if let Some(b_idx) = back_idx {
                // Walk backward over trailing `mov` phi copies right before `b hdr_lbl`.
                let mut k = b_idx;
                while k > i + 4 && parse_mov_reg(&lines[k - 1]).is_some() {
                    k -= 1;
                }
                // Check if `lines[k - 1]` is `sub rT, rX, #imm`.
                if k > i + 4
                    && let Some((rt, srn, imm)) = parse_add_sub_imm(&lines[k - 1], "sub")
                    && srn == rx
                    && crate::asm::encode_thumb_mod_imm(imm).is_some()
                    && (rt == rx || is_caller_saved_temp(rt))
                {
                    let mut saw_rx_copy = rt == rx;
                    let mut other_movs: Vec<&str> = Vec::new();
                    let mut ok = true;
                    for ml in &lines[k..b_idx] {
                        let Some((md, ms)) = parse_mov_reg(ml) else {
                            ok = false;
                            break;
                        };
                        if md == rx && ms == rt && !saw_rx_copy {
                            saw_rx_copy = true;
                            continue;
                        }
                        if md == rx || ms == rx || (rt != rx && (md == rt || ms == rt)) {
                            ok = false;
                            break;
                        }
                        other_movs.push(ml.as_str());
                    }
                    if ok && saw_rx_copy {
                        // Emit header guard + body up to `sub` + other phi movs + `subs` + `bne body_lbl`.
                        for l in &lines[i..k - 1] {
                            out.push_str(l);
                            out.push('\n');
                        }
                        for ml in other_movs {
                            out.push_str(ml);
                            out.push('\n');
                        }
                        let _ = std::fmt::Write::write_fmt(
                            &mut out,
                            format_args!("    subs {rx}, {rx}, #{imm}\n    bne {body_lbl}\n"),
                        );
                        i = b_idx + 1;
                        continue;
                    }
                }
            }
        }
        out.push_str(&lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

/// Folds sequential `ldr/str rt, [rn, #0]; add rn, rn, #imm` into T3 post-increment
/// `ldr/str rt, [rn], #imm` and folds countdown `sub` + `cmp #0` + `bne`/`beq` into
/// `subs` + `bne`/`beq` (#291).
fn fold_post_inc_and_subs_bne(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let n = lines.len();
    let mut out = String::with_capacity(asm.len());
    let mut i = 0usize;
    while i < n {
        // 1. Post-increment addressing:
        //    `ldr/str rt, [rn, #0]` + `add rn, rn, #imm` -> `ldr/str rt, [rn], #imm`
        if i + 1 < n
            && let Some((mn, rt, rn)) = parse_zero_offset_mem(lines[i])
            && rt != rn
            && rn != "r9"
            && let Some((ard, arn, step)) = parse_add_sub_imm(lines[i + 1], "add")
            && ard == rn
            && arn == rn
            && step <= 255
        {
            let _ = std::fmt::Write::write_fmt(
                &mut out,
                format_args!("    {mn} {rt}, [{rn}], #{step}\n"),
            );
            i += 2;
            continue;
        }

        // 2a. Direct countdown: `sub rX, rX, #imm` + `cmp rX, #0` + `bne|beq L`
        if i + 2 < n
            && let Some((rd, rn, imm)) = parse_add_sub_imm(lines[i], "sub")
            && rd == rn
            && crate::asm::encode_thumb_mod_imm(imm).is_some()
            && parse_cmp_reg_imm(lines[i + 1]) == Some((rd, 0))
            && let Some((cc, tgt)) = parse_cond_branch(lines[i + 2])
            && matches!(cc, "ne" | "eq")
        {
            let _ = std::fmt::Write::write_fmt(
                &mut out,
                format_args!("    subs {rd}, {rd}, #{imm}\n    b{cc} {tgt}\n"),
            );
            i += 3;
            continue;
        }

        // 2b. Countdown with phi copy before cmp:
        //     `sub rT, rX, #imm` + `mov rX, rT` + `cmp rX, #0` + `bne|beq L`
        //     OR `sub rT, rX, #imm` + `cmp rT, #0` + `mov rX, rT` + `bne|beq L`
        if i + 3 < n
            && let Some((rt, rx, imm)) = parse_add_sub_imm(lines[i], "sub")
            && rt != rx
            && is_caller_saved_temp(rt)
            && crate::asm::encode_thumb_mod_imm(imm).is_some()
            && let Some((cc, tgt)) = parse_cond_branch(lines[i + 3])
            && matches!(cc, "ne" | "eq")
        {
            let form1 = parse_mov_reg(lines[i + 1]) == Some((rx, rt))
                && parse_cmp_reg_imm(lines[i + 2]) == Some((rx, 0));
            let form2 = parse_cmp_reg_imm(lines[i + 1]) == Some((rt, 0))
                && parse_mov_reg(lines[i + 2]) == Some((rx, rt));
            if form1 || form2 {
                let _ = std::fmt::Write::write_fmt(
                    &mut out,
                    format_args!("    subs {rx}, {rx}, #{imm}\n    b{cc} {tgt}\n"),
                );
                i += 4;
                continue;
            }
        }

        out.push_str(lines[i]);
        out.push('\n');
        i += 1;
    }
    out
}

fn if_convert_it_clamps(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();

    // Run up to 2 iterations so inner clamp arm collapses first, then outer clamp arm merges.
    for _round in 0..2 {
        let mut ref_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut lbl_pos: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for (idx, l) in lines.iter().enumerate() {
            if let Some(lbl) = parse_label_def(l) {
                lbl_pos.insert(lbl.to_string(), idx);
            } else if let Some((_, tgt)) = parse_cond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            } else if let Some(tgt) = parse_uncond_branch(l) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }
        let mut dead_lines = vec![false; lines.len()];

        let mut next_lines: Vec<String> = Vec::with_capacity(lines.len());
        let mut changed = false;
        let n = lines.len();
        let mut i = 0usize;
        while i < n {
            if dead_lines[i] {
                i += 1;
                continue;
            }
            // Pattern C (#344): out-of-line 1-assign cold side-arm placed after L_join by #327:
            //   b<cc> L_arm; L_join: ... ; L_arm: <simple reg assign>; b L_join
            if i + 1 < n
                && let Some((cc, arm_lbl)) = parse_cond_branch(&lines[i])
                && let Some(join_lbl) = parse_label_def(&lines[i + 1])
                && ref_counts.get(arm_lbl).copied().unwrap_or(0) == 1
                && let Some(&apos) = lbl_pos.get(arm_lbl)
                && apos > i + 1
                && !dead_lines[apos]
            {
                let sl: Vec<&str> = lines[apos + 1..n.min(apos + 3)]
                    .iter()
                    .map(String::as_str)
                    .collect();
                if let Some((rd, rhs, consumed, _)) = parse_simple_reg_assign(&sl)
                    && apos + 1 + consumed < n
                    && parse_uncond_branch(&lines[apos + 1 + consumed]) == Some(join_lbl)
                {
                    next_lines.push(format!("    it {cc}"));
                    next_lines.push(format!("    mov{cc} {rd}, {rhs}"));
                    for d in &mut dead_lines[apos..=apos + 1 + consumed] {
                        *d = true;
                    }
                    i += 1;
                    changed = true;
                    continue;
                }
            }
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

    #[test]
    fn issue292_strips_redundant_sxt_after_ldrsh_ldrsb_and_collapses_ssat_usat() {
        let asm = "\
    ldrsh r0, [r5, r2, lsl #1]\n\
    sxth r0, r0\n\
    ldrsb r1, [r5, r3]\n\
    sxtb r1, r1\n\
    movw r1, #0x8000\n\
    movt r1, #0xFFFF\n\
    cmp r4, r1\n\
    bge __bb2\n\
__bb1:\n\
    movw r0, #0x8000\n\
    movt r0, #0xFFFF\n\
    mov r4, r0\n\
    b __bb5\n\
__bb2:\n\
    movw r1, #0x7FFF\n\
    cmp r4, r1\n\
    ble __bb4\n\
__bb3:\n\
    movw r0, #0x7FFF\n\
    mov r4, r0\n\
    b __bb5\n\
__bb4:\n\
__bb5:\n\
    cmp r6, #0\n\
    bge __bb7\n\
__bb6:\n\
    movs r0, #0\n\
    mov r6, r0\n\
    b __bb10\n\
__bb7:\n\
    cmp r6, #255\n\
    ble __bb9\n\
__bb8:\n\
    movs r0, #255\n\
    mov r6, r0\n\
    b __bb10\n\
__bb9:\n\
__bb10:\n";
        let opt = peephole_arm(asm);
        assert!(!opt.contains("sxth"), "opt:\n{opt}");
        assert!(!opt.contains("sxtb"), "opt:\n{opt}");
        assert!(opt.contains("ssat r4, #16, r4"), "opt:\n{opt}");
        assert!(opt.contains("usat r6, #8, r6"), "opt:\n{opt}");
    }

    #[test]
    fn issue291_folds_post_increment_and_subs_bne() {
        let asm = "\
__lp:\n\
    ldr r0, [r4, #0]\n\
    add r4, r4, #4\n\
    str r0, [r5, #0]\n\
    add r5, r5, #4\n\
    sub r3, r6, #1\n\
    mov r6, r3\n\
    cmp r6, #0\n\
    bne __lp\n";
        let opt = peephole_arm(asm);
        assert!(opt.contains("ldr r0, [r4], #4"), "opt:\n{opt}");
        assert!(opt.contains("str r0, [r5], #4"), "opt:\n{opt}");
        assert!(opt.contains("subs r6, r6, #1\n    bne __lp"), "opt:\n{opt}");
        assert!(!opt.contains("cmp r6, #0"), "opt:\n{opt}");
    }

    #[test]
    fn issue296_out_of_order_ssat31_and_store_to_reload_across_movs() {
        let asm = "\
    cmp r5, #3221225472\n\
    bge __bb6\n\
    b __bb5\n\
__bb6:\n\
    movw r1, #0xFFFF\n\
    movt r1, #0x3FFF\n\
    cmp r5, r1\n\
    ble __bb9\n\
    b __bb7\n\
__bb5:\n\
    movw r0, #0x0000\n\
    movt r0, #0xC000\n\
    mov r5, r0\n\
    b __bb9\n\
__bb7:\n\
    movw r0, #0xFFFF\n\
    movt r0, #0x3FFF\n\
    mov r5, r0\n\
    b __bb9\n\
__bb9:\n\
    strb r0, [r9, #210]\n\
    mov r5, r8\n\
    mov r4, r3\n\
    mov r7, r2\n\
    ldrb r0, [r9, #210]\n\
    mov r6, r0\n";
        let opt = peephole_arm(asm);
        assert!(opt.contains("ssat r5, #31, r5"), "opt:\n{opt}");
        assert!(!opt.contains("bge __bb6"), "opt:\n{opt}");
        assert!(!opt.contains("ldrb r0, [r9, #210]"), "opt:\n{opt}");
    }

    #[test]
    fn issue297_eliminates_dead_r9_store_folds_in_place_phi_add_and_inlined_ssat16() {
        let asm = "\
// fn sdm_loop\n\
__bb13:\n\
    add r2, r7, #1\n\
    add r0, r6, #1\n\
    str r0, [r9, #228]\n\
    mov r5, r8\n\
    mov r4, r3\n\
    mov r7, r2\n\
    mov r6, r0\n\
    b __bb5\n\
__clamp:\n\
    movw r1, #0x8000\n\
    movt r1, #0xFFFF\n\
    cmp r4, r1\n\
    bge __c2\n\
__c1:\n\
    movw r3, #0x8000\n\
    mov r5, r3\n\
    b __c5\n\
__c2:\n\
    movw r1, #0x7FFF\n\
    cmp r4, r1\n\
    ble __c4\n\
__c3:\n\
    movw r3, #0x7FFF\n\
    mov r5, r3\n\
    b __c5\n\
__c4:\n\
    uxth r5, r4\n\
__c5:\n";
        let opt = peephole_arm(asm);
        assert!(!opt.contains("str r0, [r9, #228]"), "opt:\n{opt}");
        assert!(opt.contains("add r7, r7, #1"), "opt:\n{opt}");
        assert!(opt.contains("add r6, r6, #1"), "opt:\n{opt}");
        assert!(!opt.contains("mov r7, r2"), "opt:\n{opt}");
        assert!(!opt.contains("mov r6, r0"), "opt:\n{opt}");
        assert!(opt.contains("ssat r5, #16, r4"), "opt:\n{opt}");
    }

    #[test]
    fn issue302_ssat31_across_spill_reload_and_core1_bb9_mov_ping_pong() {
        let asm = "\
__f__bb5:\n\
    ldr r0, [r9, #340]\n\
    rsb r3, r4, r0, lsl #1\n\
    str r3, [r9, #340]\n\
    cmp r3, #3221225472\n\
    bge __f__bb9\n\
__f__bb8:\n\
    movw r0, #0x0000\n\
    movt r0, #0xC000\n\
    mov r4, r0\n\
    b __f__bb12\n\
__f__bb9:\n\
    ldr r3, [r9, #340]\n\
    movw r1, #0xFFFF\n\
    movt r1, #0x3FFF\n\
    cmp r3, r1\n\
    ble __f__bb11\n\
__f__bb10:\n\
    movw r0, #0xFFFF\n\
    movt r0, #0x3FFF\n\
    mov r4, r0\n\
    b __f__bb12\n\
__f__bb11:\n\
    ldr r3, [r9, #340]\n\
    mov r4, r3\n\
__f__bb12:\n\
    uxth r0, r4\n\
    lsr r3, r0, #13\n\
    uxth r0, r3\n\
    mov r3, r0\n\
    uxtb r0, r3\n\
    add r3, r0, #1\n\
    ldr r1, [r9, #484]\n\
    uxtb r0, r3\n\
    ldrb r3, [r1, r0]\n\
    uxth r0, r4\n\
    pop {r4, pc}\n";
        let opt = peephole_arm(asm);
        assert!(
            opt.contains("ssat r4, #31, r3"),
            "issue #302: expected ssat #31 collapse across str/ldr reload:\n{opt}"
        );
        assert!(
            !opt.contains("mov r0, r3\n    mov r3, r0"),
            "issue #302: expected zero mov ping-pong:\n{opt}"
        );
        assert!(
            (opt.contains("add r3, r3, #1") || opt.contains("lsr r0, r0, #13"))
                && opt.contains("ldrb r3, [r1, r3]")
                && !opt.contains("mov r0, r3")
                && !opt.contains("mov r3, r0"),
            "issue #302: expected dead mov forwarding in bb9:\n{opt}"
        );
    }

    #[test]
    fn issue305_cse_same_bb_frame_loads_and_drop_dead_store() {
        let asm = "\
// fn render_voice_mix
__mix__bb12:\n\
    ldr r1, [r9, #376]\n\
    ldr r2, [r1, r4, lsl #2]\n\
    smlawb r3, r12, r5, r2\n\
    ldr r1, [r9, #376]\n\
    str r3, [r1, r4, lsl #2]\n\
    ldr r1, [r9, #380]\n\
    ldr r3, [r1, r4, lsl #2]\n\
    ldr r0, [r9, #356]\n\
    smlawb r3, r0, r5, r3\n\
    ldr r1, [r9, #380]\n\
    str r3, [r1, r4, lsl #2]\n\
    pop {r4, r5, pc}\n";
        let opt = peephole_arm(asm);
        assert_eq!(
            opt.matches("ldr r1, [r9, #376]").count(),
            1,
            "issue #305: redundant ldr r1, [r9, #376] should be elided:\n{opt}"
        );
        assert_eq!(
            opt.matches("ldr r1, [r9, #380]").count(),
            1,
            "issue #305: redundant ldr r1, [r9, #380] should be elided:\n{opt}"
        );
    }

    #[test]
    fn issues328_330_331_dead_priv_ssa_store_and_dsp_fusions() {
        let asm = "\
// fn reverb_step [r9_vals: 180..400]
__reverb_step_0__bb0:\n\
    str r1, [r9, #12]\n\
    bl __helper_1\n\
    lsl r3, r0, #1\n\
    sub r10, r3, r4\n\
    asr r3, r10, #8\n\
    str r3, [r9, #360]\n\
    mov r0, r3\n\
    ssat r0, #16, r0\n\
    smulwb r1, r12, r5\n\
    add r3, r4, r1\n\
__reverb_step_0__bb1:\n\
    mov r0, r3\n\
    pop {r4, r5, pc}\n";
        let opt = peephole_arm(asm);
        assert!(
            opt.contains("str r1, [r9, #12]"),
            "callee overflow arg store outside [r9_vals] must be preserved:\n{opt}"
        );
        assert!(
            !opt.contains("str r3, [r9, #360]"),
            "issues #330/#331: dead private SSA store inside [r9_vals] should be dropped:\n{opt}"
        );
        assert!(
            opt.contains("rsb r10, r4, r0, lsl #1"),
            "issue #330: expected lsl+sub -> rsb fusion:\n{opt}"
        );
        assert!(
            opt.contains("ssat r0, #16, r10, asr #8"),
            "issues #330/#331: expected asr+mov+ssat -> ssat ..., asr #8 fusion:\n{opt}"
        );
        assert!(
            opt.contains("smlawb r3, r12, r5, r4"),
            "issue #328: expected smulwb+add -> smlawb fusion before internal __bb label:\n{opt}"
        );
    }

    #[test]
    fn issues335_to_339_cfg_dse_coalesce_retarget_and_spin_loop() {
        let asm = "\
// fn svf_and_mix [r9_vals: 180..400]
__svf_and_mix_0__bb5:\n\
    ldr r3, [r9, #360]\n\
    smulwb r0, r12, r5\n\
    mov r1, r0\n\
    add r3, r3, r1\n\
    str r3, [r2, #0]\n\
    ldr r0, [r9, #356]\n\
    uxth r3, r6\n\
    mov r6, r3\n\
    ubfx r3, r4, #0, #15\n\
    mov r7, r3\n\
    b __svf_and_mix_0__bb17\n\
__svf_and_mix_0__bb17:\n\
    asr r3, r10, #8\n\
    str r3, [r9, #360]\n\
    mov r0, r3\n\
    ssat r0, #16, r0\n\
    mov r3, r0\n\
    strh r3, [r8, #0]\n\
    pop {r4, r5, r6, r7, pc}\n\
// fn catmull_bb45 [r9_vals: 180..320]
__catmull_bb45_1__bb45:\n\
    ldrsh r0, [r12, #2]\n\
    str r0, [r9, #192]\n\
    str r3, [r9, #184]\n\
    ldrsh r3, [r12, #6]\n\
    ldr r0, [r9, #192]\n\
    str r0, [r9, #184]\n\
    str r3, [r9, #192]\n\
__catmull_bb45_1__bb43:\n\
    ldr r3, [r9, #184]\n\
    ldr r12, [r9, #192]\n\
    add r0, r3, r12\n\
    pop {pc}\n\
// fn spin_poll [r9_vals: 0..0]
__spin_poll_2__bb5:\n\
    ldr r3, [r4, #0]\n\
    tst r3, #256\n\
    beq __spin_poll_2__bb4\n\
    b __spin_poll_2__bb5\n\
__spin_poll_2__bb6:\n\
    movs r0, #1\n\
    pop {pc}\n\
__spin_poll_2__bb4:\n\
    movs r0, #0\n\
    pop {pc}\n";
        let opt = peephole_arm(asm);
        assert!(
            opt.contains("smlawb r3, r12, r5, r3"),
            "issue #335: expected smulwb+mov+add -> smlawb:\n{opt}"
        );
        assert!(
            !opt.contains("str r3, [r9, #360]")
                && (opt.contains("ssat r0, #16, r10, asr #8")
                    || opt.contains("ssat r3, #16, r10, asr #8")),
            "issue #336: expected CFG DSE of reused [r9, #360] + ssat ..., asr #8:\n{opt}"
        );
        assert!(
            !opt.contains("str r3, [r9, #184]")
                && !opt.contains("ldr r0, [r9, #192]")
                && opt.contains("str r0, [r9, #184]"),
            "issue #337: expected dead str #184 dropped and #192->#184 copy coalesced:\n{opt}"
        );
        assert!(
            opt.contains("uxth r6, r6") && opt.contains("ubfx r7, r4, #0, #15"),
            "issue #338: expected direct destination retargeting for uxth/ubfx:\n{opt}"
        );
        assert!(
            opt.contains("bne __spin_poll_2__bb5"),
            "issue #339: expected inverted self-loop bne __spin_poll_2__bb5:\n{opt}"
        );
    }

    #[test]
    fn issues344_345_it_clamp_after_cfg_dse_and_smull_smlal_mov_forwarding() {
        let asm = "\
// fn sdm_and_svf [r9_vals: 180..240]
__sdm_and_svf_0__bb14:\n\
    cmp r6, #1\n\
    bge __sdm_and_svf_0__bb16\n\
__sdm_and_svf_0__bb15:\n\
    movs r0, #1\n\
    str r0, [r9, #200]\n\
    mov r6, r0\n\
__sdm_and_svf_0__bb16:\n\
    cmp r6, #124\n\
    ble __sdm_and_svf_0__bb19\n\
__sdm_and_svf_0__bb17:\n\
    movs r0, #124\n\
    str r0, [r9, #204]\n\
    mov r6, r0\n\
__sdm_and_svf_0__bb19:\n\
    ldr r0, [r9, #364]\n\
    mov r1, r4\n\
    mov r2, r7\n\
    smull r12, r0, r0, r1\n\
    smlal r12, r0, r2, r3\n\
    pop {r4, r6, r7, pc}\n";
        let opt = peephole_arm(asm);
        assert!(
            opt.contains("it lt\n    movlt r6, #1") && opt.contains("it gt\n    movgt r6, #124"),
            "issue #344: expected IT if-conversion of clamp arms after CFG DSE:\n{opt}"
        );
        assert!(
            opt.contains("smull r12, r0, r0, r4")
                && opt.contains("smlal r12, r0, r7, r3")
                && !opt.contains("mov r1, r4")
                && !opt.contains("mov r2, r7"),
            "issue #345: expected mov forwarding directly into smull/smlal:\n{opt}"
        );
    }
}
