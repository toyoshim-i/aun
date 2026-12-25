//! Two-pass ARMv8-M Mainline (Thumb-2) assembler for Cortex-M33 (RP2350 / Pico 2).
//!
//! Emits real little-endian Thumb-2 machine code, supports XIP Flash + SRAM-resident
//! code sections (`VMA != LMA`), and packages output through `aun-link` into ELF32
//! (`EM_ARM`), flat `.bin`, and optional RP2350 `.uf2`.

use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone)]
pub struct ArmAssembled {
    pub bin: Vec<u8>,
    pub uf2: Option<Vec<u8>>,
    pub elf_bytes: Vec<u8>,
    pub symbols: BTreeMap<String, u32>,
    pub xip_bytes: u32,
    pub sram_code_bytes: u32,
}

fn strip_comment(line: &str) -> &str {
    if let Some(i) = line.find("//") {
        &line[..i]
    } else if let Some(i) = line.find(';') {
        &line[..i]
    } else {
        line
    }
}

fn split_operands(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        match ch {
            '[' | '{' | '(' => {
                depth += 1;
                cur.push(ch);
            }
            ']' | '}' | ')' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

fn parse_reg(tok: &str) -> Option<u16> {
    match tok.trim().to_ascii_lowercase().as_str() {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        "r4" => Some(4),
        "r5" => Some(5),
        "r6" => Some(6),
        "r7" => Some(7),
        "r8" => Some(8),
        "r9" | "sb" => Some(9),
        "r10" | "sl" => Some(10),
        "r11" | "fp" => Some(11),
        "r12" | "ip" => Some(12),
        "r13" | "sp" => Some(13),
        "r14" | "lr" => Some(14),
        "r15" | "pc" => Some(15),
        _ => None,
    }
}

fn parse_reg_list(tok: &str) -> Result<u16, String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| format!("expected register list `{{...}}`, got `{t}`"))?;
    let mut mask = 0u16;
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let ra = parse_reg(a).ok_or_else(|| format!("invalid register `{a}`"))?;
            let rb = parse_reg(b).ok_or_else(|| format!("invalid register `{b}`"))?;
            for r in ra..=rb {
                mask |= 1u16 << r;
            }
        } else {
            let r = parse_reg(p).ok_or_else(|| format!("invalid register `{p}`"))?;
            mask |= 1u16 << r;
        }
    }
    Ok(mask)
}

fn eval_atom(tok: &str, pc: u32, syms: &HashMap<String, u32>) -> Option<i64> {
    let t = tok.trim().trim_start_matches('#');
    if t.is_empty() {
        return None;
    }
    if t == "." {
        return Some(pc as i64);
    }
    if let Some(inner) = t.strip_prefix(":lower16:") {
        return eval_expr_opt(inner, pc, syms).map(|v| (v as u32 & 0xFFFF) as i64);
    }
    if let Some(inner) = t.strip_prefix(":upper16:") {
        return eval_expr_opt(inner, pc, syms).map(|v| ((v as u32 >> 16) & 0xFFFF) as i64);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u64::from_str_radix(hex, 16).ok().map(|v| v as i64);
    }
    if let Some(hex) = t.strip_prefix('$') {
        return u64::from_str_radix(hex, 16).ok().map(|v| v as i64);
    }
    if let Ok(n) = t.parse::<i64>() {
        return Some(n);
    }
    syms.get(t).map(|&v| v as i64)
}

fn eval_expr_opt(expr: &str, pc: u32, syms: &HashMap<String, u32>) -> Option<i64> {
    let mut e = expr.trim().trim_start_matches('#').trim();
    if e.is_empty() {
        return None;
    }
    while e.starts_with('(') && e.ends_with(')') {
        let mut depth = 0i32;
        let mut wraps = true;
        for (idx, b) in e.bytes().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 && idx + 1 < e.len() {
                        wraps = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps && depth == 0 {
            e = e[1..e.len() - 1].trim();
        } else {
            break;
        }
    }
    if e.starts_with(":lower16:") || e.starts_with(":upper16:") {
        return eval_atom(e, pc, syms);
    }
    if let Some(rest) = e.strip_prefix('-')
        && let Some(v) = eval_expr_opt(rest, pc, syms)
    {
        return Some(-v);
    }
    let bytes = e.as_bytes();
    let mut depth = 0i32;
    for i in (1..bytes.len()).rev() {
        match bytes[i] {
            b')' => depth += 1,
            b'(' => depth -= 1,
            b'|' if depth == 0 => {
                let l = eval_expr_opt(&e[..i], pc, syms)?;
                let r = eval_expr_opt(&e[i + 1..], pc, syms)?;
                return Some(l | r);
            }
            b'+' if depth == 0 => {
                let l = eval_expr_opt(&e[..i], pc, syms)?;
                let r = eval_expr_opt(&e[i + 1..], pc, syms)?;
                return Some(l.wrapping_add(r));
            }
            b'-' if depth == 0 => {
                let l = eval_expr_opt(&e[..i], pc, syms)?;
                let r = eval_expr_opt(&e[i + 1..], pc, syms)?;
                return Some(l.wrapping_sub(r));
            }
            _ => {}
        }
    }
    depth = 0;
    for i in (1..bytes.len()).rev() {
        match bytes[i] {
            b')' => depth += 1,
            b'(' => depth -= 1,
            b'/' if depth == 0 => {
                let l = eval_expr_opt(&e[..i], pc, syms)?;
                let r = eval_expr_opt(&e[i + 1..], pc, syms)?;
                if r == 0 {
                    return None;
                }
                return Some(l / r);
            }
            _ => {}
        }
    }
    eval_atom(e, pc, syms)
}

fn emit_hw(out: &mut Vec<u8>, hw: u16) {
    out.extend_from_slice(&hw.to_le_bytes());
}

fn emit_t32(out: &mut Vec<u8>, hw1: u16, hw2: u16) {
    emit_hw(out, hw1);
    emit_hw(out, hw2);
}

fn try_parse_reg_mem_operand(
    tok: &str,
    pc: u32,
    syms: &HashMap<String, u32>,
) -> Result<Option<(u16, u16, u16)>, String> {
    let t = tok.trim();
    let Some(inner) = t.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else {
        return Ok(None);
    };
    let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let Some(rn) = parse_reg(parts[0]) else {
        return Ok(None);
    };
    let Some(rm) = parse_reg(parts[1]) else {
        return Ok(None);
    };
    let shift = if let Some(sh) = parts.get(2) {
        let s_lo = sh.to_ascii_lowercase();
        let rest = s_lo
            .strip_prefix("lsl")
            .ok_or_else(|| format!("expected `lsl #imm2` in `{t}`"))?
            .trim();
        let v = eval_expr_opt(rest, pc, syms)
            .ok_or_else(|| format!("cannot evaluate shift in `{t}`"))?;
        if !(0..=3).contains(&v) {
            return Err(format!("Thumb-2 register-offset shift {v} out of 0..=3"));
        }
        v as u16
    } else {
        0
    };
    Ok(Some((rn, rm, shift)))
}

fn parse_mem_operand(
    tok: &str,
    pc: u32,
    syms: &HashMap<String, u32>,
) -> Result<(u16, u16), String> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("expected memory operand `[Rn, #imm]`, got `{t}`"))?;
    let parts: Vec<&str> = inner.split(',').map(|s| s.trim()).collect();
    let rn = parse_reg(parts[0]).ok_or_else(|| format!("invalid base register `{}`", parts[0]))?;
    let imm = if parts.len() >= 2 {
        let v = eval_expr_opt(parts[1], pc, syms)
            .ok_or_else(|| format!("cannot evaluate memory offset `{}`", parts[1]))?;
        if !(0..=4095).contains(&v) {
            return Err(format!("Thumb-2 memory offset {v} out of range 0..=4095"));
        }
        v as u16
    } else {
        0
    };
    Ok((rn, imm))
}

/// Encodes a 32-bit constant as a 12-bit Thumb-2 modified immediate (`i:imm3:imm8`),
/// matching ARMv8-M `ThumbExpandImm` (#291).
pub(crate) fn encode_thumb_mod_imm(v: u32) -> Option<u16> {
    if v <= 0xFF {
        return Some(v as u16);
    }
    let b0 = v & 0xFF;
    if b0 != 0 && v == (b0 | (b0 << 16)) {
        return Some(0x100 | b0 as u16);
    }
    let b1 = (v >> 8) & 0xFF;
    if b1 != 0 && v == ((b1 << 8) | (b1 << 24)) {
        return Some(0x200 | b1 as u16);
    }
    if b0 != 0 && v == b0.wrapping_mul(0x0101_0101) {
        return Some(0x300 | b0 as u16);
    }
    for rot in 8u32..=31 {
        let unrot = v.rotate_left(rot);
        if (unrot & 0xFFFF_FF80) == 0x80 {
            return Some(((rot as u16) << 7) | ((unrot & 0x7F) as u16));
        }
    }
    None
}

fn emit_mod_imm_dp(out: &mut Vec<u8>, hw1_base: u16, rn: u16, rd: u16, imm12: u16) {
    let i = (imm12 >> 11) & 1;
    let imm3 = (imm12 >> 8) & 0x7;
    let imm8 = imm12 & 0xFF;
    emit_t32(
        out,
        hw1_base | (i << 10) | rn,
        (imm3 << 12) | (rd << 8) | imm8,
    );
}

fn cond_code(cc: &str) -> Option<u16> {
    match cc {
        "EQ" => Some(0x0),
        "NE" => Some(0x1),
        "CS" | "HS" => Some(0x2),
        "CC" | "LO" => Some(0x3),
        "MI" => Some(0x4),
        "PL" => Some(0x5),
        "VS" => Some(0x6),
        "VC" => Some(0x7),
        "HI" => Some(0x8),
        "LS" => Some(0x9),
        "GE" => Some(0xA),
        "LT" => Some(0xB),
        "GT" => Some(0xC),
        "LE" => Some(0xD),
        _ => None,
    }
}

fn parse_dp_shift(s: &str, pc: u32, syms: &HashMap<String, u32>) -> Result<(u16, u16), String> {
    let t = s.trim();
    if t.is_empty() {
        return Ok((0, 0));
    }
    let up = t.to_ascii_uppercase();
    let (stype, rest) = if let Some(r) = up.strip_prefix("LSL") {
        (0u16, r)
    } else if let Some(r) = up.strip_prefix("LSR") {
        (1u16, r)
    } else if let Some(r) = up.strip_prefix("ASR") {
        (2u16, r)
    } else {
        return Err(format!("expected `lsl|lsr|asr #imm` shift, got `{t}`"));
    };
    let imm_str = rest.trim().strip_prefix('#').unwrap_or(rest.trim());
    let sh = eval_expr_opt(imm_str, pc, syms)
        .ok_or_else(|| format!("cannot resolve shift immediate `{t}`"))?;
    if !(0..=31).contains(&sh) {
        return Err(format!("shift amount {sh} out of range 0..=31 in `{t}`"));
    }
    Ok((stype, sh as u16))
}

fn encode_dp_shifted_hw2(rd: u16, rm: u16, stype: u16, sh: u16) -> u16 {
    let imm3 = (sh >> 2) & 0x7;
    let imm2 = sh & 0x3;
    (imm3 << 12) | (rd << 8) | (imm2 << 6) | ((stype & 3) << 4) | rm
}

fn encode_inst(
    mnem: &str,
    ops: &[String],
    pc: u32,
    syms: &HashMap<String, u32>,
    pass2: bool,
    narrow_branch: bool,
) -> Result<Vec<u8>, String> {
    let up = mnem.to_ascii_uppercase();
    let force_wide = up.ends_with(".W");
    let base = up.strip_suffix(".W").unwrap_or(&up);
    let mut out = Vec::with_capacity(4);
    let o0 = ops.first().map(String::as_str).unwrap_or("");
    let o1 = ops.get(1).map(String::as_str).unwrap_or("");
    let o2 = ops.get(2).map(String::as_str).unwrap_or("");
    let o3 = ops.get(3).map(String::as_str).unwrap_or("");

    match base {
        "NOP" => emit_hw(&mut out, 0xBF00),
        "YIELD" => emit_hw(&mut out, 0xBF10),
        "WFE" => emit_hw(&mut out, 0xBF20),
        "WFI" => emit_hw(&mut out, 0xBF30),
        "SEV" => emit_hw(&mut out, 0xBF40),
        "DSB" => emit_t32(&mut out, 0xF3BF, 0x8F4F),
        "DMB" => emit_t32(&mut out, 0xF3BF, 0x8F5F),
        "ISB" => emit_t32(&mut out, 0xF3BF, 0x8F6F),
        "CPSID" => emit_hw(&mut out, 0xB672),
        "CPSIE" => emit_hw(&mut out, 0xB662),
        "PUSH" => {
            let mask = parse_reg_list(o0)?;
            if mask == 0 {
                return Err("PUSH register list cannot be empty".to_string());
            }
            if (mask & !0x40FF) == 0 {
                // 16-bit T1 PUSH: supports {r0-r7, lr} including single-register `push {lr}` (0xB500).
                emit_hw(&mut out, 0xB400 | ((mask >> 6) & 0x0100) | (mask & 0x00FF));
            } else if mask.count_ones() == 1 {
                // 32-bit T3 PUSH (STR Rt, [SP, #-4]!): avoids UNPREDICTABLE 1-reg T2 encoding.
                let rt = mask.trailing_zeros() as u16;
                emit_t32(&mut out, 0xF84D, (rt << 12) | 0x0D04);
            } else {
                emit_t32(&mut out, 0xE92D, mask);
            }
        }
        "POP" => {
            let mask = parse_reg_list(o0)?;
            if mask == 0 {
                return Err("POP register list cannot be empty".to_string());
            }
            if (mask & !0x80FF) == 0 {
                // 16-bit T1 POP: supports {r0-r7, pc} including single-register `pop {pc}` (0xBD00).
                emit_hw(&mut out, 0xBC00 | ((mask >> 7) & 0x0100) | (mask & 0x00FF));
            } else if mask.count_ones() == 1 {
                // 32-bit T3 POP (LDR Rt, [SP], #4): avoids UNPREDICTABLE 1-reg T2 encoding.
                let rt = mask.trailing_zeros() as u16;
                emit_t32(&mut out, 0xF85D, (rt << 12) | 0x0B04);
            } else {
                emit_t32(&mut out, 0xE8BD, mask);
            }
        }
        "STMIA" | "STM" => {
            let writeback = o0.trim().ends_with('!');
            let rn_tok = o0.trim().trim_end_matches('!');
            let rn = parse_reg(rn_tok)
                .ok_or_else(|| format!("STMIA expects base register, got `{o0}`"))?;
            let mask = parse_reg_list(o1)?;
            if mask == 0 {
                return Err("STMIA register list cannot be empty".to_string());
            }
            if !force_wide && writeback && rn <= 7 && (mask & !0x00FF) == 0 {
                // 16-bit T1 STMIA Rn!, {r0-r7}
                emit_hw(&mut out, 0xC000 | (rn << 8) | (mask & 0x00FF));
            } else {
                if mask.count_ones() < 2 {
                    return Err("32-bit T2 STMIA.W requires at least 2 registers".to_string());
                }
                emit_t32(&mut out, 0xE880 | (u16::from(writeback) << 5) | rn, mask);
            }
        }
        "LDMIA" | "LDM" => {
            let writeback = o0.trim().ends_with('!');
            let rn_tok = o0.trim().trim_end_matches('!');
            let rn = parse_reg(rn_tok)
                .ok_or_else(|| format!("LDMIA expects base register, got `{o0}`"))?;
            let mask = parse_reg_list(o1)?;
            if mask == 0 {
                return Err("LDMIA register list cannot be empty".to_string());
            }
            let rn_in_list = (mask & (1 << rn)) != 0;
            if !force_wide && rn <= 7 && (mask & !0x00FF) == 0 && writeback != rn_in_list {
                // 16-bit T1 LDMIA Rn{!}, {r0-r7} (writeback iff Rn not in list)
                emit_hw(&mut out, 0xC800 | (rn << 8) | (mask & 0x00FF));
            } else {
                if mask.count_ones() < 2 {
                    return Err("32-bit T2 LDMIA.W requires at least 2 registers".to_string());
                }
                emit_t32(&mut out, 0xE890 | (u16::from(writeback) << 5) | rn, mask);
            }
        }
        "IT" => {
            let cond = cond_code(&o0.to_ascii_uppercase())
                .ok_or_else(|| format!("IT expects condition code, got `{o0}`"))?;
            emit_hw(&mut out, 0xBF00 | (cond << 4) | 0x08);
        }
        "ITE" => {
            let cond = cond_code(&o0.to_ascii_uppercase())
                .ok_or_else(|| format!("ITE expects condition code, got `{o0}`"))?;
            let mask = if (cond & 1) == 0 { 0x0C } else { 0x04 };
            emit_hw(&mut out, 0xBF00 | (cond << 4) | mask);
        }
        "BX" => {
            let rm = parse_reg(o0).ok_or_else(|| format!("BX expects register, got `{o0}`"))?;
            emit_hw(&mut out, 0x4700 | (rm << 3));
        }
        "BLX" => {
            let rm = parse_reg(o0).ok_or_else(|| format!("BLX expects register, got `{o0}`"))?;
            emit_hw(&mut out, 0x4780 | (rm << 3));
        }
        "MOV" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("MOV expects Rd, got `{o0}`"))?;
            if let Some(rm) = parse_reg(o1) {
                emit_hw(&mut out, 0x4600 | ((rd & 8) << 4) | (rm << 3) | (rd & 7));
            } else {
                let imm = if pass2 {
                    eval_expr_opt(o1, pc, syms)
                        .ok_or_else(|| format!("cannot resolve MOV imm `{o1}`"))?
                        as u16
                } else {
                    0
                };
                let imm4 = (imm >> 12) & 0xF;
                let i = (imm >> 11) & 1;
                let imm3 = (imm >> 8) & 0x7;
                let imm8 = imm & 0xFF;
                emit_t32(
                    &mut out,
                    0xF240 | (i << 10) | imm4,
                    (imm3 << 12) | (rd << 8) | imm8,
                );
            }
        }
        "MOVS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("MOVS expects Rd, got `{o0}`"))?;
            let imm = eval_expr_opt(o1, pc, syms)
                .ok_or_else(|| format!("cannot resolve MOVS imm `{o1}`"))?;
            if rd < 8 && (0..=255).contains(&imm) {
                emit_hw(&mut out, 0x2000 | (rd << 8) | (imm as u16));
            } else {
                return Err(format!(
                    "MOVS 16-bit immediate requires r0-r7 and 0..=255, got `{o0}, {o1}`"
                ));
            }
        }
        "MOVW" | "MOVT" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let imm = if pass2 {
                eval_expr_opt(o1, pc, syms)
                    .ok_or_else(|| format!("cannot resolve {base} imm `{o1}`"))?
                    as u16
            } else {
                0
            };
            let imm4 = (imm >> 12) & 0xF;
            let i = (imm >> 11) & 1;
            let imm3 = (imm >> 8) & 0x7;
            let imm8 = imm & 0xFF;
            let op_hi = if base == "MOVW" { 0xF240 } else { 0xF2C0 };
            emit_t32(
                &mut out,
                op_hi | (i << 10) | imm4,
                (imm3 << 12) | (rd << 8) | imm8,
            );
        }
        "MVN" | "MVNS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rm = parse_reg(o1).ok_or_else(|| format!("{base} expects Rm, got `{o1}`"))?;
            if base == "MVNS" && !force_wide && rd < 8 && rm < 8 {
                emit_hw(&mut out, 0x43C0 | (rm << 3) | rd);
            } else {
                let hw1 = if base == "MVNS" { 0xEA7F } else { 0xEA6F };
                emit_t32(&mut out, hw1, (rd << 8) | rm);
            }
        }
        "RSB" | "RSBS" | "RSBLT" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let set_flags = base == "RSBS";
            if let Some(rm) = parse_reg(o2) {
                let (stype, sh) = parse_dp_shift(o3, pc, syms)?;
                let hw1 = if set_flags { 0xEBD0 } else { 0xEBC0 } | rn;
                emit_t32(&mut out, hw1, encode_dp_shifted_hw2(rd, rm, stype, sh));
            } else {
                let v = eval_expr_opt(o2, pc, syms)
                    .ok_or_else(|| format!("cannot resolve {base} imm `{o2}`"))?;
                let imm12 = encode_thumb_mod_imm(v as u32).ok_or_else(|| {
                    format!("{base} immediate {v} is not a valid Thumb-2 modified immediate")
                })?;
                let hw1 = if set_flags { 0xF1D0 } else { 0xF1C0 };
                emit_mod_imm_dp(&mut out, hw1, rn, rd, imm12);
            }
        }
        "SXTB16" => {
            if ops.len() != 2 {
                return Err("SXTB16 expects two registers".into());
            }
            let rd = parse_reg(o0).ok_or("SXTB16 expects Rd")?;
            let rm = parse_reg(o1).ok_or("SXTB16 expects Rm")?;
            emit_t32(&mut out, 0xFA2F, 0xF080 | (rd << 8) | rm);
        }
        "SXTB" | "SXTH" | "UXTB" | "UXTH" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rm = parse_reg(o1).ok_or_else(|| format!("{base} expects Rm, got `{o1}`"))?;
            if rd < 8 && rm < 8 {
                let op = match base {
                    "SXTH" => 0xB200,
                    "SXTB" => 0xB240,
                    "UXTH" => 0xB280,
                    _ => 0xB2C0,
                };
                emit_hw(&mut out, op | (rm << 3) | rd);
            } else {
                let hw1 = match base {
                    "SXTH" => 0xFA0F,
                    "SXTB" => 0xFA4F,
                    "UXTH" => 0xFA1F,
                    _ => 0xFA5F,
                };
                emit_t32(&mut out, hw1, 0xF080 | (rd << 8) | rm);
            }
        }
        "LDR" | "LDRH" | "LDRB" | "LDRSH" | "LDRSB" | "STR" | "STRH" | "STRB" => {
            let rt = parse_reg(o0).ok_or_else(|| format!("{base} expects Rt, got `{o0}`"))?;
            if !o2.is_empty() {
                // T3 post-increment addressing: `LDR/STR Rt, [Rn], #imm8` (#291).
                let (rn, off) = parse_mem_operand(o1, pc, syms)?;
                if off != 0 {
                    return Err(format!(
                        "{base} post-increment base `{o1}` must not include an offset"
                    ));
                }
                if rt == rn || rn == 15 {
                    return Err(format!(
                        "{base} post-increment cannot use Rt == Rn or PC as base"
                    ));
                }
                let step = eval_expr_opt(o2, pc, syms)
                    .ok_or_else(|| format!("cannot evaluate {base} post-inc step `{o2}`"))?;
                if !(0..=255).contains(&step) {
                    return Err(format!(
                        "{base} post-increment step {step} out of range 0..=255"
                    ));
                }
                let hw1 = match base {
                    "LDR" => 0xF850,
                    "LDRH" => 0xF830,
                    "LDRB" => 0xF810,
                    "LDRSH" => 0xF930,
                    "LDRSB" => 0xF910,
                    "STR" => 0xF840,
                    "STRH" => 0xF820,
                    _ => 0xF800,
                } | rn;
                emit_t32(&mut out, hw1, (rt << 12) | 0x0B00 | (step as u16 & 0xFF));
            } else if let Some((rn, rm, shift)) = try_parse_reg_mem_operand(o1, pc, syms)? {
                if !force_wide && shift == 0 && rt < 8 && rn < 8 && rm < 8 {
                    let op16 = match base {
                        "STR" => 0x5000,
                        "STRH" => 0x5200,
                        "STRB" => 0x5400,
                        "LDRSB" => 0x5600,
                        "LDR" => 0x5800,
                        "LDRH" => 0x5A00,
                        "LDRB" => 0x5C00,
                        _ => 0x5E00, // LDRSH
                    };
                    emit_hw(&mut out, op16 | (rm << 6) | (rn << 3) | rt);
                } else {
                    let hw1 = match base {
                        "LDR" => 0xF850,
                        "LDRH" => 0xF830,
                        "LDRB" => 0xF810,
                        "LDRSH" => 0xF930,
                        "LDRSB" => 0xF910,
                        "STR" => 0xF840,
                        "STRH" => 0xF820,
                        _ => 0xF800,
                    } | rn;
                    emit_t32(&mut out, hw1, (rt << 12) | ((shift & 3) << 4) | rm);
                }
            } else {
                let (rn, imm12) = parse_mem_operand(o1, pc, syms)?;
                let mut emitted16 = false;
                if !force_wide && rt < 8 {
                    if rn < 8 {
                        match base {
                            "LDR" if imm12 % 4 == 0 && imm12 <= 124 => {
                                emit_hw(&mut out, 0x6800 | ((imm12 / 4) << 6) | (rn << 3) | rt);
                                emitted16 = true;
                            }
                            "STR" if imm12 % 4 == 0 && imm12 <= 124 => {
                                emit_hw(&mut out, 0x6000 | ((imm12 / 4) << 6) | (rn << 3) | rt);
                                emitted16 = true;
                            }
                            "LDRB" if imm12 <= 31 => {
                                emit_hw(&mut out, 0x7800 | (imm12 << 6) | (rn << 3) | rt);
                                emitted16 = true;
                            }
                            "STRB" if imm12 <= 31 => {
                                emit_hw(&mut out, 0x7000 | (imm12 << 6) | (rn << 3) | rt);
                                emitted16 = true;
                            }
                            "LDRH" if imm12 % 2 == 0 && imm12 <= 62 => {
                                emit_hw(&mut out, 0x8800 | ((imm12 / 2) << 6) | (rn << 3) | rt);
                                emitted16 = true;
                            }
                            "STRH" if imm12 % 2 == 0 && imm12 <= 62 => {
                                emit_hw(&mut out, 0x8000 | ((imm12 / 2) << 6) | (rn << 3) | rt);
                                emitted16 = true;
                            }
                            _ => {}
                        }
                    } else if rn == 13 && imm12 % 4 == 0 && imm12 <= 1020 {
                        match base {
                            "LDR" => {
                                emit_hw(&mut out, 0x9800 | (rt << 8) | (imm12 / 4));
                                emitted16 = true;
                            }
                            "STR" => {
                                emit_hw(&mut out, 0x9000 | (rt << 8) | (imm12 / 4));
                                emitted16 = true;
                            }
                            _ => {}
                        }
                    }
                }
                if !emitted16 {
                    let hw1 = match base {
                        "LDR" => 0xF8D0,
                        "LDRH" => 0xF8B0,
                        "LDRB" => 0xF890,
                        "LDRSH" => 0xF9B0,
                        "LDRSB" => 0xF990,
                        "STR" => 0xF8C0,
                        "STRH" => 0xF8A0,
                        _ => 0xF880,
                    } | rn;
                    emit_t32(&mut out, hw1, (rt << 12) | (imm12 & 0xFFF));
                }
            }
        }
        "ADD" | "ADDS" | "ADC" | "ADCS" | "SUB" | "SUBS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            if let Some(rm) = parse_reg(o2) {
                let (stype, sh) = parse_dp_shift(o3, pc, syms)?;
                if !force_wide && stype == 0 && sh == 0 {
                    if base == "ADDS" && rd < 8 && rn < 8 && rm < 8 {
                        emit_hw(&mut out, 0x1800 | (rm << 6) | (rn << 3) | rd);
                        return Ok(out);
                    }
                    if base == "SUBS" && rd < 8 && rn < 8 && rm < 8 {
                        emit_hw(&mut out, 0x1A00 | (rm << 6) | (rn << 3) | rd);
                        return Ok(out);
                    }
                    if base == "ADD" && rd != 15 && rn != 15 && rm != 15 {
                        if rd == rn && !(rd == 13 && rm == 13) {
                            emit_hw(&mut out, 0x4400 | ((rd & 8) << 4) | (rm << 3) | (rd & 7));
                            return Ok(out);
                        }
                        if rd == rm && !(rd == 13 && rn == 13) {
                            emit_hw(&mut out, 0x4400 | ((rd & 8) << 4) | (rn << 3) | (rd & 7));
                            return Ok(out);
                        }
                    }
                    if base == "ADCS" && rd < 8 && rn < 8 && rm < 8 {
                        if rd == rn {
                            emit_hw(&mut out, 0x4140 | (rm << 3) | rd);
                            return Ok(out);
                        }
                        if rd == rm {
                            emit_hw(&mut out, 0x4140 | (rn << 3) | rd);
                            return Ok(out);
                        }
                    }
                }
                let hw1 = match base {
                    "ADD" => 0xEB00,
                    "ADDS" => 0xEB10,
                    "ADC" => 0xEB40,
                    "ADCS" => 0xEB50,
                    "SUB" => 0xEBA0,
                    _ => 0xEBB0,
                } | rn;
                emit_t32(&mut out, hw1, encode_dp_shifted_hw2(rd, rm, stype, sh));
            } else {
                let v = eval_expr_opt(o2, pc, syms)
                    .ok_or_else(|| format!("cannot resolve {base} imm `{o2}`"))?;
                if !force_wide && matches!(base, "ADDS" | "SUBS") && rd < 8 && rn < 8 {
                    if (0..=7).contains(&v) {
                        let op = if base == "ADDS" { 0x1C00 } else { 0x1E00 };
                        emit_hw(&mut out, op | ((v as u16) << 6) | (rn << 3) | rd);
                        return Ok(out);
                    }
                    if rd == rn && (0..=255).contains(&v) {
                        let op = if base == "ADDS" { 0x3000 } else { 0x3800 };
                        emit_hw(&mut out, op | (rd << 8) | (v as u16));
                        return Ok(out);
                    }
                }
                if matches!(base, "ADDS" | "ADC" | "ADCS" | "SUBS") {
                    let imm12 = encode_thumb_mod_imm(v as u32).ok_or_else(|| {
                        format!("{base} immediate {v} is not a valid Thumb-2 modified immediate")
                    })?;
                    let op_hi = match base {
                        "ADDS" => 0xF110,
                        "ADC" => 0xF140,
                        "ADCS" => 0xF150,
                        _ => 0xF1B0,
                    };
                    emit_mod_imm_dp(&mut out, op_hi, rn, rd, imm12);
                } else if (0..=4095).contains(&v) {
                    let imm12 = v as u16;
                    let i = (imm12 >> 11) & 1;
                    let imm3 = (imm12 >> 8) & 0x7;
                    let imm8 = imm12 & 0xFF;
                    let op_hi = if base == "ADD" { 0xF200 } else { 0xF2A0 };
                    emit_t32(
                        &mut out,
                        op_hi | (i << 10) | rn,
                        (imm3 << 12) | (rd << 8) | imm8,
                    );
                } else if let Some(imm12) = encode_thumb_mod_imm(v as u32) {
                    let op_hi = if base == "ADD" { 0xF100 } else { 0xF1A0 };
                    emit_mod_imm_dp(&mut out, op_hi, rn, rd, imm12);
                } else {
                    return Err(format!(
                        "{base} immediate {v} out of 12-bit / Thumb-2 modified immediate range"
                    ));
                }
            }
        }
        "AND" | "ANDS" | "ORR" | "ORRS" | "EOR" | "EORS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let set_flags = matches!(base, "ANDS" | "ORRS" | "EORS");
            if let Some(rm) = parse_reg(o2) {
                let (stype, sh) = parse_dp_shift(o3, pc, syms)?;
                if set_flags && !force_wide && stype == 0 && sh == 0 && rd < 8 && rn < 8 && rm < 8 {
                    let other = if rd == rn {
                        Some(rm)
                    } else if rd == rm {
                        Some(rn)
                    } else {
                        None
                    };
                    if let Some(op_r) = other {
                        let op16 = match base {
                            "ANDS" => 0x4000,
                            "EORS" => 0x4040,
                            _ => 0x4300,
                        };
                        emit_hw(&mut out, op16 | (op_r << 3) | rd);
                        return Ok(out);
                    }
                }
                let hw1 = match base {
                    "AND" => 0xEA00,
                    "ANDS" => 0xEA10,
                    "ORR" => 0xEA40,
                    "ORRS" => 0xEA50,
                    "EOR" => 0xEA80,
                    _ => 0xEA90,
                } | rn;
                emit_t32(&mut out, hw1, encode_dp_shifted_hw2(rd, rm, stype, sh));
            } else {
                let v = eval_expr_opt(o2, pc, syms)
                    .ok_or_else(|| format!("cannot resolve {base} imm `{o2}`"))?;
                let imm12 = encode_thumb_mod_imm(v as u32).ok_or_else(|| {
                    format!("{base} immediate {v} is not a valid Thumb-2 modified immediate")
                })?;
                let hw1 = match base {
                    "AND" => 0xF000,
                    "ANDS" => 0xF010,
                    "ORR" => 0xF040,
                    "ORRS" => 0xF050,
                    "EOR" => 0xF080,
                    _ => 0xF090,
                };
                emit_mod_imm_dp(&mut out, hw1, rn, rd, imm12);
            }
        }
        "LSL" | "LSLS" | "LSR" | "LSRS" | "ASR" | "ASRS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let set_flags = matches!(base, "LSLS" | "LSRS" | "ASRS");
            if let Some(rm) = parse_reg(o2) {
                if set_flags && !force_wide && rd < 8 && rn == rd && rm < 8 {
                    let op16 = match base {
                        "LSLS" => 0x4080,
                        "LSRS" => 0x40C0,
                        _ => 0x4100,
                    };
                    emit_hw(&mut out, op16 | (rm << 3) | rd);
                } else {
                    let hw1 = match base {
                        "LSL" => 0xFA00,
                        "LSLS" => 0xFA10,
                        "LSR" => 0xFA20,
                        "LSRS" => 0xFA30,
                        "ASR" => 0xFA40,
                        _ => 0xFA50,
                    } | rn;
                    emit_t32(&mut out, hw1, 0xF000 | (rd << 8) | rm);
                }
            } else {
                let sh_raw = eval_expr_opt(o2, pc, syms)
                    .ok_or_else(|| format!("cannot resolve {base} shift `{o2}`"))?;
                let sh = (sh_raw as u16) & 0x1F;
                if set_flags && !force_wide && rd < 8 && rn < 8 {
                    match base {
                        "LSLS" if (1..=31).contains(&sh_raw) => {
                            emit_hw(&mut out, (sh << 6) | (rn << 3) | rd);
                            return Ok(out);
                        }
                        "LSRS" if (1..=32).contains(&sh_raw) => {
                            emit_hw(&mut out, 0x0800 | (sh << 6) | (rn << 3) | rd);
                            return Ok(out);
                        }
                        "ASRS" if (1..=32).contains(&sh_raw) => {
                            emit_hw(&mut out, 0x1000 | (sh << 6) | (rn << 3) | rd);
                            return Ok(out);
                        }
                        _ => {}
                    }
                }
                let stype = match base {
                    "LSL" | "LSLS" => 0x0000,
                    "LSR" | "LSRS" => 0x0010,
                    _ => 0x0020,
                };
                let imm3 = (sh >> 2) & 0x7;
                let imm2 = sh & 0x3;
                let hw1 = if set_flags { 0xEA5F } else { 0xEA4F };
                emit_t32(
                    &mut out,
                    hw1,
                    (imm3 << 12) | (rd << 8) | (imm2 << 6) | stype | rn,
                );
            }
        }
        "MUL" | "MULS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            if base == "MULS" && !force_wide && rd < 8 && rn < 8 && rm < 8 {
                if rd == rn {
                    emit_hw(&mut out, 0x4340 | (rm << 3) | rd);
                    return Ok(out);
                }
                if rd == rm {
                    emit_hw(&mut out, 0x4340 | (rn << 3) | rd);
                    return Ok(out);
                }
            }
            emit_t32(&mut out, 0xFB00 | rn, 0xF000 | (rd << 8) | rm);
        }
        "MLS" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("MLS expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("MLS expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("MLS expects Rm, got `{o2}`"))?;
            let ra = parse_reg(o3).ok_or_else(|| format!("MLS expects Ra, got `{o3}`"))?;
            emit_t32(&mut out, 0xFB00 | rn, (ra << 12) | (rd << 8) | 0x0010 | rm);
        }
        "SDIV" | "UDIV" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let hw1 = if base == "SDIV" { 0xFB90 } else { 0xFBB0 } | rn;
            emit_t32(&mut out, hw1, 0xF0F0 | (rd << 8) | rm);
        }
        "SMULL" | "UMULL" | "SMLAL" | "UMLAL" => {
            let rdlo = parse_reg(o0).ok_or_else(|| format!("{base} expects RdLo, got `{o0}`"))?;
            let rdhi = parse_reg(o1).ok_or_else(|| format!("{base} expects RdHi, got `{o1}`"))?;
            let rn = parse_reg(o2).ok_or_else(|| format!("{base} expects Rn, got `{o2}`"))?;
            let rm = parse_reg(o3).ok_or_else(|| format!("{base} expects Rm, got `{o3}`"))?;
            let hw1 = match base {
                "SMULL" => 0xFB80,
                "UMULL" => 0xFBA0,
                "SMLAL" => 0xFBC0,
                _ => 0xFBE0,
            } | rn;
            emit_t32(&mut out, hw1, (rdlo << 12) | (rdhi << 8) | rm);
        }
        "SMUAD" | "SMLAD" => {
            let arity = if base == "SMUAD" { 3 } else { 4 };
            if ops.len() != arity {
                return Err(format!("{base} expects {arity} registers"));
            }
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let ra = if base == "SMUAD" {
                15
            } else {
                parse_reg(o3).ok_or_else(|| format!("{base} expects Ra, got `{o3}`"))?
            };
            emit_t32(&mut out, 0xFB20 | rn, (ra << 12) | (rd << 8) | rm);
        }
        "SMULWB" | "SMULWT" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let top = if base == "SMULWT" { 0x0010 } else { 0x0000 };
            emit_t32(&mut out, 0xFB30 | rn, 0xF000 | (rd << 8) | top | rm);
        }
        "SMLAWB" | "SMLAWT" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let ra = parse_reg(o3).ok_or_else(|| format!("{base} expects Ra, got `{o3}`"))?;
            let top = if base == "SMLAWT" { 0x0010 } else { 0x0000 };
            emit_t32(&mut out, 0xFB30 | rn, (ra << 12) | (rd << 8) | top | rm);
        }
        "SMMUL" | "SMMULR" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let rbit = if base == "SMMULR" { 0x0010 } else { 0x0000 };
            emit_t32(&mut out, 0xFB50 | rn, 0xF000 | (rd << 8) | rbit | rm);
        }
        "SMMLA" | "SMMLAR" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let ra = parse_reg(o3).ok_or_else(|| format!("{base} expects Ra, got `{o3}`"))?;
            let rbit = if base == "SMMLAR" { 0x0010 } else { 0x0000 };
            emit_t32(&mut out, 0xFB50 | rn, (ra << 12) | (rd << 8) | rbit | rm);
        }
        "PKHBT" | "PKHTB" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let rm = parse_reg(o2).ok_or_else(|| format!("{base} expects Rm, got `{o2}`"))?;
            let is_tb = base == "PKHTB";
            let imm5: u16 = if o3.is_empty() {
                0
            } else {
                let (stype, sh) = parse_dp_shift(o3, pc, syms)?;
                if is_tb {
                    if stype != 2 {
                        return Err(format!("PKHTB only supports ASR shift, got `{o3}`"));
                    }
                    sh & 0x1F
                } else {
                    if stype != 0 {
                        return Err(format!("PKHBT only supports LSL shift, got `{o3}`"));
                    }
                    sh & 0x1F
                }
            };
            let imm3 = (imm5 >> 2) & 0x7;
            let imm2 = imm5 & 0x3;
            let tb = if is_tb { 0x0020 } else { 0x0000 };
            emit_t32(
                &mut out,
                0xEAC0 | rn,
                (imm3 << 12) | (rd << 8) | (imm2 << 6) | tb | rm,
            );
        }
        "SSAT" | "USAT" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let imm = eval_expr_opt(o1, pc, syms)
                .ok_or_else(|| format!("cannot resolve {base} bit width `{o1}`"))?;
            let rn = parse_reg(o2).ok_or_else(|| format!("{base} expects Rn, got `{o2}`"))?;
            let sat_imm = if base == "SSAT" {
                if !(1..=32).contains(&imm) {
                    return Err(format!("SSAT width {imm} out of 1..=32 range"));
                }
                (imm - 1) as u16
            } else {
                if !(0..=31).contains(&imm) {
                    return Err(format!("USAT width {imm} out of 0..=31 range"));
                }
                imm as u16
            };
            let (sh_bit, imm5): (u16, u16) = if o3.is_empty() {
                (0, 0)
            } else {
                let (stype, sh) = parse_dp_shift(o3, pc, syms)?;
                match stype {
                    0 => (0, sh & 0x1F), // LSL #0..=31
                    2 => (1, sh & 0x1F), // ASR #1..=32 (32 encodes as 0)
                    _ => return Err(format!("{base} only supports LSL or ASR shift, got `{o3}`")),
                }
            };
            let imm3 = (imm5 >> 2) & 0x7;
            let imm2 = imm5 & 0x3;
            let hw1 = (if base == "SSAT" { 0xF300 } else { 0xF380 }) | (sh_bit << 5) | rn;
            emit_t32(
                &mut out,
                hw1,
                (imm3 << 12) | (rd << 8) | (imm2 << 6) | (sat_imm & 0x1F),
            );
        }
        "TST" => {
            let rn = parse_reg(o0).ok_or_else(|| format!("TST expects Rn, got `{o0}`"))?;
            if let Some(rm) = parse_reg(o1) {
                let (stype, sh) = parse_dp_shift(o2, pc, syms)?;
                if !force_wide && stype == 0 && sh == 0 && rn < 8 && rm < 8 {
                    emit_hw(&mut out, 0x4200 | (rm << 3) | rn);
                } else {
                    emit_t32(
                        &mut out,
                        0xEA10 | rn,
                        encode_dp_shifted_hw2(15, rm, stype, sh),
                    );
                }
            } else {
                let v = eval_expr_opt(o1, pc, syms)
                    .ok_or_else(|| format!("cannot resolve TST imm `{o1}`"))?;
                let imm12 = encode_thumb_mod_imm(v as u32).ok_or_else(|| {
                    format!("TST immediate {v} is not a valid Thumb-2 modified immediate")
                })?;
                emit_mod_imm_dp(&mut out, 0xF010, rn, 15, imm12);
            }
        }
        "UBFX" | "SBFX" => {
            let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
            let rn = parse_reg(o1).ok_or_else(|| format!("{base} expects Rn, got `{o1}`"))?;
            let lsb = eval_expr_opt(o2, pc, syms)
                .ok_or_else(|| format!("cannot resolve {base} lsb `{o2}`"))?;
            let width = eval_expr_opt(o3, pc, syms)
                .ok_or_else(|| format!("cannot resolve {base} width `{o3}`"))?;
            if !(0..=31).contains(&lsb) || !(1..=32).contains(&width) || lsb + width > 32 {
                return Err(format!(
                    "{base} lsb={lsb}, width={width} out of range (lsb+width <= 32)"
                ));
            }
            let imm5 = lsb as u16;
            let imm3 = (imm5 >> 2) & 0x7;
            let imm2 = imm5 & 0x3;
            let widthm1 = (width - 1) as u16 & 0x1F;
            let hw1 = if base == "UBFX" { 0xF3C0 } else { 0xF340 } | rn;
            emit_t32(
                &mut out,
                hw1,
                (imm3 << 12) | (rd << 8) | (imm2 << 6) | widthm1,
            );
        }
        "CMP" => {
            let rn = parse_reg(o0).ok_or_else(|| format!("CMP expects Rn, got `{o0}`"))?;
            if let Some(rm) = parse_reg(o1) {
                if !force_wide && rn < 8 && rm < 8 {
                    emit_hw(&mut out, 0x4280 | (rm << 3) | rn);
                } else if !force_wide && rn != 15 && rm != 15 {
                    emit_hw(&mut out, 0x4500 | ((rn & 8) << 4) | (rm << 3) | (rn & 7));
                } else {
                    emit_t32(&mut out, 0xEBB0 | rn, 0x0F00 | rm);
                }
            } else {
                let v = eval_expr_opt(o1, pc, syms)
                    .ok_or_else(|| format!("cannot resolve CMP imm `{o1}`"))?;
                if !force_wide && rn < 8 && (0..=255).contains(&v) {
                    emit_hw(&mut out, 0x2800 | (rn << 8) | (v as u16));
                } else {
                    let imm12 = encode_thumb_mod_imm(v as u32).ok_or_else(|| {
                        format!("CMP immediate {v} is not a valid Thumb-2 modified immediate")
                    })?;
                    emit_mod_imm_dp(&mut out, 0xF1B0, rn, 15, imm12);
                }
            }
        }
        "B" | "BL" => {
            let is_bl = base == "BL";
            if !is_bl && narrow_branch && !force_wide {
                let disp = if pass2 {
                    let target = eval_expr_opt(o0, pc, syms)
                        .ok_or_else(|| format!("cannot resolve {base} target `{o0}`"))?;
                    let d = target - (pc as i64 + 4);
                    if (d & 1) != 0 || !(-2048..=2046).contains(&d) {
                        return Err(format!("B.N target `{o0}` out of 11-bit range (disp={d})"));
                    }
                    d as i32 as u32
                } else {
                    0
                };
                emit_hw(&mut out, 0xE000 | (((disp >> 1) & 0x7FF) as u16));
                return Ok(out);
            }
            let disp = if pass2 {
                let target = eval_expr_opt(o0, pc, syms)
                    .ok_or_else(|| format!("cannot resolve {base} target `{o0}`"))?;
                let d = target - (pc as i64 + 4);
                if (d & 1) != 0 || !(-16_777_216..=16_777_214).contains(&d) {
                    return Err(format!(
                        "{base} target `{o0}` out of 24-bit range (disp={d})"
                    ));
                }
                d as i32 as u32
            } else {
                0
            };
            let s = ((disp >> 24) & 1) as u16;
            let i1 = ((disp >> 23) & 1) as u16;
            let i2 = ((disp >> 22) & 1) as u16;
            let j1 = (!(i1 ^ s)) & 1;
            let j2 = (!(i2 ^ s)) & 1;
            let imm10 = ((disp >> 12) & 0x3FF) as u16;
            let imm11 = ((disp >> 1) & 0x7FF) as u16;
            let hw1 = 0xF000 | (s << 10) | imm10;
            let hw2 = (if is_bl { 0xD000 } else { 0x9000 }) | (j1 << 13) | (j2 << 11) | imm11;
            emit_t32(&mut out, hw1, hw2);
        }
        "TBB" => {
            let inner = o0
                .trim()
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .ok_or_else(|| format!("TBB expects [Rn, Rm], got `{o0}`"))?;
            let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
            if parts.len() != 2 {
                return Err(format!("TBB expects [Rn, Rm], got `{o0}`"));
            }
            let rn =
                parse_reg(parts[0]).ok_or_else(|| format!("invalid TBB base `{}`", parts[0]))?;
            let rm =
                parse_reg(parts[1]).ok_or_else(|| format!("invalid TBB index `{}`", parts[1]))?;
            if rn == 13 || rm == 13 || rm == 15 {
                return Err(format!("invalid TBB registers `{o0}`"));
            }
            emit_t32(&mut out, 0xE8D0 | rn, 0xF000 | rm);
        }
        _ => {
            if let Some(cc_str) = base.strip_prefix('B')
                && let Some(cond) = cond_code(cc_str)
            {
                if narrow_branch && !force_wide {
                    let disp = if pass2 {
                        let target = eval_expr_opt(o0, pc, syms)
                            .ok_or_else(|| format!("cannot resolve {base} target `{o0}`"))?;
                        let d = target - (pc as i64 + 4);
                        if (d & 1) != 0 || !(-256..=254).contains(&d) {
                            return Err(format!(
                                "{base}.N target `{o0}` out of 8-bit range (disp={d})"
                            ));
                        }
                        d as i32 as u32
                    } else {
                        0
                    };
                    emit_hw(
                        &mut out,
                        0xD000 | (cond << 8) | (((disp >> 1) & 0xFF) as u16),
                    );
                    return Ok(out);
                }
                let disp = if pass2 {
                    let target = eval_expr_opt(o0, pc, syms)
                        .ok_or_else(|| format!("cannot resolve {base} target `{o0}`"))?;
                    let d = target - (pc as i64 + 4);
                    if (d & 1) != 0 || !(-1_048_576..=1_048_574).contains(&d) {
                        return Err(format!(
                            "{base} target `{o0}` out of 20-bit range (disp={d})"
                        ));
                    }
                    d as i32 as u32
                } else {
                    0
                };
                let s = ((disp >> 20) & 1) as u16;
                let j2 = ((disp >> 19) & 1) as u16;
                let j1 = ((disp >> 18) & 1) as u16;
                let imm6 = ((disp >> 12) & 0x3F) as u16;
                let imm11 = ((disp >> 1) & 0x7FF) as u16;
                let hw1 = 0xF000 | (s << 10) | (cond << 6) | imm6;
                let hw2 = 0x8000 | (j1 << 13) | (j2 << 11) | imm11;
                emit_t32(&mut out, hw1, hw2);
            } else if let Some(cc_str) = base.strip_prefix("MOV")
                && cond_code(cc_str).is_some()
            {
                let rd = parse_reg(o0).ok_or_else(|| format!("{base} expects Rd, got `{o0}`"))?;
                if let Some(rm) = parse_reg(o1) {
                    emit_hw(&mut out, 0x4600 | ((rd & 8) << 4) | (rm << 3) | (rd & 7));
                } else {
                    let imm = eval_expr_opt(o1, pc, syms)
                        .ok_or_else(|| format!("cannot resolve {base} imm `{o1}`"))?;
                    if rd < 8 && (0..=255).contains(&imm) {
                        emit_hw(&mut out, 0x2000 | (rd << 8) | (imm as u16));
                    } else {
                        let imm16 = imm as u16;
                        let imm4 = (imm16 >> 12) & 0xF;
                        let i = (imm16 >> 11) & 1;
                        let imm3 = (imm16 >> 8) & 0x7;
                        let imm8 = imm16 & 0xFF;
                        emit_t32(
                            &mut out,
                            0xF240 | (i << 10) | imm4,
                            (imm3 << 12) | (rd << 8) | imm8,
                        );
                    }
                }
            } else {
                return Err(format!("unsupported ARM Thumb-2 mnemonic `{mnem}`"));
            }
        }
    }
    Ok(out)
}

struct Segment {
    name: String,
    vma: u32,
    lma: u32,
    data: Vec<u8>,
}

/// Assembles Thumb-2 source with optional `.sram_code <vma> [sym_prefix]` / `.end_sram_code`
/// VMA!=LMA sections into flat binary, ELF32 (`EM_ARM`), and optional RP2350 UF2.
pub fn assemble_arm(
    src: &str,
    xip_origin: u32,
    xip_limit: u32,
    sram_code_limit: Option<u32>,
    uf2_cfg: Option<aun_link::Uf2Config>,
) -> Result<ArmAssembled, String> {
    assemble_arm_with_sram_limits(
        src,
        xip_origin,
        xip_limit,
        sram_code_limit,
        &HashMap::new(),
        uf2_cfg,
    )
}

/// Like [`assemble_arm`], with per-section VMA upper limits for additional `sram_code` spaces
/// (keyed by section name such as `".__aun_sram_code_1"` -> `(space_name, end_addr)`).
pub fn assemble_arm_with_sram_limits(
    src: &str,
    xip_origin: u32,
    xip_limit: u32,
    sram_code_limit: Option<u32>,
    extra_sram_limits: &HashMap<String, (String, u32)>,
    uf2_cfg: Option<aun_link::Uf2Config>,
) -> Result<ArmAssembled, String> {
    let mut syms: HashMap<String, u32> = HashMap::new();
    let mut prev_branch_pcs: HashMap<usize, u32> = HashMap::new();
    let mut narrow_branches: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut frozen_wide: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut segments: Vec<Segment> = Vec::new();
    let mut sram_code_bytes = 0u32;

    // Layout & 16-bit branch relaxation loop (#725, #728), followed by a final emission pass.
    // Narrowing decisions always use `(prev_branch_pcs[lineno], syms[target])` from the SAME
    // previous layout pass so shrinking earlier instructions cannot skew backward displacements.
    // Any narrowed branch that later exceeds range (e.g. due to `.align`) is permanently moved
    // to `frozen_wide`, guaranteeing monotone convergence without oscillation.
    const MAX_LAYOUT_ITERS: usize = 32;
    let mut pass2 = false;
    let mut fallback_wide = false;
    for iter in 0..(MAX_LAYOUT_ITERS + 3) {
        if pass2 {
            segments.clear();
        }
        let mut next_syms: HashMap<String, u32> = if pass2 {
            HashMap::new()
        } else {
            HashMap::with_capacity(syms.len())
        };
        let mut next_branch_pcs: HashMap<usize, u32> = if pass2 {
            HashMap::new()
        } else {
            HashMap::with_capacity(prev_branch_pcs.len())
        };
        let mut branches_changed = false;
        let mut pc = xip_origin;
        let mut cur_vma = xip_origin;
        let mut cur_lma = xip_origin;
        let mut cur_name = ".text".to_string();
        let mut cur_bytes: Vec<u8> = Vec::new();
        let mut group = None;
        let mut group_base = 0;
        let mut peak = 0;
        let mut primary_sram_bytes = 0u32;
        let mut extra_sram_bytes = 0u32;
        let mut saved_xip_lma: Option<u32> = None;
        let mut it_rem = 0usize;

        let flush_seg = |segments: &mut Vec<Segment>,
                         name: &str,
                         vma: u32,
                         lma: u32,
                         bytes: &mut Vec<u8>,
                         pass2: bool| {
            if pass2 && !bytes.is_empty() {
                segments.push(Segment {
                    name: name.to_string(),
                    vma,
                    lma,
                    data: std::mem::take(bytes),
                });
            } else {
                bytes.clear();
            }
        };

        for (lineno, raw_line) in src.lines().enumerate() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            let rest = if let Some(colon) = line.find(':') {
                let maybe_lbl = line[..colon].trim();
                if !maybe_lbl.is_empty()
                    && !maybe_lbl.contains(' ')
                    && !maybe_lbl.contains('\t')
                    && !maybe_lbl.starts_with('.')
                {
                    if !pass2 {
                        next_syms.insert(maybe_lbl.to_string(), pc);
                    }
                    it_rem = 0;
                    line[colon + 1..].trim()
                } else {
                    line
                }
            } else {
                line
            };
            if rest.is_empty() {
                continue;
            }

            let mut parts = rest.splitn(2, char::is_whitespace);
            let head = parts.next().unwrap().trim();
            let tail = parts.next().unwrap_or("").trim();
            let head_lo = head.to_ascii_lowercase();

            match head_lo.as_str() {
                ".org" => {
                    let addr = eval_expr_opt(tail, pc, &syms)
                        .ok_or_else(|| format!("line {}: invalid .org `{tail}`", lineno + 1))?
                        as u32;
                    flush_seg(
                        &mut segments,
                        &cur_name,
                        cur_vma,
                        cur_lma,
                        &mut cur_bytes,
                        pass2,
                    );
                    pc = addr;
                    cur_vma = addr;
                    cur_lma = addr;
                    cur_name = ".text".to_string();
                }
                ".sram_code" | ".sram_overlay" => {
                    // Align current XIP LMA to 4 bytes before storing SRAM code payload in Flash.
                    let pad = (4 - (pc & 3)) & 3;
                    for _ in 0..pad {
                        if pass2 {
                            cur_bytes.push(0);
                        }
                        pc += 1;
                    }
                    let lma_start = pc;
                    flush_seg(
                        &mut segments,
                        &cur_name,
                        cur_vma,
                        cur_lma,
                        &mut cur_bytes,
                        pass2,
                    );
                    let (name, sram_vma, sec_name) = if head_lo == ".sram_overlay" {
                        let has_sram = if pass2 {
                            syms.contains_key("__aun_sram_code_vma")
                        } else {
                            next_syms.contains_key("__aun_sram_code_vma")
                        };
                        if peak == 0 || !has_sram {
                            return Err(".sram_overlay must follow resident SRAM code".into());
                        }
                        let (mid, name) = tail.split_once(' ').ok_or("invalid .sram_overlay")?;
                        if group != Some(mid) {
                            group = Some(mid);
                            group_base = peak;
                        }
                        (name, group_base, format!(".{name}"))
                    } else if let Some((vma_tok, sym_prefix)) = tail.split_once(' ') {
                        let sym_prefix = sym_prefix.trim();
                        let vma = eval_expr_opt(vma_tok.trim(), pc, &syms)
                            .ok_or("invalid .sram_code")? as u32;
                        (sym_prefix, vma, format!(".{sym_prefix}"))
                    } else {
                        (
                            "__aun_sram_code",
                            eval_expr_opt(tail, pc, &syms).ok_or("invalid .sram_code")? as u32,
                            ".sram_code".into(),
                        )
                    };
                    if !pass2 {
                        next_syms.insert(format!("{name}_lma"), lma_start);
                        next_syms.insert(format!("{name}_vma"), sram_vma);
                    }
                    saved_xip_lma = Some(lma_start);
                    pc = sram_vma;
                    cur_vma = sram_vma;
                    cur_lma = lma_start;
                    cur_name = sec_name;
                }
                ".end_sram_code" => {
                    let pad = (4 - (pc & 3)) & 3;
                    for _ in 0..pad {
                        if pass2 {
                            cur_bytes.push(0);
                        }
                        pc += 1;
                    }
                    let lma_start = saved_xip_lma.take().ok_or_else(|| {
                        format!("line {}: .end_sram_code without .sram_code", lineno + 1)
                    })?;
                    let sz = pc - cur_vma;
                    let is_primary_sram = cur_name == ".sram_code";
                    let is_overlay = cur_name.starts_with(".__aun_overlay_");
                    let name = if is_primary_sram {
                        "__aun_sram_code"
                    } else {
                        cur_name.trim_start_matches('.')
                    };
                    if is_primary_sram || is_overlay {
                        peak = peak.max(pc);
                        let base_map = if pass2 { &syms } else { &next_syms };
                        let base = *base_map
                            .get("__aun_sram_code_vma")
                            .ok_or("missing ARM SRAM base")?;
                        primary_sram_bytes = peak - base;
                        if is_overlay && (cur_vma - base > 65535 || sz > 65535) {
                            return Err("ARM overlay offset or size exceeds LoadOp u16".into());
                        }
                        if !pass2 {
                            next_syms.insert(format!("{name}_end"), pc);
                            next_syms.insert(format!("{name}_size"), sz);
                            if is_overlay {
                                next_syms.insert(format!("{name}_offset"), cur_vma - base);
                            }
                        }
                    } else {
                        extra_sram_bytes = extra_sram_bytes.saturating_add(sz);
                        if !pass2 {
                            next_syms.insert(format!("{name}_end"), pc);
                            next_syms.insert(format!("{name}_size"), sz);
                        }
                    }
                    sram_code_bytes = primary_sram_bytes.saturating_add(extra_sram_bytes);
                    flush_seg(
                        &mut segments,
                        &cur_name,
                        cur_vma,
                        cur_lma,
                        &mut cur_bytes,
                        pass2,
                    );
                    let resume_xip = lma_start + sz;
                    pc = resume_xip;
                    cur_vma = resume_xip;
                    cur_lma = resume_xip;
                    cur_name = ".text.post_sram".to_string();
                }
                ".align" => {
                    let a = eval_expr_opt(tail, pc, &syms).unwrap_or(4) as u32;
                    let a = a.max(1);
                    let rem = pc % a;
                    if rem != 0 {
                        let pad = a - rem;
                        for _ in 0..pad {
                            if pass2 {
                                cur_bytes.push(0);
                            }
                            pc += 1;
                        }
                    }
                }
                ".balign" => {
                    let ops = split_operands(tail);
                    let a = ops
                        .first()
                        .and_then(|s| eval_expr_opt(s, pc, &syms))
                        .unwrap_or(4) as u32;
                    let fill_byte = ops
                        .get(1)
                        .and_then(|s| eval_expr_opt(s, pc, &syms))
                        .map(|v| v as u8);
                    let a = a.max(1);
                    let rem = pc % a;
                    if rem != 0 {
                        let mut pad = a - rem;
                        if let Some(b) = fill_byte {
                            for _ in 0..pad {
                                if pass2 {
                                    cur_bytes.push(b);
                                }
                                pc += 1;
                            }
                        } else {
                            // Code alignment (#736): pad even gaps with 16-bit Thumb NOP (0xBF00)
                            // so fall-through does not execute 0x0000 (`movs r0, r0`, which
                            // clobbers NZCV flags).
                            while pad >= 2 {
                                if pass2 {
                                    cur_bytes.extend_from_slice(&0xBF00u16.to_le_bytes());
                                }
                                pc += 2;
                                pad -= 2;
                            }
                            while pad > 0 {
                                if pass2 {
                                    cur_bytes.push(0);
                                }
                                pc += 1;
                                pad -= 1;
                            }
                        }
                    }
                }
                ".byte" => {
                    for op in split_operands(tail) {
                        let v = if pass2 {
                            let val = eval_expr_opt(&op, pc, &syms).ok_or_else(|| {
                                format!("line {}: unresolved .byte `{op}`", lineno + 1)
                            })?;
                            if !(-128..=255).contains(&val) {
                                return Err(format!(
                                    "line {}: .byte `{op}` out of range ({val})",
                                    lineno + 1
                                ));
                            }
                            val as u8
                        } else {
                            0
                        };
                        if pass2 {
                            cur_bytes.push(v);
                        }
                        pc += 1;
                    }
                }
                ".hword" => {
                    for op in split_operands(tail) {
                        let v = if pass2 {
                            eval_expr_opt(&op, pc, &syms).ok_or_else(|| {
                                format!("line {}: unresolved .hword `{op}`", lineno + 1)
                            })? as u16
                        } else {
                            0
                        };
                        if pass2 {
                            cur_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        pc += 2;
                    }
                }
                ".word" => {
                    for op in split_operands(tail) {
                        let v = if pass2 {
                            eval_expr_opt(&op, pc, &syms).ok_or_else(|| {
                                format!("line {}: unresolved .word `{op}`", lineno + 1)
                            })? as u32
                        } else {
                            0
                        };
                        if pass2 {
                            cur_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        pc += 4;
                    }
                }
                _ => {
                    let ops = split_operands(tail);
                    let in_it = it_rem > 0;
                    if in_it {
                        it_rem -= 1;
                    } else if head_lo.starts_with("it")
                        && head_lo.len() <= 4
                        && head_lo[1..].bytes().all(|b| b == b't' || b == b'e')
                    {
                        it_rem = head_lo.len() - 1;
                    }
                    if !pass2 && !in_it && !head_lo.ends_with(".w") {
                        let up = head_lo.to_ascii_uppercase();
                        let is_uncond_b = up == "B";
                        let is_cond_b =
                            !is_uncond_b && up.strip_prefix('B').and_then(cond_code).is_some();
                        if is_uncond_b || is_cond_b {
                            next_branch_pcs.insert(lineno, pc);
                            if iter > 0
                                && !fallback_wide
                                && let Some(&prev_pc) = prev_branch_pcs.get(&lineno)
                                && let Some(target) =
                                    ops.first().and_then(|o| eval_expr_opt(o, prev_pc, &syms))
                            {
                                let d = target - (prev_pc as i64 + 4);
                                let (tight_lo, tight_hi, hard_lo, hard_hi) = if is_uncond_b {
                                    (-2044, 2042, -2048, 2046)
                                } else {
                                    (-252, 250, -256, 254)
                                };
                                let in_hard = (d & 1) == 0 && (hard_lo..=hard_hi).contains(&d);
                                let in_tight = (d & 1) == 0 && (tight_lo..=tight_hi).contains(&d);
                                if narrow_branches.contains(&lineno) {
                                    if !in_hard {
                                        narrow_branches.remove(&lineno);
                                        frozen_wide.insert(lineno);
                                        branches_changed = true;
                                    }
                                } else if !frozen_wide.contains(&lineno) && in_tight {
                                    narrow_branches.insert(lineno);
                                    branches_changed = true;
                                }
                            }
                        }
                    }
                    let encoded = encode_inst(
                        head,
                        &ops,
                        pc,
                        &syms,
                        pass2,
                        narrow_branches.contains(&lineno),
                    )
                    .map_err(|e| format!("line {}: {e}", lineno + 1))?;
                    pc += encoded.len() as u32;
                    if pass2 {
                        cur_bytes.extend_from_slice(&encoded);
                    }
                }
            }
        }
        flush_seg(
            &mut segments,
            &cur_name,
            cur_vma,
            cur_lma,
            &mut cur_bytes,
            pass2,
        );
        if pass2 {
            break;
        }
        let converged = iter > 0
            && !branches_changed
            && next_syms == syms
            && next_branch_pcs == prev_branch_pcs;
        syms = next_syms;
        prev_branch_pcs = next_branch_pcs;
        if converged {
            pass2 = true;
        } else if iter == MAX_LAYOUT_ITERS {
            // Safety fallback: never emit with unconverged narrow branches.
            narrow_branches.clear();
            fallback_wide = true;
        } else if fallback_wide {
            pass2 = true;
        }
    }

    let mut sections = Vec::with_capacity(segments.len());
    let mut xip_end_used = xip_origin;
    for seg in segments {
        let lma_end = seg.lma.saturating_add(seg.data.len() as u32);
        if lma_end > xip_limit.saturating_add(1) {
            return Err(format!(
                "ARM XIP Flash overflow: section `{}` ends at 0x{lma_end:08X} (limit 0x{xip_limit:08X})",
                seg.name
            ));
        }
        if (seg.name == ".sram_code" || seg.name.starts_with(".__aun_overlay_"))
            && let Some(sram_lim) = sram_code_limit
        {
            let vma_end = seg.vma.saturating_add(seg.data.len() as u32);
            if vma_end > sram_lim.saturating_add(1) {
                return Err(format!(
                    "ARM SramCode overflow: section `.sram_code` ends at 0x{vma_end:08X} (limit 0x{sram_lim:08X})"
                ));
            }
        } else if let Some((sp_name, sram_lim)) = extra_sram_limits.get(&seg.name) {
            let vma_end = seg.vma.saturating_add(seg.data.len() as u32);
            if vma_end > sram_lim.saturating_add(1) {
                return Err(format!(
                    "ARM {sp_name} overflow: section `{}` ends at 0x{vma_end:08X} (limit 0x{sram_lim:08X})",
                    seg.name
                ));
            }
        }
        xip_end_used = xip_end_used.max(lma_end);
        sections.push(aun_link::PlacedSection {
            name: seg.name,
            kind: aun_link::SectionKind::ProgBits,
            space: Some("XipFlash".to_string()),
            bank: None,
            overlay: None,
            vma: seg.vma,
            lma: seg.lma,
            align: 4,
            data: seg.data,
            nobits_size: 0,
        });
    }

    let sorted_syms: BTreeMap<String, u32> = syms.into_iter().collect();
    let linked = aun_link::LinkedImage {
        arch: aun_link::Arch::Arm,
        entry: sorted_syms.get("__aun_start").map(|&a| a | 1),
        sections,
        symbols: sorted_syms.clone(),
    };

    let bin = aun_link::to_flat_bin(&linked, xip_origin, 0x00);
    let elf_bytes = aun_link::write_exec_elf(&linked);
    let uf2 = uf2_cfg.map(|cfg| aun_link::to_uf2(&linked, cfg));

    Ok(ArmAssembled {
        bin,
        uf2,
        elf_bytes,
        symbols: sorted_syms,
        xip_bytes: xip_end_used.saturating_sub(xip_origin),
        sram_code_bytes,
    })
}

fn is_thumb_branch_mnemonic(mnem: &str) -> Option<bool> {
    // Returns `Some(is_cbz)` for branch mnemonics that target a label.
    let base = mnem
        .strip_suffix(".n")
        .or_else(|| mnem.strip_suffix(".w"))
        .unwrap_or(mnem);
    match base {
        "cbz" | "cbnz" => Some(true),
        "b" | "beq" | "bne" | "bcs" | "bhs" | "bcc" | "blo" | "bmi" | "bpl" | "bvs" | "bvc"
        | "bhi" | "bls" | "bge" | "blt" | "bgt" | "ble" => Some(false),
        _ => None,
    }
}

fn is_it_mnemonic(mnem: &str) -> bool {
    let b = mnem.as_bytes();
    (2..=5).contains(&b.len())
        && b[0] == b'i'
        && b[1] == b't'
        && b[2..].iter().all(|&c| c == b't' || c == b'e')
}

/// Inserts `    .balign 4` before hot loop headers (labels targeted by a backward
/// branch within a `Speed`-optimized function) to avoid Cortex-M33 unaligned
/// 32-bit Thumb-2 instruction fetch penalties (#736).
pub fn align_hot_loop_headers(
    src: &str,
    speed_fn_labels: &std::collections::HashSet<String>,
    all_fn_labels: &std::collections::HashSet<String>,
) -> String {
    if speed_fn_labels.is_empty() {
        return src.to_string();
    }
    let lines: Vec<&str> = src.lines().collect();
    let mut label_info: HashMap<&str, (usize, bool)> = HashMap::new();
    let mut hot_headers: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut cur_fn_is_speed = false;
    let mut it_rem = 0usize;

    for (idx, raw) in lines.iter().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix(".section") {
            let sec = rest.trim();
            if sec.starts_with(".rodata") || sec.starts_with(".data") || sec.starts_with(".bss") {
                cur_fn_is_speed = false;
            }
            it_rem = 0;
            continue;
        }
        if line.starts_with('.') {
            continue;
        }
        if let Some(lbl) = line.strip_suffix(':') {
            let lbl = lbl.trim();
            // #744: Module-qualified function labels contain `__` (e.g. `__core__osc_fm_w_87`),
            // so match against `speed_fn_labels` / `all_fn_labels` directly instead of `!contains("__")`.
            if speed_fn_labels.contains(lbl) {
                cur_fn_is_speed = true;
            } else if all_fn_labels.contains(lbl) || (!lbl.contains("__") && !lbl.starts_with('.'))
            {
                cur_fn_is_speed = false;
            }
            if cur_fn_is_speed && it_rem == 0 {
                label_info.insert(lbl, (idx, true));
            }
            continue;
        }
        let mut parts = line.splitn(2, |c: char| c.is_ascii_whitespace());
        let mnem = parts.next().unwrap_or("").to_ascii_lowercase();
        let tail = parts.next().unwrap_or("").trim();
        if is_it_mnemonic(&mnem) {
            it_rem = mnem.len() - 1;
            continue;
        }
        it_rem = it_rem.saturating_sub(1);
        if cur_fn_is_speed && let Some(is_cbz) = is_thumb_branch_mnemonic(&mnem) {
            let target = if is_cbz {
                tail.rsplit(',').next().unwrap_or("").trim()
            } else {
                tail
            };
            if let Some(&(lbl_idx, true)) = label_info.get(target)
                && lbl_idx < idx
            {
                // #746: Only emit `.balign 4` when the first executable instruction at the
                // header is 32-bit (4 bytes). A 16-bit Thumb instruction at `mod 4 == 2` has
                // zero fetch penalty on Cortex-M33, so padding it with a `nop` only adds
                // fall-through latency.
                let first_stmt = lines[lbl_idx + 1..]
                    .iter()
                    .map(|l| strip_comment(l).trim())
                    .find(|l| !l.is_empty() && !l.ends_with(':'));
                let is_32bit_code = first_stmt.is_some_and(|stmt| {
                    if stmt.starts_with('.') {
                        return false;
                    }
                    let mut p = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                    let m = p.next().unwrap_or("");
                    let t = p.next().unwrap_or("").trim();
                    let ops = split_operands(t);
                    let empty_syms = HashMap::new();
                    encode_inst(m, &ops, 0, &empty_syms, false, false)
                        .is_ok_and(|bytes| bytes.len() >= 4)
                });
                // #747: Skip `.balign 4` before tiny volatile spin-wait poll loops
                // (e.g. `ldr.w ip, [r4]; tst.w ip, #256; bne loop`): aligning an idle
                // hardware-polling loop yields zero speedup while adding a +1 clock NOP
                // on every non-spinning fall-through entry.
                let is_tiny_poll_spin_loop = {
                    let mut inst_count = 0usize;
                    let mut has_load = false;
                    let mut only_poll_ops = true;
                    for raw_l in &lines[(lbl_idx + 1)..=idx] {
                        let s = strip_comment(raw_l).trim();
                        if s.is_empty() || s.ends_with(':') || s.starts_with('.') {
                            continue;
                        }
                        inst_count += 1;
                        if inst_count > 4 {
                            only_poll_ops = false;
                            break;
                        }
                        let m = s
                            .split(|c: char| c.is_ascii_whitespace())
                            .next()
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let base = m
                            .strip_suffix(".n")
                            .or_else(|| m.strip_suffix(".w"))
                            .unwrap_or(&m);
                        if matches!(
                            base,
                            "ldr"
                                | "ldrb"
                                | "ldrh"
                                | "ldrsb"
                                | "ldrsh"
                                | "ldrex"
                                | "ldrexb"
                                | "ldrexh"
                        ) {
                            has_load = true;
                        } else if matches!(
                            base,
                            "tst"
                                | "cmp"
                                | "cmn"
                                | "teq"
                                | "and"
                                | "ands"
                                | "bic"
                                | "bics"
                                | "lsr"
                                | "lsrs"
                                | "lsl"
                                | "lsls"
                                | "uxtb"
                                | "uxth"
                                | "mov"
                                | "movs"
                                | "dmb"
                                | "dsb"
                                | "isb"
                                | "nop"
                        ) || is_thumb_branch_mnemonic(&m).is_some()
                        {
                            // Allowed pure poll / test / branch instruction.
                        } else {
                            only_poll_ops = false;
                            break;
                        }
                    }
                    has_load && only_poll_ops && inst_count <= 4
                };
                if is_32bit_code && !is_tiny_poll_spin_loop {
                    // #744: If duplicate alias labels share this PC (e.g. `__bb1:` followed by
                    // `__bb2:`), hoist `.balign 4` before the FIRST label in the contiguous run
                    // so no NOP splits the alias labels and every alias is 4-byte aligned.
                    let mut align_idx = lbl_idx;
                    let mut scan = lbl_idx;
                    while scan > 0 {
                        scan -= 1;
                        let prev = strip_comment(lines[scan]).trim();
                        if prev.is_empty() {
                            continue;
                        }
                        if prev.ends_with(':') {
                            align_idx = scan;
                        } else {
                            break;
                        }
                    }
                    // #746: Never insert a `.balign 4` `nop` on a loop-exit fallthrough
                    // immediately following a backward conditional branch (e.g. a tight
                    // spin-loop exit like `bne wait_m2` falling through into bus handling).
                    let is_loop_exit_fallthrough = (0..align_idx)
                        .rev()
                        .find_map(|pidx| {
                            let s = strip_comment(lines[pidx]).trim();
                            if s.is_empty() || s.ends_with(':') || s.starts_with('.') {
                                None
                            } else {
                                Some((pidx, s))
                            }
                        })
                        .is_some_and(|(pidx, prev_stmt)| {
                            let mut pp = prev_stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                            let pm = pp.next().unwrap_or("").to_ascii_lowercase();
                            let pt = pp.next().unwrap_or("").trim();
                            let pbase = pm
                                .strip_suffix(".n")
                                .or_else(|| pm.strip_suffix(".w"))
                                .unwrap_or(&pm);
                            if pbase == "b" {
                                return false;
                            }
                            let Some(prev_is_cbz) = is_thumb_branch_mnemonic(&pm) else {
                                return false;
                            };
                            let ptgt = if prev_is_cbz {
                                pt.rsplit(',').next().unwrap_or("").trim()
                            } else {
                                pt
                            };
                            label_info.get(ptgt).is_some_and(|&(t_idx, _)| t_idx < pidx)
                        });
                    if !is_loop_exit_fallthrough {
                        hot_headers.insert(align_idx);
                    }
                }
            }
        }
    }

    if hot_headers.is_empty() {
        return src.to_string();
    }

    let mut out = String::with_capacity(src.len() + hot_headers.len() * 16);
    let mut prev_non_empty = "";
    for (idx, line) in lines.iter().enumerate() {
        if hot_headers.contains(&idx) && !prev_non_empty.starts_with(".balign") {
            out.push_str("    .balign 4\n");
        }
        out.push_str(line);
        out.push('\n');
        let trimmed = strip_comment(line).trim();
        if !trimmed.is_empty() {
            prev_non_empty = trimmed;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_thumb2_core_and_emits_valid_rp2350_uf2() {
        let src = r#"
            .org 0x10000000
            .word 0x20081FF8
            .word __aun_start | 1
            __aun_start:
                movw r9, #0x0000
                movt r9, #0x2008
                movw r0, #42
                str r0, [r9, #0]
                ldr r1, [r9, #0]
                add r0, r1, #8
                bl helper
            __aun_halt:
                b __aun_halt
            helper:
                push {lr}
                mul r0, r0, r1
                pop {pc}
        "#;
        let out = assemble_arm(
            src,
            0x1000_0000,
            0x103F_FFFF,
            None,
            Some(aun_link::Uf2Config::RP2350_ARM_S),
        )
        .expect("assemble_arm");
        assert!(!out.bin.is_empty());
        let uf2 = out.uf2.expect("uf2");
        assert_eq!(uf2.len() % 512, 0);
        assert_eq!(&uf2[0..4], b"UF2\n");
        assert_eq!(
            u32::from_le_bytes(uf2[28..32].try_into().unwrap()),
            aun_link::Uf2Config::RP2350_ARM_S.family_id
        );
        // Check ELF32 EM_ARM (40) little-endian
        assert_eq!(out.elf_bytes[5], 1);
        assert_eq!(
            u16::from_le_bytes([out.elf_bytes[18], out.elf_bytes[19]]),
            40
        );
    }

    #[test]
    fn issue653_assembles_tbb_and_halfword_byte_table_offsets() {
        let src = r#"
            .org 0x10000000
            entry:
                tbb [pc, r4]
            tbl:
                .byte (a0 - tbl) / 2
                .byte (a1 - tbl) / 2
                .byte (a0 - tbl) / 2
                .align 2
            a0:
                mov r0, #1
                bx lr
            a1:
                mov r0, #2
                bx lr
        "#;
        let out = assemble_arm(src, 0x1000_0000, 0x1000_FFFF, None, None).expect("tbb asm");
        // TBB [pc, r4]: hw1 = 0xE8DF, hw2 = 0xF004
        assert_eq!(u16::from_le_bytes([out.bin[0], out.bin[1]]), 0xE8DF);
        assert_eq!(u16::from_le_bytes([out.bin[2], out.bin[3]]), 0xF004);
        // Table is 3 bytes + 1 pad byte = 4 bytes -> a0 is at tbl + 4 (halfword offset 2).
        assert_eq!(out.bin[4], 2);
        assert_eq!(out.bin[6], 2);
        assert!(out.bin[5] > 2);
    }

    #[test]
    fn issue728_backward_bne_out_of_narrow_range_stays_wide_after_earlier_shrinkage() {
        // Reproduce #728: many earlier short branches shrink from 4B -> 2B on iter 1,
        // shifting PC down by > 200 bytes. A subsequent backward `bne` with true
        // displacement -284 (outside T16 [-256, +254]) must stay 32-bit BNE.W and
        // never be falsely narrowed using stale `syms`.
        let mut src = String::from(".org 0x10000000\nentry:\n");
        for i in 0..120 {
            src.push_str(&format!("    b s{i}\ns{i}:\n"));
        }
        src.push_str("loop_hdr:\n");
        // 70 x 4-byte instructions = 280 bytes -> backward BNE disp = -(280 + 4) = -284
        for _ in 0..70 {
            src.push_str("    movw r8, #1234\n");
        }
        src.push_str("    bne loop_hdr\n");
        // Also check a truly short backward BNE still narrows to 2 bytes.
        src.push_str("short_hdr:\n    adds r0, r0, #1\n    bne short_hdr\n    bx lr\n");

        let out = assemble_arm(&src, 0x1000_0000, 0x1000_FFFF, None, None)
            .expect("backward BNE at disp=-284 must stay wide");
        // 120 * 2B (narrowed B) + 70 * 4B (movw) + 4B (wide BNE) + 2B (adds) + 2B (narrow BNE) + 2B (bx lr)
        assert_eq!(out.bin.len(), 120 * 2 + 70 * 4 + 4 + 2 + 2 + 2);
    }

    #[test]
    fn issue736_balign4_pads_with_thumb_nop_and_aligns_hot_loop_headers() {
        let src = r#".org 0x10000000
hot_fn:
    movs r0, #0
hot_fn__bb1:
    add.w r0, r0, #1
    cmp r0, #10
    bne hot_fn__bb1
    bx lr
size_fn:
    movs r0, #0
size_fn__bb1:
    add.w r0, r0, #1
    cmp r0, #10
    bne size_fn__bb1
    bx lr
"#;
        let mut speed_fns = std::collections::HashSet::new();
        speed_fns.insert("hot_fn".to_string());
        let mut all_fns = speed_fns.clone();
        all_fns.insert("size_fn".to_string());
        let aligned = align_hot_loop_headers(src, &speed_fns, &all_fns);
        assert!(
            aligned.contains("    .balign 4\nhot_fn__bb1:"),
            "expected .balign 4 before hot loop header:\n{aligned}"
        );
        assert!(
            !aligned.contains("    .balign 4\nsize_fn__bb1:"),
            "size-optimized function loop header should not be padded:\n{aligned}"
        );
        let out = assemble_arm(&aligned, 0x1000_0000, 0x1000_FFFF, None, None).expect("asm");
        let hdr = out.symbols["hot_fn__bb1"];
        assert_eq!(
            hdr, 0x1000_0004,
            "hot_fn__bb1 must be 4-byte aligned: {hdr:#x}"
        );
        // `movs r0, #0` is 2 bytes at offset 0 -> `.balign 4` inserts a 2-byte Thumb NOP (0xBF00).
        assert_eq!(
            u16::from_le_bytes([out.bin[2], out.bin[3]]),
            0xBF00,
            "expected 16-bit Thumb NOP (0xBF00) padding before hot loop header"
        );
    }

    #[test]
    fn issue744_aligns_module_qualified_speed_fns_and_duplicate_alias_headers() {
        let src = r#".org 0x20000000
size_helper:
    movs r0, #0
size_helper__bb1:
    adds r0, r0, #1
    cmp r0, #4
    bne size_helper__bb1
    bx lr
__core__osc_fm_w_87:
    movs r0, #0
__core__osc_fm_w_87__bb1:
__core__osc_fm_w_87__bb2:
    add.w r0, r0, #1
    cmp r0, #16
    bne __core__osc_fm_w_87__bb2
    bx lr
__rp2350b_sdm__modulate_ch_u16_153:
    movs r0, #0
__rp2350b_sdm__modulate_ch_u16_153__bb5:
__rp2350b_sdm__modulate_ch_u16_153__bb6:
    add.w r0, r0, #1
    cmp r0, #8
    bne __rp2350b_sdm__modulate_ch_u16_153__bb5
    bx lr
__core__cold_helper_99:
    movs r0, #0
__core__cold_helper_99__bb1:
    add.w r0, r0, #1
    cmp r0, #4
    bne __core__cold_helper_99__bb1
    bx lr
"#;
        let speed_fns: std::collections::HashSet<String> =
            ["__core__osc_fm_w_87", "__rp2350b_sdm__modulate_ch_u16_153"]
                .into_iter()
                .map(str::to_string)
                .collect();
        let all_fns: std::collections::HashSet<String> = [
            "size_helper",
            "__core__osc_fm_w_87",
            "__rp2350b_sdm__modulate_ch_u16_153",
            "__core__cold_helper_99",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        let aligned = align_hot_loop_headers(src, &speed_fns, &all_fns);
        assert!(
            aligned.contains("    .balign 4\n__core__osc_fm_w_87__bb1:\n__core__osc_fm_w_87__bb2:"),
            "expected .balign 4 before BOTH alias labels in __core__osc_fm_w_87:\n{aligned}"
        );
        assert!(
            aligned.contains(
                "    .balign 4\n__rp2350b_sdm__modulate_ch_u16_153__bb5:\n__rp2350b_sdm__modulate_ch_u16_153__bb6:"
            ),
            "expected .balign 4 before BOTH alias labels in __rp2350b_sdm__modulate_ch_u16_153:\n{aligned}"
        );
        assert!(
            !aligned.contains("    .balign 4\n__core__cold_helper_99__bb1:"),
            "size-mode module-qualified fn must not be padded:\n{aligned}"
        );
        let out = assemble_arm(&aligned, 0x2000_0000, 0x2000_FFFF, None, None).expect("asm");
        for lbl in [
            "__core__osc_fm_w_87__bb1",
            "__core__osc_fm_w_87__bb2",
            "__rp2350b_sdm__modulate_ch_u16_153__bb5",
            "__rp2350b_sdm__modulate_ch_u16_153__bb6",
        ] {
            let addr = out.symbols[lbl];
            assert_eq!(addr % 4, 0, "{lbl} must be 4-byte aligned (got {addr:#x})");
        }
        assert_eq!(
            out.symbols["__core__osc_fm_w_87__bb1"],
            out.symbols["__core__osc_fm_w_87__bb2"]
        );
    }

    #[test]
    fn issue746_skips_balign4_for_16bit_headers_and_loop_exit_fallthroughs() {
        let src = r#".org 0x200818c0
__rp2350b_fc_bus__core1_bus_loop_202:
    movs r0, #0
__rp2350b_fc_bus__core1_bus_loop_202__bb1:
    add.w r0, r0, #1
    cmp r0, #16
    bne __rp2350b_fc_bus__core1_bus_loop_202__bb1
__rp2350b_fc_bus__core1_bus_loop_202__bb2:
    ldr r6, [r4, #28]
    str r3, [r4, #16]
__rp2350b_fc_bus__core1_bus_loop_202__bb3:
    cmp r5, #0
    bne __rp2350b_fc_bus__core1_bus_loop_202__bb3
    b __rp2350b_fc_bus__core1_bus_loop_202__bb2
__rp2350b_fc_bus__core1_bus_loop_202__bb4:
    add.w r1, r1, #1
    cmp r1, #16
    bne __rp2350b_fc_bus__core1_bus_loop_202__bb4
__rp2350b_fc_bus__core1_bus_loop_202__bb5:
    ldr.w r6, [r4, #28]
    b __rp2350b_fc_bus__core1_bus_loop_202__bb5
"#;
        let speed_fns: std::collections::HashSet<String> =
            ["__rp2350b_fc_bus__core1_bus_loop_202".to_string()]
                .into_iter()
                .collect();
        let aligned = align_hot_loop_headers(src, &speed_fns, &speed_fns);
        // 32-bit spin-loop header __bb1 IS aligned.
        assert!(
            aligned.contains("    .balign 4\n__rp2350b_fc_bus__core1_bus_loop_202__bb1:"),
            "expected .balign 4 on 32-bit spin-loop header __bb1:\n{aligned}"
        );
        // 16-bit headers (__bb2 `ldr r6, [r4, #28]`, __bb3 `cmp r5, #0`) must NOT get .balign 4.
        assert!(
            !aligned.contains("    .balign 4\n__rp2350b_fc_bus__core1_bus_loop_202__bb2:"),
            "must not emit .balign 4 before 16-bit header / loop-exit fallthrough __bb2:\n{aligned}"
        );
        assert!(
            !aligned.contains("    .balign 4\n__rp2350b_fc_bus__core1_bus_loop_202__bb3:"),
            "must not emit .balign 4 before 16-bit header __bb3:\n{aligned}"
        );
        // Even a 32-bit header (__bb5) immediately on a spin-loop exit fallthrough must NOT get .balign 4.
        assert!(
            !aligned.contains("    .balign 4\n__rp2350b_fc_bus__core1_bus_loop_202__bb5:"),
            "must not emit .balign 4 on loop-exit fallthrough __bb5:\n{aligned}"
        );
        let out = assemble_arm(&aligned, 0x2008_18c0, 0x2008_FFFF, None, None).expect("asm");
        assert_eq!(
            out.symbols["__rp2350b_fc_bus__core1_bus_loop_202__bb1"] % 4,
            0
        );
    }

    #[test]
    fn issue747_skips_balign4_before_volatile_spin_wait_poll_loop() {
        let src = r#".org 0x200818c0
__rp2350b_fc_bus__core1_bus_loop_203:
    cmp r6, #0
    bne __rp2350b_fc_bus__core1_bus_loop_203__bb9
__rp2350b_fc_bus__core1_bus_loop_203__bb1:
    ldr.w r12, [r4]
    tst.w r12, #256
    bne __rp2350b_fc_bus__core1_bus_loop_203__bb1
__rp2350b_fc_bus__core1_bus_loop_203__bb9:
    bx lr
"#;
        let speed_fns: std::collections::HashSet<String> =
            ["__rp2350b_fc_bus__core1_bus_loop_203".to_string()]
                .into_iter()
                .collect();
        let aligned = align_hot_loop_headers(src, &speed_fns, &speed_fns);
        assert!(
            !aligned.contains(".balign 4"),
            "issue #747: tiny volatile spin-wait poll loop must not get .balign 4 NOP:\n{aligned}"
        );
    }
}
