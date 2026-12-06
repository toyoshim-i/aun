//! Built-in two-pass WDC 65C816 assembler emitting `aun_link::RelocObject` and linking via `aun-link`.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct AssembledOutput {
    pub bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub sfc_rom: Option<Vec<u8>>,
    pub symbols: HashMap<String, u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AddrMode {
    Imp,
    Acc,
    Imm8,
    Imm16,
    Dp,
    DpX,
    DpY,
    Abs,
    AbsX,
    AbsY,
    Ind,
    IndX,
    IndY,
    Rel,
}

#[derive(Debug, Clone)]
enum Stmt {
    Label(String),
    Org(u16),
    SetA16(bool),
    SetI16(bool),
    Byte(Vec<String>),
    Word(Vec<String>),
    Res(usize),
    Inst {
        mnem: String,
        operand: Option<String>,
    },
}

fn strip_comment(line: &str) -> &str {
    let mut in_str = false;
    for (i, b) in line.bytes().enumerate() {
        if b == b'"' {
            in_str = !in_str;
        } else if !in_str && b == b';' {
            return &line[..i];
        }
    }
    line
}

fn split_csv(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    for ch in s.chars() {
        match ch {
            '"' => {
                in_str = !in_str;
                cur.push(ch);
            }
            ',' if !in_str => {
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

fn eval_atom(tok: &str, pc: u16, syms: &HashMap<String, u16>) -> Option<i32> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    if t == "*" || t == "." {
        return Some(pc as i32);
    }
    if let Some(hex) = t.strip_prefix('$') {
        return i32::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return i32::from_str_radix(hex, 16).ok();
    }
    if let Some(bin) = t.strip_prefix('%') {
        return i32::from_str_radix(bin, 2).ok();
    }
    if let Ok(n) = t.parse::<i32>() {
        return Some(n);
    }
    syms.get(t).map(|&v| v as i32)
}

fn eval_expr_opt(expr: &str, pc: u16, syms: &HashMap<String, u16>) -> Option<i32> {
    let e = expr.trim();
    if e.is_empty() {
        return None;
    }
    if let Some(rest) = e.strip_prefix('<') {
        return eval_expr_opt(rest, pc, syms).map(|v| v & 0xFF);
    }
    if let Some(rest) = e.strip_prefix('>') {
        return eval_expr_opt(rest, pc, syms).map(|v| (v >> 8) & 0xFF);
    }
    if e.starts_with('(') && e.ends_with(')') {
        let mut depth = 0i32;
        let mut wraps_all = true;
        for (i, ch) in e.char_indices() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 && i + 1 < e.len() {
                    wraps_all = false;
                    break;
                }
            }
        }
        if wraps_all {
            return eval_expr_opt(&e[1..e.len() - 1], pc, syms);
        }
    }
    let mut depth = 0i32;
    let bytes = e.as_bytes();
    for i in (1..bytes.len()).rev() {
        match bytes[i] {
            b')' => depth += 1,
            b'(' => depth -= 1,
            b'+' if depth == 0 => {
                let l = eval_expr_opt(&e[..i], pc, syms)?;
                let r = eval_expr_opt(&e[i + 1..], pc, syms)?;
                return Some(l + r);
            }
            b'-' if depth == 0 => {
                let l = eval_expr_opt(&e[..i], pc, syms)?;
                let r = eval_expr_opt(&e[i + 1..], pc, syms)?;
                return Some(l - r);
            }
            _ => {}
        }
    }
    eval_atom(e, pc, syms)
}

fn eval_expr(expr: &str, pc: u16, syms: &HashMap<String, u16>) -> Result<i32, String> {
    eval_expr_opt(expr, pc, syms)
        .ok_or_else(|| format!("cannot evaluate 65816 expression `{expr}`"))
}

fn is_branch(mnem: &str) -> bool {
    matches!(
        mnem,
        "BCC" | "BCS" | "BEQ" | "BMI" | "BNE" | "BPL" | "BVC" | "BVS" | "BRA"
    )
}

fn imm_uses_a_width(mnem: &str) -> bool {
    matches!(
        mnem,
        "LDA" | "ADC" | "SBC" | "AND" | "ORA" | "EOR" | "CMP" | "BIT"
    )
}

fn imm_uses_i_width(mnem: &str) -> bool {
    matches!(mnem, "LDX" | "LDY" | "CPX" | "CPY")
}

fn opcode_for(mnem: &str, mode: AddrMode) -> Option<u8> {
    use AddrMode::*;
    Some(match (mnem, mode) {
        // Load / Store
        ("LDA", Imm8) | ("LDA", Imm16) => 0xA9,
        ("LDA", Dp) => 0xA5,
        ("LDA", DpX) => 0xB5,
        ("LDA", Abs) => 0xAD,
        ("LDA", AbsX) => 0xBD,
        ("LDA", AbsY) => 0xB9,
        ("LDA", IndX) => 0xA1,
        ("LDA", IndY) => 0xB1,

        ("LDX", Imm8) | ("LDX", Imm16) => 0xA2,
        ("LDX", Dp) => 0xA6,
        ("LDX", DpY) => 0xB6,
        ("LDX", Abs) => 0xAE,
        ("LDX", AbsY) => 0xBE,

        ("LDY", Imm8) | ("LDY", Imm16) => 0xA0,
        ("LDY", Dp) => 0xA4,
        ("LDY", DpX) => 0xB4,
        ("LDY", Abs) => 0xAC,
        ("LDY", AbsX) => 0xBC,

        ("STA", Dp) => 0x85,
        ("STA", DpX) => 0x95,
        ("STA", Abs) => 0x8D,
        ("STA", AbsX) => 0x9D,
        ("STA", AbsY) => 0x99,
        ("STA", IndX) => 0x81,
        ("STA", IndY) => 0x91,

        ("STX", Dp) => 0x86,
        ("STX", DpY) => 0x96,
        ("STX", Abs) => 0x8E,

        ("STY", Dp) => 0x84,
        ("STY", DpX) => 0x94,
        ("STY", Abs) => 0x8C,

        // 65C02 / 65C816 STZ
        ("STZ", Dp) => 0x64,
        ("STZ", DpX) => 0x74,
        ("STZ", Abs) => 0x9C,
        ("STZ", AbsX) => 0x9E,

        // Transfers & 65C816 Native Mode Control
        ("TAX", Imp) => 0xAA,
        ("TAY", Imp) => 0xA8,
        ("TXA", Imp) => 0x8A,
        ("TYA", Imp) => 0x98,
        ("TSX", Imp) => 0xBA,
        ("TXS", Imp) => 0x9A,
        ("TCD", Imp) => 0x5B,
        ("TDC", Imp) => 0x7B,
        ("TCS", Imp) => 0x1B,
        ("TSC", Imp) => 0x3B,
        ("XBA", Imp) => 0xEB,
        ("XCE", Imp) => 0xFB,
        ("REP", Imm8) => 0xC2,
        ("SEP", Imm8) => 0xE2,

        // Stack (6502 + 65C816)
        ("PHA", Imp) => 0x48,
        ("PHP", Imp) => 0x08,
        ("PLA", Imp) => 0x68,
        ("PLP", Imp) => 0x28,
        ("PHX", Imp) => 0xDA,
        ("PHY", Imp) => 0x5A,
        ("PLX", Imp) => 0xFA,
        ("PLY", Imp) => 0x7A,
        ("PHB", Imp) => 0x8B,
        ("PLB", Imp) => 0xAB,
        ("PHK", Imp) => 0x4B,
        ("PHD", Imp) => 0x0B,
        ("PLD", Imp) => 0x2B,
        ("PEA", Abs) | ("PEA", Imm16) => 0xF4,

        // Logic
        ("AND", Imm8) | ("AND", Imm16) => 0x29,
        ("AND", Dp) => 0x25,
        ("AND", DpX) => 0x35,
        ("AND", Abs) => 0x2D,
        ("AND", AbsX) => 0x3D,
        ("AND", AbsY) => 0x39,
        ("AND", IndX) => 0x21,
        ("AND", IndY) => 0x31,

        ("EOR", Imm8) | ("EOR", Imm16) => 0x49,
        ("EOR", Dp) => 0x45,
        ("EOR", DpX) => 0x55,
        ("EOR", Abs) => 0x4D,
        ("EOR", AbsX) => 0x5D,
        ("EOR", AbsY) => 0x59,
        ("EOR", IndX) => 0x41,
        ("EOR", IndY) => 0x51,

        ("ORA", Imm8) | ("ORA", Imm16) => 0x09,
        ("ORA", Dp) => 0x05,
        ("ORA", DpX) => 0x15,
        ("ORA", Abs) => 0x0D,
        ("ORA", AbsX) => 0x1D,
        ("ORA", AbsY) => 0x19,
        ("ORA", IndX) => 0x01,
        ("ORA", IndY) => 0x11,

        ("BIT", Imm8) | ("BIT", Imm16) => 0x89,
        ("BIT", Dp) => 0x24,
        ("BIT", Abs) => 0x2C,

        // Arithmetic
        ("ADC", Imm8) | ("ADC", Imm16) => 0x69,
        ("ADC", Dp) => 0x65,
        ("ADC", DpX) => 0x75,
        ("ADC", Abs) => 0x6D,
        ("ADC", AbsX) => 0x7D,
        ("ADC", AbsY) => 0x79,
        ("ADC", IndX) => 0x61,
        ("ADC", IndY) => 0x71,

        ("SBC", Imm8) | ("SBC", Imm16) => 0xE9,
        ("SBC", Dp) => 0xE5,
        ("SBC", DpX) => 0xF5,
        ("SBC", Abs) => 0xED,
        ("SBC", AbsX) => 0xFD,
        ("SBC", AbsY) => 0xF9,
        ("SBC", IndX) => 0xE1,
        ("SBC", IndY) => 0xF1,

        ("CMP", Imm8) | ("CMP", Imm16) => 0xC9,
        ("CMP", Dp) => 0xC5,
        ("CMP", DpX) => 0xD5,
        ("CMP", Abs) => 0xCD,
        ("CMP", AbsX) => 0xDD,
        ("CMP", AbsY) => 0xD9,
        ("CMP", IndX) => 0xC1,
        ("CMP", IndY) => 0xD1,

        ("CPX", Imm8) | ("CPX", Imm16) => 0xE0,
        ("CPX", Dp) => 0xE4,
        ("CPX", Abs) => 0xEC,

        ("CPY", Imm8) | ("CPY", Imm16) => 0xC0,
        ("CPY", Dp) => 0xC4,
        ("CPY", Abs) => 0xCC,

        // Inc / Dec
        ("INC", Acc) | ("INC", Imp) => 0x1A,
        ("INC", Dp) => 0xE6,
        ("INC", DpX) => 0xF6,
        ("INC", Abs) => 0xEE,
        ("INC", AbsX) => 0xFE,
        ("INX", Imp) => 0xE8,
        ("INY", Imp) => 0xC8,

        ("DEC", Acc) | ("DEC", Imp) => 0x3A,
        ("DEC", Dp) => 0xC6,
        ("DEC", DpX) => 0xD6,
        ("DEC", Abs) => 0xCE,
        ("DEC", AbsX) => 0xDE,
        ("DEX", Imp) => 0xCA,
        ("DEY", Imp) => 0x88,

        // Shifts / Rotates
        ("ASL", Acc) | ("ASL", Imp) => 0x0A,
        ("ASL", Dp) => 0x06,
        ("ASL", DpX) => 0x16,
        ("ASL", Abs) => 0x0E,
        ("ASL", AbsX) => 0x1E,

        ("LSR", Acc) | ("LSR", Imp) => 0x4A,
        ("LSR", Dp) => 0x46,
        ("LSR", DpX) => 0x56,
        ("LSR", Abs) => 0x4E,
        ("LSR", AbsX) => 0x5E,

        ("ROL", Acc) | ("ROL", Imp) => 0x2A,
        ("ROL", Dp) => 0x26,
        ("ROL", DpX) => 0x36,
        ("ROL", Abs) => 0x2E,
        ("ROL", AbsX) => 0x3E,

        ("ROR", Acc) | ("ROR", Imp) => 0x6A,
        ("ROR", Dp) => 0x66,
        ("ROR", DpX) => 0x76,
        ("ROR", Abs) => 0x6E,
        ("ROR", AbsX) => 0x7E,

        // Jumps / Calls / Returns / Halt
        ("JMP", Abs) => 0x4C,
        ("JMP", Ind) => 0x6C,
        ("JSR", Abs) => 0x20,
        ("RTS", Imp) => 0x60,
        ("RTL", Imp) => 0x6B,
        ("RTI", Imp) => 0x40,
        ("BRK", Imp) => 0x00,
        ("NOP", Imp) => 0xEA,
        ("WAI", Imp) => 0xCB,
        ("STP", Imp) => 0xDB,

        // Branches
        ("BRA", Rel) => 0x80,
        ("BPL", Rel) => 0x10,
        ("BMI", Rel) => 0x30,
        ("BVC", Rel) => 0x50,
        ("BVS", Rel) => 0x70,
        ("BCC", Rel) => 0x90,
        ("BCS", Rel) => 0xB0,
        ("BNE", Rel) => 0xD0,
        ("BEQ", Rel) => 0xF0,

        // Flags
        ("CLC", Imp) => 0x18,
        ("CLD", Imp) => 0xD8,
        ("CLI", Imp) => 0x58,
        ("CLV", Imp) => 0xB8,
        ("SEC", Imp) => 0x38,
        ("SED", Imp) => 0xF8,
        ("SEI", Imp) => 0x78,

        _ => return None,
    })
}

fn mode_size(mode: AddrMode) -> u16 {
    match mode {
        AddrMode::Imp | AddrMode::Acc => 1,
        AddrMode::Imm8
        | AddrMode::Dp
        | AddrMode::DpX
        | AddrMode::DpY
        | AddrMode::IndX
        | AddrMode::IndY
        | AddrMode::Rel => 2,
        AddrMode::Imm16 | AddrMode::Abs | AddrMode::AbsX | AddrMode::AbsY | AddrMode::Ind => 3,
    }
}

fn parse_operand<'a>(
    mnem: &str,
    operand: Option<&'a str>,
    known_dp: bool,
    a16: bool,
    i16: bool,
) -> Result<(AddrMode, Option<&'a str>), String> {
    let Some(raw) = operand.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((AddrMode::Imp, None));
    };
    if raw.eq_ignore_ascii_case("A") {
        return Ok((AddrMode::Acc, None));
    }
    if is_branch(mnem) {
        return Ok((AddrMode::Rel, Some(raw)));
    }
    if let Some(imm) = raw.strip_prefix('#') {
        let is_16 =
            (a16 && imm_uses_a_width(mnem)) || (i16 && imm_uses_i_width(mnem)) || mnem == "PEA";
        let mode = if is_16 {
            AddrMode::Imm16
        } else {
            AddrMode::Imm8
        };
        return Ok((mode, Some(imm.trim())));
    }
    if raw.starts_with('(') {
        let up = raw.to_ascii_uppercase();
        if up.ends_with("),Y") {
            return Ok((AddrMode::IndY, Some(raw[1..raw.len() - 3].trim())));
        }
        if up.ends_with(",X)") {
            return Ok((AddrMode::IndX, Some(raw[1..raw.len() - 3].trim())));
        }
        if raw.ends_with(')') {
            return Ok((AddrMode::Ind, Some(raw[1..raw.len() - 1].trim())));
        }
    }
    if let Some((lhs, rhs)) = raw.rsplit_once(',') {
        let idx = rhs.trim().to_ascii_uppercase();
        let expr = lhs.trim();
        if idx == "X" {
            let mode = if known_dp && opcode_for(mnem, AddrMode::DpX).is_some() {
                AddrMode::DpX
            } else {
                AddrMode::AbsX
            };
            return Ok((mode, Some(expr)));
        }
        if idx == "Y" {
            let mode = if known_dp && opcode_for(mnem, AddrMode::DpY).is_some() {
                AddrMode::DpY
            } else {
                AddrMode::AbsY
            };
            return Ok((mode, Some(expr)));
        }
    }
    let mode = if known_dp && opcode_for(mnem, AddrMode::Dp).is_some() {
        AddrMode::Dp
    } else {
        AddrMode::Abs
    };
    Ok((mode, Some(raw)))
}

fn operand_expr_str(operand: Option<&str>) -> Option<&str> {
    let raw = operand.map(str::trim).filter(|s| !s.is_empty())?;
    if raw.eq_ignore_ascii_case("A") || raw.starts_with('#') || raw.starts_with('(') {
        return None;
    }
    if let Some((lhs, _)) = raw.rsplit_once(',') {
        Some(lhs.trim())
    } else {
        Some(raw)
    }
}

/// Assembles WDC 65C816 assembly source and links via `aun-link`.
pub fn assemble_wdc65816(
    src: &str,
    code_origin: u16,
    code_limit: u16,
    sfc_header: Option<&aun_link::SfcHeaderConfig>,
) -> Result<AssembledOutput, String> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut syms: HashMap<String, u16> = HashMap::new();

    for raw_line in src.lines() {
        let mut line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if let Some((lhs, rhs)) = line.split_once('=')
            && !lhs.contains(':')
            && !lhs.trim().contains(char::is_whitespace)
        {
            let name = lhs.trim().to_string();
            let val = eval_expr(rhs.trim(), 0, &syms)? as u16;
            syms.insert(name, val);
            continue;
        }
        while let Some((lbl, rest)) = line.split_once(':') {
            let l = lbl.trim();
            if !l.is_empty() && !l.contains(char::is_whitespace) {
                stmts.push(Stmt::Label(l.to_string()));
                line = rest.trim();
            } else {
                break;
            }
        }
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or("").trim();
        let tail = parts.next().map(str::trim).filter(|s| !s.is_empty());
        let head_up = head.to_ascii_uppercase();
        match head_up.as_str() {
            ".ORG" | "ORG" => {
                let expr = tail.ok_or_else(|| "`.org` requires an address".to_string())?;
                stmts.push(Stmt::Org(eval_expr(expr, 0, &syms)? as u16));
            }
            ".A8" => stmts.push(Stmt::SetA16(false)),
            ".A16" => stmts.push(Stmt::SetA16(true)),
            ".I8" => stmts.push(Stmt::SetI16(false)),
            ".I16" => stmts.push(Stmt::SetI16(true)),
            ".BYTE" | ".DB" => {
                let expr = tail.ok_or_else(|| "`.byte` requires operands".to_string())?;
                stmts.push(Stmt::Byte(split_csv(expr)));
            }
            ".WORD" | ".DW" => {
                let expr = tail.ok_or_else(|| "`.word` requires operands".to_string())?;
                stmts.push(Stmt::Word(split_csv(expr)));
            }
            ".RES" | ".DS" => {
                let expr = tail.ok_or_else(|| "`.res` requires a byte count".to_string())?;
                stmts.push(Stmt::Res(eval_expr(expr, 0, &syms)? as usize));
            }
            _ => {
                stmts.push(Stmt::Inst {
                    mnem: head_up,
                    operand: tail.map(str::to_string),
                });
            }
        }
    }

    // Pass 1: record label addresses and freeze addressing modes.
    let mut pc = code_origin;
    let mut a16 = false;
    let mut i16 = false;
    let mut inst_modes: Vec<Option<AddrMode>> = Vec::with_capacity(stmts.len());
    for st in &stmts {
        match st {
            Stmt::Label(name) => {
                syms.insert(name.clone(), pc);
                inst_modes.push(None);
            }
            Stmt::Org(addr) => {
                pc = *addr;
                inst_modes.push(None);
            }
            Stmt::SetA16(v) => {
                a16 = *v;
                inst_modes.push(None);
            }
            Stmt::SetI16(v) => {
                i16 = *v;
                inst_modes.push(None);
            }
            Stmt::Byte(items) => {
                for it in items {
                    let t = it.trim();
                    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
                        pc = pc.wrapping_add((t.len() - 2) as u16);
                    } else {
                        pc = pc.wrapping_add(1);
                    }
                }
                inst_modes.push(None);
            }
            Stmt::Word(items) => {
                pc = pc.wrapping_add((items.len() * 2) as u16);
                inst_modes.push(None);
            }
            Stmt::Res(n) => {
                pc = pc.wrapping_add(*n as u16);
                inst_modes.push(None);
            }
            Stmt::Inst { mnem, operand } => {
                let known_dp = operand_expr_str(operand.as_deref())
                    .and_then(|e| eval_expr_opt(e, pc, &syms))
                    .is_some_and(|v| (0..=0xFF).contains(&v));
                let (mode, _) = parse_operand(mnem, operand.as_deref(), known_dp, a16, i16)?;
                if opcode_for(mnem, mode).is_none() {
                    return Err(format!(
                        "unsupported 65816 instruction `{mnem} {}` (mode {mode:?})",
                        operand.as_deref().unwrap_or("")
                    ));
                }
                pc = pc.wrapping_add(mode_size(mode));
                inst_modes.push(Some(mode));
            }
        }
    }

    // Pass 2: emit segments.
    let mut segments: Vec<(u16, Vec<u8>)> = Vec::new();
    let mut cur_start = code_origin;
    let mut cur_bytes: Vec<u8> = Vec::new();
    let flush = |start: &mut u16, bytes: &mut Vec<u8>, segs: &mut Vec<(u16, Vec<u8>)>| {
        if !bytes.is_empty() {
            segs.push((*start, std::mem::take(bytes)));
        }
    };

    pc = code_origin;
    a16 = false;
    i16 = false;
    for (idx, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Label(_) => {}
            Stmt::SetA16(v) => a16 = *v,
            Stmt::SetI16(v) => i16 = *v,
            Stmt::Org(addr) => {
                if *addr != pc {
                    flush(&mut cur_start, &mut cur_bytes, &mut segments);
                    pc = *addr;
                    cur_start = pc;
                }
            }
            Stmt::Byte(items) => {
                for it in items {
                    let t = it.trim();
                    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
                        cur_bytes.extend_from_slice(&t.as_bytes()[1..t.len() - 1]);
                        pc = pc.wrapping_add((t.len() - 2) as u16);
                    } else {
                        let v = eval_expr(t, pc, &syms)? as u8;
                        cur_bytes.push(v);
                        pc = pc.wrapping_add(1);
                    }
                }
            }
            Stmt::Word(items) => {
                for it in items {
                    let v = eval_expr(it, pc, &syms)? as u16;
                    cur_bytes.push((v & 0xFF) as u8);
                    cur_bytes.push((v >> 8) as u8);
                    pc = pc.wrapping_add(2);
                }
            }
            Stmt::Res(n) => {
                cur_bytes.resize(cur_bytes.len() + *n, 0);
                pc = pc.wrapping_add(*n as u16);
            }
            Stmt::Inst { mnem, operand } => {
                let mode = inst_modes[idx].unwrap();
                let known_dp = matches!(mode, AddrMode::Dp | AddrMode::DpX | AddrMode::DpY);
                let (_, expr_opt) = parse_operand(mnem, operand.as_deref(), known_dp, a16, i16)?;
                let op = opcode_for(mnem, mode).unwrap();
                cur_bytes.push(op);
                let sz = mode_size(mode);
                match mode {
                    AddrMode::Imp | AddrMode::Acc => {}
                    AddrMode::Imm8
                    | AddrMode::Dp
                    | AddrMode::DpX
                    | AddrMode::DpY
                    | AddrMode::IndX
                    | AddrMode::IndY => {
                        let val = eval_expr(expr_opt.unwrap(), pc, &syms)?;
                        cur_bytes.push((val & 0xFF) as u8);
                    }
                    AddrMode::Imm16
                    | AddrMode::Abs
                    | AddrMode::AbsX
                    | AddrMode::AbsY
                    | AddrMode::Ind => {
                        let val = eval_expr(expr_opt.unwrap(), pc, &syms)? as u16;
                        cur_bytes.push((val & 0xFF) as u8);
                        cur_bytes.push((val >> 8) as u8);
                    }
                    AddrMode::Rel => {
                        let target = eval_expr(expr_opt.unwrap(), pc, &syms)?;
                        let disp = target - (pc as i32 + 2);
                        if !(-128..=127).contains(&disp) {
                            return Err(format!(
                                "65816 branch `{mnem} {}` out of range (disp = {disp}) at 0x{pc:04X}",
                                expr_opt.unwrap()
                            ));
                        }
                        cur_bytes.push((disp as i8) as u8);
                    }
                }
                pc = pc.wrapping_add(sz);
            }
        }
    }
    flush(&mut cur_start, &mut cur_bytes, &mut segments);

    // Build RelocObject and link via aun-link.
    let mut obj = aun_link::RelocObject::new("wdc65816.o", aun_link::Arch::Wdc65816);
    for (idx, (addr, data)) in segments.into_iter().enumerate() {
        let mut sec = aun_link::Section::progbits(format!(".text.{idx}"), data);
        sec.space = Some("PrgRom".to_string());
        sec.fixed_addr = Some(addr as u32);
        obj.sections.push(sec);
    }
    for (name, &addr) in &syms {
        obj.symbols.push(aun_link::Symbol {
            name: name.clone(),
            binding: aun_link::SymbolBinding::Global,
            location: aun_link::SymbolLocation::Absolute(addr as u32),
            size: 0,
        });
    }

    let link_cfg = aun_link::LinkConfig {
        arch: aun_link::Arch::Wdc65816,
        regions: vec![aun_link::MemoryRegion::new(
            "PrgRom",
            code_origin as u32,
            code_limit as u32,
        )],
        default_region: "PrgRom".to_string(),
        entry_symbol: syms
            .contains_key("__aun_reset")
            .then(|| "__aun_reset".to_string()),
    };
    let linked = aun_link::link_objects(&[obj], &link_cfg)?;
    let bin = aun_link::to_flat_bin(&linked, code_origin as u32, 0x00);
    let elf_bytes = aun_link::write_exec_elf(&linked);
    let sfc_rom = match sfc_header {
        Some(hdr) => Some(aun_link::to_sfc_rom(&linked, hdr)?),
        None => None,
    };

    Ok(AssembledOutput {
        bin,
        elf_bytes,
        sfc_rom,
        symbols: syms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_65816_native_mode_and_links_sfc_rom_with_checksum() {
        let asm = "\
            .org $8000
        __aun_reset:
            sei
            clc
            xce
            rep #$10
            .i16
            ldx #$1FFF
            txs
            sep #$30
            .i8
            stz $0010
        halt:
            bra halt
            .org $FFE4
            .word halt, halt, halt, halt, halt, halt
            .org $FFF4
            .word halt, halt, halt, halt, __aun_reset, halt
        ";
        let hdr = aun_link::SfcHeaderConfig::lorom_32k("AUN 65816 TEST");
        let out = assemble_wdc65816(asm, 0x8000, 0xFFFF, Some(&hdr)).expect("assemble 65816");
        let sfc = out.sfc_rom.expect("sfc rom");
        assert_eq!(sfc.len(), 32768);
        // Verify SNES checksum + complement == 0xFFFF.
        let comp = u16::from_le_bytes([sfc[0x7FDC], sfc[0x7FDD]]);
        let sum = u16::from_le_bytes([sfc[0x7FDE], sfc[0x7FDF]]);
        assert_eq!(comp ^ sum, 0xFFFF);
        let actual_sum: u16 = sfc.iter().fold(0u16, |acc, &b| acc.wrapping_add(b as u16));
        assert_eq!(actual_sum, sum);
    }
}
