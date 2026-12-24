//! Built-in two-pass MOS 6502 assembler emitting `aun_link::RelocObject` and linking via `aun-link`.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct AssembledOutput {
    pub bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub nes_rom: Option<Vec<u8>>,
    pub pce_rom: Option<Vec<u8>>,
    pub symbols: HashMap<String, u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AddrMode {
    Imp,
    Acc,
    Imm,
    Zp,
    ZpX,
    ZpY,
    Abs,
    AbsX,
    AbsY,
    Ind,
    IndX,
    IndY,
    Rel,
    /// HuC6280 7-byte block transfer: `op src_lo src_hi dst_lo dst_hi len_lo len_hi`.
    Block3,
}

#[derive(Debug, Clone)]
enum Stmt {
    Label(String),
    Org(u16),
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
    // Split on top-level '+' or '-' (right-to-left for left-associativity).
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
    eval_expr_opt(expr, pc, syms).ok_or_else(|| format!("cannot evaluate 6502 expression `{expr}`"))
}

fn is_branch(mnem: &str) -> bool {
    matches!(
        mnem,
        "BCC" | "BCS" | "BEQ" | "BMI" | "BNE" | "BPL" | "BVC" | "BVS" | "BRA"
    )
}

fn is_block3(mnem: &str) -> bool {
    matches!(mnem, "TII" | "TDD" | "TIN" | "TIA" | "TAI")
}

fn opcode_for(mnem: &str, mode: AddrMode) -> Option<u8> {
    use AddrMode::*;
    Some(match (mnem, mode) {
        // Load / Store
        ("LDA", Imm) => 0xA9,
        ("LDA", Zp) => 0xA5,
        ("LDA", ZpX) => 0xB5,
        ("LDA", Abs) => 0xAD,
        ("LDA", AbsX) => 0xBD,
        ("LDA", AbsY) => 0xB9,
        ("LDA", IndX) => 0xA1,
        ("LDA", IndY) => 0xB1,

        ("LDX", Imm) => 0xA2,
        ("LDX", Zp) => 0xA6,
        ("LDX", ZpY) => 0xB6,
        ("LDX", Abs) => 0xAE,
        ("LDX", AbsY) => 0xBE,

        ("LDY", Imm) => 0xA0,
        ("LDY", Zp) => 0xA4,
        ("LDY", ZpX) => 0xB4,
        ("LDY", Abs) => 0xAC,
        ("LDY", AbsX) => 0xBC,

        ("STA", Zp) => 0x85,
        ("STA", ZpX) => 0x95,
        ("STA", Abs) => 0x8D,
        ("STA", AbsX) => 0x9D,
        ("STA", AbsY) => 0x99,
        ("STA", IndX) => 0x81,
        ("STA", IndY) => 0x91,

        ("STX", Zp) => 0x86,
        ("STX", ZpY) => 0x96,
        ("STX", Abs) => 0x8E,

        ("STY", Zp) => 0x84,
        ("STY", ZpX) => 0x94,
        ("STY", Abs) => 0x8C,

        // Transfers
        ("TAX", Imp) => 0xAA,
        ("TAY", Imp) => 0xA8,
        ("TXA", Imp) => 0x8A,
        ("TYA", Imp) => 0x98,
        ("TSX", Imp) => 0xBA,
        ("TXS", Imp) => 0x9A,

        // Stack
        ("PHA", Imp) => 0x48,
        ("PHP", Imp) => 0x08,
        ("PLA", Imp) => 0x68,
        ("PLP", Imp) => 0x28,

        // Logic
        ("AND", Imm) => 0x29,
        ("AND", Zp) => 0x25,
        ("AND", ZpX) => 0x35,
        ("AND", Abs) => 0x2D,
        ("AND", AbsX) => 0x3D,
        ("AND", AbsY) => 0x39,
        ("AND", IndX) => 0x21,
        ("AND", IndY) => 0x31,

        ("EOR", Imm) => 0x49,
        ("EOR", Zp) => 0x45,
        ("EOR", ZpX) => 0x55,
        ("EOR", Abs) => 0x4D,
        ("EOR", AbsX) => 0x5D,
        ("EOR", AbsY) => 0x59,
        ("EOR", IndX) => 0x41,
        ("EOR", IndY) => 0x51,

        ("ORA", Imm) => 0x09,
        ("ORA", Zp) => 0x05,
        ("ORA", ZpX) => 0x15,
        ("ORA", Abs) => 0x0D,
        ("ORA", AbsX) => 0x1D,
        ("ORA", AbsY) => 0x19,
        ("ORA", IndX) => 0x01,
        ("ORA", IndY) => 0x11,

        ("BIT", Zp) => 0x24,
        ("BIT", Abs) => 0x2C,

        // Arithmetic
        ("ADC", Imm) => 0x69,
        ("ADC", Zp) => 0x65,
        ("ADC", ZpX) => 0x75,
        ("ADC", Abs) => 0x6D,
        ("ADC", AbsX) => 0x7D,
        ("ADC", AbsY) => 0x79,
        ("ADC", IndX) => 0x61,
        ("ADC", IndY) => 0x71,

        ("SBC", Imm) => 0xE9,
        ("SBC", Zp) => 0xE5,
        ("SBC", ZpX) => 0xF5,
        ("SBC", Abs) => 0xED,
        ("SBC", AbsX) => 0xFD,
        ("SBC", AbsY) => 0xF9,
        ("SBC", IndX) => 0xE1,
        ("SBC", IndY) => 0xF1,

        ("CMP", Imm) => 0xC9,
        ("CMP", Zp) => 0xC5,
        ("CMP", ZpX) => 0xD5,
        ("CMP", Abs) => 0xCD,
        ("CMP", AbsX) => 0xDD,
        ("CMP", AbsY) => 0xD9,
        ("CMP", IndX) => 0xC1,
        ("CMP", IndY) => 0xD1,

        ("CPX", Imm) => 0xE0,
        ("CPX", Zp) => 0xE4,
        ("CPX", Abs) => 0xEC,

        ("CPY", Imm) => 0xC0,
        ("CPY", Zp) => 0xC4,
        ("CPY", Abs) => 0xCC,

        // Inc / Dec
        ("INC", Zp) => 0xE6,
        ("INC", ZpX) => 0xF6,
        ("INC", Abs) => 0xEE,
        ("INC", AbsX) => 0xFE,
        ("INX", Imp) => 0xE8,
        ("INY", Imp) => 0xC8,

        ("DEC", Zp) => 0xC6,
        ("DEC", ZpX) => 0xD6,
        ("DEC", Abs) => 0xCE,
        ("DEC", AbsX) => 0xDE,
        ("DEX", Imp) => 0xCA,
        ("DEY", Imp) => 0x88,

        // Shifts / Rotates
        ("ASL", Acc) | ("ASL", Imp) => 0x0A,
        ("ASL", Zp) => 0x06,
        ("ASL", ZpX) => 0x16,
        ("ASL", Abs) => 0x0E,
        ("ASL", AbsX) => 0x1E,

        ("LSR", Acc) | ("LSR", Imp) => 0x4A,
        ("LSR", Zp) => 0x46,
        ("LSR", ZpX) => 0x56,
        ("LSR", Abs) => 0x4E,
        ("LSR", AbsX) => 0x5E,

        ("ROL", Acc) | ("ROL", Imp) => 0x2A,
        ("ROL", Zp) => 0x26,
        ("ROL", ZpX) => 0x36,
        ("ROL", Abs) => 0x2E,
        ("ROL", AbsX) => 0x3E,

        ("ROR", Acc) | ("ROR", Imp) => 0x6A,
        ("ROR", Zp) => 0x66,
        ("ROR", ZpX) => 0x76,
        ("ROR", Abs) => 0x6E,
        ("ROR", AbsX) => 0x7E,

        // Jumps / Calls / Returns
        ("JMP", Abs) => 0x4C,
        ("JMP", Ind) => 0x6C,
        ("JSR", Abs) => 0x20,
        ("RTS", Imp) => 0x60,
        ("RTI", Imp) => 0x40,
        ("BRK", Imp) => 0x00,
        ("NOP", Imp) => 0xEA,

        // Branches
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

        // 65C02 / HuC6280 extensions
        ("BRA", Rel) => 0x80,
        ("PHX", Imp) => 0xDA,
        ("PHY", Imp) => 0x5A,
        ("PLX", Imp) => 0xFA,
        ("PLY", Imp) => 0x7A,
        ("INC", Acc) | ("INC", Imp) => 0x1A,
        ("DEC", Acc) | ("DEC", Imp) => 0x3A,
        ("STZ", Zp) => 0x64,
        ("STZ", ZpX) => 0x74,
        ("STZ", Abs) => 0x9C,
        ("STZ", AbsX) => 0x9E,

        // HuC6280 (PC Engine) specific instructions
        ("SXY", Imp) => 0x02,
        ("SAX", Imp) => 0x22,
        ("SAY", Imp) => 0x42,
        ("CLA", Imp) => 0x62,
        ("CLX", Imp) => 0x82,
        ("CLY", Imp) => 0xC2,
        ("CSL", Imp) => 0x54,
        ("CSH", Imp) => 0xD4,
        ("SET", Imp) => 0xF4,
        ("TMA", Imm) => 0x43,
        ("TAM", Imm) => 0x53,
        ("ST0", Imm) => 0x03,
        ("ST1", Imm) => 0x13,
        ("ST2", Imm) => 0x23,
        ("TII", Block3) => 0x73,
        ("TDD", Block3) => 0xC3,
        ("TIN", Block3) => 0xD3,
        ("TIA", Block3) => 0xE3,
        ("TAI", Block3) => 0xF3,

        _ => return None,
    })
}

fn mode_size(mode: AddrMode) -> u16 {
    match mode {
        AddrMode::Imp | AddrMode::Acc => 1,
        AddrMode::Imm
        | AddrMode::Zp
        | AddrMode::ZpX
        | AddrMode::ZpY
        | AddrMode::IndX
        | AddrMode::IndY
        | AddrMode::Rel => 2,
        AddrMode::Abs | AddrMode::AbsX | AddrMode::AbsY | AddrMode::Ind => 3,
        AddrMode::Block3 => 7,
    }
}

/// Parses an operand string into `(AddrMode, expr_str)` using `known_zp` (which must be
/// computed identically in pass 1 and pass 2 so section layouts stay invariant).
fn parse_operand<'a>(
    mnem: &str,
    operand: Option<&'a str>,
    known_zp: bool,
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
    if is_block3(mnem) {
        return Ok((AddrMode::Block3, Some(raw)));
    }
    if let Some(imm) = raw.strip_prefix('#') {
        return Ok((AddrMode::Imm, Some(imm.trim())));
    }
    // Forced 16-bit absolute prefix (`!$0000`, `!$0000,X`, `!$0000,Y`) for HuC6280 I/O `$0000..=$00FF`.
    let (raw, force_abs) = match raw.strip_prefix('!') {
        Some(rest) => (rest.trim(), true),
        None => (raw, false),
    };
    let effective_zp = known_zp && !force_abs;
    // Indirect modes: `(expr,X)`, `(expr),Y`, `(expr)`.
    if raw.starts_with('(') {
        let up = raw.to_ascii_uppercase();
        if up.ends_with("),Y") {
            let inner = &raw[1..raw.len() - 3];
            return Ok((AddrMode::IndY, Some(inner.trim())));
        }
        if up.ends_with(",X)") {
            let inner = &raw[1..raw.len() - 3];
            return Ok((AddrMode::IndX, Some(inner.trim())));
        }
        if raw.ends_with(')') {
            let inner = &raw[1..raw.len() - 1];
            return Ok((AddrMode::Ind, Some(inner.trim())));
        }
    }
    // Indexed modes: `expr,X` or `expr,Y`.
    if let Some((lhs, rhs)) = raw.rsplit_once(',') {
        let idx = rhs.trim().to_ascii_uppercase();
        let expr = lhs.trim();
        if idx == "X" {
            let mode = if effective_zp && opcode_for(mnem, AddrMode::ZpX).is_some() {
                AddrMode::ZpX
            } else {
                AddrMode::AbsX
            };
            return Ok((mode, Some(expr)));
        }
        if idx == "Y" {
            let mode = if effective_zp && opcode_for(mnem, AddrMode::ZpY).is_some() {
                AddrMode::ZpY
            } else {
                AddrMode::AbsY
            };
            return Ok((mode, Some(expr)));
        }
    }
    // Direct Zp vs Abs.
    let mode = if effective_zp && opcode_for(mnem, AddrMode::Zp).is_some() {
        AddrMode::Zp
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

/// Assembles MOS 6502 assembly source and links via `aun-link`.
pub fn assemble_mos6502(
    src: &str,
    code_origin: u16,
    _code_limit: u16,
    chr_rom: Option<&[u8]>,
    nes_header: Option<&aun_link::NesHeaderConfig>,
    pce_header: Option<&aun_link::PceHeaderConfig>,
) -> Result<AssembledOutput, String> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut syms: HashMap<String, u16> = HashMap::new();

    for raw_line in src.lines() {
        let mut line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        // Handle `NAME = expr` equates.
        if let Some((lhs, rhs)) = line.split_once('=')
            && !lhs.contains(':')
            && !lhs.trim().contains(char::is_whitespace)
        {
            let name = lhs.trim().to_string();
            let val = eval_expr(rhs.trim(), 0, &syms)? as u16;
            syms.insert(name, val);
            continue;
        }
        // Handle leading `label:`.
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
                let addr = eval_expr(expr, 0, &syms)? as u16;
                stmts.push(Stmt::Org(addr));
            }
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
                let n = eval_expr(expr, 0, &syms)? as usize;
                stmts.push(Stmt::Res(n));
            }
            ".EQU" => {
                let rest = tail.ok_or_else(|| "`.equ` requires `NAME, expr`".to_string())?;
                let (name, expr) = rest
                    .split_once(',')
                    .ok_or_else(|| format!("invalid `.equ` syntax: `{line}`"))?;
                let val = eval_expr(expr.trim(), 0, &syms)? as u16;
                syms.insert(name.trim().to_string(), val);
            }
            _ => {
                stmts.push(Stmt::Inst {
                    mnem: head_up,
                    operand: tail.map(str::to_string),
                });
            }
        }
    }

    // Pass 1: record label addresses and freeze ZP vs Abs mode decisions per instruction.
    let mut pc = code_origin;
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
                let known_zp = operand_expr_str(operand.as_deref())
                    .and_then(|e| eval_expr_opt(e, pc, &syms))
                    .is_some_and(|v| (0..=0xFF).contains(&v));
                let (mode, _) = parse_operand(mnem, operand.as_deref(), known_zp)?;
                if opcode_for(mnem, mode).is_none() {
                    return Err(format!(
                        "unsupported 6502 instruction `{mnem} {}` (mode {mode:?})",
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
    for (idx, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Label(_) => {}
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
                let known_zp = matches!(mode, AddrMode::Zp | AddrMode::ZpX | AddrMode::ZpY);
                let (_, expr_opt) = parse_operand(mnem, operand.as_deref(), known_zp)?;
                let op = opcode_for(mnem, mode).unwrap();
                cur_bytes.push(op);
                let sz = mode_size(mode);
                match mode {
                    AddrMode::Imp | AddrMode::Acc => {}
                    AddrMode::Imm
                    | AddrMode::Zp
                    | AddrMode::ZpX
                    | AddrMode::ZpY
                    | AddrMode::IndX
                    | AddrMode::IndY => {
                        let val = eval_expr(expr_opt.unwrap(), pc, &syms)?;
                        cur_bytes.push((val & 0xFF) as u8);
                    }
                    AddrMode::Abs | AddrMode::AbsX | AddrMode::AbsY | AddrMode::Ind => {
                        let val = eval_expr(expr_opt.unwrap(), pc, &syms)? as u16;
                        cur_bytes.push((val & 0xFF) as u8);
                        cur_bytes.push((val >> 8) as u8);
                    }
                    AddrMode::Rel => {
                        let target = eval_expr(expr_opt.unwrap(), pc, &syms)?;
                        let disp = target - (pc as i32 + 2);
                        if !(-128..=127).contains(&disp) {
                            return Err(format!(
                                "6502 branch `{mnem} {}` out of range (disp = {disp}) at 0x{pc:04X}",
                                expr_opt.unwrap()
                            ));
                        }
                        cur_bytes.push((disp as i8) as u8);
                    }
                    AddrMode::Block3 => {
                        let parts = split_csv(expr_opt.unwrap());
                        if parts.len() != 3 {
                            return Err(format!(
                                "HuC6280 `{mnem}` requires 3 operands `src, dst, len` (got `{}`)",
                                expr_opt.unwrap()
                            ));
                        }
                        for p in &parts {
                            let v = eval_expr(p, pc, &syms)? as u16;
                            cur_bytes.push((v & 0xFF) as u8);
                            cur_bytes.push((v >> 8) as u8);
                        }
                    }
                }
                pc = pc.wrapping_add(sz);
            }
        }
    }
    flush(&mut cur_start, &mut cur_bytes, &mut segments);

    // Build RelocObject and link via aun-link.
    let mut obj = aun_link::RelocObject::new("mos6502.o", aun_link::Arch::Mos6502);
    for (idx, (addr, data)) in segments.into_iter().enumerate() {
        let mut sec = aun_link::Section::progbits(format!(".text.{idx}"), data);
        sec.space = Some("PrgRom".to_string());
        sec.fixed_addr = Some(addr as u32);
        obj.sections.push(sec);
    }
    if let Some(chr) = chr_rom {
        let mut chr_sec = aun_link::Section::progbits(".chr", chr.to_vec());
        chr_sec.space = Some("ChrRom".to_string());
        chr_sec.fixed_addr = Some(0);
        obj.sections.push(chr_sec);
    }
    for (name, &addr) in &syms {
        obj.symbols.push(aun_link::Symbol {
            name: name.clone(),
            binding: aun_link::SymbolBinding::Global,
            location: aun_link::SymbolLocation::Absolute(addr as u32),
            size: 0,
        });
    }

    let mut regions = vec![aun_link::MemoryRegion::new(
        "PrgRom",
        code_origin as u32,
        0xFFFF,
    )];
    if let Some(chr) = chr_rom
        && !chr.is_empty()
    {
        regions.push(aun_link::MemoryRegion::new(
            "ChrRom",
            0,
            (chr.len() - 1) as u32,
        ));
    }

    let link_cfg = aun_link::LinkConfig {
        arch: aun_link::Arch::Mos6502,
        regions,
        default_region: "PrgRom".to_string(),
        entry_symbol: syms
            .contains_key("__aun_reset")
            .then(|| "__aun_reset".to_string()),
    };
    let linked = aun_link::link_objects(&[obj], &link_cfg)?;
    let bin = aun_link::to_flat_bin(&linked, code_origin as u32, 0xFF);
    let elf_bytes = aun_link::write_exec_elf(&linked);
    let nes_rom = match nes_header {
        Some(hdr) => Some(aun_link::to_nes_rom(&linked, hdr)?),
        None => None,
    };
    let pce_rom = match pce_header {
        Some(hdr) => Some(aun_link::to_pce_rom(&linked, hdr)?),
        None => None,
    };

    Ok(AssembledOutput {
        bin,
        elf_bytes,
        nes_rom,
        pce_rom,
        symbols: syms,
    })
}

/// Scratch written by a self-contained inline assembly fragment. Unknown
/// destinations, calls and jumps out of the fragment require the full save.
pub(crate) fn inline_scratch(src: &str, zp_base: u16) -> Option<u16> {
    let lines = || {
        src.lines()
            .map(|s| strip_comment(s).trim())
            .filter(|s| !s.is_empty())
    };
    let labels: std::collections::HashSet<_> =
        lines().filter_map(|s| s.strip_suffix(':')).collect();
    let mut mask = 0;
    for line in lines() {
        if line.ends_with(':') {
            if line.contains(char::is_whitespace) {
                return None;
            }
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let op = parts.next()?.to_ascii_uppercase();
        let arg = parts.next().unwrap_or("").trim();
        match op.as_str() {
            "STA" | "STX" | "STY" | "STZ" | "INC" | "DEC" | "ASL" | "LSR" | "ROL" | "ROR" => {
                if arg.eq_ignore_ascii_case("a") {
                    continue;
                }
                let (base, indexed) = arg.split_once(',').map_or((arg, false), |(a, _)| (a, true));
                let forced = base.starts_with('!');
                let a = u16::from_str_radix(base.trim_start_matches('!').strip_prefix('$')?, 16)
                    .ok()?;
                if a < 256 && !forced {
                    if indexed {
                        return None;
                    }
                    if a < 16 {
                        mask |= 1 << a;
                    }
                } else if indexed {
                    if a > u16::MAX - 255 || (a <= zp_base + 15 && a + 255 >= zp_base) {
                        return None;
                    }
                } else if (zp_base..=zp_base + 15).contains(&a) {
                    mask |= 1 << (a - zp_base);
                }
            }
            "JMP" | "BRA" | "BCC" | "BCS" | "BEQ" | "BMI" | "BNE" | "BPL" | "BVC" | "BVS"
                if labels.contains(arg) => {}
            "LDA" | "LDX" | "LDY" | "BIT" | "CMP" | "CPX" | "CPY" | "AND" | "ORA" | "EOR"
            | "ADC" | "SBC" | "TAX" | "TAY" | "TXA" | "TYA" | "INY" | "INX" | "DEY" | "DEX"
            | "CLC" | "SEC" | "CLD" | "CLV" | "NOP" | "PHA" | "PLA" | "PHP" | "PLP" => {}
            _ => return None,
        }
    }
    Some(mask)
}

/// Size a compiler-generated instruction. Unknown labels are conservatively absolute.
pub(crate) fn instruction_size(line: &str) -> Option<i32> {
    let mut parts = line.splitn(2, ' ');
    let op = parts.next()?.to_ascii_uppercase();
    let operand = parts.next();
    let zp = operand_expr_str(operand)
        .and_then(|s| s.strip_prefix('$'))
        .and_then(|s| u16::from_str_radix(s, 16).ok())
        .is_some_and(|a| a <= 255);
    let (mode, _) = parse_operand(&op, operand, zp).ok()?;
    opcode_for(&op, mode)?;
    Some(i32::from(mode_size(mode)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_6502_core_and_links_nes_rom() {
        let asm = "\
            .org $8000
        __aun_reset:
            sei
            cld
            ldx #$FF
            txs
            lda #$42
            sta $0010
            lda $0010
            sta $0300
        halt:
            jmp halt
            .org $FFFA
            .word halt
            .word __aun_reset
            .word halt
        ";
        let hdr = aun_link::NesHeaderConfig::nrom_32k(0);
        let out =
            assemble_mos6502(asm, 0x8000, 0xFFFF, None, Some(&hdr), None).expect("assemble 6502");
        assert_eq!(out.symbols["__aun_reset"], 0x8000);
        // `sta $0010` should assemble as ZP `85 10`, `sta $0300` as Abs `8D 00 03`.
        assert_eq!(&out.bin[0..6], &[0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0xA9]);
        let nes = out.nes_rom.expect("nes rom");
        assert_eq!(nes.len(), 16 + 32768);
        assert_eq!(&nes[0..4], b"NES\x1A");
    }
}
