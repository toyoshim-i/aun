//! Built-in two-pass Intel 8086 (16-bit real mode) assembler emitting `aun_link::RelocObject`
//! and linking via `aun-link` (including DOS `.COM` packaging).

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct AssembledOutput {
    pub bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub dos_com: Option<Vec<u8>>,
    pub symbols: HashMap<String, u16>,
}

#[derive(Debug, Clone)]
enum Stmt {
    Label(String),
    Org(u16),
    Byte(Vec<String>),
    Word(Vec<String>),
    Res(usize),
    Inst { mnem: String, ops: Vec<String> },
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
    if t == "$" || t == "." {
        return Some(pc as i32);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return i32::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = t.strip_prefix('$') {
        return i32::from_str_radix(hex, 16).ok();
    }
    if let Some(hex) = t.strip_suffix('h').or_else(|| t.strip_suffix('H'))
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return i32::from_str_radix(hex, 16).ok();
    }
    if let Ok(n) = t.parse::<i32>() {
        return Some(n);
    }
    syms.get(t).map(|&v| v as i32)
}

fn eval_expr(expr: &str, pc: u16, syms: &HashMap<String, u16>) -> Option<i32> {
    let e = expr.trim();
    if e.is_empty() {
        return None;
    }
    let bytes = e.as_bytes();
    for i in (1..bytes.len()).rev() {
        if bytes[i] == b'+' {
            return Some(eval_expr(&e[..i], pc, syms)? + eval_expr(&e[i + 1..], pc, syms)?);
        }
        if bytes[i] == b'-' {
            return Some(eval_expr(&e[..i], pc, syms)? - eval_expr(&e[i + 1..], pc, syms)?);
        }
    }
    eval_atom(e, pc, syms)
}

fn parse_reg8(s: &str) -> Option<u8> {
    Some(match s.trim().to_ascii_uppercase().as_str() {
        "AL" => 0,
        "CL" => 1,
        "DL" => 2,
        "BL" => 3,
        "AH" => 4,
        "CH" => 5,
        "DH" => 6,
        "BH" => 7,
        _ => return None,
    })
}

fn parse_reg16(s: &str) -> Option<u8> {
    Some(match s.trim().to_ascii_uppercase().as_str() {
        "AX" => 0,
        "CX" => 1,
        "DX" => 2,
        "BX" => 3,
        "SP" => 4,
        "BP" => 5,
        "SI" => 6,
        "DI" => 7,
        _ => return None,
    })
}

fn parse_sreg(s: &str) -> Option<u8> {
    Some(match s.trim().to_ascii_uppercase().as_str() {
        "ES" => 0,
        "CS" => 1,
        "SS" => 2,
        "DS" => 3,
        _ => return None,
    })
}

#[derive(Debug, Clone)]
enum MemOp {
    Bx,
    Si,
    Di,
    Disp16(u16),
}

/// Parses `[BX]`, `[SI]`, `[DI]`, `[expr]`, with optional `BYTE`/`WORD` prefix and `ES:`/`DS:`/`CS:`/`SS:` override.
fn parse_mem(
    op: &str,
    pc: u16,
    syms: &HashMap<String, u16>,
    pass2: bool,
) -> Option<(Option<u8>, Option<u8>, MemOp)> {
    let mut s = op.trim();
    let mut width_hint = None;
    let up = s.to_ascii_uppercase();
    if up.starts_with("BYTE ") {
        width_hint = Some(1u8);
        s = s[5..].trim();
        if s.to_ascii_uppercase().starts_with("PTR ") {
            s = s[4..].trim();
        }
    } else if up.starts_with("WORD ") {
        width_hint = Some(2u8);
        s = s[5..].trim();
        if s.to_ascii_uppercase().starts_with("PTR ") {
            s = s[4..].trim();
        }
    }
    let mut seg_prefix = None;
    let su = s.to_ascii_uppercase();
    if su.starts_with("ES:") {
        seg_prefix = Some(0x26u8);
        s = s[3..].trim();
    } else if su.starts_with("CS:") {
        seg_prefix = Some(0x2Eu8);
        s = s[3..].trim();
    } else if su.starts_with("SS:") {
        seg_prefix = Some(0x36u8);
        s = s[3..].trim();
    } else if su.starts_with("DS:") {
        seg_prefix = Some(0x3Eu8);
        s = s[3..].trim();
    }
    let inner = s.strip_prefix('[')?.strip_suffix(']')?.trim();
    let iu = inner.to_ascii_uppercase();
    let mem = match iu.as_str() {
        "BX" => MemOp::Bx,
        "SI" => MemOp::Si,
        "DI" => MemOp::Di,
        _ => {
            let v = if pass2 {
                eval_expr(inner, pc, syms)? as u16
            } else {
                eval_expr(inner, pc, syms).unwrap_or(0) as u16
            };
            MemOp::Disp16(v)
        }
    };
    Some((width_hint, seg_prefix, mem))
}

fn emit_modrm_mem(reg: u8, mem: &MemOp, out: &mut Vec<u8>) {
    match *mem {
        MemOp::Bx => out.push((reg << 3) | 7),
        MemOp::Si => out.push((reg << 3) | 4),
        MemOp::Di => out.push((reg << 3) | 5),
        MemOp::Disp16(d) => {
            out.push((reg << 3) | 6);
            out.extend_from_slice(&d.to_le_bytes());
        }
    }
}

fn jcc_opcode(mnem: &str) -> Option<u8> {
    Some(match mnem {
        "JO" => 0x70,
        "JNO" => 0x71,
        "JB" | "JC" | "JNAE" => 0x72,
        "JAE" | "JNC" | "JNB" => 0x73,
        "JE" | "JZ" => 0x74,
        "JNE" | "JNZ" => 0x75,
        "JBE" | "JNA" => 0x76,
        "JA" | "JNBE" => 0x77,
        "JS" => 0x78,
        "JNS" => 0x79,
        "JP" | "JPE" => 0x7A,
        "JNP" | "JPO" => 0x7B,
        "JL" | "JNGE" => 0x7C,
        "JGE" | "JNL" => 0x7D,
        "JLE" | "JNG" => 0x7E,
        "JG" | "JNLE" => 0x7F,
        _ => return None,
    })
}

fn alu_reg(mnem: &str) -> Option<u8> {
    Some(match mnem {
        "ADD" => 0,
        "OR" => 1,
        "ADC" => 2,
        "SBB" => 3,
        "AND" => 4,
        "SUB" => 5,
        "XOR" => 6,
        "CMP" => 7,
        _ => return None,
    })
}

fn encode_inst(
    mnem: &str,
    ops: &[String],
    pc: u16,
    syms: &HashMap<String, u16>,
    pass2: bool,
) -> Result<Vec<u8>, String> {
    let o0 = ops.first().map(String::as_str).unwrap_or("");
    let o1 = ops.get(1).map(String::as_str).unwrap_or("");
    let mut b = Vec::new();

    match mnem {
        "NOP" => b.push(0x90),
        "RET" => b.push(0xC3),
        "IRET" => b.push(0xCF),
        "CLI" => b.push(0xFA),
        "STI" => b.push(0xFB),
        "CLD" => b.push(0xFC),
        "STD" => b.push(0xFD),
        "CBW" => b.push(0x98),
        "CWD" => b.push(0x99),
        "HLT" => b.push(0xF4),
        "STOSB" => b.push(0xAA),
        "MOVSB" => b.push(0xA4),
        "REP" => {
            b.push(0xF3);
            match o0.trim().to_ascii_uppercase().as_str() {
                "STOSB" => b.push(0xAA),
                "MOVSB" => b.push(0xA4),
                other => return Err(format!("unsupported REP `{other}`")),
            }
        }
        "INT" => {
            let v = eval_expr(o0, pc, syms)
                .ok_or_else(|| format!("cannot evaluate INT vector `{o0}`"))?
                as u8;
            b.push(0xCD);
            b.push(v);
        }
        "IN" => {
            if o0.trim().eq_ignore_ascii_case("AL") && o1.trim().eq_ignore_ascii_case("DX") {
                b.push(0xEC);
            } else if o0.trim().eq_ignore_ascii_case("AX") && o1.trim().eq_ignore_ascii_case("DX") {
                b.push(0xED);
            } else {
                return Err(format!("unsupported `IN {o0}, {o1}`"));
            }
        }
        "OUT" => {
            if o0.trim().eq_ignore_ascii_case("DX") && o1.trim().eq_ignore_ascii_case("AL") {
                b.push(0xEE);
            } else if o0.trim().eq_ignore_ascii_case("DX") && o1.trim().eq_ignore_ascii_case("AX") {
                b.push(0xEF);
            } else {
                return Err(format!("unsupported `OUT {o0}, {o1}`"));
            }
        }
        "PUSH" => {
            if let Some(r) = parse_reg16(o0) {
                b.push(0x50 + r);
            } else if let Some(sr) = parse_sreg(o0) {
                b.push(0x06 | (sr << 3));
            } else {
                return Err(format!("unsupported `PUSH {o0}`"));
            }
        }
        "POP" => {
            if let Some(r) = parse_reg16(o0) {
                b.push(0x58 + r);
            } else if let Some(sr) = parse_sreg(o0) {
                b.push(0x07 | (sr << 3));
            } else {
                return Err(format!("unsupported `POP {o0}`"));
            }
        }
        "INC" => {
            if let Some(r) = parse_reg16(o0) {
                b.push(0x40 + r);
            } else if let Some(r) = parse_reg8(o0) {
                b.push(0xFE);
                b.push(0xC0 | r);
            } else {
                return Err(format!("unsupported `INC {o0}`"));
            }
        }
        "DEC" => {
            if let Some(r) = parse_reg16(o0) {
                b.push(0x48 + r);
            } else if let Some(r) = parse_reg8(o0) {
                b.push(0xFE);
                b.push(0xC8 | r);
            } else {
                return Err(format!("unsupported `DEC {o0}`"));
            }
        }
        "NOT" | "NEG" | "MUL" | "IMUL" | "DIV" | "IDIV" => {
            let sub = match mnem {
                "NOT" => 2u8,
                "NEG" => 3u8,
                "MUL" => 4u8,
                "IMUL" => 5u8,
                "DIV" => 6u8,
                _ => 7u8,
            };
            if let Some(r) = parse_reg8(o0) {
                b.push(0xF6);
                b.push(0xC0 | (sub << 3) | r);
            } else if let Some(r) = parse_reg16(o0) {
                b.push(0xF7);
                b.push(0xC0 | (sub << 3) | r);
            } else {
                return Err(format!("unsupported `{mnem} {o0}`"));
            }
        }
        "SHL" | "SAL" | "SHR" | "SAR" => {
            let sub = match mnem {
                "SHL" | "SAL" => 4u8,
                "SHR" => 5u8,
                _ => 7u8,
            };
            let by_cl = o1.trim().eq_ignore_ascii_case("CL");
            let by_1 = o1.trim() == "1";
            if !by_cl && !by_1 {
                return Err(format!(
                    "8086 `{mnem}` count must be `1` or `CL`, got `{o1}`"
                ));
            }
            if let Some(r) = parse_reg8(o0) {
                b.push(if by_cl { 0xD2 } else { 0xD0 });
                b.push(0xC0 | (sub << 3) | r);
            } else if let Some(r) = parse_reg16(o0) {
                b.push(if by_cl { 0xD3 } else { 0xD1 });
                b.push(0xC0 | (sub << 3) | r);
            } else {
                return Err(format!("unsupported `{mnem} {o0}, {o1}`"));
            }
        }
        "CALL" | "JMP" => {
            let op = if mnem == "CALL" { 0xE8u8 } else { 0xE9u8 };
            let disp = if pass2 {
                let target = eval_expr(o0, pc, syms)
                    .ok_or_else(|| format!("cannot resolve `{mnem} {o0}`"))?
                    as u16;
                target.wrapping_sub(pc.wrapping_add(3))
            } else {
                0
            };
            b.push(op);
            b.extend_from_slice(&disp.to_le_bytes());
        }
        "MOV" => {
            if let Some(sr) = parse_sreg(o0) {
                let r16 = parse_reg16(o1)
                    .ok_or_else(|| format!("`MOV sreg, r16` expected r16, got `{o1}`"))?;
                b.push(0x8E);
                b.push(0xC0 | (sr << 3) | r16);
            } else if let Some(sr) = parse_sreg(o1) {
                let r16 = parse_reg16(o0)
                    .ok_or_else(|| format!("`MOV r16, sreg` expected r16, got `{o0}`"))?;
                b.push(0x8C);
                b.push(0xC0 | (sr << 3) | r16);
            } else if let Some(dst) = parse_reg8(o0) {
                if let Some(src) = parse_reg8(o1) {
                    b.push(0x8A);
                    b.push(0xC0 | (dst << 3) | src);
                } else if let Some((_, seg, mem)) = parse_mem(o1, pc, syms, pass2) {
                    if let Some(p) = seg {
                        b.push(p);
                    }
                    b.push(0x8A);
                    emit_modrm_mem(dst, &mem, &mut b);
                } else {
                    let v = if pass2 {
                        eval_expr(o1, pc, syms)
                            .ok_or_else(|| format!("cannot evaluate imm8 `{o1}`"))?
                            as u8
                    } else {
                        0
                    };
                    b.push(0xB0 + dst);
                    b.push(v);
                }
            } else if let Some(dst) = parse_reg16(o0) {
                if let Some(src) = parse_reg16(o1) {
                    b.push(0x8B);
                    b.push(0xC0 | (dst << 3) | src);
                } else if let Some((_, seg, mem)) = parse_mem(o1, pc, syms, pass2) {
                    if let Some(p) = seg {
                        b.push(p);
                    }
                    b.push(0x8B);
                    emit_modrm_mem(dst, &mem, &mut b);
                } else {
                    let v = if pass2 {
                        eval_expr(o1, pc, syms)
                            .ok_or_else(|| format!("cannot evaluate imm16 `{o1}`"))?
                            as u16
                    } else {
                        0
                    };
                    b.push(0xB8 + dst);
                    b.extend_from_slice(&v.to_le_bytes());
                }
            } else if let Some((wh, seg, mem)) = parse_mem(o0, pc, syms, pass2) {
                if let Some(p) = seg {
                    b.push(p);
                }
                if let Some(src) = parse_reg8(o1) {
                    b.push(0x88);
                    emit_modrm_mem(src, &mem, &mut b);
                } else if let Some(src) = parse_reg16(o1) {
                    b.push(0x89);
                    emit_modrm_mem(src, &mem, &mut b);
                } else if wh == Some(1) {
                    let v = if pass2 {
                        eval_expr(o1, pc, syms)
                            .ok_or_else(|| format!("cannot evaluate imm8 `{o1}`"))?
                            as u8
                    } else {
                        0
                    };
                    b.push(0xC6);
                    emit_modrm_mem(0, &mem, &mut b);
                    b.push(v);
                } else {
                    let v = if pass2 {
                        eval_expr(o1, pc, syms)
                            .ok_or_else(|| format!("cannot evaluate imm16 `{o1}`"))?
                            as u16
                    } else {
                        0
                    };
                    b.push(0xC7);
                    emit_modrm_mem(0, &mem, &mut b);
                    b.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                return Err(format!("unsupported `MOV {o0}, {o1}`"));
            }
        }
        _ => {
            if let Some(op) = jcc_opcode(mnem) {
                let disp = if pass2 {
                    let target = eval_expr(o0, pc, syms)
                        .ok_or_else(|| format!("cannot resolve `{mnem} {o0}`"))?;
                    let d = target - (pc as i32 + 2);
                    if !(-128..=127).contains(&d) {
                        return Err(format!(
                            "8086 `{mnem} {o0}` out of rel8 range (disp={d}) at 0x{pc:04X}"
                        ));
                    }
                    d as i8 as u8
                } else {
                    0
                };
                b.push(op);
                b.push(disp);
            } else if let Some(sub) = alu_reg(mnem) {
                if let Some(dst) = parse_reg8(o0) {
                    if let Some(src) = parse_reg8(o1) {
                        b.push((sub << 3) | 0x02);
                        b.push(0xC0 | (dst << 3) | src);
                    } else if let Some((_, seg, mem)) = parse_mem(o1, pc, syms, pass2) {
                        if let Some(p) = seg {
                            b.push(p);
                        }
                        b.push((sub << 3) | 0x02);
                        emit_modrm_mem(dst, &mem, &mut b);
                    } else {
                        let v = if pass2 {
                            eval_expr(o1, pc, syms)
                                .ok_or_else(|| format!("cannot evaluate imm8 `{o1}`"))?
                                as u8
                        } else {
                            0
                        };
                        b.push(0x80);
                        b.push(0xC0 | (sub << 3) | dst);
                        b.push(v);
                    }
                } else if let Some(dst) = parse_reg16(o0) {
                    if let Some(src) = parse_reg16(o1) {
                        b.push((sub << 3) | 0x03);
                        b.push(0xC0 | (dst << 3) | src);
                    } else if let Some((_, seg, mem)) = parse_mem(o1, pc, syms, pass2) {
                        if let Some(p) = seg {
                            b.push(p);
                        }
                        b.push((sub << 3) | 0x03);
                        emit_modrm_mem(dst, &mem, &mut b);
                    } else {
                        let v = if pass2 {
                            eval_expr(o1, pc, syms)
                                .ok_or_else(|| format!("cannot evaluate imm16 `{o1}`"))?
                                as u16
                        } else {
                            0
                        };
                        b.push(0x81);
                        b.push(0xC0 | (sub << 3) | dst);
                        b.extend_from_slice(&v.to_le_bytes());
                    }
                } else {
                    return Err(format!("unsupported `{mnem} {o0}, {o1}`"));
                }
            } else {
                return Err(format!("unsupported i8086 instruction `{mnem}`"));
            }
        }
    }
    Ok(b)
}

/// Assembles Intel 8086 assembly and links via `aun-link` (optionally emitting DOS `.COM`).
pub fn assemble_i8086(
    src: &str,
    code_origin: u16,
    code_limit: u16,
    emit_dos_com: bool,
) -> Result<AssembledOutput, String> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut syms: HashMap<String, u16> = HashMap::new();

    for raw_line in src.lines() {
        let mut line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        while let Some((lbl, rest)) = line.split_once(':') {
            let l = lbl.trim();
            // Do not treat segment overrides like `es:[bx]` as labels.
            let lu = l.to_ascii_uppercase();
            if !l.is_empty()
                && !l.contains(char::is_whitespace)
                && !matches!(lu.as_str(), "ES" | "CS" | "SS" | "DS")
            {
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
        let head = parts.next().unwrap_or("").trim().to_ascii_uppercase();
        let tail = parts.next().map(str::trim).unwrap_or("");
        match head.as_str() {
            ".ORG" | "ORG" => {
                let addr = eval_expr(tail, 0, &syms)
                    .ok_or_else(|| format!("invalid `.org` address `{tail}`"))?
                    as u16;
                stmts.push(Stmt::Org(addr));
            }
            ".BYTE" | ".DB" | "DB" => stmts.push(Stmt::Byte(split_csv(tail))),
            ".WORD" | ".DW" | "DW" => stmts.push(Stmt::Word(split_csv(tail))),
            ".RES" | ".DS" => {
                let n = eval_expr(tail, 0, &syms)
                    .ok_or_else(|| format!("invalid `.res` count `{tail}`"))?
                    as usize;
                stmts.push(Stmt::Res(n));
            }
            _ => {
                let ops = if tail.is_empty() {
                    Vec::new()
                } else {
                    split_csv(tail)
                };
                stmts.push(Stmt::Inst { mnem: head, ops });
            }
        }
    }

    // Pass 1: record label addresses.
    let mut pc = code_origin;
    for st in &stmts {
        match st {
            Stmt::Label(name) => {
                syms.insert(name.clone(), pc);
            }
            Stmt::Org(addr) => pc = *addr,
            Stmt::Byte(items) => pc = pc.wrapping_add(items.len() as u16),
            Stmt::Word(items) => pc = pc.wrapping_add((items.len() * 2) as u16),
            Stmt::Res(n) => pc = pc.wrapping_add(*n as u16),
            Stmt::Inst { mnem, ops } => {
                let bytes = encode_inst(mnem, ops, pc, &syms, false)?;
                pc = pc.wrapping_add(bytes.len() as u16);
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
    for st in &stmts {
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
                    let v = eval_expr(it, pc, &syms)
                        .ok_or_else(|| format!("cannot evaluate .byte `{it}`"))?
                        as u8;
                    cur_bytes.push(v);
                    pc = pc.wrapping_add(1);
                }
            }
            Stmt::Word(items) => {
                for it in items {
                    let v = eval_expr(it, pc, &syms)
                        .ok_or_else(|| format!("cannot evaluate .word `{it}`"))?
                        as u16;
                    cur_bytes.extend_from_slice(&v.to_le_bytes());
                    pc = pc.wrapping_add(2);
                }
            }
            Stmt::Res(n) => {
                cur_bytes.resize(cur_bytes.len() + *n, 0);
                pc = pc.wrapping_add(*n as u16);
            }
            Stmt::Inst { mnem, ops } => {
                let bytes = encode_inst(mnem, ops, pc, &syms, true)?;
                pc = pc.wrapping_add(bytes.len() as u16);
                cur_bytes.extend_from_slice(&bytes);
            }
        }
    }
    flush(&mut cur_start, &mut cur_bytes, &mut segments);

    let mut obj = aun_link::RelocObject::new("i8086.o", aun_link::Arch::I8086);
    for (idx, (addr, data)) in segments.into_iter().enumerate() {
        let mut sec = aun_link::Section::progbits(format!(".text.{idx}"), data);
        sec.space = Some("Code".to_string());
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
        arch: aun_link::Arch::I8086,
        regions: vec![aun_link::MemoryRegion::new(
            "Code",
            code_origin as u32,
            (code_limit as u32).max(0xFFFF),
        )],
        default_region: "Code".to_string(),
        entry_symbol: syms
            .contains_key("__aun_start")
            .then(|| "__aun_start".to_string()),
    };
    let linked = aun_link::link_objects(&[obj], &link_cfg)?;
    let bin = aun_link::to_flat_bin(&linked, code_origin as u32, 0x00);
    let elf_bytes = aun_link::write_exec_elf(&linked);
    let dos_com = if emit_dos_com {
        Some(aun_link::to_dos_com(&linked)?)
    } else {
        None
    };

    Ok(AssembledOutput {
        bin,
        elf_bytes,
        dos_com,
        symbols: syms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_i8086_core_and_emits_dos_com() {
        let asm = "\
            .org 0x0100
        __aun_start:
            mov ax, 0xA000
            mov es, ax
            mov bx, 0x0000
            mov al, 0x0F
            mov es:[bx], al
            mov ax, 0x4C00
            int 0x21
        ";
        let out = assemble_i8086(asm, 0x0100, 0xFFFF, true).expect("assemble i8086");
        assert_eq!(out.symbols["__aun_start"], 0x0100);
        let com = out.dos_com.expect("dos_com");
        // mov ax, 0xA000 (B8 00 A0), mov es, ax (8E C0), mov bx, 0 (BB 00 00),
        // mov al, 0x0F (B0 0F), mov es:[bx], al (26 88 07), mov ax, 0x4C00 (B8 00 4C), int 0x21 (CD 21)
        assert_eq!(
            com,
            vec![
                0xB8, 0x00, 0xA0, 0x8E, 0xC0, 0xBB, 0x00, 0x00, 0xB0, 0x0F, 0x26, 0x88, 0x07, 0xB8,
                0x00, 0x4C, 0xCD, 0x21
            ]
        );
    }
}
