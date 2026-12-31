//! Built-in two-pass Sony SPC700 assembler emitting `aun_link::RelocObject` and linking via `aun-link`.

use aun_asm_core::{
    CommentStyle, CsvStyle, ExprConfig, FixedLinkSpec, SegmentEmitter, eval_expr_u16,
    eval_expr_u16_opt, link_fixed_segments, split_csv as core_split_csv,
    strip_comment as core_strip_comment, strip_labels,
};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct AssembledOutput {
    pub bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub spc_file: Option<Vec<u8>>,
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
    core_strip_comment(line, CommentStyle::Semicolon)
}

fn split_csv(s: &str) -> Vec<String> {
    core_split_csv(s, CsvStyle::PLAIN)
}

fn eval_expr_opt(expr: &str, pc: u16, syms: &HashMap<String, u16>) -> Option<i32> {
    eval_expr_u16_opt(expr, pc, syms, &ExprConfig::MOS).map(|v| v as i32)
}

fn eval_expr(expr: &str, pc: u16, syms: &HashMap<String, u16>) -> Result<i32, String> {
    eval_expr_u16(expr, pc, syms, &ExprConfig::MOS)
        .map(|v| v as i32)
        .map_err(|_| format!("cannot evaluate SPC700 expression `{expr}`"))
}

fn is_imm(s: &str) -> Option<&str> {
    s.trim().strip_prefix('#')
}

fn is_abs(s: &str) -> Option<&str> {
    s.trim().strip_prefix('!')
}

fn is_ind_y(s: &str) -> Option<&str> {
    let t = s.trim();
    let up = t.to_ascii_uppercase();
    if t.starts_with('(') && up.ends_with(")+Y") {
        Some(t[1..t.len() - 3].trim())
    } else {
        None
    }
}

fn is_dp_x(s: &str) -> Option<&str> {
    let t = s.trim();
    if t.starts_with('!') || t.starts_with('(') {
        return None;
    }
    let up = t.to_ascii_uppercase();
    if up.ends_with("+X") {
        Some(t[..t.len() - 2].trim())
    } else {
        None
    }
}

fn encode_inst(
    mnem: &str,
    ops: &[String],
    pc: u16,
    syms: &HashMap<String, u16>,
    pass2: bool,
) -> Result<Vec<u8>, String> {
    let ev = |expr: &str| -> Result<i32, String> {
        if pass2 {
            eval_expr(expr, pc, syms)
        } else {
            Ok(eval_expr_opt(expr, pc, syms).unwrap_or(0))
        }
    };
    let ev_rel = |expr: &str| -> Result<u8, String> {
        if !pass2 {
            return Ok(0);
        }
        let target = eval_expr(expr, pc, syms)?;
        let disp = target - (pc as i32 + 2);
        if !(-128..=127).contains(&disp) {
            return Err(format!(
                "SPC700 branch `{mnem} {expr}` out of range (disp = {disp}) at 0x{pc:04X}"
            ));
        }
        Ok((disp as i8) as u8)
    };

    let o0 = ops.first().map(|s| s.trim()).unwrap_or("");
    let o1 = ops.get(1).map(|s| s.trim()).unwrap_or("");
    let o0u = o0.to_ascii_uppercase();
    let o1u = o1.to_ascii_uppercase();

    Ok(match mnem {
        // Implied
        "NOP" => vec![0x00],
        "XCN" => vec![0x9F],
        "CLRP" => vec![0x20],
        "SETP" => vec![0x40],
        "CLRC" => vec![0x60],
        "SETC" => vec![0x80],
        "EI" => vec![0xA0],
        "DI" => vec![0xC0],
        "CLRV" => vec![0xE0],
        "RET" => vec![0x6F],
        "RETI" => vec![0x7F],
        "SLEEP" => vec![0xEF],
        "STOP" => vec![0xFF],
        "MUL" if o0u == "YA" => vec![0xCF],
        "DIV" if o0u == "YA" && o1u == "X" => vec![0x9E],

        // Stack
        "PUSH" => match o0u.as_str() {
            "PSW" => vec![0x0D],
            "A" => vec![0x2D],
            "X" => vec![0x4D],
            "Y" => vec![0x6D],
            _ => return Err(format!("invalid PUSH operand `{o0}`")),
        },
        "POP" => match o0u.as_str() {
            "PSW" => vec![0x8E],
            "A" => vec![0xAE],
            "X" => vec![0xCE],
            "Y" => vec![0xEE],
            _ => return Err(format!("invalid POP operand `{o0}`")),
        },

        // Branches
        "BPL" => vec![0x10, ev_rel(o0)?],
        "BRA" => vec![0x2F, ev_rel(o0)?],
        "BMI" => vec![0x30, ev_rel(o0)?],
        "BVC" => vec![0x50, ev_rel(o0)?],
        "BVS" => vec![0x70, ev_rel(o0)?],
        "BCC" => vec![0x90, ev_rel(o0)?],
        "BCS" => vec![0xB0, ev_rel(o0)?],
        "BNE" => vec![0xD0, ev_rel(o0)?],
        "BEQ" => vec![0xF0, ev_rel(o0)?],

        // Jumps / Calls
        "JMP" => {
            let expr = is_abs(o0).unwrap_or(o0);
            let a = ev(expr)? as u16;
            vec![0x5F, (a & 0xFF) as u8, (a >> 8) as u8]
        }
        "CALL" => {
            let expr = is_abs(o0).unwrap_or(o0);
            let a = ev(expr)? as u16;
            vec![0x3F, (a & 0xFF) as u8, (a >> 8) as u8]
        }

        // MOVW / ADDW / SUBW
        "MOVW" if o0u == "YA" => vec![0xBA, ev(o1)? as u8],
        "MOVW" if o1u == "YA" => vec![0xDA, ev(o0)? as u8],
        "ADDW" if o0u == "YA" => vec![0x7A, ev(o1)? as u8],
        "SUBW" if o0u == "YA" => vec![0x9A, ev(o1)? as u8],

        // MOV
        "MOV" => match (o0u.as_str(), o1u.as_str()) {
            ("A", "X") => vec![0x7D],
            ("X", "A") => vec![0x5D],
            ("A", "Y") => vec![0xDD],
            ("Y", "A") => vec![0xFD],
            ("X", "SP") => vec![0x9D],
            ("SP", "X") => vec![0xBD],
            ("A", _) => {
                if let Some(imm) = is_imm(o1) {
                    vec![0xE8, ev(imm)? as u8]
                } else if let Some(dp) = is_ind_y(o1) {
                    vec![0xF7, ev(dp)? as u8]
                } else if let Some(abs) = is_abs(o1) {
                    let a = ev(abs)? as u16;
                    vec![0xE5, (a & 0xFF) as u8, (a >> 8) as u8]
                } else if let Some(dp) = is_dp_x(o1) {
                    vec![0xF4, ev(dp)? as u8]
                } else {
                    vec![0xE4, ev(o1)? as u8]
                }
            }
            ("X", _) => {
                if let Some(imm) = is_imm(o1) {
                    vec![0xCD, ev(imm)? as u8]
                } else if let Some(abs) = is_abs(o1) {
                    let a = ev(abs)? as u16;
                    vec![0xE9, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0xF8, ev(o1)? as u8]
                }
            }
            ("Y", _) => {
                if let Some(imm) = is_imm(o1) {
                    vec![0x8D, ev(imm)? as u8]
                } else if let Some(abs) = is_abs(o1) {
                    let a = ev(abs)? as u16;
                    vec![0xEC, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0xEB, ev(o1)? as u8]
                }
            }
            (_, "A") => {
                if let Some(dp) = is_ind_y(o0) {
                    vec![0xD7, ev(dp)? as u8]
                } else if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0xC5, (a & 0xFF) as u8, (a >> 8) as u8]
                } else if let Some(dp) = is_dp_x(o0) {
                    vec![0xD4, ev(dp)? as u8]
                } else {
                    vec![0xC4, ev(o0)? as u8]
                }
            }
            (_, "X") => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0xC9, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0xD8, ev(o0)? as u8]
                }
            }
            (_, "Y") => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0xCC, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0xCB, ev(o0)? as u8]
                }
            }
            _ => {
                if let Some(imm) = is_imm(o1) {
                    // MOV dp, #imm -> 0x8F imm dp
                    vec![0x8F, ev(imm)? as u8, ev(o0)? as u8]
                } else {
                    // MOV dp_dst, dp_src -> 0xFA src dst
                    vec![0xFA, ev(o1)? as u8, ev(o0)? as u8]
                }
            }
        },

        // Binary ALU ops on A
        "OR" | "AND" | "EOR" | "CMP" | "ADC" | "SBC" => {
            if mnem == "CMP"
                && o0u == "X"
                && let Some(imm) = is_imm(o1)
            {
                return Ok(vec![0xC8, ev(imm)? as u8]);
            }
            if mnem == "CMP"
                && o0u == "Y"
                && let Some(imm) = is_imm(o1)
            {
                return Ok(vec![0xAD, ev(imm)? as u8]);
            }
            if o0u != "A" {
                return Err(format!("unsupported `{mnem} {o0}, {o1}`"));
            }
            let base = match mnem {
                "OR" => 0x00u8,
                "AND" => 0x20u8,
                "EOR" => 0x40u8,
                "CMP" => 0x60u8,
                "ADC" => 0x80u8,
                _ => 0xA0u8,
            };
            if let Some(imm) = is_imm(o1) {
                vec![base | 0x08, ev(imm)? as u8]
            } else if let Some(abs) = is_abs(o1) {
                let a = ev(abs)? as u16;
                vec![base | 0x05, (a & 0xFF) as u8, (a >> 8) as u8]
            } else {
                vec![base | 0x04, ev(o1)? as u8]
            }
        }

        // Unary Inc / Dec / Shifts
        "INC" => match o0u.as_str() {
            "A" => vec![0xBC],
            "X" => vec![0x3D],
            "Y" => vec![0xFC],
            _ => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0xAC, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0xAB, ev(o0)? as u8]
                }
            }
        },
        "DEC" => match o0u.as_str() {
            "A" => vec![0x9C],
            "X" => vec![0x1D],
            "Y" => vec![0xDC],
            _ => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0x8C, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0x8B, ev(o0)? as u8]
                }
            }
        },
        "ASL" => match o0u.as_str() {
            "A" | "" => vec![0x1C],
            _ => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0x0C, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0x0B, ev(o0)? as u8]
                }
            }
        },
        "LSR" => match o0u.as_str() {
            "A" | "" => vec![0x5C],
            _ => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0x4C, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0x4B, ev(o0)? as u8]
                }
            }
        },
        "ROL" => match o0u.as_str() {
            "A" | "" => vec![0x3C],
            _ => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0x2C, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0x2B, ev(o0)? as u8]
                }
            }
        },
        "ROR" => match o0u.as_str() {
            "A" | "" => vec![0x7C],
            _ => {
                if let Some(abs) = is_abs(o0) {
                    let a = ev(abs)? as u16;
                    vec![0x6C, (a & 0xFF) as u8, (a >> 8) as u8]
                } else {
                    vec![0x6B, ev(o0)? as u8]
                }
            }
        },

        _ => return Err(format!("unsupported SPC700 instruction `{mnem} {ops:?}`")),
    })
}

pub fn assemble_spc700(
    src: &str,
    code_origin: u16,
    code_limit: u16,
    spc_header: Option<&aun_link::SpcHeaderConfig>,
) -> Result<AssembledOutput, String> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut syms: HashMap<String, u16> = HashMap::new();

    for raw_line in src.lines() {
        let mut line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        let (lbls, rest) = strip_labels(line, |_| false);
        for l in lbls {
            stmts.push(Stmt::Label(l.to_string()));
        }
        line = rest;
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or("").trim().to_ascii_uppercase();
        let tail = parts.next().map(str::trim).filter(|s| !s.is_empty());
        match head.as_str() {
            ".ORG" | "ORG" => {
                let expr = tail.ok_or_else(|| "`.org` requires an address".to_string())?;
                stmts.push(Stmt::Org(eval_expr(expr, 0, &syms)? as u16));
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
                stmts.push(Stmt::Res(eval_expr(expr, 0, &syms)? as usize));
            }
            _ => {
                let ops = tail.map(split_csv).unwrap_or_default();
                stmts.push(Stmt::Inst { mnem: head, ops });
            }
        }
    }

    // Pass 1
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

    // Pass 2
    let mut emitter = SegmentEmitter::new(u32::from(code_origin));
    for st in &stmts {
        match st {
            Stmt::Label(_) => {}
            Stmt::Org(addr) => emitter.org(u32::from(*addr)),
            Stmt::Byte(items) => {
                for it in items {
                    let v = eval_expr(it, emitter.pc() as u16, &syms)? as u8;
                    emitter.push_u8(v);
                }
            }
            Stmt::Word(items) => {
                for it in items {
                    let v = eval_expr(it, emitter.pc() as u16, &syms)? as u16;
                    emitter.push_u16_le(v);
                }
            }
            Stmt::Res(n) => emitter.reserve(*n, 0),
            Stmt::Inst { mnem, ops } => {
                let bytes = encode_inst(mnem, ops, emitter.pc() as u16, &syms, true)?;
                emitter.push_bytes(&bytes);
            }
        }
    }

    let linked = link_fixed_segments(FixedLinkSpec {
        obj_name: "spc700.o",
        arch: aun_link::Arch::Spc700,
        space_name: "ARam",
        region_start: u32::from(code_origin),
        region_end: u32::from(code_limit),
        segments: emitter.finish(),
        extra_sections: Vec::new(),
        symbols: syms
            .iter()
            .map(|(k, &v)| (k.clone(), u32::from(v)))
            .collect(),
        entry_symbol: syms
            .contains_key("__aun_start")
            .then(|| "__aun_start".to_string()),
    })?;
    let bin = aun_link::to_flat_bin(&linked, code_origin as u32, 0x00);
    let elf_bytes = aun_link::write_exec_elf(&linked);
    let spc_file = match spc_header {
        Some(hdr) => Some(aun_link::to_spc_file(&linked, hdr)?),
        None => None,
    };

    Ok(AssembledOutput {
        bin,
        elf_bytes,
        spc_file,
        symbols: syms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_spc700_core_and_emits_valid_spc_file() {
        let asm = "\
            .org $0200
        __aun_start:
            clrp
            mov x, #$EF
            mov sp, x
            mov a, #$06
            mov y, #$07
            mul ya
            mov $20, a
            mov $21, y
        halt:
            bra halt
        ";
        let hdr = aun_link::SpcHeaderConfig::new("AUN SPC700 TEST", 0x0200);
        let out = assemble_spc700(asm, 0x0200, 0xFFBF, Some(&hdr)).expect("assemble spc700");
        let spc = out.spc_file.expect("spc file");
        assert_eq!(spc.len(), 66048);
        assert_eq!(&spc[0..33], b"SNES-SPC700 Sound File Data v0.30");
        assert_eq!(u16::from_le_bytes([spc[37], spc[38]]), 0x0200);
    }
}
