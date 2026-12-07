//! Built-in two-pass Motorola 68000 big-endian assembler emitting `aun_link::RelocObject`
//! and linking via `aun-link`.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct AssembledOutput {
    pub bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub md_rom: Option<Vec<u8>>,
    pub symbols: HashMap<String, u32>,
}

#[derive(Debug, Clone)]
enum Stmt {
    Label(String),
    Org(u32),
    Align(u32),
    Byte(Vec<String>),
    Word(Vec<String>),
    Long(Vec<String>),
    Res(usize),
    Inst { mnem: String, ops: Vec<String> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Size {
    B,
    W,
    L,
}

impl Size {
    fn std_bits(self) -> u16 {
        match self {
            Size::B => 0,
            Size::W => 1,
            Size::L => 2,
        }
    }
    fn move_bits(self) -> u16 {
        match self {
            Size::B => 1,
            Size::W => 3,
            Size::L => 2,
        }
    }
}

#[derive(Debug, Clone)]
enum Ea {
    Dn(u16),
    An(u16),
    Ind(u16),
    PostInc(u16),
    PreDec(u16),
    Disp(u16, i16),
    AbsL(u32),
    Imm(u32),
}

impl Ea {
    fn mode_reg(&self) -> (u16, u16) {
        match *self {
            Ea::Dn(r) => (0, r),
            Ea::An(r) => (1, r),
            Ea::Ind(r) => (2, r),
            Ea::PostInc(r) => (3, r),
            Ea::PreDec(r) => (4, r),
            Ea::Disp(r, _) => (5, r),
            Ea::AbsL(_) => (7, 1),
            Ea::Imm(_) => (7, 4),
        }
    }
    fn bits(&self) -> u16 {
        let (m, r) = self.mode_reg();
        (m << 3) | r
    }
    fn emit_ext(&self, sz: Size, out: &mut Vec<u16>) {
        match *self {
            Ea::Disp(_, d) => out.push(d as u16),
            Ea::AbsL(a) => {
                out.push((a >> 16) as u16);
                out.push((a & 0xFFFF) as u16);
            }
            Ea::Imm(v) => match sz {
                Size::B => out.push((v & 0xFF) as u16),
                Size::W => out.push((v & 0xFFFF) as u16),
                Size::L => {
                    out.push((v >> 16) as u16);
                    out.push((v & 0xFFFF) as u16);
                }
            },
            _ => {}
        }
    }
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
    let mut paren = 0i32;
    for ch in s.chars() {
        match ch {
            '"' => {
                in_str = !in_str;
                cur.push(ch);
            }
            '(' if !in_str => {
                paren += 1;
                cur.push(ch);
            }
            ')' if !in_str => {
                paren -= 1;
                cur.push(ch);
            }
            ',' if !in_str && paren == 0 => {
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

fn eval_atom(tok: &str, pc: u32, syms: &HashMap<String, u32>) -> Option<i64> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    if t == "*" || t == "." {
        return Some(pc as i64);
    }
    if let Some(hex) = t.strip_prefix('$') {
        return u64::from_str_radix(hex, 16).ok().map(|v| v as i64);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u64::from_str_radix(hex, 16).ok().map(|v| v as i64);
    }
    if let Some(bin) = t.strip_prefix('%') {
        return u64::from_str_radix(bin, 2).ok().map(|v| v as i64);
    }
    if let Ok(n) = t.parse::<i64>() {
        return Some(n);
    }
    syms.get(t).map(|&v| v as i64)
}

fn eval_expr_opt(expr: &str, pc: u32, syms: &HashMap<String, u32>) -> Option<i64> {
    let e = expr.trim();
    if e.is_empty() {
        return None;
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
            b'+' if depth == 0 => {
                return Some(
                    eval_expr_opt(&e[..i], pc, syms)? + eval_expr_opt(&e[i + 1..], pc, syms)?,
                );
            }
            b'-' if depth == 0 => {
                return Some(
                    eval_expr_opt(&e[..i], pc, syms)? - eval_expr_opt(&e[i + 1..], pc, syms)?,
                );
            }
            _ => {}
        }
    }
    eval_atom(e, pc, syms)
}

fn parse_dreg(s: &str) -> Option<u16> {
    let u = s.trim().to_ascii_uppercase();
    let rest = u.strip_prefix('D')?;
    if rest.len() == 1 {
        let d = rest.as_bytes()[0];
        if (b'0'..=b'7').contains(&d) {
            return Some((d - b'0') as u16);
        }
    }
    None
}

fn parse_areg(s: &str) -> Option<u16> {
    let u = s.trim().to_ascii_uppercase();
    if u == "SP" {
        return Some(7);
    }
    let rest = u.strip_prefix('A')?;
    if rest.len() == 1 {
        let d = rest.as_bytes()[0];
        if (b'0'..=b'7').contains(&d) {
            return Some((d - b'0') as u16);
        }
    }
    None
}

fn parse_ea(op: &str, pc: u32, syms: &HashMap<String, u32>, pass2: bool) -> Result<Ea, String> {
    let t = op.trim();
    if let Some(d) = parse_dreg(t) {
        return Ok(Ea::Dn(d));
    }
    if let Some(a) = parse_areg(t) {
        return Ok(Ea::An(a));
    }
    if let Some(imm) = t.strip_prefix('#') {
        let v = if pass2 {
            eval_expr_opt(imm.trim(), pc, syms)
                .ok_or_else(|| format!("cannot evaluate m68k immediate `{imm}`"))?
                as u32
        } else {
            eval_expr_opt(imm.trim(), pc, syms).unwrap_or(0) as u32
        };
        return Ok(Ea::Imm(v));
    }
    if let Some(inner) = t.strip_prefix("-(").and_then(|s| s.strip_suffix(')'))
        && let Some(a) = parse_areg(inner)
    {
        return Ok(Ea::PreDec(a));
    }
    if let Some(inner) = t.strip_prefix('(').and_then(|s| s.strip_suffix(")+"))
        && let Some(a) = parse_areg(inner)
    {
        return Ok(Ea::PostInc(a));
    }
    if let Some(inner) = t.strip_prefix('(').and_then(|s| s.strip_suffix(')'))
        && let Some(a) = parse_areg(inner)
    {
        return Ok(Ea::Ind(a));
    }
    // `disp(An)`
    if let Some(lp) = t.find('(')
        && t.ends_with(')')
        && lp > 0
    {
        let inner = &t[lp + 1..t.len() - 1];
        if let Some(a) = parse_areg(inner) {
            let disp_str = t[..lp].trim();
            let d = if pass2 {
                eval_expr_opt(disp_str, pc, syms)
                    .ok_or_else(|| format!("cannot evaluate m68k disp `{disp_str}`"))?
                    as i16
            } else {
                eval_expr_opt(disp_str, pc, syms).unwrap_or(0) as i16
            };
            return Ok(Ea::Disp(a, d));
        }
    }
    // Strip optional `.L` / `.W` suffix on absolute addresses (always encode as AbsL for 24/32-bit safety).
    let raw = t
        .strip_suffix(".L")
        .or_else(|| t.strip_suffix(".l"))
        .unwrap_or(t)
        .trim();
    let addr = if pass2 {
        eval_expr_opt(raw, pc, syms)
            .ok_or_else(|| format!("cannot evaluate m68k address `{raw}`"))? as u32
    } else {
        eval_expr_opt(raw, pc, syms).unwrap_or(0) as u32
    };
    Ok(Ea::AbsL(addr))
}

fn split_mnem_size(mnem: &str) -> (&str, Option<Size>) {
    if let Some((base, suf)) = mnem.rsplit_once('.') {
        let sz = match suf {
            "B" => Some(Size::B),
            "W" => Some(Size::W),
            "L" => Some(Size::L),
            _ => None,
        };
        if sz.is_some() {
            return (base, sz);
        }
    }
    (mnem, None)
}

fn branch_cond(base: &str) -> Option<u16> {
    Some(match base {
        "BRA" => 0x0,
        "BSR" => 0x1,
        "BHI" => 0x2,
        "BLS" => 0x3,
        "BCC" | "BHS" => 0x4,
        "BCS" | "BLO" => 0x5,
        "BNE" => 0x6,
        "BEQ" => 0x7,
        "BVC" => 0x8,
        "BVS" => 0x9,
        "BPL" => 0xA,
        "BMI" => 0xB,
        "BGE" => 0xC,
        "BLT" => 0xD,
        "BGT" => 0xE,
        "BLE" => 0xF,
        _ => return None,
    })
}

fn encode_inst(
    mnem: &str,
    ops: &[String],
    pc: u32,
    syms: &HashMap<String, u32>,
    pass2: bool,
) -> Result<Vec<u16>, String> {
    let (base, sz_opt) = split_mnem_size(mnem);
    let sz = sz_opt.unwrap_or(Size::W);
    let o0 = ops.first().map(String::as_str).unwrap_or("");
    let o1 = ops.get(1).map(String::as_str).unwrap_or("");
    let mut w = Vec::new();

    match base {
        "NOP" => w.push(0x4E71),
        "RTS" => w.push(0x4E75),
        "RTE" => w.push(0x4E73),
        "ILLEGAL" => w.push(0x4AFC),
        "MOVEM" => {
            // Fixed ISR save/restore forms used by Aun:
            // `MOVEM.L D0-D7/A0-A6, -(SP)` -> 0x48E7 0xFFFE
            // `MOVEM.L (SP)+, D0-D7/A0-A6` -> 0x4CDF 0x7FFF
            let u0 = o0.trim().to_ascii_uppercase();
            let u1 = o1.trim().to_ascii_uppercase();
            if u0 == "D0-D7/A0-A6" && (u1 == "-(SP)" || u1 == "-(A7)") {
                w.push(0x48E7);
                w.push(0xFFFE);
            } else if (u0 == "(SP)+" || u0 == "(A7)+") && u1 == "D0-D7/A0-A6" {
                w.push(0x4CDF);
                w.push(0x7FFF);
            } else {
                return Err(format!("unsupported MOVEM form `{o0}, {o1}`"));
            }
        }
        "MOVE" | "MOVEA" => {
            let src = parse_ea(o0, pc, syms, pass2)?;
            let dst = parse_ea(o1, pc, syms, pass2)?;
            let (dm, dr) = dst.mode_reg();
            w.push((sz.move_bits() << 12) | (dr << 9) | (dm << 6) | src.bits());
            src.emit_ext(sz, &mut w);
            dst.emit_ext(sz, &mut w);
        }
        "MOVEQ" => {
            let imm = match parse_ea(o0, pc, syms, pass2)? {
                Ea::Imm(v) => v as u8,
                _ => return Err(format!("MOVEQ requires #imm, got `{o0}`")),
            };
            let dn = parse_dreg(o1).ok_or_else(|| format!("MOVEQ requires Dn, got `{o1}`"))?;
            w.push(0x7000 | (dn << 9) | (imm as u16));
        }
        "LEA" => {
            let src = parse_ea(o0, pc, syms, pass2)?;
            let an = parse_areg(o1).ok_or_else(|| format!("LEA requires An, got `{o1}`"))?;
            w.push(0x41C0 | (an << 9) | src.bits());
            src.emit_ext(Size::L, &mut w);
        }
        "CLR" | "NEG" | "NOT" | "TST" => {
            let base_op = match base {
                "CLR" => 0x4200u16,
                "NEG" => 0x4400u16,
                "NOT" => 0x4600u16,
                _ => 0x4A00u16,
            };
            let ea = parse_ea(o0, pc, syms, pass2)?;
            w.push(base_op | (sz.std_bits() << 6) | ea.bits());
            ea.emit_ext(sz, &mut w);
        }
        "EXT" => {
            let dn = parse_dreg(o0).ok_or_else(|| format!("EXT requires Dn, got `{o0}`"))?;
            let op = match sz {
                Size::W => 0x4880 | dn,
                Size::L => 0x48C0 | dn,
                Size::B => return Err("EXT.B is invalid on 68000".to_string()),
            };
            w.push(op);
        }
        "SWAP" => {
            let dn = parse_dreg(o0).ok_or_else(|| format!("SWAP requires Dn, got `{o0}`"))?;
            w.push(0x4840 | dn);
        }
        "JMP" | "JSR" => {
            let ea = parse_ea(o0, pc, syms, pass2)?;
            let op = if base == "JMP" { 0x4EC0 } else { 0x4E80 };
            w.push(op | ea.bits());
            ea.emit_ext(Size::L, &mut w);
        }
        "ORI" | "ANDI" | "SUBI" | "ADDI" | "EORI" | "CMPI" => {
            let imm_val = match parse_ea(o0, pc, syms, pass2)? {
                Ea::Imm(v) => v,
                _ => return Err(format!("{base} requires #imm, got `{o0}`")),
            };
            if o1.trim().eq_ignore_ascii_case("SR") {
                let op = match base {
                    "ORI" => 0x007Cu16,
                    "ANDI" => 0x027Cu16,
                    "EORI" => 0x0A7Cu16,
                    _ => return Err(format!("{base} to SR is invalid")),
                };
                w.push(op);
                w.push((imm_val & 0xFFFF) as u16);
            } else {
                let base_op = match base {
                    "ORI" => 0x0000u16,
                    "ANDI" => 0x0200u16,
                    "SUBI" => 0x0400u16,
                    "ADDI" => 0x0600u16,
                    "EORI" => 0x0A00u16,
                    _ => 0x0C00u16,
                };
                let dst = parse_ea(o1, pc, syms, pass2)?;
                w.push(base_op | (sz.std_bits() << 6) | dst.bits());
                Ea::Imm(imm_val).emit_ext(sz, &mut w);
                dst.emit_ext(sz, &mut w);
            }
        }
        "ADDQ" | "SUBQ" => {
            let q = match parse_ea(o0, pc, syms, pass2)? {
                Ea::Imm(v) => v,
                _ => return Err(format!("{base} requires #imm, got `{o0}`")),
            };
            let dst = parse_ea(o1, pc, syms, pass2)?;
            let bit8 = if base == "SUBQ" { 0x0100 } else { 0x0000 };
            w.push(0x5000 | bit8 | (((q & 7) as u16) << 9) | (sz.std_bits() << 6) | dst.bits());
            dst.emit_ext(sz, &mut w);
        }
        "ADDA" | "SUBA" => {
            let src = parse_ea(o0, pc, syms, pass2)?;
            let an = parse_areg(o1).ok_or_else(|| format!("{base} requires An, got `{o1}`"))?;
            let base_op = if base == "ADDA" { 0xD000 } else { 0x9000 };
            let opmode = if sz == Size::L { 7u16 } else { 3u16 };
            w.push(base_op | (an << 9) | (opmode << 6) | src.bits());
            src.emit_ext(sz, &mut w);
        }
        "ADD" | "SUB" | "AND" | "OR" => {
            let base_op = match base {
                "ADD" => 0xD000u16,
                "SUB" => 0x9000u16,
                "AND" => 0xC000u16,
                _ => 0x8000u16,
            };
            if let Some(dn) = parse_dreg(o1) {
                let src = parse_ea(o0, pc, syms, pass2)?;
                w.push(base_op | (dn << 9) | (sz.std_bits() << 6) | src.bits());
                src.emit_ext(sz, &mut w);
            } else if let Some(dn) = parse_dreg(o0) {
                let dst = parse_ea(o1, pc, syms, pass2)?;
                w.push(base_op | (dn << 9) | ((sz.std_bits() + 4) << 6) | dst.bits());
                dst.emit_ext(sz, &mut w);
            } else {
                return Err(format!("{base} requires a Dn operand: `{o0}, {o1}`"));
            }
        }
        "EOR" => {
            let dn = parse_dreg(o0).ok_or_else(|| format!("EOR source must be Dn, got `{o0}`"))?;
            let dst = parse_ea(o1, pc, syms, pass2)?;
            w.push(0xB000 | (dn << 9) | ((sz.std_bits() + 4) << 6) | dst.bits());
            dst.emit_ext(sz, &mut w);
        }
        "CMP" => {
            let src = parse_ea(o0, pc, syms, pass2)?;
            let dn = parse_dreg(o1).ok_or_else(|| format!("CMP dest must be Dn, got `{o1}`"))?;
            w.push(0xB000 | (dn << 9) | (sz.std_bits() << 6) | src.bits());
            src.emit_ext(sz, &mut w);
        }
        "MULU" | "MULS" | "DIVU" | "DIVS" => {
            let src = parse_ea(o0, pc, syms, pass2)?;
            let dn = parse_dreg(o1).ok_or_else(|| format!("{base} dest must be Dn, got `{o1}`"))?;
            let op = match base {
                "MULU" => 0xC0C0u16,
                "MULS" => 0xC1C0u16,
                "DIVU" => 0x80C0u16,
                _ => 0x81C0u16,
            };
            w.push(op | (dn << 9) | src.bits());
            src.emit_ext(Size::W, &mut w);
        }
        "LSL" | "LSR" | "ASL" | "ASR" => {
            let dir = if base.ends_with('L') { 1u16 } else { 0u16 };
            let kind = if base.starts_with('L') { 1u16 } else { 0u16 };
            let dn = parse_dreg(o1).ok_or_else(|| format!("{base} dest must be Dn, got `{o1}`"))?;
            if let Some(dm) = parse_dreg(o0) {
                w.push(0xE020 | (dm << 9) | (dir << 8) | (sz.std_bits() << 6) | (kind << 3) | dn);
            } else if let Ea::Imm(cnt) = parse_ea(o0, pc, syms, pass2)? {
                w.push(
                    0xE000
                        | (((cnt & 7) as u16) << 9)
                        | (dir << 8)
                        | (sz.std_bits() << 6)
                        | (kind << 3)
                        | dn,
                );
            } else {
                return Err(format!("unsupported {base} count `{o0}`"));
            }
        }
        "DBRA" | "DBF" => {
            let dn = parse_dreg(o0).ok_or_else(|| format!("DBRA requires Dn, got `{o0}`"))?;
            let disp = if pass2 {
                let target = eval_expr_opt(o1, pc, syms)
                    .ok_or_else(|| format!("cannot resolve DBRA target `{o1}`"))?;
                let d = target - (pc as i64 + 2);
                if !(-32768..=32767).contains(&d) {
                    return Err(format!("DBRA target `{o1}` out of 16-bit range (disp={d})"));
                }
                d as i16 as u16
            } else {
                0
            };
            w.push(0x51C8 | dn);
            w.push(disp);
        }
        _ => {
            if let Some(cond) = branch_cond(base) {
                // Always emit 16-bit displacement form (4 bytes, ±32 KiB).
                let disp = if pass2 {
                    let target = eval_expr_opt(o0, pc, syms)
                        .ok_or_else(|| format!("cannot resolve branch target `{o0}`"))?;
                    let d = target - (pc as i64 + 2);
                    if !(-32768..=32767).contains(&d) {
                        return Err(format!(
                            "m68k branch `{mnem} {o0}` out of 16-bit range (disp={d})"
                        ));
                    }
                    d as i16 as u16
                } else {
                    0
                };
                w.push(0x6000 | (cond << 8));
                w.push(disp);
            } else {
                return Err(format!("unsupported m68k instruction `{mnem}`"));
            }
        }
    }
    Ok(w)
}

/// Assembles Motorola 68000 big-endian assembly and links via `aun-link`.
pub fn assemble_m68k(
    src: &str,
    code_origin: u32,
    code_limit: u32,
    md_header: Option<&aun_link::MdHeaderConfig>,
) -> Result<AssembledOutput, String> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut syms: HashMap<String, u32> = HashMap::new();

    for raw_line in src.lines() {
        let mut line = strip_comment(raw_line).trim();
        if line.is_empty() {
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
        let head = parts.next().unwrap_or("").trim().to_ascii_uppercase();
        let tail = parts.next().map(str::trim).unwrap_or("");
        match head.as_str() {
            ".ORG" | "ORG" => {
                let addr = eval_expr_opt(tail, 0, &syms)
                    .ok_or_else(|| format!("invalid `.org` address `{tail}`"))?
                    as u32;
                stmts.push(Stmt::Org(addr));
            }
            ".ALIGN" | "EVEN" => {
                let a = if head == "EVEN" || tail.is_empty() {
                    2
                } else {
                    eval_expr_opt(tail, 0, &syms).unwrap_or(2) as u32
                };
                stmts.push(Stmt::Align(a.max(1)));
            }
            ".BYTE" | ".DB" | "DC.B" => stmts.push(Stmt::Byte(split_csv(tail))),
            ".WORD" | ".DW" | "DC.W" => stmts.push(Stmt::Word(split_csv(tail))),
            ".LONG" | ".DL" | "DC.L" => stmts.push(Stmt::Long(split_csv(tail))),
            ".RES" | ".DS" | "DS.B" => {
                let n = eval_expr_opt(tail, 0, &syms)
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
            Stmt::Align(a) => {
                let rem = pc % *a;
                if rem != 0 {
                    pc += *a - rem;
                }
            }
            Stmt::Byte(items) => pc += items.len() as u32,
            Stmt::Word(items) => pc += (items.len() * 2) as u32,
            Stmt::Long(items) => pc += (items.len() * 4) as u32,
            Stmt::Res(n) => pc += *n as u32,
            Stmt::Inst { mnem, ops } => {
                let words = encode_inst(mnem, ops, pc, &syms, false)?;
                pc += (words.len() * 2) as u32;
            }
        }
    }

    // Pass 2: emit big-endian segments.
    let mut segments: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut cur_start = code_origin;
    let mut cur_bytes: Vec<u8> = Vec::new();
    let flush = |start: &mut u32, bytes: &mut Vec<u8>, segs: &mut Vec<(u32, Vec<u8>)>| {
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
            Stmt::Align(a) => {
                let rem = pc % *a;
                if rem != 0 {
                    let pad = (*a - rem) as usize;
                    cur_bytes.resize(cur_bytes.len() + pad, 0);
                    pc += pad as u32;
                }
            }
            Stmt::Byte(items) => {
                for it in items {
                    let v = eval_expr_opt(it, pc, &syms)
                        .ok_or_else(|| format!("cannot evaluate .byte `{it}`"))?
                        as u8;
                    cur_bytes.push(v);
                    pc += 1;
                }
            }
            Stmt::Word(items) => {
                for it in items {
                    let v = eval_expr_opt(it, pc, &syms)
                        .ok_or_else(|| format!("cannot evaluate .word `{it}`"))?
                        as u16;
                    cur_bytes.extend_from_slice(&v.to_be_bytes());
                    pc += 2;
                }
            }
            Stmt::Long(items) => {
                for it in items {
                    let v = eval_expr_opt(it, pc, &syms)
                        .ok_or_else(|| format!("cannot evaluate .long `{it}`"))?
                        as u32;
                    cur_bytes.extend_from_slice(&v.to_be_bytes());
                    pc += 4;
                }
            }
            Stmt::Res(n) => {
                cur_bytes.resize(cur_bytes.len() + *n, 0);
                pc += *n as u32;
            }
            Stmt::Inst { mnem, ops } => {
                let words = encode_inst(mnem, ops, pc, &syms, true)?;
                for word in words {
                    cur_bytes.extend_from_slice(&word.to_be_bytes());
                    pc += 2;
                }
            }
        }
    }
    flush(&mut cur_start, &mut cur_bytes, &mut segments);

    let min_addr = segments
        .iter()
        .map(|(a, _)| *a)
        .min()
        .unwrap_or(code_origin);
    let max_addr = segments
        .iter()
        .map(|(a, d)| a + d.len().saturating_sub(1) as u32)
        .max()
        .unwrap_or(code_limit)
        .max(code_limit);

    let mut obj = aun_link::RelocObject::new("m68k.o", aun_link::Arch::M68k);
    for (idx, (addr, data)) in segments.into_iter().enumerate() {
        let mut sec = aun_link::Section::progbits(format!(".text.{idx}"), data);
        sec.space = Some("Rom".to_string());
        sec.fixed_addr = Some(addr);
        obj.sections.push(sec);
    }
    for (name, &addr) in &syms {
        obj.symbols.push(aun_link::Symbol {
            name: name.clone(),
            binding: aun_link::SymbolBinding::Global,
            location: aun_link::SymbolLocation::Absolute(addr),
            size: 0,
        });
    }

    let link_cfg = aun_link::LinkConfig {
        arch: aun_link::Arch::M68k,
        regions: vec![aun_link::MemoryRegion::new("Rom", min_addr, max_addr)],
        default_region: "Rom".to_string(),
        entry_symbol: syms
            .contains_key("__aun_start")
            .then(|| "__aun_start".to_string()),
    };
    let linked = aun_link::link_objects(&[obj], &link_cfg)?;
    let bin = aun_link::to_flat_bin(&linked, min_addr, 0x00);
    let elf_bytes = aun_link::write_exec_elf(&linked);
    let md_rom = match md_header {
        Some(hdr) => Some(aun_link::to_md_rom(&linked, hdr)?),
        None => None,
    };

    Ok(AssembledOutput {
        bin,
        elf_bytes,
        md_rom,
        symbols: syms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembles_m68k_core_and_emits_valid_md_rom() {
        let asm = "\
            .org $000000
            .long $00FFFFFE
            .long __aun_start
            .org $000200
        __aun_start:
            moveq #7, d0
            mulu.w #6, d0
            move.w d0, $00FF0000
        halt:
            bra.w halt
        ";
        let hdr = aun_link::MdHeaderConfig::new("AUN M68K TEST");
        let out = assemble_m68k(asm, 0x000200, 0x00FFFF, Some(&hdr)).expect("assemble m68k");
        assert_eq!(out.symbols["__aun_start"], 0x000200);
        let md = out.md_rom.expect("md_rom");
        assert_eq!(md.len(), 65536);
        assert_eq!(&md[0x100..0x110], b"SEGA MEGA DRIVE ");
        // Initial PC at $000004 == $00000200 big-endian
        assert_eq!(&md[4..8], &[0x00, 0x00, 0x02, 0x00]);
    }
}
