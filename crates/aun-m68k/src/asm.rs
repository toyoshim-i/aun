//! Built-in two-pass Motorola 68000 big-endian assembler emitting `aun_link::RelocObject`
//! and linking via `aun-link`.

use aun_asm_core::{
    CommentStyle, CsvStyle, ExprConfig, FixedLinkSpec, SegmentEmitter, align_pad,
    eval_expr_u32_opt, link_fixed_segments, split_csv as core_split_csv,
    strip_comment as core_strip_comment, strip_labels,
};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct AssembledOutput {
    pub bin: Vec<u8>,
    pub elf_bytes: Vec<u8>,
    pub md_rom: Option<Vec<u8>>,
    pub symbols: HashMap<String, u32>,
    /// Byte offsets (relative to `code_origin`) of 32-bit big-endian absolute addresses
    /// referencing relocatable label symbols.
    pub relocs: Vec<u32>,
    /// Assembler diagnostics (e.g. out-of-range 16-bit branch relaxation warnings).
    pub warnings: Vec<String>,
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
    Idx {
        an: u16,
        xn_is_a: bool,
        xn: u16,
        is_long: bool,
        disp8: i8,
    },
    PcDisp(i16),
    AbsL(u32, bool),
    Imm(u32, bool),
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
            Ea::Idx { an, .. } => (6, an),
            Ea::PcDisp(_) => (7, 2),
            Ea::AbsL(_, _) => (7, 1),
            Ea::Imm(_, _) => (7, 4),
        }
    }
    fn bits(&self) -> u16 {
        let (m, r) = self.mode_reg();
        (m << 3) | r
    }
    fn is_areg(&self) -> bool {
        matches!(self, Ea::An(_))
    }
    /// MC68000 Data addressing modes (all except `An` direct).
    fn is_data(&self) -> bool {
        !matches!(self, Ea::An(_))
    }
    /// MC68000 Memory addressing modes (all except `Dn` and `An` direct).
    fn is_memory(&self) -> bool {
        !matches!(self, Ea::Dn(_) | Ea::An(_))
    }
    /// MC68000 Control addressing modes: `(An)`, `d16(An)`, `d8(An,Xn)`, `d16(PC)`, `abs.L`.
    fn is_control(&self) -> bool {
        matches!(
            self,
            Ea::Ind(_) | Ea::Disp(_, _) | Ea::Idx { .. } | Ea::PcDisp(_) | Ea::AbsL(_, _)
        )
    }
    /// MC68000 Alterable addressing modes (all except PC-relative and `#imm`).
    fn is_alterable(&self) -> bool {
        !matches!(self, Ea::PcDisp(_) | Ea::Imm(_, _))
    }
    /// MC68000 Data Alterable addressing modes.
    fn is_data_alterable(&self) -> bool {
        self.is_data() && self.is_alterable()
    }
    /// MC68000 Memory Alterable addressing modes.
    fn is_mem_alterable(&self) -> bool {
        self.is_memory() && self.is_alterable()
    }
    fn emit_ext(
        &self,
        sz: Size,
        out: &mut Vec<u16>,
        inst_pc: u32,
        relocs: Option<&mut Vec<u32>>,
    ) -> Result<(), String> {
        match *self {
            Ea::Disp(_, d) | Ea::PcDisp(d) => out.push(d as u16),
            Ea::Idx {
                xn_is_a,
                xn,
                is_long,
                disp8,
                ..
            } => {
                let ext = (u16::from(xn_is_a) << 15)
                    | ((xn & 7) << 12)
                    | (u16::from(is_long) << 11)
                    | u16::from(disp8 as u8);
                out.push(ext);
            }
            Ea::AbsL(a, is_reloc) => {
                if is_reloc && let Some(r) = relocs {
                    r.push(inst_pc + (out.len() * 2) as u32);
                }
                out.push((a >> 16) as u16);
                out.push((a & 0xFFFF) as u16);
            }
            Ea::Imm(v, is_reloc) => {
                if is_reloc {
                    if sz != Size::L {
                        return Err(
                            "relocatable m68k immediate requires 32-bit `.L` operand size"
                                .to_string(),
                        );
                    }
                    if let Some(r) = relocs {
                        r.push(inst_pc + (out.len() * 2) as u32);
                    }
                }
                match sz {
                    Size::B => out.push((v & 0xFF) as u16),
                    Size::W => out.push((v & 0xFFFF) as u16),
                    Size::L => {
                        out.push((v >> 16) as u16);
                        out.push((v & 0xFFFF) as u16);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn strip_outer_parens(mut s: &str) -> &str {
    loop {
        let t = s.trim();
        if t.starts_with('(') && t.ends_with(')') {
            let mut depth = 0i32;
            let mut wraps_all = true;
            for (i, ch) in t.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 && i + 1 < t.len() {
                            wraps_all = false;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if wraps_all && depth == 0 {
                s = &t[1..t.len() - 1];
                continue;
            }
        }
        return t;
    }
}

fn term_contains_reloc_sym(term: &str, reloc_syms: &HashSet<String>) -> bool {
    let bytes = term.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'$' {
            // Skip M68k `$HEX` literal.
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                i += 1;
            }
            continue;
        }
        if b == b'0' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B') {
            i += 2;
            while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                i += 1;
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if reloc_syms.contains(&term[start..i]) {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

/// Computes the net relocation multiplicity of an assembly expression (`0` = absolute constant,
/// `1` = single relocatable base-relative address). Rejects non-linear uses of relocatable
/// labels (e.g. `sym * 2` or `sym1 + sym2`).
fn expr_reloc_delta(expr: &str, reloc_syms: &HashSet<String>) -> Result<i32, String> {
    let s = strip_outer_parens(expr);
    if s.is_empty() {
        return Ok(0);
    }
    if reloc_syms.contains(s) {
        return Ok(1);
    }
    // Split into top-level additive (`+` / `-`) terms outside parentheses.
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut terms: Vec<(i32, &str)> = Vec::new();
    let mut cur_sign = 1i32;
    let mut start = 0usize;
    let mut prev_non_ws: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                depth += 1;
                prev_non_ws = Some(b);
            }
            b')' => {
                depth -= 1;
                prev_non_ws = Some(b);
            }
            b'+' | b'-' if depth == 0 => {
                let is_unary = matches!(
                    prev_non_ws,
                    None | Some(
                        b'+' | b'-' | b'*' | b'/' | b'(' | b'&' | b'|' | b'^' | b'<' | b'>'
                    )
                );
                if !is_unary {
                    terms.push((cur_sign, s[start..i].trim()));
                    cur_sign = if b == b'-' { -1 } else { 1 };
                    start = i + 1;
                }
                prev_non_ws = Some(b);
            }
            c if !c.is_ascii_whitespace() => {
                prev_non_ws = Some(c);
            }
            _ => {}
        }
    }
    terms.push((cur_sign, s[start..].trim()));

    if terms.len() == 1 {
        let (sign, raw) = terms[0];
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix('+') {
            return Ok(sign * expr_reloc_delta(rest, reloc_syms)?);
        }
        if let Some(rest) = trimmed.strip_prefix('-') {
            return Ok(-sign * expr_reloc_delta(rest, reloc_syms)?);
        }
        if trimmed.starts_with('(') && trimmed.ends_with(')') {
            return Ok(sign * expr_reloc_delta(trimmed, reloc_syms)?);
        }
        if reloc_syms.contains(trimmed) {
            return Ok(sign);
        }
        if term_contains_reloc_sym(trimmed, reloc_syms) {
            return Err(format!(
                "unsupported non-linear relocatable m68k expression `{expr}`"
            ));
        }
        return Ok(0);
    }

    let mut total = 0i32;
    for (sign, term) in terms {
        total += sign * expr_reloc_delta(term, reloc_syms)?;
    }
    Ok(total)
}

fn expr_is_relocatable(expr: &str, reloc_syms: &HashSet<String>) -> Result<bool, String> {
    match expr_reloc_delta(expr, reloc_syms)? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(format!(
            "invalid m68k relocatable expression `{expr}` (relocation multiplicity {other})"
        )),
    }
}

/// Returns `true` for a constant expression that refers to labels, such as `target - table`.
fn expr_is_label_diff(expr: &str, reloc_syms: &HashSet<String>) -> bool {
    term_contains_reloc_sym(expr, reloc_syms) && expr_reloc_delta(expr, reloc_syms) == Ok(0)
}

fn parse_movem_reg_idx(tok: &str) -> Option<u16> {
    if let Some(d) = parse_dreg(tok) {
        Some(d)
    } else {
        parse_areg(tok).map(|a| 8 + a)
    }
}

/// Parses an M68k `MOVEM` register list (e.g. `D0-D7/A0-A6`, `D0-D2/A0-A1`, `A0/A1`)
/// into the standard normal-order bitmask (`bit 0 = D0 .. bit 7 = D7, bit 8 = A0 .. bit 15 = A7`).
fn parse_movem_reglist(s: &str) -> Option<u16> {
    let t = s.trim();
    if t.is_empty() || t.contains('(') || t.contains('#') {
        return None;
    }
    let mut mask = 0u16;
    for part in t.split('/') {
        let p = part.trim();
        if p.is_empty() {
            return None;
        }
        if let Some((lo_s, hi_s)) = p.split_once('-') {
            let lo = parse_movem_reg_idx(lo_s)?;
            let hi = parse_movem_reg_idx(hi_s)?;
            if lo > hi {
                return None;
            }
            for bit in lo..=hi {
                mask |= 1u16 << bit;
            }
        } else {
            let bit = parse_movem_reg_idx(p)?;
            mask |= 1u16 << bit;
        }
    }
    (mask != 0).then_some(mask)
}

fn strip_comment(line: &str) -> &str {
    core_strip_comment(line, CommentStyle::Semicolon)
}

fn split_csv(s: &str) -> Vec<String> {
    core_split_csv(s, CsvStyle::PARENS)
}

fn eval_expr_opt(expr: &str, pc: u32, syms: &HashMap<String, u32>) -> Option<i64> {
    eval_expr_u32_opt(expr, pc, syms, &ExprConfig::M68K)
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

fn parse_ea(
    op: &str,
    pc: u32,
    syms: &HashMap<String, u32>,
    reloc_syms: &HashSet<String>,
    pass2: bool,
) -> Result<Ea, String> {
    let t = op.trim();
    if let Some(d) = parse_dreg(t) {
        return Ok(Ea::Dn(d));
    }
    if let Some(a) = parse_areg(t) {
        return Ok(Ea::An(a));
    }
    if let Some(imm) = t.strip_prefix('#') {
        let imm_expr = imm.trim();
        let (v, is_reloc) = if pass2 {
            let v = eval_expr_opt(imm_expr, pc, syms)
                .ok_or_else(|| format!("cannot evaluate m68k immediate `{imm}`"))?
                as u32;
            let r = expr_is_relocatable(imm_expr, reloc_syms)?;
            (v, r)
        } else {
            (eval_expr_opt(imm_expr, pc, syms).unwrap_or(0) as u32, false)
        };
        return Ok(Ea::Imm(v, is_reloc));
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
    // `d8(An, Xn.W|L)` or `(An, Xn.W|L)`
    if let Some(lp) = t.find('(')
        && t.ends_with(')')
    {
        let inner = t[lp + 1..t.len() - 1].trim();
        let disp_str = t[..lp].trim();
        if let Some((base_s, idx_s)) = inner.split_once(',')
            && let Some(an) = parse_areg(base_s)
        {
            let idx_trim = idx_s.trim();
            let (idx_reg_s, is_long) = if let Some(r) = idx_trim
                .strip_suffix(".L")
                .or_else(|| idx_trim.strip_suffix(".l"))
            {
                (r.trim(), true)
            } else if let Some(r) = idx_trim
                .strip_suffix(".W")
                .or_else(|| idx_trim.strip_suffix(".w"))
            {
                (r.trim(), false)
            } else {
                (idx_trim, false)
            };
            let (xn_is_a, xn) = if let Some(d) = parse_dreg(idx_reg_s) {
                (false, d)
            } else if let Some(a) = parse_areg(idx_reg_s) {
                (true, a)
            } else {
                return Err(format!("invalid m68k index register `{idx_s}`"));
            };
            let disp8 = if disp_str.is_empty() {
                0i8
            } else if pass2 {
                if expr_is_relocatable(disp_str, reloc_syms)? {
                    return Err(format!(
                        "relocatable symbol cannot be used as 8-bit index displacement `{disp_str}`"
                    ));
                }
                let v = eval_expr_opt(disp_str, pc, syms)
                    .ok_or_else(|| format!("cannot evaluate m68k index disp `{disp_str}`"))?;
                if !(-128..=127).contains(&v) {
                    return Err(format!(
                        "m68k index displacement `{disp_str}` out of 8-bit signed range ({v})"
                    ));
                }
                v as i8
            } else {
                0i8
            };
            return Ok(Ea::Idx {
                an,
                xn_is_a,
                xn,
                is_long,
                disp8,
            });
        }
    }
    // `disp(An)` or `label(PC)`
    if let Some(lp) = t.find('(')
        && t.ends_with(')')
        && lp > 0
    {
        let inner = t[lp + 1..t.len() - 1].trim();
        let disp_str = t[..lp].trim();
        if let Some(a) = parse_areg(inner) {
            let d = if pass2 {
                if expr_is_relocatable(disp_str, reloc_syms)? {
                    return Err(format!(
                        "relocatable symbol cannot be used as 16-bit displacement `{disp_str}`"
                    ));
                }
                eval_expr_opt(disp_str, pc, syms)
                    .ok_or_else(|| format!("cannot evaluate m68k disp `{disp_str}`"))?
                    as i16
            } else {
                eval_expr_opt(disp_str, pc, syms).unwrap_or(0) as i16
            };
            return Ok(Ea::Disp(a, d));
        }
        if inner.eq_ignore_ascii_case("PC") {
            let d = if pass2 {
                let val = eval_expr_opt(disp_str, pc, syms)
                    .ok_or_else(|| format!("cannot evaluate m68k PC-relative `{disp_str}`"))?;
                let rel = if expr_is_relocatable(disp_str, reloc_syms)? {
                    val - (pc as i64 + 2)
                } else {
                    val
                };
                if !(-32768..=32767).contains(&rel) {
                    return Err(format!(
                        "m68k PC-relative displacement `{disp_str}(pc)` out of 16-bit range ({rel})"
                    ));
                }
                rel as i16
            } else {
                0
            };
            return Ok(Ea::PcDisp(d));
        }
    }
    // Strip optional `.L` / `.W` suffix on absolute addresses (always encode as AbsL for 24/32-bit safety).
    let raw = t
        .strip_suffix(".L")
        .or_else(|| t.strip_suffix(".l"))
        .unwrap_or(t)
        .trim();
    let (addr, is_reloc) = if pass2 {
        let a = eval_expr_opt(raw, pc, syms)
            .ok_or_else(|| format!("cannot evaluate m68k address `{raw}`"))? as u32;
        let r = expr_is_relocatable(raw, reloc_syms)?;
        (a, r)
    } else {
        (eval_expr_opt(raw, pc, syms).unwrap_or(0) as u32, false)
    };
    Ok(Ea::AbsL(addr, is_reloc))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BranchSize {
    /// 2-byte PC-relative 8-bit branch (`disp8 != 0 && disp8 != -1`, even).
    Short,
    /// 4-byte PC-relative 16-bit branch (±32 KiB).
    Word,
    /// 6/8/12-byte 32-bit `JMP`/`JSR` relaxation (emits relocation & warning), or a 6-byte
    /// absolute `LEA`.
    Long,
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

fn split_branch_mnem(mnem: &str) -> (&str, Option<BranchSize>) {
    if let Some((base, suf)) = mnem.rsplit_once('.') {
        let bsz = match suf {
            "S" | "B" => Some(BranchSize::Short),
            "W" => Some(BranchSize::Word),
            "L" => Some(BranchSize::Long),
            _ => None,
        };
        if bsz.is_some() && branch_cond(base).is_some() {
            return (base, bsz);
        }
    }
    (mnem, None)
}

fn fits_branch_short(disp: i64) -> bool {
    // 68000 treats disp8 == 0 as 16-bit ext word; 68020+ treats disp8 == -1 (0xFF) as 32-bit ext.
    (-128..=127).contains(&disp) && disp != 0 && disp != -1 && (disp & 1) == 0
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

fn scc_cond(base: &str) -> Option<u16> {
    condition(base.strip_prefix('S')?)
}

fn dbcc_cond(base: &str) -> Option<u16> {
    if base == "DBRA" {
        return Some(1);
    }
    condition(base.strip_prefix("DB")?)
}

fn condition(base: &str) -> Option<u16> {
    Some(match base {
        "T" => 0x0,
        "F" => 0x1,
        "HI" => 0x2,
        "LS" => 0x3,
        "CC" | "HS" => 0x4,
        "CS" | "LO" => 0x5,
        "NE" => 0x6,
        "EQ" => 0x7,
        "VC" => 0x8,
        "VS" => 0x9,
        "PL" => 0xA,
        "MI" => 0xB,
        "GE" => 0xC,
        "LT" => 0xD,
        "GT" => 0xE,
        "LE" => 0xF,
        _ => return None,
    })
}

/// Returns the label expression of `lea label(pc), An`, which is relaxed to an absolute address
/// when it is out of 16-bit range, like a branch.
fn pc_lea_target<'a>(
    mnem: &str,
    ops: &'a [String],
    reloc_syms: &HashSet<String>,
) -> Option<&'a str> {
    if !matches!(mnem, "LEA" | "LEA.L") {
        return None;
    }
    let src = ops.first()?.trim();
    let at = src.len().checked_sub(4)?;
    let (expr, base) = (src.get(..at)?.trim(), src.get(at..)?);
    (base.eq_ignore_ascii_case("(pc)") && expr_is_relocatable(expr, reloc_syms) == Ok(true))
        .then_some(expr)
}

fn branch_target_operand<'a>(mnem: &str, ops: &'a [String]) -> Option<&'a str> {
    let (base, _) = split_branch_mnem(mnem);
    if dbcc_cond(base).is_some() {
        ops.get(1).map(String::as_str)
    } else if branch_cond(base).is_some() {
        ops.first().map(String::as_str)
    } else {
        None
    }
}

fn initial_branch_size(mnem: &str) -> BranchSize {
    let (base, explicit) = split_branch_mnem(mnem);
    if dbcc_cond(base).is_some() {
        return BranchSize::Word;
    }
    if branch_cond(base).is_some() {
        return explicit.unwrap_or(BranchSize::Short);
    }
    BranchSize::Word
}

fn is_fixed_short_branch(mnem: &str) -> bool {
    let (base, explicit) = split_branch_mnem(mnem);
    branch_cond(base).is_some() && explicit == Some(BranchSize::Short)
}

#[allow(clippy::too_many_arguments)]
fn encode_inst(
    mnem: &str,
    ops: &[String],
    pc: u32,
    syms: &HashMap<String, u32>,
    reloc_syms: &HashSet<String>,
    pass2: bool,
    branch_sz: BranchSize,
    mut relocs: Option<&mut Vec<u32>>,
) -> Result<Vec<u16>, String> {
    let (br_base, _) = split_branch_mnem(mnem);
    let (base, sz_opt) = if branch_cond(br_base).is_some() {
        (br_base, None)
    } else {
        split_mnem_size(mnem)
    };
    let sz = sz_opt.unwrap_or(Size::W);
    let o0 = ops.first().map(String::as_str).unwrap_or("");
    let o1 = ops.get(1).map(String::as_str).unwrap_or("");
    let mut w = Vec::new();

    match base {
        "NOP" => w.push(0x4E71),
        "RTS" => w.push(0x4E75),
        "RTE" => w.push(0x4E73),
        "ILLEGAL" => w.push(0x4AFC),
        "TRAP" => {
            let vec = match parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                Ea::Imm(v, false) => v,
                _ => return Err(format!("TRAP requires constant #0..#15, got `{o0}`")),
            };
            if pass2 && vec > 15 {
                return Err(format!("TRAP vector #{vec} out of range 0..=15"));
            }
            w.push(0x4E40 | ((vec & 0x0F) as u16));
        }
        "STOP" => {
            let imm = match parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                Ea::Imm(v, false) => v as u16,
                _ => return Err(format!("STOP requires #imm, got `{o0}`")),
            };
            w.push(0x4E72);
            w.push(imm);
        }
        "LINK" => {
            let an = parse_areg(o0).ok_or_else(|| format!("LINK requires An, got `{o0}`"))?;
            let disp = match parse_ea(o1, pc, syms, reloc_syms, pass2)? {
                Ea::Imm(v, false) => v as i16 as u16,
                _ => return Err(format!("LINK requires #disp16, got `{o1}`")),
            };
            w.push(0x4E50 | an);
            w.push(disp);
        }
        "UNLK" => {
            let an = parse_areg(o0).ok_or_else(|| format!("UNLK requires An, got `{o0}`"))?;
            w.push(0x4E58 | an);
        }
        "EXG" => {
            if let (Some(dx), Some(dy)) = (parse_dreg(o0), parse_dreg(o1)) {
                w.push(0xC140 | (dx << 9) | dy);
            } else if let (Some(ax), Some(ay)) = (parse_areg(o0), parse_areg(o1)) {
                w.push(0xC148 | (ax << 9) | ay);
            } else if let (Some(dx), Some(ay)) = (parse_dreg(o0), parse_areg(o1)) {
                w.push(0xC188 | (dx << 9) | ay);
            } else if let (Some(ax), Some(dy)) = (parse_areg(o0), parse_dreg(o1)) {
                w.push(0xC188 | (dy << 9) | ax);
            } else {
                return Err(format!("unsupported EXG operands `{o0}, {o1}`"));
            }
        }
        "PEA" => {
            let ea = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            if !ea.is_control() {
                return Err(format!("invalid PEA effective address `{o0}`"));
            }
            w.push(0x4840 | ea.bits());
            ea.emit_ext(Size::L, &mut w, pc, relocs)?;
        }
        "MOVEM" => {
            let sz_bit = match sz {
                Size::W => 0x0000u16,
                Size::L => 0x0040u16,
                Size::B => return Err("MOVEM.B is invalid on 68000".to_string()),
            };
            if let Some(mask) = parse_movem_reglist(o0) {
                let ea = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
                if !((ea.is_control() && ea.is_alterable()) || matches!(ea, Ea::PreDec(_))) {
                    return Err(format!("invalid MOVEM destination `{o1}`"));
                }
                let final_mask = if matches!(ea, Ea::PreDec(_)) {
                    mask.reverse_bits()
                } else {
                    mask
                };
                w.push(0x4880 | sz_bit | ea.bits());
                w.push(final_mask);
                ea.emit_ext(Size::L, &mut w, pc, relocs)?;
            } else if let Some(mask) = parse_movem_reglist(o1) {
                let ea = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
                if !(ea.is_control() || matches!(ea, Ea::PostInc(_))) {
                    return Err(format!("invalid MOVEM source `{o0}`"));
                }
                w.push(0x4C80 | sz_bit | ea.bits());
                w.push(mask);
                ea.emit_ext(Size::L, &mut w, pc, relocs)?;
            } else {
                return Err(format!("unsupported MOVEM form `{o0}, {o1}`"));
            }
        }
        "MOVE" | "MOVEA" => {
            if base == "MOVE" {
                if o0.trim().eq_ignore_ascii_case("SR") {
                    if sz != Size::W {
                        return Err(format!("{mnem} from SR requires word size"));
                    }
                    let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
                    if !dst.is_data_alterable() {
                        return Err(format!(
                            "invalid {mnem} from SR destination `{o1}` (requires data alterable EA)"
                        ));
                    }
                    w.push(0x40C0 | dst.bits());
                    dst.emit_ext(Size::W, &mut w, pc, relocs)?;
                    return Ok(w);
                }
                if o0.trim().eq_ignore_ascii_case("CCR") {
                    if sz != Size::W {
                        return Err(format!("{mnem} from CCR requires word size"));
                    }
                    let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
                    if !dst.is_data_alterable() {
                        return Err(format!(
                            "invalid {mnem} from CCR destination `{o1}` (requires data alterable EA)"
                        ));
                    }
                    w.push(0x42C0 | dst.bits());
                    dst.emit_ext(Size::W, &mut w, pc, relocs)?;
                    return Ok(w);
                }
                if o1.trim().eq_ignore_ascii_case("CCR") {
                    if sz != Size::W {
                        return Err(format!("{mnem} to CCR requires word size"));
                    }
                    let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
                    if !src.is_data() {
                        return Err(format!(
                            "invalid {mnem} to CCR source `{o0}` (requires data EA)"
                        ));
                    }
                    w.push(0x44C0 | src.bits());
                    src.emit_ext(Size::W, &mut w, pc, relocs)?;
                    return Ok(w);
                }
                if o1.trim().eq_ignore_ascii_case("SR") {
                    if sz != Size::W {
                        return Err(format!("{mnem} to SR requires word size"));
                    }
                    let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
                    if !src.is_data() {
                        return Err(format!(
                            "invalid {mnem} to SR source `{o0}` (requires data EA)"
                        ));
                    }
                    w.push(0x46C0 | src.bits());
                    src.emit_ext(Size::W, &mut w, pc, relocs)?;
                    return Ok(w);
                }
                if o1.trim().eq_ignore_ascii_case("USP") {
                    let an = parse_areg(o0)
                        .ok_or_else(|| format!("MOVE to USP requires An, got `{o0}`"))?;
                    w.push(0x4E60 | an);
                    return Ok(w);
                }
                if o0.trim().eq_ignore_ascii_case("USP") {
                    let an = parse_areg(o1)
                        .ok_or_else(|| format!("MOVE from USP requires An, got `{o1}`"))?;
                    w.push(0x4E68 | an);
                    return Ok(w);
                }
            }
            let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
            if base == "MOVEA" {
                if sz == Size::B {
                    return Err("MOVEA.B is invalid on 68000".to_string());
                }
                if !dst.is_areg() {
                    return Err(format!("MOVEA destination must be An, got `{o1}`"));
                }
            } else {
                if sz == Size::B && (src.is_areg() || dst.is_areg()) {
                    return Err(format!(
                        "byte-sized {mnem} cannot use address register direct: `{o0}, {o1}`"
                    ));
                }
                if !dst.is_alterable() {
                    return Err(format!(
                        "invalid {mnem} destination `{o1}` (requires alterable EA)"
                    ));
                }
            }
            let (dm, dr) = dst.mode_reg();
            w.push((sz.move_bits() << 12) | (dr << 9) | (dm << 6) | src.bits());
            src.emit_ext(sz, &mut w, pc, relocs.as_deref_mut())?;
            dst.emit_ext(sz, &mut w, pc, relocs)?;
        }
        "MOVEQ" => {
            let imm = match parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                Ea::Imm(v, false) => v as u8,
                _ => return Err(format!("MOVEQ requires #imm, got `{o0}`")),
            };
            let dn = parse_dreg(o1).ok_or_else(|| format!("MOVEQ requires Dn, got `{o1}`"))?;
            w.push(0x7000 | (dn << 9) | (imm as u16));
        }
        "LEA" => {
            let far = (branch_sz == BranchSize::Long)
                .then(|| pc_lea_target(mnem, ops, reloc_syms))
                .flatten();
            let o0 = far.unwrap_or(o0);
            let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            if !src.is_control() {
                return Err(format!(
                    "invalid LEA effective address `{o0}` (requires control EA)"
                ));
            }
            let an = parse_areg(o1).ok_or_else(|| format!("LEA requires An, got `{o1}`"))?;
            w.push(0x41C0 | (an << 9) | src.bits());
            src.emit_ext(Size::L, &mut w, pc, relocs)?;
        }
        "CLR" | "NEG" | "NOT" | "TST" => {
            let base_op = match base {
                "CLR" => 0x4200u16,
                "NEG" => 0x4400u16,
                "NOT" => 0x4600u16,
                _ => 0x4A00u16,
            };
            let ea = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            if !ea.is_data_alterable() {
                return Err(format!(
                    "invalid {mnem} operand `{o0}` (requires data alterable EA)"
                ));
            }
            w.push(base_op | (sz.std_bits() << 6) | ea.bits());
            ea.emit_ext(sz, &mut w, pc, relocs)?;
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
            let ea = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            if !ea.is_control() {
                return Err(format!(
                    "invalid {base} effective address `{o0}` (requires control EA)"
                ));
            }
            let op = if base == "JMP" { 0x4EC0 } else { 0x4E80 };
            w.push(op | ea.bits());
            ea.emit_ext(Size::L, &mut w, pc, relocs)?;
        }
        "ORI" | "ANDI" | "SUBI" | "ADDI" | "EORI" | "CMPI" => {
            let (imm_val, imm_reloc) = match parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                Ea::Imm(v, r) => (v, r),
                _ => return Err(format!("{base} requires #imm, got `{o0}`")),
            };
            if o1.trim().eq_ignore_ascii_case("SR") {
                if imm_reloc {
                    return Err(format!("{base} to SR cannot use relocatable immediate"));
                }
                let op = match base {
                    "ORI" => 0x007Cu16,
                    "ANDI" => 0x027Cu16,
                    "EORI" => 0x0A7Cu16,
                    _ => return Err(format!("{base} to SR is invalid")),
                };
                w.push(op);
                w.push((imm_val & 0xFFFF) as u16);
            } else if o1.trim().eq_ignore_ascii_case("CCR") {
                if imm_reloc {
                    return Err(format!("{base} to CCR cannot use relocatable immediate"));
                }
                let op = match base {
                    "ORI" => 0x003Cu16,
                    "ANDI" => 0x023Cu16,
                    "EORI" => 0x0A3Cu16,
                    _ => return Err(format!("{base} to CCR is invalid")),
                };
                w.push(op);
                w.push((imm_val & 0xFF) as u16);
            } else {
                let base_op = match base {
                    "ORI" => 0x0000u16,
                    "ANDI" => 0x0200u16,
                    "SUBI" => 0x0400u16,
                    "ADDI" => 0x0600u16,
                    "EORI" => 0x0A00u16,
                    _ => 0x0C00u16,
                };
                let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
                if !dst.is_data_alterable() {
                    return Err(format!(
                        "invalid {mnem} destination `{o1}` (requires data alterable EA)"
                    ));
                }
                w.push(base_op | (sz.std_bits() << 6) | dst.bits());
                Ea::Imm(imm_val, imm_reloc).emit_ext(sz, &mut w, pc, relocs.as_deref_mut())?;
                dst.emit_ext(sz, &mut w, pc, relocs)?;
            }
        }
        "BTST" | "BCHG" | "BCLR" | "BSET" => {
            let sub = match base {
                "BTST" => 0u16,
                "BCHG" => 1u16,
                "BCLR" => 2u16,
                _ => 3u16,
            };
            let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
            if let Some(dn) = parse_dreg(o0) {
                let valid = if base == "BTST" {
                    dst.is_data()
                } else {
                    dst.is_data_alterable()
                };
                if !valid {
                    return Err(format!(
                        "invalid {mnem} destination `{o1}` (illegal EA mode on 68000)"
                    ));
                }
                w.push(0x0100 | (dn << 9) | (sub << 6) | dst.bits());
                dst.emit_ext(Size::B, &mut w, pc, relocs)?;
            } else if let Ea::Imm(bit, false) = parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                let valid = if base == "BTST" {
                    dst.is_data() && !matches!(dst, Ea::Imm(_, _))
                } else {
                    dst.is_data_alterable()
                };
                if !valid {
                    return Err(format!(
                        "invalid {mnem} destination `{o1}` (illegal EA mode on 68000)"
                    ));
                }
                w.push(0x0800 | (sub << 6) | dst.bits());
                w.push((bit & 0xFF) as u16);
                dst.emit_ext(Size::B, &mut w, pc, relocs)?;
            } else {
                return Err(format!("{base} requires Dn or #bit, got `{o0}`"));
            }
        }
        "ADDQ" | "SUBQ" => {
            let q = match parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                Ea::Imm(v, false) => v,
                _ => return Err(format!("{base} requires constant #1..#8, got `{o0}`")),
            };
            if pass2 && !(1..=8).contains(&q) {
                return Err(format!("{base} immediate #{q} out of range 1..=8"));
            }
            let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
            if !dst.is_alterable() {
                return Err(format!(
                    "invalid {mnem} destination `{o1}` (requires alterable EA)"
                ));
            }
            if sz == Size::B && dst.is_areg() {
                return Err(format!(
                    "byte-sized {mnem} cannot target address register `{o1}`"
                ));
            }
            let bit8 = if base == "SUBQ" { 0x0100 } else { 0x0000 };
            w.push(0x5000 | bit8 | (((q & 7) as u16) << 9) | (sz.std_bits() << 6) | dst.bits());
            dst.emit_ext(sz, &mut w, pc, relocs)?;
        }
        "ADDA" | "SUBA" | "CMPA" => {
            if sz == Size::B {
                return Err(format!("{base}.B is invalid on 68000"));
            }
            let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            let an = parse_areg(o1).ok_or_else(|| format!("{base} requires An, got `{o1}`"))?;
            let base_op = match base {
                "ADDA" => 0xD000u16,
                "SUBA" => 0x9000u16,
                _ => 0xB000u16,
            };
            let opmode = if sz == Size::L { 7u16 } else { 3u16 };
            w.push(base_op | (an << 9) | (opmode << 6) | src.bits());
            src.emit_ext(sz, &mut w, pc, relocs)?;
        }
        "ADDX" | "SUBX" => {
            let op = if base == "ADDX" { 0xD100u16 } else { 0x9100 };
            let (Some(dy), Some(dx)) = (parse_dreg(o0), parse_dreg(o1)) else {
                return Err(format!("{base} requires two Dn operands: `{o0}, {o1}`"));
            };
            w.push(op | (dx << 9) | (sz.std_bits() << 6) | dy);
        }
        "ADD" | "SUB" | "AND" | "OR" => {
            let base_op = match base {
                "ADD" => 0xD000u16,
                "SUB" => 0x9000u16,
                "AND" => 0xC000u16,
                _ => 0x8000u16,
            };
            if let Some(dn) = parse_dreg(o1) {
                let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
                if matches!(base, "AND" | "OR") {
                    if !src.is_data() {
                        return Err(format!("invalid {mnem} source `{o0}` (requires data EA)"));
                    }
                } else if sz == Size::B && src.is_areg() {
                    return Err(format!(
                        "byte-sized {mnem} cannot use address register `{o0}`"
                    ));
                }
                w.push(base_op | (dn << 9) | (sz.std_bits() << 6) | src.bits());
                src.emit_ext(sz, &mut w, pc, relocs)?;
            } else if let Some(dn) = parse_dreg(o0) {
                let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
                if !dst.is_mem_alterable() {
                    return Err(format!(
                        "invalid {mnem} destination `{o1}` (requires memory alterable EA)"
                    ));
                }
                w.push(base_op | (dn << 9) | ((sz.std_bits() + 4) << 6) | dst.bits());
                dst.emit_ext(sz, &mut w, pc, relocs)?;
            } else {
                return Err(format!("{base} requires a Dn operand: `{o0}, {o1}`"));
            }
        }
        "EOR" => {
            let dn = parse_dreg(o0).ok_or_else(|| format!("EOR source must be Dn, got `{o0}`"))?;
            let dst = parse_ea(o1, pc, syms, reloc_syms, pass2)?;
            if !dst.is_data_alterable() {
                return Err(format!(
                    "invalid {mnem} destination `{o1}` (requires data alterable EA)"
                ));
            }
            w.push(0xB000 | (dn << 9) | ((sz.std_bits() + 4) << 6) | dst.bits());
            dst.emit_ext(sz, &mut w, pc, relocs)?;
        }
        "CMP" => {
            let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            if sz == Size::B && src.is_areg() {
                return Err(format!(
                    "byte-sized {mnem} cannot use address register `{o0}`"
                ));
            }
            let dn = parse_dreg(o1).ok_or_else(|| format!("CMP dest must be Dn, got `{o1}`"))?;
            w.push(0xB000 | (dn << 9) | (sz.std_bits() << 6) | src.bits());
            src.emit_ext(sz, &mut w, pc, relocs)?;
        }
        "MULU" | "MULS" | "DIVU" | "DIVS" => {
            if sz != Size::W {
                return Err(format!("{mnem} requires word size on 68000"));
            }
            let src = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
            if !src.is_data() {
                return Err(format!("invalid {mnem} source `{o0}` (requires data EA)"));
            }
            let dn = parse_dreg(o1).ok_or_else(|| format!("{base} dest must be Dn, got `{o1}`"))?;
            let op = match base {
                "MULU" => 0xC0C0u16,
                "MULS" => 0xC1C0u16,
                "DIVU" => 0x80C0u16,
                _ => 0x81C0u16,
            };
            w.push(op | (dn << 9) | src.bits());
            src.emit_ext(Size::W, &mut w, pc, relocs)?;
        }
        "LSL" | "LSR" | "ASL" | "ASR" | "ROL" | "ROR" | "ROXR" => {
            let dir = if base.ends_with('L') { 1u16 } else { 0u16 };
            let kind = match base.as_bytes()[0] {
                b'A' => 0u16,
                b'L' => 1,
                _ if base == "ROXR" => 2,
                _ => 3,
            };
            let dn = parse_dreg(o1).ok_or_else(|| format!("{base} dest must be Dn, got `{o1}`"))?;
            if let Some(dm) = parse_dreg(o0) {
                w.push(0xE020 | (dm << 9) | (dir << 8) | (sz.std_bits() << 6) | (kind << 3) | dn);
            } else if let Ea::Imm(cnt, false) = parse_ea(o0, pc, syms, reloc_syms, pass2)? {
                if pass2 && !(1..=8).contains(&cnt) {
                    return Err(format!("{base} immediate count #{cnt} out of range 1..=8"));
                }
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
        _ if dbcc_cond(base).is_some() => {
            let opcode = 0x50C8 | (dbcc_cond(base).unwrap() << 8);
            let dn = parse_dreg(o0).ok_or_else(|| format!("{base} requires Dn, got `{o0}`"))?;
            if branch_sz == BranchSize::Long {
                // dbra dn, +4 ; bra.s +6 ; jmp target.L (12 bytes, relocatable in .X)
                let (addr, is_reloc) = if pass2 {
                    let target = eval_expr_opt(o1, pc, syms)
                        .ok_or_else(|| format!("cannot resolve {base} target `{o1}`"))?
                        as u32;
                    let r = expr_is_relocatable(o1, reloc_syms)?;
                    (target, r)
                } else {
                    (0, false)
                };
                w.push(opcode | dn);
                w.push(0x0004);
                w.push(0x6006);
                w.push(0x4EF9);
                if pass2
                    && is_reloc
                    && let Some(r) = relocs
                {
                    r.push(pc + (w.len() * 2) as u32);
                }
                w.push((addr >> 16) as u16);
                w.push((addr & 0xFFFF) as u16);
            } else {
                let disp = if pass2 {
                    let target = eval_expr_opt(o1, pc, syms)
                        .ok_or_else(|| format!("cannot resolve {base} target `{o1}`"))?;
                    let d = target - (pc as i64 + 2);
                    if !(-32768..=32767).contains(&d) {
                        return Err(format!(
                            "{base} target `{o1}` out of 16-bit range (disp={d})"
                        ));
                    }
                    d as i16 as u16
                } else {
                    0
                };
                w.push(opcode | dn);
                w.push(disp);
            }
        }
        _ => {
            if let Some(cond) = branch_cond(base) {
                match branch_sz {
                    BranchSize::Long => {
                        let (addr, is_reloc) = if pass2 {
                            let target = eval_expr_opt(o0, pc, syms)
                                .ok_or_else(|| format!("cannot resolve branch target `{o0}`"))?
                                as u32;
                            let r = expr_is_relocatable(o0, reloc_syms)?;
                            (target, r)
                        } else {
                            (0, false)
                        };
                        match cond {
                            // BRA -> JMP target.L (6 bytes)
                            0x0 => w.push(0x4EF9),
                            // BSR -> JSR target.L (6 bytes)
                            0x1 => w.push(0x4EB9),
                            // Bcc -> B!cc.S +6 ; JMP target.L (8 bytes)
                            _ => {
                                w.push(0x6006 | ((cond ^ 1) << 8));
                                w.push(0x4EF9);
                            }
                        }
                        if pass2
                            && is_reloc
                            && let Some(r) = relocs
                        {
                            r.push(pc + (w.len() * 2) as u32);
                        }
                        w.push((addr >> 16) as u16);
                        w.push((addr & 0xFFFF) as u16);
                    }
                    BranchSize::Short => {
                        let disp8 = if pass2 {
                            let target = eval_expr_opt(o0, pc, syms)
                                .ok_or_else(|| format!("cannot resolve branch target `{o0}`"))?;
                            let d = target - (pc as i64 + 2);
                            if !fits_branch_short(d) {
                                return Err(format!(
                                    "m68k short branch `{mnem} {o0}` out of valid 8-bit range (disp={d})"
                                ));
                            }
                            d as i8 as u8
                        } else {
                            2u8
                        };
                        w.push(0x6000 | (cond << 8) | u16::from(disp8));
                    }
                    BranchSize::Word => {
                        // Standard 16-bit displacement form (4 bytes, ±32 KiB).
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
                    }
                }
            } else if let Some(cond) = scc_cond(base) {
                let dst = parse_ea(o0, pc, syms, reloc_syms, pass2)?;
                if !dst.is_data_alterable() {
                    return Err(format!(
                        "invalid {mnem} destination `{o0}` (requires data alterable EA)"
                    ));
                }
                w.push(0x50C0 | (cond << 8) | dst.bits());
                dst.emit_ext(Size::B, &mut w, pc, relocs)?;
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
    assemble_with_bss(src, code_origin, code_limit, md_header, None)
}

pub(crate) fn assemble_with_bss(
    src: &str,
    code_origin: u32,
    code_limit: u32,
    md_header: Option<&aun_link::MdHeaderConfig>,
    bss_size: Option<u32>,
) -> Result<AssembledOutput, String> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut syms: HashMap<String, u32> = HashMap::new();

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

    // Pass 1: strictly monotonic 3-tier label layout and branch relaxation
    // (Short 2B -> Word 4B -> Long 6B/8B/12B).
    const MAX_RELAX_PASSES: usize = 64;
    let mut reloc_syms: HashSet<String> = HashSet::new();
    if bss_size.is_some() {
        reloc_syms.insert("__aun_bss_end".to_string());
    }
    for st in &stmts {
        if let Stmt::Label(name) = st
            && !reloc_syms.insert(name.clone())
        {
            return Err(format!("duplicate m68k label `{name}`"));
        }
    }

    let mut branch_sizes: Vec<BranchSize> = stmts
        .iter()
        .map(|st| match st {
            Stmt::Inst { mnem, .. } => initial_branch_size(mnem),
            _ => BranchSize::Word,
        })
        .collect();
    let mut stmt_pcs = vec![0u32; stmts.len()];
    let mut converged = false;
    for _ in 0..MAX_RELAX_PASSES {
        let mut pc = code_origin;
        for (idx, st) in stmts.iter().enumerate() {
            stmt_pcs[idx] = pc;
            match st {
                Stmt::Label(name) => {
                    syms.insert(name.clone(), pc);
                    // Recompute after each relaxation without emitting BSS bytes.
                    if name == "__aun_bss_base"
                        && let Some(size) = bss_size
                    {
                        syms.insert(
                            "__aun_bss_end".into(),
                            pc.checked_add(size).ok_or("m68k BSS end overflow")?,
                        );
                    }
                }
                Stmt::Org(addr) => pc = *addr,
                Stmt::Align(a) => pc += align_pad(pc, *a),
                Stmt::Byte(items) => pc += items.len() as u32,
                Stmt::Word(items) => pc += (items.len() * 2) as u32,
                Stmt::Long(items) => pc += (items.len() * 4) as u32,
                Stmt::Res(n) => pc += *n as u32,
                Stmt::Inst { mnem, ops } => {
                    let words = encode_inst(
                        mnem,
                        ops,
                        pc,
                        &syms,
                        &reloc_syms,
                        false,
                        branch_sizes[idx],
                        None,
                    )?;
                    pc += (words.len() * 2) as u32;
                }
            }
        }

        let mut changed = false;
        for (idx, st) in stmts.iter().enumerate() {
            if branch_sizes[idx] == BranchSize::Long {
                continue;
            }
            if let Stmt::Inst { mnem, ops } = st
                && !is_fixed_short_branch(mnem)
                && let Some(target_expr) = branch_target_operand(mnem, ops)
                    .or_else(|| pc_lea_target(mnem, ops, &reloc_syms))
                && let Some(target) = eval_expr_opt(target_expr, stmt_pcs[idx], &syms)
            {
                let disp = target - (stmt_pcs[idx] as i64 + 2);
                match branch_sizes[idx] {
                    BranchSize::Short if !fits_branch_short(disp) => {
                        branch_sizes[idx] = if (-32768..=32767).contains(&disp) {
                            BranchSize::Word
                        } else {
                            BranchSize::Long
                        };
                        changed = true;
                    }
                    BranchSize::Word if !(-32768..=32767).contains(&disp) => {
                        branch_sizes[idx] = BranchSize::Long;
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(format!(
            "m68k branch relaxation did not converge within {MAX_RELAX_PASSES} passes"
        ));
    }

    let mut warnings: Vec<String> = Vec::new();
    let mut relaxed_count = 0usize;
    let mut sample_branches: Vec<String> = Vec::new();
    for (idx, st) in stmts.iter().enumerate() {
        if branch_sizes[idx] == BranchSize::Long
            && let Stmt::Inst { mnem, ops } = st
            && branch_target_operand(mnem, ops).is_some()
        {
            relaxed_count += 1;
            if sample_branches.len() < 3
                && let Some(tgt) = branch_target_operand(mnem, ops)
            {
                sample_branches.push(format!("`{mnem} {tgt}`"));
            }
        }
    }
    if relaxed_count > 0 {
        let samples = sample_branches.join(", ");
        let more = if relaxed_count > sample_branches.len() {
            ", ..."
        } else {
            ""
        };
        warnings.push(format!(
            "warning: m68k: relaxed {relaxed_count} out-of-range 16-bit branch(es) to 32-bit JMP/JSR ({samples}{more}); relaxed branches add size and cycle overhead — consider splitting large hot functions"
        ));
    }

    // Pass 2: emit big-endian segments and collect 32-bit relocation offsets.
    let mut emitter = SegmentEmitter::new(code_origin);
    let mut relocs: Vec<u32> = Vec::new();
    for (idx, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Label(_) => {}
            Stmt::Org(addr) => emitter.org(*addr),
            Stmt::Align(a) => emitter.align(*a, 0),
            Stmt::Byte(items) => {
                for it in items {
                    if expr_is_relocatable(it, &reloc_syms)? {
                        return Err(format!("relocatable symbol `{it}` invalid in .byte"));
                    }
                    let v = eval_expr_opt(it, emitter.pc(), &syms)
                        .ok_or_else(|| format!("cannot evaluate .byte `{it}`"))?
                        as u8;
                    emitter.push_u8(v);
                }
            }
            Stmt::Word(items) => {
                for it in items {
                    if expr_is_relocatable(it, &reloc_syms)? {
                        return Err(format!("relocatable symbol `{it}` invalid in .word"));
                    }
                    let v = eval_expr_opt(it, emitter.pc(), &syms)
                        .ok_or_else(|| format!("cannot evaluate .word `{it}`"))?;
                    if expr_is_label_diff(it, &reloc_syms) && !(-0x8000..=0xFFFF).contains(&v) {
                        return Err(format!(
                            "m68k label difference `{it}` exceeds 16 bits ({v})"
                        ));
                    }
                    emitter.push_u16_be(v as u16);
                }
            }
            Stmt::Long(items) => {
                for it in items {
                    if expr_is_relocatable(it, &reloc_syms)? {
                        relocs.push(emitter.pc().saturating_sub(code_origin));
                    }
                    let v = eval_expr_opt(it, emitter.pc(), &syms)
                        .ok_or_else(|| format!("cannot evaluate .long `{it}`"))?
                        as u32;
                    emitter.push_u32_be(v);
                }
            }
            Stmt::Res(n) => emitter.reserve(*n, 0),
            Stmt::Inst { mnem, ops } => {
                let inst_pc = emitter.pc();
                let mut inst_relocs = Vec::new();
                let words = encode_inst(
                    mnem,
                    ops,
                    inst_pc,
                    &syms,
                    &reloc_syms,
                    true,
                    branch_sizes[idx],
                    Some(&mut inst_relocs),
                )?;
                for r in inst_relocs {
                    relocs.push(r.saturating_sub(code_origin));
                }
                for word in words {
                    emitter.push_u16_be(word);
                }
            }
        }
    }
    let segments = emitter.finish();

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

    let linked = link_fixed_segments(FixedLinkSpec {
        obj_name: "m68k.o",
        arch: aun_link::Arch::M68k,
        space_name: "Rom",
        region_start: min_addr,
        region_end: max_addr,
        segments,
        extra_sections: Vec::new(),
        symbols: syms.iter().map(|(k, &v)| (k.clone(), v)).collect(),
        entry_symbol: syms
            .contains_key("__aun_start")
            .then(|| "__aun_start".to_string()),
    })?;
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
        relocs,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn duplicate_labels_fail_before_relaxation() {
        assert!(
            assemble_m68k("lp: nop\nlp: rts", 0, 65535, None)
                .unwrap_err()
                .contains("duplicate m68k label")
        );
    }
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

    #[test]
    fn assembles_trap_movem_pea_sr_and_tracks_relocations_accurately() {
        let asm = "\
        __aun_start:
            trap #15
            movem.l d0-d2/a0-a1, -(sp)
            pea target_fn
            lea target_fn(pc), a0
            move.l #target_fn+4, d0
            move.l $00E80000.L, d1
            move.l #(__end - __aun_start), d2
            movem.l (sp)+, d0-d2/a0-a1
            move.w sr, d0
            btst #3, d0
            .word $FF00
        target_fn:
            rts
            .long target_fn
            .long $00C00000
        __end:
        ";
        let out = assemble_m68k(asm, 0, 0xFFFF, None).expect("assemble");
        // First word: `trap #15` == 0x4E4F.
        assert_eq!(&out.bin[0..2], &[0x4E, 0x4F]);
        // Second instruction: `movem.l d0-d2/a0-a1, -(sp)` == 0x48E7 0xE0C0.
        assert_eq!(&out.bin[2..6], &[0x48, 0xE7, 0xE0, 0xC0]);
        // Only 3 relocatable 32-bit sites:
        // 1. `pea target_fn` (AbsL)
        // 2. `move.l #target_fn+4, d0` (Imm.L)
        // 3. `.long target_fn`
        // NOT: `lea target_fn(pc), a0` (PC-rel), `$00E80000.L` (MMIO), `__end - __aun_start` (diff), `.long $00C00000` (const).
        assert_eq!(out.relocs.len(), 3, "unexpected relocs: {:?}", out.relocs);
        let target_addr = out.symbols["target_fn"];
        assert_eq!(
            u32::from_be_bytes(
                out.bin[out.relocs[0] as usize..out.relocs[0] as usize + 4]
                    .try_into()
                    .unwrap()
            ),
            target_addr
        );
        assert_eq!(
            u32::from_be_bytes(
                out.bin[out.relocs[1] as usize..out.relocs[1] as usize + 4]
                    .try_into()
                    .unwrap()
            ),
            target_addr + 4
        );
        assert_eq!(
            u32::from_be_bytes(
                out.bin[out.relocs[2] as usize..out.relocs[2] as usize + 4]
                    .try_into()
                    .unwrap()
            ),
            target_addr
        );
        assert!(out.warnings.is_empty());
    }

    #[test]
    fn dbcc_encodes_all_conditions_and_aliases() {
        for (cc, name) in "t f hi ls cc cs ne eq vc vs pl mi ge lt gt le"
            .split_whitespace()
            .enumerate()
            .chain([(1, "ra"), (4, "hs"), (5, "lo")])
        {
            let src = format!("again:\n    db{name} d2, again\n");
            let out = assemble_m68k(&src, 0, 0xffff, None).unwrap();
            assert_eq!(out.bin, [0x50 | cc as u8, 0xca, 0xff, 0xfe], "{name}");
        }
        let out = assemble_m68k(
            "    dbeq d3, far\n    .res 36000\nfar:\n    rts",
            0,
            0xffff,
            None,
        )
        .unwrap();
        assert_eq!(&out.bin[..4], &[0x57, 0xcb, 0, 4]);
    }

    #[test]
    fn relaxes_out_of_range_branches_with_relocations_and_warning() {
        let asm = "\
        __aun_start:
            bra.w far_target
            bsr.w far_sub
            bne.w far_target
            dbra d0, far_loop
            .res 36000
        far_target:
            nop
        far_sub:
            rts
        far_loop:
            bra.w __aun_start
        ";
        let out = assemble_m68k(asm, 0, 0xFFFF, None).expect("assemble relaxed branches");
        let far_target = out.symbols["far_target"];
        let far_sub = out.symbols["far_sub"];
        let far_loop = out.symbols["far_loop"];
        let start = out.symbols["__aun_start"];
        assert!(
            far_target > 32767,
            "expected >32 KiB layout, got {far_target}"
        );

        // 0: BRA.W far_target -> JMP far_target.L (0x4EF9 + u32, 6 bytes)
        assert_eq!(&out.bin[0..2], &[0x4E, 0xF9]);
        assert_eq!(
            u32::from_be_bytes(out.bin[2..6].try_into().unwrap()),
            far_target
        );
        // 6: BSR.W far_sub -> JSR far_sub.L (0x4EB9 + u32, 6 bytes)
        assert_eq!(&out.bin[6..8], &[0x4E, 0xB9]);
        assert_eq!(
            u32::from_be_bytes(out.bin[8..12].try_into().unwrap()),
            far_sub
        );
        // 12: BNE.W far_target -> BEQ.S +6 (0x6706) ; JMP far_target.L (0x4EF9 + u32, 8 bytes)
        assert_eq!(&out.bin[12..16], &[0x67, 0x06, 0x4E, 0xF9]);
        assert_eq!(
            u32::from_be_bytes(out.bin[16..20].try_into().unwrap()),
            far_target
        );
        // 20: DBRA d0, far_loop -> dbra d0,+4 ; bra.s +6 ; jmp far_loop.L (12 bytes)
        assert_eq!(
            &out.bin[20..28],
            &[0x51, 0xC8, 0x00, 0x04, 0x60, 0x06, 0x4E, 0xF9]
        );
        assert_eq!(
            u32::from_be_bytes(out.bin[28..32].try_into().unwrap()),
            far_loop
        );
        // Backward BRA.W __aun_start at far_loop is also relaxed to JMP __aun_start.L.
        let fl = far_loop as usize;
        assert_eq!(&out.bin[fl..fl + 2], &[0x4E, 0xF9]);
        assert_eq!(
            u32::from_be_bytes(out.bin[fl + 2..fl + 6].try_into().unwrap()),
            start
        );

        // All 5 relaxed branch targets must be recorded as 32-bit relocations.
        assert_eq!(out.relocs, vec![2, 8, 16, 28, far_loop + 2]);
        assert_eq!(out.warnings.len(), 1);
        assert!(
            out.warnings[0].contains("relaxed 5 out-of-range 16-bit branch"),
            "unexpected warning: {}",
            out.warnings[0]
        );
    }

    #[test]
    fn relaxes_out_of_range_pc_relative_lea() {
        let near = "\
        __aun_start:
            lea near_tbl(pc), a2
            rts
        near_tbl:
            .word near_tbl - __aun_start
        ";
        let out = assemble_m68k(near, 0, 0xFFFF, None).expect("assemble near lea");
        // lea 4(pc), a2 ; rts ; .word 6
        assert_eq!(&out.bin, &[0x45, 0xFA, 0x00, 0x04, 0x4E, 0x75, 0x00, 0x06]);
        assert!(out.relocs.is_empty());

        let far = "\
        __aun_start:
            lea far_tbl(pc), a2
            .res 33000
        far_tbl:
            nop
        ";
        let out = assemble_m68k(far, 0, 0xFFFF, None).expect("assemble far lea");
        assert_eq!(&out.bin[0..2], &[0x45, 0xF9]);
        assert_eq!(
            u32::from_be_bytes(out.bin[2..6].try_into().unwrap()),
            out.symbols["far_tbl"]
        );
        assert_eq!(out.relocs, vec![2]);
        assert!(out.warnings.is_empty());

        let diff = "\
        __aun_start:
            .res 70000
        far_tbl:
            .word far_tbl - __aun_start
        ";
        assert!(assemble_m68k(diff, 0, 0xFFFFFF, None).is_err());
    }

    #[test]
    fn assembles_indexed_addressing_modes() {
        let asm = "\
        __aun_start:
            movea.l (a0, d0.w), a0
            move.w 4(a1, d2.l), d3
            move.b -2(a2, a3.w), d1
        ";
        let out = assemble_m68k(asm, 0, 0xFFFF, None).expect("assemble indexed EAs");
        // movea.l (a0, d0.w), a0 -> 0x2070 0x0000
        assert_eq!(&out.bin[0..4], &[0x20, 0x70, 0x00, 0x00]);
        // move.w 4(a1, d2.l), d3 -> op=(3<<12)|(3<<9)|(0<<6)|(6<<3)|1 = 0x3631, ext=(0<<15)|(2<<12)|(1<<11)|4 = 0x2804
        assert_eq!(&out.bin[4..8], &[0x36, 0x31, 0x28, 0x04]);
        // move.b -2(a2, a3.w), d1 -> op=(1<<12)|(1<<9)|(0<<6)|(6<<3)|2 = 0x1232, ext=(1<<15)|(3<<12)|(0<<11)|0xFE = 0xB0FE
        assert_eq!(&out.bin[8..12], &[0x12, 0x32, 0xB0, 0xFE]);
        assert!(out.relocs.is_empty());
    }

    #[test]
    fn assembles_scc_and_monotonic_short_word_long_branches() {
        let asm = "\
        __aun_start:
            seq d0
            slt (a0)
            bne short_tgt
            bra next_zero
        next_zero:
            bra medium_tgt
            nop
        short_tgt:
            .res 200
        medium_tgt:
            bra __aun_start
        ";
        let out = assemble_m68k(asm, 0, 0xFFFF, None).expect("assemble Scc + short/word");
        // 0: seq d0 = 0x57C0 (2B)
        assert_eq!(&out.bin[0..2], &[0x57, 0xC0]);
        // 2: slt (a0) = 0x5DD0 (2B)
        assert_eq!(&out.bin[2..4], &[0x5D, 0xD0]);
        // 4: bne short_tgt -> 2-byte short branch (disp = +10)
        assert_eq!(out.bin[4], 0x66);
        assert_ne!(out.bin[5], 0x00);
        // 6: bra next_zero -> disp would be 0, so promoted to 4-byte Word branch (0x6000 0x0002)
        assert_eq!(&out.bin[6..8], &[0x60, 0x00]);
        // 10 (next_zero): bra medium_tgt -> >127B away, so 4-byte Word branch (0x6000 + disp16)
        let nz = out.symbols["next_zero"] as usize;
        assert_eq!(nz, 10);
        assert_eq!(&out.bin[nz..nz + 2], &[0x60, 0x00]);
        // No 32-bit Long relaxations -> no warning.
        assert!(out.warnings.is_empty());
    }

    #[test]
    fn issue1066_rejects_illegal_mc68000_effective_address_categories() {
        let illegal = [
            // OR / AND: An source or non-memory-alterable destination
            "or.l a1, d1",
            "and.w a0, d0",
            "or.l d0, a1",
            "and.w d0, #1",
            "or.b d0, lbl(pc)",
            "add.l d0, a1",
            "sub.w d0, #4",
            // EOR: An, PC-relative, or immediate destination
            "eor.l d0, a1",
            "eor.w d0, #1",
            "eor.b d0, lbl(pc)",
            // MULU / MULS / DIVU / DIVS: An source or non-word size
            "mulu.w a0, d0",
            "muls.w a1, d1",
            "divu.w a2, d2",
            "divs.w a3, d3",
            "mulu.l d1, d0",
            // Byte-sized An direct
            "add.b a0, d0",
            "sub.b a1, d1",
            "cmp.b a2, d2",
            "move.b a0, d0",
            "move.b d0, a0",
            "movea.b d0, a0",
            "addq.b #1, a0",
            "subq.b #1, a1",
            "adda.b d0, a0",
            "suba.b d0, a0",
            "cmpa.b d0, a0",
            // Non-alterable MOVE / ADDQ / SUBQ destinations
            "move.l d0, #1",
            "move.l d0, lbl(pc)",
            "addq.l #1, lbl(pc)",
            "subq.w #1, #2",
            // Unary / bit / immediate ALU ops
            "clr.l a0",
            "tst.l a0",
            "tst.w #1",
            "tst.b lbl(pc)",
            "not.w a1",
            "neg.l lbl(pc)",
            "btst d0, a0",
            "btst #3, a0",
            "btst #3, #7",
            "bset #1, a0",
            "bclr d0, lbl(pc)",
            "bchg #0, #1",
            "ori.w #1, a0",
            "andi.l #$FF, lbl(pc)",
            "eori.b #1, #2",
            "addi.l #4, a1",
            "subi.w #2, a2",
            "cmpi.l #0, a0",
            "cmpi.w #0, lbl(pc)",
            // Control EAs for LEA / JMP / JSR
            "lea d0, a0",
            "lea (a0)+, a1",
            "lea #4, a0",
            "jmp d0",
            "jsr (a0)+",
            // MOVE SR / CCR
            "move.w sr, a0",
            "move.w a0, ccr",
            "move.w a0, sr",
        ];
        for inst in illegal {
            let src = format!("lbl:\n    {inst}\n    rts\n");
            assert!(
                assemble_m68k(&src, 0, 0xFFFF, None).is_err(),
                "expected illegal MC68000 instruction `{inst}` to be rejected"
            );
        }

        // Legal MC68000 forms that must continue to assemble cleanly.
        let legal = "\
        lbl:
            or.l d0, d1
            or.l (a1), d1
            or.l d1, (a1)
            and.w #3, d0
            eor.l d0, d1
            eor.w d0, (a0)
            mulu.w (a0), d0
            divs.w #5, d1
            add.w a0, d0
            add.l a1, d1
            sub.l a0, d0
            cmp.w a0, d0
            move.l a0, d0
            move.w d0, a0
            movea.l a1, a0
            adda.w d0, a0
            suba.l #4, a7
            cmpa.l a0, a1
            addq.l #4, a7
            subq.w #2, a0
            btst d0, #7
            btst d0, lbl(pc)
            btst #3, lbl(pc)
            btst #3, d0
            bset #2, (a0)
            clr.l (a0)+
            tst.w d0
            lea lbl(pc), a0
            jmp (a0)
            jsr lbl(pc)
            move.w sr, d0
            move.w #0, ccr
            rts
        ";
        assemble_m68k(legal, 0, 0xFFFF, None).expect("legal MC68000 forms must assemble");
    }
}
