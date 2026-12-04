use super::*;

fn reg8_code(r: &str) -> Option<u8> {
    match r.to_ascii_lowercase().as_str() {
        "b" => Some(0),
        "c" => Some(1),
        "d" => Some(2),
        "e" => Some(3),
        "h" => Some(4),
        "l" => Some(5),
        "(hl)" => Some(6),
        "a" => Some(7),
        _ => None,
    }
}

fn reg16_sp_code(r: &str) -> Option<u8> {
    match r.to_ascii_lowercase().as_str() {
        "bc" => Some(0),
        "de" => Some(1),
        "hl" => Some(2),
        "sp" => Some(3),
        _ => None,
    }
}

fn reg16_af_code(r: &str) -> Option<u8> {
    match r.to_ascii_lowercase().as_str() {
        "bc" => Some(0),
        "de" => Some(1),
        "hl" => Some(2),
        "af" => Some(3),
        _ => None,
    }
}

fn cc_code(cc: &str) -> Option<u8> {
    match cc.to_ascii_lowercase().as_str() {
        "nz" => Some(0),
        "z" => Some(1),
        "nc" => Some(2),
        "c" => Some(3),
        "po" => Some(4),
        "pe" => Some(5),
        "p" => Some(6),
        "m" => Some(7),
        _ => None,
    }
}

fn has_outer_matching_parens(s: &str) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') {
        return false;
    }
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return idx == s.len() - 1;
                }
            }
            _ => {}
        }
    }
    false
}

fn parse_indexed_ix_iy(
    op: &str,
    symbols: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    pc: u16,
    pass2: bool,
) -> Result<Option<(u8, i8)>, String> {
    let t = op.trim();
    // Supports `(ix + d)`, `(ix - d)`, `(ix)`, `d(ix)`, and `iy` equivalents
    if has_outer_matching_parens(t) {
        let inner = t[1..t.len() - 1].trim();
        let lower = inner.to_ascii_lowercase();
        let prefix_opt = if lower == "ix"
            || lower
                .strip_prefix("ix")
                .is_some_and(|r| r.starts_with(|c: char| c.is_whitespace() || c == '+' || c == '-'))
        {
            Some((0xDDu8, inner[2..].trim()))
        } else if lower == "iy"
            || lower
                .strip_prefix("iy")
                .is_some_and(|r| r.starts_with(|c: char| c.is_whitespace() || c == '+' || c == '-'))
        {
            Some((0xFDu8, inner[2..].trim()))
        } else {
            None
        };
        if let Some((prefix, rest)) = prefix_opt {
            if rest.is_empty() {
                return Ok(Some((prefix, 0)));
            }
            let v = eval_or_zero(rest, symbols, scope, ext_file, pc, pass2)?;
            if pass2 && !(-128..=127).contains(&v) {
                return Err(format!(
                    "index displacement `{op}` out of range -128..=127 ({v})"
                ));
            }
            return Ok(Some((prefix, v as i8)));
        }
        return Ok(None);
    }

    if let Some(open_idx) = t.rfind('(')
        && t.ends_with(')')
    {
        let reg_part = t[open_idx + 1..t.len() - 1].trim().to_ascii_lowercase();
        let prefix = match reg_part.as_str() {
            "ix" => 0xDDu8,
            "iy" => 0xFDu8,
            _ => return Ok(None),
        };
        let off_str = t[..open_idx].trim();
        let v = if off_str.is_empty() {
            0
        } else {
            eval_or_zero(off_str, symbols, scope, ext_file, pc, pass2)?
        };
        if pass2 && !(-128..=127).contains(&v) {
            return Err(format!(
                "index displacement `{op}` out of range -128..=127 ({v})"
            ));
        }
        return Ok(Some((prefix, v as i8)));
    }
    Ok(None)
}

fn strip_parens(s: &str) -> Option<&str> {
    let t = s.trim();
    if has_outer_matching_parens(t) {
        Some(t[1..t.len() - 1].trim())
    } else {
        None
    }
}

pub(super) fn eval_or_zero(
    expr: &str,
    symbols: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    pc: u16,
    pass2: bool,
) -> Result<i32, String> {
    if pass2 {
        eval_expr_in(expr, symbols, scope, ext_file, pc)
    } else {
        Ok(0)
    }
}

pub(crate) fn encode_inst(
    mnemonic: &str,
    ops: &[String],
    pc: u16,
    symbols: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    pass2: bool,
) -> Result<(Vec<u8>, u8), String> {
    match mnemonic {
        "nop" => Ok((vec![0x00], 4)),
        "halt" => Ok((vec![0x76], 4)),
        "di" => Ok((vec![0xF3], 4)),
        "ei" => Ok((vec![0xFB], 4)),
        "scf" => Ok((vec![0x37], 4)),
        "ccf" => Ok((vec![0x3F], 4)),
        "cpl" => Ok((vec![0x2F], 4)),
        "daa" => Ok((vec![0x27], 4)),
        "rld" => Ok((vec![0xED, 0x6F], 18)),
        "rrd" => Ok((vec![0xED, 0x67], 18)),
        "neg" => Ok((vec![0xED, 0x44], 8)),
        "exx" => Ok((vec![0xD9], 4)),
        "rlca" => Ok((vec![0x07], 4)),
        "rrca" => Ok((vec![0x0F], 4)),
        "rla" => Ok((vec![0x17], 4)),
        "rra" => Ok((vec![0x1F], 4)),
        "ldi" => Ok((vec![0xED, 0xA0], 16)),
        "ldd" => Ok((vec![0xED, 0xA8], 16)),
        "ldir" => Ok((vec![0xED, 0xB0], 21)),
        "lddr" => Ok((vec![0xED, 0xB8], 21)),
        "reti" => Ok((vec![0xED, 0x4D], 14)),
        "retn" => Ok((vec![0xED, 0x45], 14)),
        "im" if ops.len() == 1 => {
            let mode = eval_or_zero(&ops[0], symbols, scope, ext_file, pc, pass2)?;
            let op2 = match mode {
                0 => 0x46,
                1 => 0x56,
                2 => 0x5E,
                _ => {
                    return Err(format!(
                        "invalid IM mode `{}` (expected 0, 1, or 2)",
                        ops[0]
                    ));
                }
            };
            Ok((vec![0xED, op2], 8))
        }
        "ret" => {
            if ops.is_empty() {
                Ok((vec![0xC9], 10))
            } else if let Some(cc) = cc_code(&ops[0]) {
                Ok((vec![0xC0 | (cc << 3)], 11))
            } else {
                Err(format!("invalid condition `{}` in RET", ops[0]))
            }
        }
        "ex" if ops.len() == 2 => {
            let a = ops[0].to_ascii_lowercase();
            let b = ops[1].to_ascii_lowercase();
            match (a.as_str(), b.as_str()) {
                ("de", "hl") => Ok((vec![0xEB], 4)),
                ("af", "af'") => Ok((vec![0x08], 4)),
                ("(sp)", "hl") => Ok((vec![0xE3], 19)),
                ("(sp)", "ix") => Ok((vec![0xDD, 0xE3], 23)),
                ("(sp)", "iy") => Ok((vec![0xFD, 0xE3], 23)),
                _ => Err(format!("unsupported EX {}, {}", ops[0], ops[1])),
            }
        }
        "push" if ops.len() == 1 => {
            let r = ops[0].to_ascii_lowercase();
            if r == "ix" {
                Ok((vec![0xDD, 0xE5], 15))
            } else if r == "iy" {
                Ok((vec![0xFD, 0xE5], 15))
            } else if let Some(c) = reg16_af_code(&r) {
                Ok((vec![0xC5 | (c << 4)], 11))
            } else {
                Err(format!("invalid PUSH operand `{}`", ops[0]))
            }
        }
        "pop" if ops.len() == 1 => {
            let r = ops[0].to_ascii_lowercase();
            if r == "ix" {
                Ok((vec![0xDD, 0xE1], 14))
            } else if r == "iy" {
                Ok((vec![0xFD, 0xE1], 14))
            } else if let Some(c) = reg16_af_code(&r) {
                Ok((vec![0xC1 | (c << 4)], 10))
            } else {
                Err(format!("invalid POP operand `{}`", ops[0]))
            }
        }
        "ld" if ops.len() == 2 => {
            let dst = ops[0].as_str();
            let src = ops[1].as_str();
            let dst_l = dst.to_ascii_lowercase();
            let src_l = src.to_ascii_lowercase();

            // Interrupt / refresh register loads: LD I/R, A and LD A, I/R
            match (dst_l.as_str(), src_l.as_str()) {
                ("i", "a") => return Ok((vec![0xED, 0x47], 9)),
                ("r", "a") => return Ok((vec![0xED, 0x4F], 9)),
                ("a", "i") => return Ok((vec![0xED, 0x57], 9)),
                ("a", "r") => return Ok((vec![0xED, 0x5F], 9)),
                _ => {}
            }
            // LD SP, HL
            if dst_l == "sp" && src_l == "hl" {
                return Ok((vec![0xF9], 6));
            }
            // LD A, (BC)/(DE) and reverse
            if dst_l == "a" && src_l == "(bc)" {
                return Ok((vec![0x0A], 7));
            }
            if dst_l == "a" && src_l == "(de)" {
                return Ok((vec![0x1A], 7));
            }
            if dst_l == "(bc)" && src_l == "a" {
                return Ok((vec![0x02], 7));
            }
            if dst_l == "(de)" && src_l == "a" {
                return Ok((vec![0x12], 7));
            }
            // LD r, (IX/IY + d) and LD (IX/IY + d), r and LD (IX/IY + d), n
            if let Some((prefix, disp)) =
                parse_indexed_ix_iy(src, symbols, scope, ext_file, pc, pass2)?
                && let Some(d) = reg8_code(dst)
                && d != 6
            {
                return Ok((vec![prefix, 0x46 | (d << 3), disp as u8], 19));
            }
            if let Some((prefix, disp)) =
                parse_indexed_ix_iy(dst, symbols, scope, ext_file, pc, pass2)?
            {
                if let Some(s) = reg8_code(src)
                    && s != 6
                {
                    return Ok((vec![prefix, 0x70 | s, disp as u8], 19));
                }
                let n = (eval_or_zero(src, symbols, scope, ext_file, pc, pass2)? & 0xFF) as u8;
                return Ok((vec![prefix, 0x36, disp as u8, n], 19));
            }
            // LD r, r' (including (HL))
            if let (Some(d), Some(s)) = (reg8_code(dst), reg8_code(src)) {
                if d == 6 && s == 6 {
                    return Err("LD (HL), (HL) is invalid (HALT)".into());
                }
                let ts = if d == 6 || s == 6 { 7 } else { 4 };
                return Ok((vec![0x40 | (d << 3) | s], ts));
            }
            // LD A, (nn)
            if dst_l == "a"
                && let Some(inner) = strip_parens(src)
            {
                let addr = eval_or_zero(inner, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = addr.to_le_bytes();
                return Ok((vec![0x3A, lo, hi], 13));
            }
            // LD (nn), A
            if src_l == "a"
                && let Some(inner) = strip_parens(dst)
            {
                let addr = eval_or_zero(inner, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = addr.to_le_bytes();
                return Ok((vec![0x32, lo, hi], 13));
            }
            // LD HL/IX/IY, (nn) / LD (nn), HL/IX/IY
            if (dst_l == "hl" || dst_l == "ix" || dst_l == "iy")
                && let Some(inner) = strip_parens(src)
            {
                let addr = eval_or_zero(inner, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = addr.to_le_bytes();
                return match dst_l.as_str() {
                    "ix" => Ok((vec![0xDD, 0x2A, lo, hi], 20)),
                    "iy" => Ok((vec![0xFD, 0x2A, lo, hi], 20)),
                    _ => Ok((vec![0x2A, lo, hi], 16)),
                };
            }
            if (src_l == "hl" || src_l == "ix" || src_l == "iy")
                && let Some(inner) = strip_parens(dst)
            {
                let addr = eval_or_zero(inner, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = addr.to_le_bytes();
                return match src_l.as_str() {
                    "ix" => Ok((vec![0xDD, 0x22, lo, hi], 20)),
                    "iy" => Ok((vec![0xFD, 0x22, lo, hi], 20)),
                    _ => Ok((vec![0x22, lo, hi], 16)),
                };
            }
            // LD rr, (nn) / LD (nn), rr (ED prefix)
            if let Some(rr) = reg16_sp_code(&dst_l)
                && let Some(inner) = strip_parens(src)
            {
                let addr = eval_or_zero(inner, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = addr.to_le_bytes();
                return Ok((vec![0xED, 0x4B | (rr << 4), lo, hi], 20));
            }
            if let Some(rr) = reg16_sp_code(&src_l)
                && let Some(inner) = strip_parens(dst)
            {
                let addr = eval_or_zero(inner, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = addr.to_le_bytes();
                return Ok((vec![0xED, 0x43 | (rr << 4), lo, hi], 20));
            }
            // LD r, n
            if let Some(d) = reg8_code(dst) {
                let n = (eval_or_zero(src, symbols, scope, ext_file, pc, pass2)? & 0xFF) as u8;
                let ts = if d == 6 { 10 } else { 7 };
                return Ok((vec![0x06 | (d << 3), n], ts));
            }
            // LD rr, nn / LD IX, nn / LD IY, nn
            if dst_l == "ix" || dst_l == "iy" {
                let prefix = if dst_l == "ix" { 0xDD } else { 0xFD };
                let nn = eval_or_zero(src, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = nn.to_le_bytes();
                return Ok((vec![prefix, 0x21, lo, hi], 14));
            }
            if let Some(rr) = reg16_sp_code(&dst_l) {
                let nn = eval_or_zero(src, symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = nn.to_le_bytes();
                return Ok((vec![0x01 | (rr << 4), lo, hi], 10));
            }
            Err(format!("unsupported LD {}, {}", dst, src))
        }
        "inc" if ops.len() == 1 => {
            if let Some((prefix, d)) =
                parse_indexed_ix_iy(&ops[0], symbols, scope, ext_file, pc, pass2)?
            {
                Ok((vec![prefix, 0x34, d as u8], 23))
            } else if ops[0].eq_ignore_ascii_case("ix") {
                Ok((vec![0xDD, 0x23], 10))
            } else if ops[0].eq_ignore_ascii_case("iy") {
                Ok((vec![0xFD, 0x23], 10))
            } else if let Some(r) = reg8_code(&ops[0]) {
                let ts = if r == 6 { 11 } else { 4 };
                Ok((vec![0x04 | (r << 3)], ts))
            } else if let Some(rr) = reg16_sp_code(&ops[0]) {
                Ok((vec![0x03 | (rr << 4)], 6))
            } else {
                Err(format!("invalid INC operand `{}`", ops[0]))
            }
        }
        "dec" if ops.len() == 1 => {
            if let Some((prefix, d)) =
                parse_indexed_ix_iy(&ops[0], symbols, scope, ext_file, pc, pass2)?
            {
                Ok((vec![prefix, 0x35, d as u8], 23))
            } else if ops[0].eq_ignore_ascii_case("ix") {
                Ok((vec![0xDD, 0x2B], 10))
            } else if ops[0].eq_ignore_ascii_case("iy") {
                Ok((vec![0xFD, 0x2B], 10))
            } else if let Some(r) = reg8_code(&ops[0]) {
                let ts = if r == 6 { 11 } else { 4 };
                Ok((vec![0x05 | (r << 3)], ts))
            } else if let Some(rr) = reg16_sp_code(&ops[0]) {
                Ok((vec![0x0B | (rr << 4)], 6))
            } else {
                Err(format!("invalid DEC operand `{}`", ops[0]))
            }
        }
        "add" if ops.len() == 2 => {
            if ops[0].eq_ignore_ascii_case("hl")
                && let Some(rr) = reg16_sp_code(&ops[1])
            {
                return Ok((vec![0x09 | (rr << 4)], 11));
            }
            if ops[0].eq_ignore_ascii_case("ix") || ops[0].eq_ignore_ascii_case("iy") {
                let prefix = if ops[0].eq_ignore_ascii_case("ix") {
                    0xDD
                } else {
                    0xFD
                };
                let rr = match ops[1].to_ascii_lowercase().as_str() {
                    "bc" => Some(0),
                    "de" => Some(1),
                    r if r.eq_ignore_ascii_case(&ops[0]) => Some(2),
                    "sp" => Some(3),
                    _ => None,
                };
                if let Some(rp) = rr {
                    return Ok((vec![prefix, 0x09 | (rp << 4)], 15));
                }
            }
            if ops[0].eq_ignore_ascii_case("a") {
                return encode_alu8(0, &ops[1], pc, symbols, scope, ext_file, pass2);
            }
            Err(format!("unsupported ADD {}, {}", ops[0], ops[1]))
        }
        "adc" if ops.len() == 2 => {
            if ops[0].eq_ignore_ascii_case("hl")
                && let Some(rr) = reg16_sp_code(&ops[1])
            {
                return Ok((vec![0xED, 0x4A | (rr << 4)], 15));
            }
            if ops[0].eq_ignore_ascii_case("a") {
                return encode_alu8(1, &ops[1], pc, symbols, scope, ext_file, pass2);
            }
            Err(format!("unsupported ADC {}, {}", ops[0], ops[1]))
        }
        "sub" => {
            let rhs = if ops.len() == 2 && ops[0].eq_ignore_ascii_case("a") {
                &ops[1]
            } else if ops.len() == 1 {
                &ops[0]
            } else {
                return Err("SUB expects 1 or 2 operands".into());
            };
            encode_alu8(2, rhs, pc, symbols, scope, ext_file, pass2)
        }
        "sbc" if ops.len() == 2 => {
            if ops[0].eq_ignore_ascii_case("hl")
                && let Some(rr) = reg16_sp_code(&ops[1])
            {
                return Ok((vec![0xED, 0x42 | (rr << 4)], 15));
            }
            if ops[0].eq_ignore_ascii_case("a") {
                return encode_alu8(3, &ops[1], pc, symbols, scope, ext_file, pass2);
            }
            Err(format!("unsupported SBC {}, {}", ops[0], ops[1]))
        }
        "and" => {
            let rhs = if ops.len() == 2 { &ops[1] } else { &ops[0] };
            encode_alu8(4, rhs, pc, symbols, scope, ext_file, pass2)
        }
        "xor" => {
            let rhs = if ops.len() == 2 { &ops[1] } else { &ops[0] };
            encode_alu8(5, rhs, pc, symbols, scope, ext_file, pass2)
        }
        "or" => {
            let rhs = if ops.len() == 2 { &ops[1] } else { &ops[0] };
            encode_alu8(6, rhs, pc, symbols, scope, ext_file, pass2)
        }
        "cp" => {
            let rhs = if ops.len() == 2 { &ops[1] } else { &ops[0] };
            encode_alu8(7, rhs, pc, symbols, scope, ext_file, pass2)
        }
        "rlc" | "rrc" | "rl" | "rr" | "sla" | "sra" | "srl" if ops.len() == 1 => {
            let base = match mnemonic {
                "rlc" => 0x00,
                "rrc" => 0x08,
                "rl" => 0x10,
                "rr" => 0x18,
                "sla" => 0x20,
                "sra" => 0x28,
                "srl" => 0x38,
                _ => unreachable!(),
            };
            if let Some((prefix, disp)) =
                parse_indexed_ix_iy(&ops[0], symbols, scope, ext_file, pc, pass2)?
            {
                return Ok((vec![prefix, 0xCB, disp as u8, base | 6], 23));
            }
            let r = reg8_code(&ops[0]).ok_or_else(|| format!("invalid shift reg `{}`", ops[0]))?;
            let ts = if r == 6 { 15 } else { 8 };
            Ok((vec![0xCB, base | r], ts))
        }
        "bit" | "res" | "set" if ops.len() == 2 => {
            let base = match mnemonic {
                "bit" => 0x40,
                "res" => 0x80,
                "set" => 0xC0,
                _ => unreachable!(),
            };
            let b = eval_or_zero(&ops[0], symbols, scope, ext_file, pc, pass2)?;
            if !(0..=7).contains(&b) {
                return Err(format!("bit index `{}` out of range 0..=7", ops[0]));
            }
            if let Some((prefix, disp)) =
                parse_indexed_ix_iy(&ops[1], symbols, scope, ext_file, pc, pass2)?
            {
                let ts = if mnemonic == "bit" { 20 } else { 23 };
                return Ok((
                    vec![prefix, 0xCB, disp as u8, base | ((b as u8) << 3) | 6],
                    ts,
                ));
            }
            let r = reg8_code(&ops[1]).ok_or_else(|| format!("invalid bit reg `{}`", ops[1]))?;
            let ts = match (mnemonic, r == 6) {
                ("bit", true) => 12,
                (_, true) => 15,
                (_, false) => 8,
            };
            Ok((vec![0xCB, base | ((b as u8) << 3) | r], ts))
        }
        "jp" => {
            if ops.len() == 1 {
                if ops[0].eq_ignore_ascii_case("(hl)") {
                    return Ok((vec![0xE9], 4));
                }
                if ops[0].eq_ignore_ascii_case("(ix)") {
                    return Ok((vec![0xDD, 0xE9], 8));
                }
                if ops[0].eq_ignore_ascii_case("(iy)") {
                    return Ok((vec![0xFD, 0xE9], 8));
                }
                let nn = eval_or_zero(&ops[0], symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = nn.to_le_bytes();
                Ok((vec![0xC3, lo, hi], 10))
            } else if ops.len() == 2 {
                let cc = cc_code(&ops[0]).ok_or_else(|| format!("invalid JP cc `{}`", ops[0]))?;
                let nn = eval_or_zero(&ops[1], symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = nn.to_le_bytes();
                Ok((vec![0xC2 | (cc << 3), lo, hi], 10))
            } else {
                Err("invalid JP operands".into())
            }
        }
        "jr" => {
            let (opcode, target_expr) = if ops.len() == 1 {
                (0x18u8, &ops[0])
            } else if ops.len() == 2 {
                let cc = cc_code(&ops[0]).ok_or_else(|| format!("invalid JR cc `{}`", ops[0]))?;
                if cc >= 4 {
                    return Err(format!("JR does not support condition `{}`", ops[0]));
                }
                (0x20 | (cc << 3), &ops[1])
            } else {
                return Err("invalid JR operands".into());
            };
            let disp = if pass2 {
                let target = eval_expr_in(target_expr, symbols, scope, ext_file, pc)?;
                let rel = target - (pc as i32 + 2);
                if !(-128..=127).contains(&rel) {
                    return Err(format!("JR target `{target_expr}` out of range ({rel})"));
                }
                rel as i8 as u8
            } else {
                0
            };
            Ok((vec![opcode, disp], 12))
        }
        "djnz" if ops.len() == 1 => {
            let disp = if pass2 {
                let target = eval_expr_in(&ops[0], symbols, scope, ext_file, pc)?;
                let rel = target - (pc as i32 + 2);
                if !(-128..=127).contains(&rel) {
                    return Err(format!("DJNZ target `{}` out of range ({rel})", ops[0]));
                }
                rel as i8 as u8
            } else {
                0
            };
            Ok((vec![0x10, disp], 13))
        }
        "call" => {
            if ops.len() == 1 {
                let nn = eval_or_zero(&ops[0], symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = nn.to_le_bytes();
                Ok((vec![0xCD, lo, hi], 17))
            } else if ops.len() == 2 {
                let cc = cc_code(&ops[0]).ok_or_else(|| format!("invalid CALL cc `{}`", ops[0]))?;
                let nn = eval_or_zero(&ops[1], symbols, scope, ext_file, pc, pass2)? as u16;
                let [lo, hi] = nn.to_le_bytes();
                Ok((vec![0xC4 | (cc << 3), lo, hi], 17))
            } else {
                Err("invalid CALL operands".into())
            }
        }
        "out" if ops.len() == 2 => {
            let port_inner =
                strip_parens(&ops[0]).ok_or_else(|| format!("invalid OUT port `{}`", ops[0]))?;
            if port_inner.eq_ignore_ascii_case("c") {
                let r = reg8_code(&ops[1])
                    .filter(|&c| c != 6)
                    .ok_or_else(|| format!("invalid OUT (C), `{}`", ops[1]))?;
                Ok((vec![0xED, 0x41 | (r << 3)], 12))
            } else if ops[1].eq_ignore_ascii_case("a") {
                let n =
                    (eval_or_zero(port_inner, symbols, scope, ext_file, pc, pass2)? & 0xFF) as u8;
                Ok((vec![0xD3, n], 11))
            } else {
                Err(format!("unsupported OUT {}, {}", ops[0], ops[1]))
            }
        }
        "in" if ops.len() == 2 => {
            let port_inner =
                strip_parens(&ops[1]).ok_or_else(|| format!("invalid IN port `{}`", ops[1]))?;
            if port_inner.eq_ignore_ascii_case("c") {
                let r = reg8_code(&ops[0])
                    .filter(|&c| c != 6)
                    .ok_or_else(|| format!("invalid IN `{}`, (C)", ops[0]))?;
                Ok((vec![0xED, 0x40 | (r << 3)], 12))
            } else if ops[0].eq_ignore_ascii_case("a") {
                let n =
                    (eval_or_zero(port_inner, symbols, scope, ext_file, pc, pass2)? & 0xFF) as u8;
                Ok((vec![0xDB, n], 11))
            } else {
                Err(format!("unsupported IN {}, {}", ops[0], ops[1]))
            }
        }
        _ => Err(format!("unsupported instruction `{mnemonic}`")),
    }
}

fn encode_alu8(
    op_idx: u8,
    rhs: &str,
    pc: u16,
    symbols: &HashMap<String, i32>,
    scope: &str,
    ext_file: Option<usize>,
    pass2: bool,
) -> Result<(Vec<u8>, u8), String> {
    if let Some((prefix, d)) = parse_indexed_ix_iy(rhs, symbols, scope, ext_file, pc, pass2)? {
        Ok((vec![prefix, 0x86 | (op_idx << 3), d as u8], 19))
    } else if let Some(r) = reg8_code(rhs) {
        let ts = if r == 6 { 7 } else { 4 };
        Ok((vec![0x80 | (op_idx << 3) | r], ts))
    } else {
        let n = (eval_or_zero(rhs, symbols, scope, ext_file, pc, pass2)? & 0xFF) as u8;
        Ok((vec![0xC6 | (op_idx << 3), n], 7))
    }
}
