//! Unified recursive-descent expression evaluator for Aun's built-in assemblers.
//!
//! Operator precedence (lowest to highest):
//! 1. Optional whole-expression prefix operators (`:lower16:` / `:upper16:`, and `<` / `>` when `lo_hi_wraps_expr`).
//! 2. Bitwise OR `|`
//! 3. Bitwise XOR `^`
//! 4. Bitwise AND `&`
//! 5. Shifts `<<`, `>>`
//! 6. Additive `+`, `-`
//! 7. Multiplicative `*`, `/`, `%`
//! 8. Unary `-`, `+`, `~`, and (when `!lo_hi_wraps_expr`) `<`, `>`
//! 9. Primary: `(expr)`, `lo(expr)`, `hi(expr)`, `'c'`, numeric literals (`0x`, `$`, `..h`, `0b`, `%`, decimal),
//!    PC tokens (`.`, `*`, standalone `$`), and symbol identifiers.

use std::collections::HashMap;

/// Syntax options parameterizing [`eval_expr_with`] for each target ISA's assembly dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExprConfig {
    /// Strip a leading `#` immediate sigil before parsing (Z80, ARM).
    pub strip_leading_hash: bool,
    /// Allow `.` as the current PC token.
    pub dot_is_pc: bool,
    /// Allow `*` in primary position as the current PC token (6502, 65816, SPC700, M68k).
    pub star_is_pc: bool,
    /// Allow standalone `$` (not followed by a hex digit) as the current PC token (MCS-51, i8086).
    pub dollar_is_pc_when_standalone: bool,
    /// Allow `%0101` binary literals in primary position (6502, 65816, SPC700, M68k).
    pub percent_is_binary: bool,
    /// Allow `0FFh` / `0FFH` suffix hex literals (Z80, i8086).
    pub suffix_h_hex: bool,
    /// Allow `lo(expr)` / `hi(expr)` byte-extraction functions (MCS-51).
    pub allow_lo_hi_funcs: bool,
    /// When `true`, `<expr` and `>expr` wrap the entire remaining expression (6502/65816/SPC700/MCS-51);
    /// when `false`, `<` and `>` bind at unary precedence (Z80/SDASZ80).
    pub lo_hi_wraps_expr: bool,
    /// Allow ARM `:lower16:expr` / `:upper16:expr` prefix operators (wrapping the remaining expression).
    pub allow_arm_reloc_ops: bool,
    /// Allow `'c'` character literals (Z80).
    pub allow_char_literals: bool,
    /// Allow `$` inside identifier/local-label tokens such as `1$` (Z80).
    pub allow_dollar_in_ident: bool,
    /// Perform 32-bit wrapping arithmetic semantics (Z80).
    pub wrap_i32: bool,
}

impl ExprConfig {
    /// MOS 6502, WDC 65C816, and Sony SPC700 preset.
    pub const MOS: Self = Self {
        strip_leading_hash: false,
        dot_is_pc: true,
        star_is_pc: true,
        dollar_is_pc_when_standalone: false,
        percent_is_binary: true,
        suffix_h_hex: false,
        allow_lo_hi_funcs: false,
        lo_hi_wraps_expr: true,
        allow_arm_reloc_ops: false,
        allow_char_literals: false,
        allow_dollar_in_ident: false,
        wrap_i32: false,
    };

    /// Motorola 68000 preset.
    pub const M68K: Self = Self {
        strip_leading_hash: false,
        dot_is_pc: true,
        star_is_pc: true,
        dollar_is_pc_when_standalone: false,
        percent_is_binary: true,
        suffix_h_hex: false,
        allow_lo_hi_funcs: false,
        lo_hi_wraps_expr: false,
        allow_arm_reloc_ops: false,
        allow_char_literals: false,
        allow_dollar_in_ident: false,
        wrap_i32: false,
    };

    /// Intel 8086 preset.
    pub const I8086: Self = Self {
        strip_leading_hash: false,
        dot_is_pc: true,
        star_is_pc: false,
        dollar_is_pc_when_standalone: true,
        percent_is_binary: false,
        suffix_h_hex: true,
        allow_lo_hi_funcs: false,
        lo_hi_wraps_expr: false,
        allow_arm_reloc_ops: false,
        allow_char_literals: false,
        allow_dollar_in_ident: false,
        wrap_i32: false,
    };

    /// MCS-51 / E8051 preset.
    pub const MCS51: Self = Self {
        strip_leading_hash: false,
        dot_is_pc: true,
        star_is_pc: false,
        dollar_is_pc_when_standalone: true,
        percent_is_binary: false,
        suffix_h_hex: false,
        allow_lo_hi_funcs: true,
        lo_hi_wraps_expr: true,
        allow_arm_reloc_ops: false,
        allow_char_literals: false,
        allow_dollar_in_ident: false,
        wrap_i32: false,
    };

    /// ARM Thumb-2 preset.
    pub const ARM: Self = Self {
        strip_leading_hash: true,
        dot_is_pc: true,
        star_is_pc: false,
        dollar_is_pc_when_standalone: false,
        percent_is_binary: false,
        suffix_h_hex: false,
        allow_lo_hi_funcs: false,
        lo_hi_wraps_expr: false,
        allow_arm_reloc_ops: true,
        allow_char_literals: false,
        allow_dollar_in_ident: false,
        wrap_i32: false,
    };

    /// Zilog Z80 / SDASZ80 preset.
    pub const Z80: Self = Self {
        strip_leading_hash: true,
        dot_is_pc: true,
        star_is_pc: false,
        dollar_is_pc_when_standalone: false,
        percent_is_binary: false,
        suffix_h_hex: true,
        allow_lo_hi_funcs: false,
        lo_hi_wraps_expr: false,
        allow_arm_reloc_ops: false,
        allow_char_literals: true,
        allow_dollar_in_ident: true,
        wrap_i32: true,
    };
}

struct Parser<'a, F> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    pc: u64,
    cfg: ExprConfig,
    resolve: F,
}

impl<'a, F: FnMut(&str) -> Result<i64, String>> Parser<'a, F> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn eat_str(&mut self, tok: &str) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(tok) {
            self.pos += tok.len();
            true
        } else {
            false
        }
    }

    fn norm(&self, v: i64) -> i64 {
        if self.cfg.wrap_i32 {
            (v as i32) as i64
        } else {
            v
        }
    }

    fn parse_expr(&mut self) -> Result<i64, String> {
        self.skip_ws();
        if self.cfg.allow_arm_reloc_ops {
            if self.eat_str(":lower16:") {
                let v = self.parse_expr()?;
                return Ok((v as u32 & 0xFFFF) as i64);
            }
            if self.eat_str(":upper16:") {
                let v = self.parse_expr()?;
                return Ok(((v as u32 >> 16) & 0xFFFF) as i64);
            }
        }
        if self.cfg.lo_hi_wraps_expr
            && !self.src[self.pos..].starts_with("<<")
            && !self.src[self.pos..].starts_with(">>")
        {
            if self.eat_str("<") {
                return Ok(self.parse_expr()? & 0xFF);
            }
            if self.eat_str(">") {
                return Ok((self.parse_expr()? >> 8) & 0xFF);
            }
        }
        self.parse_bitor()
    }

    fn parse_bitor(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat_str("|") {
            let rhs = self.parse_bitxor()?;
            lhs = self.norm(lhs | rhs);
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_bitand()?;
        while self.eat_str("^") {
            let rhs = self.parse_bitand()?;
            lhs = self.norm(lhs ^ rhs);
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_shift()?;
        while self.eat_str("&") {
            let rhs = self.parse_shift()?;
            lhs = self.norm(lhs & rhs);
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_add()?;
        loop {
            if self.eat_str("<<") {
                let rhs = self.parse_add()?;
                if rhs < 0 {
                    return Err(format!("negative shift count `{rhs}`"));
                }
                lhs = if self.cfg.wrap_i32 {
                    if rhs >= 32 {
                        0
                    } else {
                        ((lhs as i32).wrapping_shl(rhs as u32)) as i64
                    }
                } else if rhs >= 64 {
                    0
                } else {
                    lhs.wrapping_shl(rhs as u32)
                };
            } else if self.eat_str(">>") {
                let rhs = self.parse_add()?;
                if rhs < 0 {
                    return Err(format!("negative shift count `{rhs}`"));
                }
                lhs = if self.cfg.wrap_i32 {
                    let l32 = lhs as i32;
                    if rhs >= 32 {
                        if l32 < 0 { -1 } else { 0 }
                    } else {
                        l32.wrapping_shr(rhs as u32) as i64
                    }
                } else if rhs >= 64 {
                    if lhs < 0 { -1 } else { 0 }
                } else {
                    lhs.wrapping_shr(rhs as u32)
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            if self.eat_str("+") {
                let rhs = self.parse_mul()?;
                lhs = self.norm(lhs.wrapping_add(rhs));
            } else if self.eat_str("-") {
                let rhs = self.parse_mul()?;
                lhs = self.norm(lhs.wrapping_sub(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<i64, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat_str("*") {
                let rhs = self.parse_unary()?;
                lhs = self.norm(lhs.wrapping_mul(rhs));
            } else if self.eat_str("/") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err("division by zero in expression".to_string());
                }
                lhs = if self.cfg.wrap_i32 {
                    (lhs as i32).wrapping_div(rhs as i32) as i64
                } else {
                    lhs.wrapping_div(rhs)
                };
            } else if self.eat_str("%") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err("modulo by zero in expression".to_string());
                }
                lhs = if self.cfg.wrap_i32 {
                    (lhs as i32).wrapping_rem(rhs as i32) as i64
                } else {
                    lhs.wrapping_rem(rhs)
                };
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i64, String> {
        self.skip_ws();
        if self.src[self.pos..].starts_with("<<") || self.src[self.pos..].starts_with(">>") {
            return self.parse_primary();
        }
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                let v = self.parse_unary()?;
                Ok(self.norm(v.wrapping_neg()))
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'~') => {
                self.pos += 1;
                let v = self.parse_unary()?;
                Ok(self.norm(!v))
            }
            Some(b'<') if !self.cfg.lo_hi_wraps_expr => {
                self.pos += 1;
                Ok(self.parse_unary()? & 0xFF)
            }
            Some(b'>') if !self.cfg.lo_hi_wraps_expr => {
                self.pos += 1;
                Ok((self.parse_unary()? >> 8) & 0xFF)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<i64, String> {
        let Some(b) = self.peek() else {
            return Err(format!("unexpected end of expression `{}`", self.src));
        };
        match b {
            b'(' => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if !self.eat_str(")") {
                    return Err(format!("unclosed `(` in expression `{}`", self.src));
                }
                Ok(v)
            }
            b'\'' if self.cfg.allow_char_literals => self.parse_char_literal(),
            b'$' => {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_hexdigit() {
                    self.pos += 1;
                }
                if self.pos == start {
                    if self.cfg.dollar_is_pc_when_standalone {
                        return Ok(self.pc as i64);
                    }
                    return Err(format!("invalid `$` hex literal in `{}`", self.src));
                }
                parse_radix(&self.src[start..self.pos], 16, self.cfg.wrap_i32)
            }
            b'%' if self.cfg.percent_is_binary => {
                self.pos += 1;
                let start = self.pos;
                while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'0' | b'1') {
                    self.pos += 1;
                }
                if self.pos == start {
                    return Err(format!("invalid `%` binary literal in `{}`", self.src));
                }
                parse_radix(&self.src[start..self.pos], 2, self.cfg.wrap_i32)
            }
            b'*' if self.cfg.star_is_pc => {
                self.pos += 1;
                Ok(self.pc as i64)
            }
            b'.' if self.cfg.dot_is_pc => {
                let next_is_ident = self.bytes.get(self.pos + 1).is_some_and(|c| {
                    c.is_ascii_alphanumeric()
                        || *c == b'_'
                        || (self.cfg.allow_dollar_in_ident && *c == b'$')
                });
                if next_is_ident {
                    return Err(format!(
                        "unexpected `.` prefix in expression `{}`",
                        &self.src[self.pos..]
                    ));
                }
                self.pos += 1;
                Ok(self.pc as i64)
            }
            b'0'..=b'9' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_'
                        || (self.cfg.allow_dollar_in_ident && self.bytes[self.pos] == b'$'))
                {
                    self.pos += 1;
                }
                let tok = &self.src[start..self.pos];
                if self.cfg.allow_dollar_in_ident && tok.ends_with('$') {
                    return (self.resolve)(tok).map(|v| self.norm(v));
                }
                parse_number_token(tok, self.cfg.suffix_h_hex, self.cfg.wrap_i32)
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_'
                        || (self.cfg.allow_dollar_in_ident && self.bytes[self.pos] == b'$'))
                {
                    self.pos += 1;
                }
                let ident = &self.src[start..self.pos];
                if self.cfg.allow_lo_hi_funcs
                    && (ident == "lo" || ident == "hi")
                    && self.eat_str("(")
                {
                    let inner = self.parse_expr()?;
                    if !self.eat_str(")") {
                        return Err(format!("unclosed `(` in `{ident}(...)`"));
                    }
                    return Ok(if ident == "lo" {
                        inner & 0xFF
                    } else {
                        (inner >> 8) & 0xFF
                    });
                }
                match (self.resolve)(ident) {
                    Ok(val) => Ok(self.norm(val)),
                    Err(err) => {
                        if self.cfg.suffix_h_hex
                            && let Some(hex) =
                                ident.strip_suffix('h').or_else(|| ident.strip_suffix('H'))
                            && !hex.is_empty()
                            && hex.bytes().all(|x| x.is_ascii_hexdigit())
                        {
                            return parse_radix(hex, 16, self.cfg.wrap_i32);
                        }
                        Err(err)
                    }
                }
            }
            _ => Err(format!(
                "unexpected token `{}` in expression `{}`",
                &self.src[self.pos..],
                self.src
            )),
        }
    }

    fn parse_char_literal(&mut self) -> Result<i64, String> {
        self.pos += 1;
        let rest = &self.src[self.pos..];
        let mut chars = rest.char_indices();
        let Some((_, ch)) = chars.next() else {
            return Err(format!("unterminated character literal in `{}`", self.src));
        };
        let val = if ch == '\\' {
            let Some((_, esc)) = chars.next() else {
                return Err(format!("unterminated character escape in `{}`", self.src));
            };
            match esc {
                'n' => b'\n' as i64,
                'r' => b'\r' as i64,
                't' => b'\t' as i64,
                '0' => 0,
                '\\' => b'\\' as i64,
                '\'' => b'\'' as i64,
                '"' => b'"' as i64,
                other => other as i64,
            }
        } else {
            ch as i64
        };
        let Some((close_off, '\'')) = chars.next() else {
            return Err(format!("unterminated character literal in `{}`", self.src));
        };
        self.pos += close_off + 1;
        Ok(val)
    }
}

fn parse_radix(digits: &str, radix: u32, wrap_i32: bool) -> Result<i64, String> {
    if digits.is_empty() {
        return Err("empty numeric literal".to_string());
    }
    if wrap_i32 {
        u32::from_str_radix(digits, radix)
            .map(|v| (v as i32) as i64)
            .map_err(|_| format!("invalid base-{radix} integer `{digits}`"))
    } else {
        u64::from_str_radix(digits, radix)
            .map(|v| v as i64)
            .map_err(|_| format!("invalid base-{radix} integer `{digits}`"))
    }
}

fn parse_number_token(tok: &str, suffix_h_hex: bool, wrap_i32: bool) -> Result<i64, String> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        return parse_radix(hex, 16, wrap_i32);
    }
    if let Some(bin) = tok.strip_prefix("0b").or_else(|| tok.strip_prefix("0B")) {
        return parse_radix(bin, 2, wrap_i32);
    }
    if suffix_h_hex
        && let Some(hex) = tok.strip_suffix('h').or_else(|| tok.strip_suffix('H'))
        && !hex.is_empty()
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return parse_radix(hex, 16, wrap_i32);
    }
    let parsed = tok
        .parse::<i64>()
        .map_err(|_| format!("invalid integer literal `{tok}`"))?;
    if wrap_i32 {
        if (i32::MIN as i64..=u32::MAX as i64).contains(&parsed) {
            Ok((parsed as i32) as i64)
        } else {
            Err(format!("invalid integer literal `{tok}`"))
        }
    } else {
        Ok(parsed)
    }
}

/// Evaluates an assembly integer/symbol expression using a custom identifier resolver.
pub fn eval_expr_with<F>(
    raw: &str,
    pc: u64,
    cfg: &ExprConfig,
    resolve_ident: F,
) -> Result<i64, String>
where
    F: FnMut(&str) -> Result<i64, String>,
{
    let trimmed = raw.trim();
    let s = if cfg.strip_leading_hash {
        trimmed.strip_prefix('#').unwrap_or(trimmed).trim()
    } else {
        trimmed
    };
    if s.is_empty() {
        return Err("empty expression".to_string());
    }
    let mut parser = Parser {
        src: s,
        bytes: s.as_bytes(),
        pos: 0,
        pc,
        cfg: *cfg,
        resolve: resolve_ident,
    };
    let val = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "unexpected trailing token `{}` in expression `{raw}`",
            &parser.src[parser.pos..]
        ));
    }
    Ok(val)
}

/// Convenience wrapper evaluating `raw` against a `HashMap<String, u16>` symbol table.
pub fn eval_expr_u16(
    raw: &str,
    pc: u16,
    syms: &HashMap<String, u16>,
    cfg: &ExprConfig,
) -> Result<i64, String> {
    eval_expr_with(raw, u64::from(pc), cfg, |ident| {
        syms.get(ident)
            .map(|&v| i64::from(v))
            .ok_or_else(|| format!("undefined symbol `{ident}`"))
    })
}

/// Convenience wrapper returning `Option<i64>` for a `HashMap<String, u16>` symbol table.
pub fn eval_expr_u16_opt(
    raw: &str,
    pc: u16,
    syms: &HashMap<String, u16>,
    cfg: &ExprConfig,
) -> Option<i64> {
    eval_expr_u16(raw, pc, syms, cfg).ok()
}

/// Convenience wrapper evaluating `raw` against a `HashMap<String, u32>` symbol table.
pub fn eval_expr_u32(
    raw: &str,
    pc: u32,
    syms: &HashMap<String, u32>,
    cfg: &ExprConfig,
) -> Result<i64, String> {
    eval_expr_with(raw, u64::from(pc), cfg, |ident| {
        syms.get(ident)
            .map(|&v| i64::from(v))
            .ok_or_else(|| format!("undefined symbol `{ident}`"))
    })
}

/// Convenience wrapper returning `Option<i64>` for a `HashMap<String, u32>` symbol table.
pub fn eval_expr_u32_opt(
    raw: &str,
    pc: u32,
    syms: &HashMap<String, u32>,
    cfg: &ExprConfig,
) -> Option<i64> {
    eval_expr_u32(raw, pc, syms, cfg).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unary_minus_binds_tighter_than_addition() {
        let mut syms = HashMap::new();
        syms.insert("a".to_string(), 10u32);
        syms.insert("b".to_string(), 3u32);
        // Previously M68k mis-evaluated `-a + b` as `-(a + b) = -13`.
        assert_eq!(eval_expr_u32("-a + b", 0, &syms, &ExprConfig::M68K), Ok(-7));
        assert_eq!(
            eval_expr_u32("-(a + b)", 0, &syms, &ExprConfig::M68K),
            Ok(-13)
        );
    }

    #[test]
    fn arm_reloc_operators_wrap_trailing_expression() {
        let mut syms = HashMap::new();
        syms.insert("func".to_string(), 0x1000_FFFFu32);
        assert_eq!(
            eval_expr_u32("#:lower16:func + 4", 0, &syms, &ExprConfig::ARM),
            Ok(0x0003)
        );
        assert_eq!(
            eval_expr_u32("#:upper16:func + 4", 0, &syms, &ExprConfig::ARM),
            Ok(0x1001)
        );
        assert_eq!(
            eval_expr_u32("#:lower16:func | 1", 0, &syms, &ExprConfig::ARM),
            Ok(0xFFFF)
        );
        assert_eq!(
            eval_expr_u32("(func - 0x1000FFFB) / 2", 0, &syms, &ExprConfig::ARM),
            Ok(2)
        );
    }

    #[test]
    fn mos_mcs51_i8086_and_z80_presets() {
        let mut syms16 = HashMap::new();
        syms16.insert("tbl".to_string(), 0x80FEu16);
        assert_eq!(
            eval_expr_u16("<tbl + 4", 0, &syms16, &ExprConfig::MOS),
            Ok(0x02)
        );
        assert_eq!(
            eval_expr_u16(">tbl + 4", 0, &syms16, &ExprConfig::MOS),
            Ok(0x81)
        );
        assert_eq!(
            eval_expr_u16("%1010 + * ", 0x100, &syms16, &ExprConfig::MOS),
            Ok(0x10A)
        );

        assert_eq!(
            eval_expr_u16("hi(tbl + 4)", 0, &syms16, &ExprConfig::MCS51),
            Ok(0x81)
        );
        assert_eq!(
            eval_expr_u16("$ - 2", 0x0200, &syms16, &ExprConfig::MCS51),
            Ok(0x01FE)
        );
        assert_eq!(
            eval_expr_u16("0FFh + $", 0x0100, &syms16, &ExprConfig::I8086),
            Ok(0x01FF)
        );

        assert_eq!(
            eval_expr_u16("#-6 & 0xFF", 0, &syms16, &ExprConfig::Z80),
            Ok(0xFA)
        );
        assert_eq!(
            eval_expr_u16("#'A' + 1", 0, &syms16, &ExprConfig::Z80),
            Ok(66)
        );
        assert_eq!(
            eval_expr_u16("#~0x0F & 0xFF", 0, &syms16, &ExprConfig::Z80),
            Ok(0xF0)
        );
    }
}
