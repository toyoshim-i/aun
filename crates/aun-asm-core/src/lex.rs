//! Shared line lexing utilities for built-in assemblers.

/// Comment delimiter conventions supported by Aun's built-in assemblers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommentStyle {
    /// `;` comments outside `"..."` strings (MOS 6502, 65816, SPC700, MCS-51, M68k, i8086).
    Semicolon,
    /// `;` comments outside `"..."` strings (with `\` escapes) and `'...'` char literals,
    /// while preserving register prime suffixes such as `af'` (Z80).
    SemicolonZ80,
    /// `;` or `//` comments outside `"..."` strings (ARM Thumb-2).
    SemicolonOrSlashSlash,
}

/// Strips an inline comment from `line` according to `style`.
pub fn strip_comment(line: &str, style: CommentStyle) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        if in_quotes {
            if style == CommentStyle::SemicolonZ80 && b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_quotes = true,
            b'\'' if style == CommentStyle::SemicolonZ80 => {
                let prev_is_ident =
                    i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                if !prev_is_ident {
                    let mut j = i + 1;
                    let mut esc = false;
                    while j < bytes.len() {
                        if esc {
                            esc = false;
                        } else if bytes[j] == b'\\' {
                            esc = true;
                        } else if bytes[j] == b'\'' {
                            i = j;
                            break;
                        }
                        j += 1;
                    }
                }
            }
            b';' => return &line[..i],
            b'/' if style == CommentStyle::SemicolonOrSlashSlash
                && bytes.get(i + 1) == Some(&b'/') =>
            {
                return &line[..i];
            }
            _ => {}
        }
        i += 1;
    }
    line
}

/// Nesting rules for [`split_csv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvStyle {
    pub balance_parens: bool,
    pub balance_brackets: bool,
    pub balance_braces: bool,
    pub handle_escapes_and_chars: bool,
}

impl CsvStyle {
    /// Splits on top-level `,` outside `"..."` strings only.
    pub const PLAIN: Self = Self {
        balance_parens: false,
        balance_brackets: false,
        balance_braces: false,
        handle_escapes_and_chars: false,
    };

    /// Splits on top-level `,` outside `"..."` strings and balanced `(...)`.
    pub const PARENS: Self = Self {
        balance_parens: true,
        balance_brackets: false,
        balance_braces: false,
        handle_escapes_and_chars: false,
    };

    /// Splits on top-level `,` outside `"..."` strings and balanced `()`, `[]`, `{}`.
    pub const BRACKETS: Self = Self {
        balance_parens: true,
        balance_brackets: true,
        balance_braces: true,
        handle_escapes_and_chars: false,
    };

    /// Z80/SDASZ80 operand splitter handling string escapes, `'c'` char literals (ignoring `af'`),
    /// and balanced `(...)`.
    pub const Z80: Self = Self {
        balance_parens: true,
        balance_brackets: false,
        balance_braces: false,
        handle_escapes_and_chars: true,
    };
}

/// Splits a comma-separated operand or directive list according to `style`.
pub fn split_csv(s: &str, style: CsvStyle) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if escaped {
            cur.push(ch);
            escaped = false;
            i += 1;
            continue;
        }
        if in_str {
            cur.push(ch);
            if style.handle_escapes_and_chars && ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                cur.push(ch);
            }
            '\'' if style.handle_escapes_and_chars => {
                let prev_is_ident =
                    i > 0 && (chars[i - 1].is_ascii_alphanumeric() || chars[i - 1] == '_');
                if !prev_is_ident {
                    let mut j = i + 1;
                    let mut esc = false;
                    let mut found_close = None;
                    while j < chars.len() {
                        if esc {
                            esc = false;
                        } else if chars[j] == '\\' {
                            esc = true;
                        } else if chars[j] == '\'' {
                            found_close = Some(j);
                            break;
                        }
                        j += 1;
                    }
                    if let Some(end) = found_close {
                        for &c in &chars[i..=end] {
                            cur.push(c);
                        }
                        i = end + 1;
                        continue;
                    }
                }
                cur.push(ch);
            }
            '(' if style.balance_parens => {
                depth += 1;
                cur.push(ch);
            }
            ')' if style.balance_parens => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            '[' if style.balance_brackets => {
                depth += 1;
                cur.push(ch);
            }
            ']' if style.balance_brackets => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            '{' if style.balance_braces => {
                depth += 1;
                cur.push(ch);
            }
            '}' if style.balance_braces => {
                depth = (depth - 1).max(0);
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
        i += 1;
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

/// Peels zero or more leading `label:` prefixes from `line`, stopping when `skip(candidate)` is
/// `true` (e.g. `ES`/`CS`/`SS`/`DS` segment overrides on i8086) or when the text before `:`
/// contains whitespace, quotes, commas, or starts with `.`.
pub fn strip_labels(line: &str, skip: impl Fn(&str) -> bool) -> (Vec<&str>, &str) {
    let mut labels = Vec::new();
    let mut rest = line.trim();
    while let Some((before, after)) = rest.split_once(':') {
        let lbl = before.trim();
        if lbl.is_empty()
            || lbl.contains(char::is_whitespace)
            || lbl.contains(',')
            || lbl.contains('"')
            || lbl.starts_with('.')
            || skip(lbl)
        {
            break;
        }
        labels.push(lbl);
        rest = after.trim();
    }
    (labels, rest)
}

/// Extracts raw bytes from a simple `"..."` string token (without escape processing).
pub fn parse_quoted_string_bytes(tok: &str) -> Option<&[u8]> {
    let t = tok.trim();
    if t.starts_with('"') && t.ends_with('"') && t.len() >= 2 {
        Some(&t.as_bytes()[1..t.len() - 1])
    } else {
        None
    }
}

/// Parses a quoted ASCII/UTF-8 string literal with standard escapes (`\n`, `\r`, `\t`, `\0`, `\\`, `\"`, `\'`),
/// optionally appending a trailing NUL byte (`.ascii` vs `.asciz`).
pub fn parse_escaped_ascii_bytes(tail: &str, nul_term: bool) -> Result<Vec<u8>, String> {
    let t = tail.trim();
    let Some(rest) = t.strip_prefix('"') else {
        return Err(format!("expected quoted string literal, found `{tail}`"));
    };
    let mut bytes = Vec::new();
    let mut chars = rest.chars();
    let mut closed = false;
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                closed = true;
                break;
            }
            '\\' => {
                let Some(esc) = chars.next() else {
                    return Err("unterminated escape in string literal".to_string());
                };
                let b = match esc {
                    'n' => b'\n',
                    'r' => b'\r',
                    't' => b'\t',
                    '0' => 0,
                    '\\' => b'\\',
                    '"' => b'"',
                    '\'' => b'\'',
                    other => other as u8,
                };
                bytes.push(b);
            }
            other => {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(other.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    if !closed {
        return Err("unterminated string literal".to_string());
    }
    if nul_term {
        bytes.push(0);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_comment_respects_strings_z80_primes_and_slash_slash() {
        assert_eq!(
            strip_comment("ld a, ';' ; trailing", CommentStyle::SemicolonZ80).trim(),
            "ld a, ';'"
        );
        assert_eq!(
            strip_comment("ex af, af' ; swap alt", CommentStyle::SemicolonZ80).trim(),
            "ex af, af'"
        );
        assert_eq!(
            strip_comment(".ascii \"A;B\" ; note", CommentStyle::SemicolonZ80).trim(),
            ".ascii \"A;B\""
        );
        assert_eq!(
            strip_comment("mov r0, #1 // comment", CommentStyle::SemicolonOrSlashSlash).trim(),
            "mov r0, #1"
        );
    }

    #[test]
    fn split_csv_balances_brackets_and_quotes() {
        assert_eq!(
            split_csv("ldr r0, [r1, r2, lsl #2], {r0, r1}", CsvStyle::BRACKETS),
            vec!["ldr r0", "[r1, r2, lsl #2]", "{r0, r1}"]
        );
        assert_eq!(split_csv("ex af, af'", CsvStyle::Z80), vec!["ex af", "af'"]);
        assert_eq!(
            split_csv("',' , \",\", (a + b)", CsvStyle::Z80),
            vec!["','", "\",\"", "(a + b)"]
        );
    }

    #[test]
    fn strip_labels_honors_skip_predicate() {
        let (lbls, rest) = strip_labels("loop: es:[bx]", |l| l.eq_ignore_ascii_case("es"));
        assert_eq!(lbls, vec!["loop"]);
        assert_eq!(rest, "es:[bx]");
    }
}
