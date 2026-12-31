//! Lexer for Aun source files (`.aun`).

use crate::ast::{TextEncoding, TextLiteral, TextPart};
use crate::diag::Diagnostic;
use aun_ir::Span;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    // Identifiers & literals
    Ident(String),
    IntLit {
        value: u64,
        suffix: Option<String>,
    },
    FixedLit {
        text: String,
        suffix: Option<String>,
    },
    ByteLit(u8),
    StrLit(String),
    DataString(TextLiteral),
    ByteStrLit(Vec<u8>),

    // Keywords
    As,
    Asm,
    Bank,
    BankGroup,
    Bool,
    Break,
    Const,
    Continue,
    Default,
    Else,
    Enum,
    Extern,
    False,
    Fn,
    For,
    Goto,
    Transit,
    If,
    Impl,
    In,
    InterruptController,
    Let,
    Loop,
    Machine,
    Match,
    Mod,
    Mut,
    On,
    Pub,
    Unsafe,
    Requires,
    Return,
    SelfLower,
    SelfUpper,
    Space,
    Stack,
    State,
    Static,
    Struct,
    Switch,
    Target,
    Transitions,
    True,
    Type,
    Use,
    While,
    With,

    // Operators
    Plus,         // +
    Minus,        // -
    Star,         // *
    Slash,        // /
    Percent,      // %
    PlusPipe,     // +|
    MinusPipe,    // -|
    StarPipe,     // *|
    PlusPercent,  // +%
    MinusPercent, // -%
    StarPercent,  // *%
    Eq,           // =
    PlusEq,       // +=
    MinusEq,      // -=
    StarEq,       // *=
    SlashEq,      // /=
    AmpEq,        // &=
    PipeEq,       // |=
    CaretEq,      // ^=
    ShlEq,        // <<=
    ShrEq,        // >>=
    RotLEq,       // <|<=
    RotREq,       // >|>=
    EqEq,         // ==
    BangEq,       // !=
    Lt,           // <
    LtEq,         // <=
    Gt,           // >
    GtEq,         // >=
    AmpAmp,       // &&
    PipePipe,     // ||
    Bang,         // !
    Amp,          // &
    Pipe,         // |
    Caret,        // ^
    Shl,          // <<
    Shr,          // >>
    RotL,         // <|<
    RotR,         // >|>

    // Punctuation
    LParen,     // (
    RParen,     // )
    LBrace,     // {
    RBrace,     // }
    LBracket,   // [
    RBracket,   // ]
    Comma,      // ,
    Semi,       // ;
    Colon,      // :
    ColonColon, // ::
    Dot,        // .
    DotDot,     // ..
    DotDotEq,   // ..=
    Arrow,      // ->
    FatArrow,   // =>
    Hash,       // #
    At,         // @
    Prime,      // '

    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub struct Lexer<'a> {
    file_id: u16,
    src: &'a [u8],
    pos: usize,
    diagnostics: Vec<Diagnostic>,
}

impl<'a> Lexer<'a> {
    pub fn new(file_id: u16, src: &'a str) -> Self {
        Self {
            file_id,
            src: src.as_bytes(),
            pos: 0,
            diagnostics: Vec::new(),
        }
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, Vec<Diagnostic>> {
        let mut tokens = Vec::new();
        loop {
            self.skip_ws_and_comments();
            let start = self.pos;
            let Some(b) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span: Span::new(self.file_id, start as u32, start as u32),
                });
                break;
            };

            let kind = match b {
                b'b' if self.peek_at(1) == Some(b'\'') => self.lex_byte_lit(start),
                b'b' if self.peek_at(1) == Some(b'"') => self.lex_byte_string(start),
                b's' if self.src[start..].starts_with(b"sjis\"") => {
                    self.pos += 4;
                    self.lex_string(start, Some(TextEncoding::Sjis))
                }
                b'u' if self.src[start..].starts_with(b"utf8\"") => {
                    self.pos += 4;
                    self.lex_string(start, Some(TextEncoding::Utf8))
                }
                b'A'..=b'Z' | b'a'..=b'z' | b'_' => self.lex_ident_or_kw(start),
                b'0'..=b'9' => self.lex_number(start),
                b'"' => self.lex_string(start, None),
                _ => self.lex_punct(start),
            };

            if let Some(kind) = kind {
                tokens.push(Token {
                    kind,
                    span: Span::new(self.file_id, start as u32, self.pos as u32),
                });
            }
        }

        if self.diagnostics.is_empty() {
            Ok(tokens)
        } else {
            Err(self.diagnostics)
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.src.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
                self.pos += 1;
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
                self.pos += 2;
                while let Some(b) = self.peek() {
                    self.pos += 1;
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'*') {
                let start = self.pos;
                self.pos += 2;
                let mut depth = 1usize;
                while depth > 0 {
                    match (self.peek(), self.peek_at(1)) {
                        (Some(b'/'), Some(b'*')) => {
                            self.pos += 2;
                            depth += 1;
                        }
                        (Some(b'*'), Some(b'/')) => {
                            self.pos += 2;
                            depth -= 1;
                        }
                        (Some(_), _) => {
                            self.pos += 1;
                        }
                        (None, _) => {
                            self.diagnostics.push(Diagnostic::error(
                                "unterminated block comment",
                                Span::new(self.file_id, start as u32, self.pos as u32),
                            ));
                            break;
                        }
                    }
                }
                continue;
            }
            break;
        }
    }

    fn lex_ident_or_kw(&mut self, start: usize) -> Option<TokenKind> {
        while matches!(
            self.peek(),
            Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_')
        ) {
            self.pos += 1;
        }
        let text = std::str::from_utf8(&self.src[start..self.pos]).unwrap();
        let kind = match text {
            "as" => TokenKind::As,
            "asm" => TokenKind::Asm,
            "bank" => TokenKind::Bank,
            "bank_group" => TokenKind::BankGroup,
            "bool" => TokenKind::Bool,
            "break" => TokenKind::Break,
            "const" => TokenKind::Const,
            "continue" => TokenKind::Continue,
            "default" => TokenKind::Default,
            "else" => TokenKind::Else,
            "enum" => TokenKind::Enum,
            "extern" => TokenKind::Extern,
            "false" => TokenKind::False,
            "fn" => TokenKind::Fn,
            "for" => TokenKind::For,
            "goto" => TokenKind::Goto,
            "transit" => TokenKind::Transit,
            "if" => TokenKind::If,
            "impl" => TokenKind::Impl,
            "in" => TokenKind::In,
            "interrupt_controller" => TokenKind::InterruptController,
            "let" => TokenKind::Let,
            "loop" => TokenKind::Loop,
            "machine" => TokenKind::Machine,
            "match" => TokenKind::Match,
            "mod" => TokenKind::Mod,
            "mut" => TokenKind::Mut,
            "on" => TokenKind::On,
            "pub" => TokenKind::Pub,
            "unsafe" => TokenKind::Unsafe,
            "requires" => TokenKind::Requires,
            "return" => TokenKind::Return,
            "self" => TokenKind::SelfLower,
            "Self" => TokenKind::SelfUpper,
            "space" => TokenKind::Space,
            "stack" => TokenKind::Stack,
            "state" => TokenKind::State,
            "static" => TokenKind::Static,
            "struct" => TokenKind::Struct,
            "switch" => TokenKind::Switch,
            "target" => TokenKind::Target,
            "transitions" => TokenKind::Transitions,
            "true" => TokenKind::True,
            "type" => TokenKind::Type,
            "use" => TokenKind::Use,
            "while" => TokenKind::While,
            "with" => TokenKind::With,
            _ => TokenKind::Ident(text.to_string()),
        };
        Some(kind)
    }

    fn lex_number(&mut self, start: usize) -> Option<TokenKind> {
        let mut radix = 10u32;
        if self.peek() == Some(b'0') {
            match self.peek_at(1) {
                Some(b'x' | b'X') => {
                    self.pos += 2;
                    radix = 16;
                }
                Some(b'b' | b'B') => {
                    self.pos += 2;
                    radix = 2;
                }
                _ => {}
            }
        }

        let digits_start = self.pos;
        while let Some(b) = self.peek() {
            let valid = match radix {
                2 => matches!(b, b'0' | b'1' | b'_'),
                10 => matches!(b, b'0'..=b'9' | b'_'),
                16 => b.is_ascii_hexdigit() || b == b'_',
                _ => false,
            };
            if valid {
                self.pos += 1;
            } else {
                break;
            }
        }

        // Fixed-point literal: decimal digits followed by '.' and a digit (not '..').
        if radix == 10 && self.peek() == Some(b'.') && matches!(self.peek_at(1), Some(b'0'..=b'9'))
        {
            self.pos += 1; // consume '.'
            while matches!(self.peek(), Some(b'0'..=b'9' | b'_')) {
                self.pos += 1;
            }
            let num_end = self.pos;
            let suffix = self.lex_opt_suffix();
            let text = std::str::from_utf8(&self.src[start..num_end])
                .unwrap()
                .replace('_', "");
            return Some(TokenKind::FixedLit { text, suffix });
        }

        let digits_end = self.pos;
        let cleaned = std::str::from_utf8(&self.src[digits_start..digits_end])
            .unwrap()
            .replace('_', "");
        let suffix = self.lex_opt_suffix();

        if cleaned.is_empty() {
            self.diagnostics.push(Diagnostic::error(
                "invalid numeric literal: expected digits",
                Span::new(self.file_id, start as u32, self.pos as u32),
            ));
            return None;
        }

        match u64::from_str_radix(&cleaned, radix) {
            Ok(value) => Some(TokenKind::IntLit { value, suffix }),
            Err(_) => {
                self.diagnostics.push(Diagnostic::error(
                    "integer literal overflows u64",
                    Span::new(self.file_id, start as u32, self.pos as u32),
                ));
                None
            }
        }
    }

    fn lex_opt_suffix(&mut self) -> Option<String> {
        if matches!(self.peek(), Some(b'A'..=b'Z' | b'a'..=b'z')) {
            let s = self.pos;
            while matches!(
                self.peek(),
                Some(b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_')
            ) {
                self.pos += 1;
            }
            Some(
                std::str::from_utf8(&self.src[s..self.pos])
                    .unwrap()
                    .to_string(),
            )
        } else {
            None
        }
    }

    fn lex_escape_byte(&mut self, start: usize, ctx: &str) -> Option<u8> {
        match self.bump() {
            Some(b'n') => Some(b'\n'),
            Some(b'r') => Some(b'\r'),
            Some(b't') => Some(b'\t'),
            Some(b'0') => Some(b'\0'),
            Some(b'\\') => Some(b'\\'),
            Some(b'\'') => Some(b'\''),
            Some(b'"') => Some(b'"'),
            Some(b'x') => {
                let d0 = self.bump().and_then(|c| (c as char).to_digit(16));
                let d1 = self.bump().and_then(|c| (c as char).to_digit(16));
                match (d0, d1) {
                    (Some(h), Some(l)) => Some(((h << 4) | l) as u8),
                    _ => {
                        self.diagnostics.push(Diagnostic::error(
                            format!("invalid hex escape in {ctx}"),
                            Span::new(self.file_id, start as u32, self.pos as u32),
                        ));
                        None
                    }
                }
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    format!("invalid escape in {ctx}"),
                    Span::new(self.file_id, start as u32, self.pos as u32),
                ));
                None
            }
        }
    }

    fn lex_byte_lit(&mut self, start: usize) -> Option<TokenKind> {
        self.pos += 2; // consume b'
        let byte = match self.bump() {
            Some(b'\\') => self.lex_escape_byte(start, "byte literal")?,
            Some(b) if b != b'\'' => b,
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    "empty or unterminated byte literal",
                    Span::new(self.file_id, start as u32, self.pos as u32),
                ));
                return None;
            }
        };
        if self.bump() != Some(b'\'') {
            self.diagnostics.push(Diagnostic::error(
                "unterminated byte literal",
                Span::new(self.file_id, start as u32, self.pos as u32),
            ));
            return None;
        }
        Some(TokenKind::ByteLit(byte))
    }

    fn lex_byte_string(&mut self, start: usize) -> Option<TokenKind> {
        self.pos += 2; // consume b"
        let mut out = Vec::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Some(TokenKind::ByteStrLit(out)),
                b'\\' => out.push(self.lex_escape_byte(start, "byte string literal")?),
                other => out.push(other),
            }
        }
        self.diagnostics.push(Diagnostic::error(
            "unterminated byte string literal",
            Span::new(self.file_id, start as u32, self.pos as u32),
        ));
        None
    }

    fn lex_string(&mut self, start: usize, encoding: Option<TextEncoding>) -> Option<TokenKind> {
        let mut parts = Vec::new();
        self.pos += 1; // consume '"'
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => {
                    if parts.is_empty() && encoding.is_none() {
                        return Some(TokenKind::StrLit(out));
                    }
                    if !out.is_empty() {
                        parts.push(TextPart::Text(out));
                    }
                    return Some(TokenKind::DataString(TextLiteral { encoding, parts }));
                }
                b'\\' => {
                    let byte = self.lex_escape_byte(start, "string literal")?;
                    if byte.is_ascii() {
                        out.push(byte as char);
                    } else {
                        if !out.is_empty() {
                            parts.push(TextPart::Text(std::mem::take(&mut out)));
                        }
                        parts.push(TextPart::Byte(byte));
                    }
                }
                _ => {
                    // ASCII delimiters always fall on UTF-8 character boundaries.
                    let begin = self.pos - 1;
                    while !matches!(self.peek(), None | Some(b'"' | b'\\')) {
                        self.pos += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.src[begin..self.pos]).unwrap());
                }
            }
        }
        self.diagnostics.push(Diagnostic::error(
            "unterminated string literal",
            Span::new(self.file_id, start as u32, self.pos as u32),
        ));
        None
    }

    fn lex_punct(&mut self, start: usize) -> Option<TokenKind> {
        let b = self.bump()?;
        let kind = match b {
            b'+' => match self.peek() {
                Some(b'|') => {
                    self.pos += 1;
                    TokenKind::PlusPipe
                }
                Some(b'%') => {
                    self.pos += 1;
                    TokenKind::PlusPercent
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::PlusEq
                }
                _ => TokenKind::Plus,
            },
            b'-' => match self.peek() {
                Some(b'|') => {
                    self.pos += 1;
                    TokenKind::MinusPipe
                }
                Some(b'%') => {
                    self.pos += 1;
                    TokenKind::MinusPercent
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::MinusEq
                }
                Some(b'>') => {
                    self.pos += 1;
                    TokenKind::Arrow
                }
                _ => TokenKind::Minus,
            },
            b'*' => match self.peek() {
                Some(b'|') => {
                    self.pos += 1;
                    TokenKind::StarPipe
                }
                Some(b'%') => {
                    self.pos += 1;
                    TokenKind::StarPercent
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::StarEq
                }
                _ => TokenKind::Star,
            },
            b'/' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::SlashEq
                } else {
                    TokenKind::Slash
                }
            }
            b'%' => TokenKind::Percent,
            b'=' => match self.peek() {
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::EqEq
                }
                Some(b'>') => {
                    self.pos += 1;
                    TokenKind::FatArrow
                }
                _ => TokenKind::Eq,
            },
            b'!' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::BangEq
                } else {
                    TokenKind::Bang
                }
            }
            b'<' => match self.peek() {
                Some(b'|') if self.peek_at(1) == Some(b'<') => {
                    self.pos += 2;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::RotLEq
                    } else {
                        TokenKind::RotL
                    }
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::LtEq
                }
                Some(b'<') => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::ShlEq
                    } else {
                        TokenKind::Shl
                    }
                }
                _ => TokenKind::Lt,
            },
            b'>' => match self.peek() {
                Some(b'|') if self.peek_at(1) == Some(b'>') => {
                    self.pos += 2;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::RotREq
                    } else {
                        TokenKind::RotR
                    }
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::GtEq
                }
                Some(b'>') => {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::ShrEq
                    } else {
                        TokenKind::Shr
                    }
                }
                _ => TokenKind::Gt,
            },
            b'&' => match self.peek() {
                Some(b'&') => {
                    self.pos += 1;
                    TokenKind::AmpAmp
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::AmpEq
                }
                _ => TokenKind::Amp,
            },
            b'|' => match self.peek() {
                Some(b'|') => {
                    self.pos += 1;
                    TokenKind::PipePipe
                }
                Some(b'=') => {
                    self.pos += 1;
                    TokenKind::PipeEq
                }
                _ => TokenKind::Pipe,
            },
            b'^' => {
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    TokenKind::CaretEq
                } else {
                    TokenKind::Caret
                }
            }
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semi,
            b':' => {
                if self.peek() == Some(b':') {
                    self.pos += 1;
                    TokenKind::ColonColon
                } else {
                    TokenKind::Colon
                }
            }
            b'.' => {
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                    if self.peek() == Some(b'=') {
                        self.pos += 1;
                        TokenKind::DotDotEq
                    } else {
                        TokenKind::DotDot
                    }
                } else {
                    TokenKind::Dot
                }
            }
            b'#' => TokenKind::Hash,
            b'@' => TokenKind::At,
            b'\'' => TokenKind::Prime,
            other => {
                self.diagnostics.push(Diagnostic::error(
                    format!("unexpected character `{}`", other as char),
                    Span::new(self.file_id, start as u32, self.pos as u32),
                ));
                return None;
            }
        };
        Some(kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_preserves_utf8_across_escapes() {
        let src = r#""é┃\n日本語\"🦀\x21" b"┃\xff""#;
        let tokens = Lexer::new(0, src).tokenize().unwrap();
        assert_eq!(tokens[0].kind, TokenKind::StrLit("é┃\n日本語\"🦀!".into()));
        assert_eq!(
            tokens[1].kind,
            TokenKind::ByteStrLit(vec![0xe2, 0x94, 0x83, 0xff])
        );
    }

    #[test]
    fn lex_operators_and_literals() {
        let src = "let x: q8_8 = 1.5q8_8 +| 0x10u8 -% 0..=10; /* nested /* comment */ */";
        let tokens = Lexer::new(0, src).tokenize().expect("lex should succeed");
        let kinds: Vec<_> = tokens.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Let,
                TokenKind::Ident("x".into()),
                TokenKind::Colon,
                TokenKind::Ident("q8_8".into()),
                TokenKind::Eq,
                TokenKind::FixedLit {
                    text: "1.5".into(),
                    suffix: Some("q8_8".into()),
                },
                TokenKind::PlusPipe,
                TokenKind::IntLit {
                    value: 0x10,
                    suffix: Some("u8".into()),
                },
                TokenKind::MinusPercent,
                TokenKind::IntLit {
                    value: 0,
                    suffix: None,
                },
                TokenKind::DotDotEq,
                TokenKind::IntLit {
                    value: 10,
                    suffix: None,
                },
                TokenKind::Semi,
                TokenKind::Eof,
            ]
        );
    }
}
