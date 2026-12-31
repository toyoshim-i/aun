//! Recursive-descent + Pratt parser for Aun.

use crate::ast::*;
mod generics;
mod stmt_expr;
#[cfg(test)]
mod tests;

use crate::diag::Diagnostic;
use crate::lexer::{Lexer, Token, TokenKind};
use aun_ir::{ArithMode, Span};

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    diagnostics: Vec<Diagnostic>,
}

impl Parser {
    pub fn parse_str(file_id: u16, src: &str) -> Result<File, Vec<Diagnostic>> {
        let (file, diagnostics) = Self::parse_str_recover(file_id, src);
        if diagnostics.is_empty() {
            Ok(file)
        } else {
            Err(diagnostics)
        }
    }

    /// Parses `src` with statement- and item-level error recovery, always returning
    /// whatever AST items and statements were recovered alongside any diagnostics.
    pub fn parse_str_recover(file_id: u16, src: &str) -> (File, Vec<Diagnostic>) {
        let tokens = match Lexer::new(file_id, src).tokenize() {
            Ok(tokens) => tokens,
            Err(diags) => return (File { items: Vec::new() }, diags),
        };
        let mut parser = Self {
            tokens,
            pos: 0,
            diagnostics: Vec::new(),
        };
        let file = parser.parse_file();
        (file, parser.diagnostics)
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn peek_at(&self, offset: usize) -> &TokenKind {
        let idx = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[idx].kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        self.peek_kind() == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind, msg: &str) -> Option<Token> {
        if self.check(kind) {
            Some(self.bump())
        } else {
            let span = self.peek().span;
            self.diagnostics.push(Diagnostic::error(
                format!("{msg}, found `{:?}`", self.peek_kind()),
                span,
            ));
            None
        }
    }

    fn expect_ident(&mut self, msg: &str) -> Option<(String, Span)> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(name) => {
                self.bump();
                Some((name, tok.span))
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    format!("{msg}, found `{:?}`", tok.kind),
                    tok.span,
                ));
                None
            }
        }
    }

    fn expect_reg_ident(&mut self, msg: &str) -> Option<(String, Span)> {
        let (mut name, mut span) = self.expect_ident(msg)?;
        if self.check(&TokenKind::Prime) {
            let ptok = self.bump();
            name.push('\'');
            span = Span::new(span.file_id, span.start, ptok.span.end);
        }
        Some((name, span))
    }

    fn parse_file(&mut self) -> File {
        let mut items = Vec::new();
        while !self.check(&TokenKind::Eof) {
            if let Some(item) = self.parse_item() {
                items.push(item);
            } else {
                // Synchronize to next likely item start
                self.bump();
            }
        }
        File { items }
    }

    fn parse_attrs(&mut self) -> Vec<Attr> {
        let mut attrs = Vec::new();
        while self.check(&TokenKind::Hash) {
            let start = self.bump().span;
            if self
                .expect(&TokenKind::LBracket, "expected `[` after `#`")
                .is_none()
            {
                break;
            }
            let name = match self.peek_kind().clone() {
                TokenKind::Ident(s) => {
                    self.bump();
                    s
                }
                TokenKind::Requires => {
                    self.bump();
                    "requires".to_string()
                }
                TokenKind::Space => {
                    self.bump();
                    "space".to_string()
                }
                TokenKind::Stack => {
                    self.bump();
                    "stack".to_string()
                }
                other => {
                    let span = self.peek().span;
                    self.diagnostics.push(Diagnostic::error(
                        format!("expected attribute name, found `{other:?}`"),
                        span,
                    ));
                    break;
                }
            };
            let mut args = Vec::new();
            if name == "export_name" {
                self.diagnostics.push(Diagnostic::error(
                    "use `#[export(\"...\")]` instead of `#[export_name = \"...\"]`",
                    start,
                ));
            }
            if self.eat(&TokenKind::Eq) {
                if name == "export" {
                    self.diagnostics.push(Diagnostic::error(
                        "use `#[export(\"...\")]` instead of `#[export = \"...\"]`",
                        start,
                    ));
                }
                let t = self.bump();
                match t.kind {
                    TokenKind::StrLit(s) | TokenKind::Ident(s) => args.push(s),
                    TokenKind::IntLit { value, suffix } => {
                        let mut s = value.to_string();
                        if let Some(suf) = suffix {
                            s.push_str(&suf);
                        }
                        args.push(s);
                    }
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            format!("expected attribute value after `=`, found `{other:?}`"),
                            t.span,
                        ));
                    }
                }
            } else if self.eat(&TokenKind::LParen) {
                if name == "export" {
                    if self.check(&TokenKind::RParen) {
                        self.diagnostics.push(Diagnostic::error(
                            "`#[export(...)]` expects a non-empty symbol name string; use `#[export]` without parentheses to export under the item's own name",
                            start,
                        ));
                    } else {
                        let tok = self.bump();
                        match tok.kind {
                            TokenKind::StrLit(s) => {
                                if s.is_empty() {
                                    self.diagnostics.push(Diagnostic::error(
                                        "`#[export(\"...\")]` expects a non-empty symbol name string",
                                        tok.span,
                                    ));
                                } else {
                                    args.push(s);
                                }
                            }
                            _ => {
                                self.diagnostics.push(Diagnostic::error(
                                    "`#[export(...)]` expects a string literal symbol name: `#[export(\"name\")]`",
                                    tok.span,
                                ));
                            }
                        }
                        if self.eat(&TokenKind::Comma) {
                            self.diagnostics.push(Diagnostic::error(
                                "`#[export(\"...\")]` accepts at most one symbol name argument",
                                self.peek().span,
                            ));
                            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                                self.bump();
                            }
                        }
                    }
                    self.expect(&TokenKind::RParen, "expected `)` in attribute");
                } else {
                    while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                        let mut arg = String::new();
                        let mut depth = 0usize;
                        while !self.check(&TokenKind::Eof) {
                            if depth == 0
                                && matches!(self.peek_kind(), TokenKind::Comma | TokenKind::RParen)
                            {
                                break;
                            }
                            let t = self.bump();
                            match t.kind {
                                TokenKind::LParen => {
                                    depth += 1;
                                    arg.push('(');
                                }
                                TokenKind::RParen => {
                                    depth -= 1;
                                    arg.push(')');
                                }
                                TokenKind::Ident(s) => arg.push_str(&s),
                                TokenKind::Bank => arg.push_str("bank"),
                                TokenKind::Pipe => arg.push('|'),
                                TokenKind::Target => arg.push_str("target"),
                                TokenKind::StrLit(s) => arg.push_str(&s),
                                TokenKind::ColonColon => arg.push_str("::"),
                                TokenKind::IntLit { value, suffix } => {
                                    arg.push_str(&value.to_string());
                                    if let Some(suf) = suffix {
                                        arg.push_str(&suf);
                                    }
                                }
                                TokenKind::Eq => arg.push('='),
                                TokenKind::Comma => arg.push(','),
                                TokenKind::Percent => arg.push('%'),
                                TokenKind::Plus => arg.push('+'),
                                TokenKind::Minus => arg.push('-'),
                                TokenKind::Prime => arg.push('\''),
                                _ => {}
                            }
                        }
                        if !arg.is_empty() {
                            args.push(arg);
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "expected `)` in attribute");
                }
            }
            let end = self
                .expect(&TokenKind::RBracket, "expected `]` after attribute")
                .map(|t| t.span)
                .unwrap_or(start);
            attrs.push(Attr {
                name,
                args,
                span: Span::new(start.file_id, start.start, end.end),
            });
        }
        attrs
    }

    /// Parses optional `pub` or `pub(crate)` / `pub(mod)` visibility.
    /// Returns `(is_pub_visible, is_linker_exported)`.
    fn eat_visibility(&mut self) -> (bool, bool) {
        if !self.eat(&TokenKind::Pub) {
            return (false, false);
        }
        if self.eat(&TokenKind::LParen) {
            let tok = self.bump();
            match tok.kind {
                TokenKind::Mod => {}
                TokenKind::Ident(ref s) if s == "crate" || s == "mod" => {}
                other => {
                    self.diagnostics.push(Diagnostic::error(
                        format!("expected `crate` or `mod` inside `pub(...)`, found `{other:?}`"),
                        tok.span,
                    ));
                }
            }
            let _ = self.expect(&TokenKind::RParen, "expected `)` after `pub(...)`");
            (true, false)
        } else {
            (true, true)
        }
    }

    fn parse_item(&mut self) -> Option<Item> {
        let attrs = self.parse_attrs();
        let (is_pub, is_exported) = self.eat_visibility();
        let pre_volatile = matches!(self.peek_kind(), TokenKind::Ident(s) if s == "volatile")
            && matches!(self.peek_at(1), TokenKind::Static);
        if pre_volatile {
            self.bump();
        }
        match self.peek_kind() {
            TokenKind::Fn => self
                .parse_fn(attrs, is_pub, is_exported, false)
                .map(Item::Fn),
            TokenKind::Unsafe => {
                self.bump();
                if !self.check(&TokenKind::Fn) {
                    let span = self.peek().span;
                    self.diagnostics.push(Diagnostic::error(
                        format!(
                            "expected `fn` after `unsafe`, found `{:?}`",
                            self.peek_kind()
                        ),
                        span,
                    ));
                    return None;
                }
                self.parse_fn(attrs, is_pub, is_exported, true)
                    .map(Item::Fn)
            }
            TokenKind::Struct => self.parse_struct(attrs, is_pub).map(Item::Struct),
            TokenKind::Enum => self.parse_enum(attrs, is_pub).map(Item::Enum),
            TokenKind::Type => self.parse_type_alias(attrs, is_pub).map(Item::TypeAlias),
            TokenKind::Impl => {
                if is_pub {
                    self.diagnostics.push(Diagnostic::error(
                        "`impl` blocks cannot be marked `pub` (mark individual methods `pub` instead)",
                        self.peek().span,
                    ));
                }
                self.parse_impl(attrs).map(Item::Impl)
            }
            TokenKind::Machine => self.parse_machine(attrs, is_pub).map(Item::Machine),
            TokenKind::Target => self.parse_target().map(Item::Target),
            TokenKind::Static => self
                .parse_static(attrs, is_pub, is_exported, pre_volatile)
                .map(Item::Static),
            TokenKind::Const => self
                .parse_const(attrs, is_pub, is_exported)
                .map(Item::Const),
            TokenKind::Extern => self.parse_extern_asm(attrs).map(Item::ExternAsm),
            TokenKind::Mod => self.parse_mod(attrs, is_pub),
            TokenKind::Use => self.parse_use(attrs, is_pub),
            TokenKind::Ident(s) if s == "include" && matches!(self.peek_at(1), TokenKind::Bang) => {
                self.parse_include()
            }
            _ => {
                let span = self.peek().span;
                self.diagnostics.push(Diagnostic::error(
                    format!("expected top-level item, found `{:?}`", self.peek_kind()),
                    span,
                ));
                None
            }
        }
    }

    fn parse_fn(
        &mut self,
        attrs: Vec<Attr>,
        is_pub: bool,
        is_exported: bool,
        is_unsafe: bool,
    ) -> Option<FnDecl> {
        let start = self.bump().span; // fn
        let (name, _) = self.expect_ident("expected function name")?;
        let generics = self.parse_optional_generic_params()?;
        self.expect(&TokenKind::LParen, "expected `(`")?;
        let mut params = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            if self.check(&TokenKind::Amp)
                && (matches!(self.peek_at(1), TokenKind::SelfLower)
                    || (matches!(self.peek_at(1), TokenKind::Mut)
                        && matches!(self.peek_at(2), TokenKind::SelfLower)))
            {
                let pspan = self.bump().span; // &
                let mutable = self.eat(&TokenKind::Mut);
                self.bump(); // self
                params.push(Param {
                    name: "self".into(),
                    ty: TypeExpr::Ref {
                        mutable,
                        inner: Box::new(TypeExpr::Named("Self".into())),
                    },
                    reg: None,
                    span: pspan,
                });
            } else if params.is_empty()
                && (self.check(&TokenKind::SelfLower)
                    || (self.check(&TokenKind::Mut)
                        && matches!(self.peek_at(1), TokenKind::SelfLower)))
            {
                let pspan = self.peek().span;
                let _ = self.eat(&TokenKind::Mut);
                self.bump(); // self
                params.push(Param {
                    name: "self".into(),
                    ty: TypeExpr::Named("Self".into()),
                    reg: None,
                    span: pspan,
                });
            } else {
                let (pname, pspan) = self.expect_ident("expected parameter name")?;
                self.expect(&TokenKind::Colon, "expected `:` after parameter name")?;
                let ty = self.parse_type()?;
                let reg = if self.eat(&TokenKind::In) {
                    if self.eat(&TokenKind::Stack) {
                        Some("stack".to_string())
                    } else {
                        Some(self.expect_ident("expected register name after `in`")?.0)
                    }
                } else {
                    None
                };
                params.push(Param {
                    name: pname,
                    ty,
                    reg,
                    span: pspan,
                });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen, "expected `)`")?;
        let (ret_ty, ret_reg) = if self.eat(&TokenKind::Arrow) {
            let ty = self.parse_type()?;
            let rreg = if self.eat(&TokenKind::In) {
                Some(
                    self.expect_ident("expected return register name after `in`")?
                        .0,
                )
            } else {
                None
            };
            (Some(ty), rreg)
        } else {
            (None, None)
        };
        let mut clobbers = Vec::new();
        if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "clobbers") {
            self.bump();
            self.expect(&TokenKind::LParen, "expected `(` after `clobbers`")?;
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                let (r, _) = self.expect_reg_ident("expected register name in `clobbers(...)`")?;
                clobbers.push(r);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "expected `)`")?;
        }
        let body = self.parse_block()?;
        let span = Span::new(start.file_id, start.start, body.span.end);
        Some(FnDecl {
            attrs,
            is_pub,
            is_exported,
            is_unsafe,
            name,
            generics,
            params,
            ret_ty,
            ret_reg,
            clobbers,
            body,
            span,
        })
    }

    fn parse_impl(&mut self, attrs: Vec<Attr>) -> Option<ImplDecl> {
        let start = self.bump().span; // impl
        let generics = self.parse_optional_generic_params()?;
        let (first, _) = self.expect_path_seg("expected type name after `impl`")?;
        let mut segs = vec![first];
        while self.eat(&TokenKind::ColonColon) {
            let (seg, _) = self.expect_path_seg("expected type path segment")?;
            segs.push(seg);
        }
        let target = segs.join("::");
        let target_args = if self.eat(&TokenKind::Lt) {
            self.parse_generic_args_after_lt()?
        } else {
            Vec::new()
        };
        self.expect(&TokenKind::LBrace, "expected `{` after `impl` target type")?;
        let mut methods = Vec::new();
        let mut on_blocks = Vec::new();
        let mut consts = Vec::new();
        let mut extern_asms = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let m_attrs = self.parse_attrs();
            if self.check(&TokenKind::On) {
                if !m_attrs.is_empty() {
                    self.diagnostics.push(Diagnostic::error(
                        "attributes are not supported on `on` blocks (place attributes on methods inside `on`)",
                        m_attrs[0].span,
                    ));
                }
                self.parse_on_block_into(&mut on_blocks);
                continue;
            }
            if self.check(&TokenKind::Const) {
                if let Some(c) = self.parse_const(m_attrs, false, false) {
                    consts.push(c);
                }
                continue;
            }
            if self.check(&TokenKind::Extern) {
                if let Some(blk) = self.parse_extern_asm(m_attrs) {
                    extern_asms.push(blk);
                }
                continue;
            }
            let (m_pub, m_exp) = self.eat_visibility();
            let m_unsafe = self.eat(&TokenKind::Unsafe);
            if self.check(&TokenKind::Fn) {
                if let Some(m) = self.parse_fn(m_attrs, m_pub, m_exp, m_unsafe) {
                    methods.push(m);
                } else {
                    return None;
                }
            } else {
                let span = self.peek().span;
                self.diagnostics.push(Diagnostic::error(
                    format!(
                        "expected `fn`, `on`, `const`, or `extern` inside `impl` block, found `{:?}`",
                        self.peek_kind()
                    ),
                    span,
                ));
                self.bump();
            }
        }
        let end = self
            .expect(&TokenKind::RBrace, "expected `}` after `impl` block")?
            .span;
        Some(ImplDecl {
            attrs,
            generics,
            target,
            target_args,
            methods,
            on_blocks,
            consts,
            extern_asms,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_struct(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<StructDecl> {
        let start = self.bump().span; // struct
        let (name, _) = self.expect_ident("expected struct name")?;
        let generics = self.parse_optional_generic_params()?;
        self.expect(&TokenKind::LBrace, "expected `{`")?;
        let mut fields = Vec::new();
        let mut field_aligns = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let fattrs = self.parse_attrs();
            let mut falign: Option<u16> = None;
            for attr in fattrs {
                if attr.name == "align" {
                    match attr.args.first().and_then(|s| s.parse::<u16>().ok()) {
                        Some(n) if n >= 1 && n.is_power_of_two() => falign = Some(n),
                        _ => self.diagnostics.push(Diagnostic::error(
                            "`#[align(N)]` on a struct field requires a power-of-two byte alignment",
                            attr.span,
                        )),
                    }
                } else {
                    self.diagnostics.push(Diagnostic::error(
                        format!("unsupported attribute `#[{}]` on struct field", attr.name),
                        attr.span,
                    ));
                }
            }
            let (fname, fspan) = self.expect_ident("expected field name")?;
            self.expect(&TokenKind::Colon, "expected `:` after field name")?;
            let fty = self.parse_type()?;
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            fields.push((fname, fty, default, fspan));
            field_aligns.push(falign);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(StructDecl {
            attrs,
            is_pub,
            name,
            generics,
            fields,
            field_aligns,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn expect_target_tag(&mut self, msg: &str) -> Option<(String, Span)> {
        match self.peek_kind().clone() {
            TokenKind::Ident(s) => {
                let sp = self.bump().span;
                Some((s, sp))
            }
            TokenKind::IntLit { value, suffix } => {
                let sp = self.bump().span;
                let s = match suffix {
                    Some(suf) => format!("{value}{suf}"),
                    None => value.to_string(),
                };
                Some((s, sp))
            }
            _ => {
                let sp = self.peek().span;
                self.diagnostics.push(Diagnostic::error(msg, sp));
                None
            }
        }
    }

    fn parse_target(&mut self) -> Option<TargetDecl> {
        let start = self.bump().span; // target
        let (name, _) = self.expect_ident("expected target name")?;
        self.expect(&TokenKind::Colon, "expected `:` after target name")?;
        let (arch, _) = self
            .expect_target_tag("expected target architecture (e.g. `z80`, `mcs51`, `mos6502`)")?;
        let variant = if self.eat(&TokenKind::LParen) {
            let (v, _) = self.expect_target_tag(
                "expected CPU variant name inside `(...)` (e.g. `ch559`, `rp2a03`)",
            )?;
            self.expect(&TokenKind::RParen, "expected `)` after CPU variant")?;
            Some(v)
        } else {
            None
        };
        self.expect(&TokenKind::LBrace, "expected `{`")?;

        let mut encoding = None;
        let mut spaces = Vec::new();
        let mut stacks = Vec::new();
        let mut bank_groups = Vec::new();
        let mut interrupt_controllers = Vec::new();
        let mut on_swap_fn = None;
        let mut reserved_regs = Vec::new();
        let mut allow_regs = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            match self.peek_kind() {
                TokenKind::Ident(key) if key == "encoding" => {
                    let span = self.bump().span;
                    let (value, loc) = self.expect_ident("expected utf8 or sjis")?;
                    if encoding.is_some() {
                        self.diagnostics
                            .push(Diagnostic::error("duplicate target encoding", span));
                    }
                    encoding = match value.as_str() {
                        "utf8" => Some(TextEncoding::Utf8),
                        "sjis" => Some(TextEncoding::Sjis),
                        _ => {
                            self.diagnostics
                                .push(Diagnostic::error("expected utf8 or sjis", loc));
                            None
                        }
                    };
                    self.expect(&TokenKind::Semi, "expected semi after encoding")?;
                }
                TokenKind::Space => {
                    let sp = self.bump().span;
                    let (sname, _) = self.expect_ident("expected space name")?;
                    let kind = if self.eat(&TokenKind::Colon) {
                        Some(
                            self.expect_ident("expected space kind (e.g. `xdata`, `sfr`, `bit`)")?
                                .0,
                        )
                    } else {
                        None
                    };
                    self.expect(&TokenKind::At, "expected `@`")?;
                    let (lo, hi) = self.parse_addr_range()?;
                    self.expect(&TokenKind::Semi, "expected `;`")?;
                    spaces.push((sname, kind, lo, hi, sp));
                }
                TokenKind::Stack => {
                    let sp = self.bump().span;
                    let (sname, _) = self.expect_ident("expected stack name")?;
                    self.expect(&TokenKind::At, "expected `@`")?;
                    let (lo, hi) = self.parse_addr_range()?;
                    self.expect(&TokenKind::Semi, "expected `;`")?;
                    stacks.push((sname, lo, hi, sp));
                }
                TokenKind::BankGroup => {
                    if let Some(bg) = self.parse_bank_group() {
                        bank_groups.push(bg);
                    }
                }
                TokenKind::InterruptController => {
                    if let Some(ic) = self.parse_interrupt_controller() {
                        interrupt_controllers.push(ic);
                    }
                }
                TokenKind::Ident(s) if s == "reserved_regs" || s == "allow_regs" => {
                    let is_allow = s == "allow_regs";
                    self.bump();
                    if self.eat(&TokenKind::LParen) {
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            if let TokenKind::Ident(mut reg) = self.bump().kind {
                                if self.eat(&TokenKind::Prime) {
                                    reg.push('\'');
                                }
                                if is_allow {
                                    allow_regs.push(reg);
                                } else {
                                    reserved_regs.push(reg);
                                }
                            }
                            self.eat(&TokenKind::Comma);
                        }
                        self.eat(&TokenKind::RParen);
                    }
                    self.eat(&TokenKind::Semi);
                }
                TokenKind::Ident(s) if s == "on_swap" => {
                    self.bump();
                    if self.eat(&TokenKind::LParen) {
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            self.bump();
                        }
                        self.eat(&TokenKind::RParen);
                    }
                    if self.eat(&TokenKind::FatArrow)
                        && let TokenKind::Ident(fn_name) = self.bump().kind
                    {
                        on_swap_fn = Some(fn_name);
                    }
                    while !self.check(&TokenKind::Semi)
                        && !self.check(&TokenKind::RBrace)
                        && !self.check(&TokenKind::Eof)
                    {
                        self.bump();
                    }
                    self.eat(&TokenKind::Semi);
                }
                other => {
                    let span = self.peek().span;
                    self.diagnostics.push(Diagnostic::error(
                        format!("unexpected token `{other:?}` in `target {name}`"),
                        span,
                    ));
                    self.bump();
                }
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(TargetDecl {
            encoding: encoding.unwrap_or_default(),
            name,
            arch,
            variant,
            spaces,
            stacks,
            bank_groups,
            interrupt_controllers,
            on_swap_fn,
            reserved_regs,
            allow_regs,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_addr_range(&mut self) -> Option<(u32, u32)> {
        let lo = match self.bump() {
            Token {
                kind: TokenKind::IntLit { value, .. },
                ..
            } => value as u32,
            other => {
                self.diagnostics.push(Diagnostic::error(
                    format!("expected start address, found `{:?}`", other.kind),
                    other.span,
                ));
                return None;
            }
        };
        self.expect(&TokenKind::DotDot, "expected `..` in address range")?;
        let hi = match self.bump() {
            Token {
                kind: TokenKind::IntLit { value, .. },
                ..
            } => value as u32,
            other => {
                self.diagnostics.push(Diagnostic::error(
                    format!("expected end address, found `{:?}`", other.kind),
                    other.span,
                ));
                return None;
            }
        };
        Some((lo, hi))
    }

    fn parse_bank_combo(&mut self) -> Option<Vec<String>> {
        let mut names = vec![self.expect_ident("expected bank name")?.0];
        while self.eat(&TokenKind::Plus) {
            names.push(self.expect_ident("expected bank name after `+`")?.0);
        }
        Some(names)
    }

    fn parse_port_writes_block(&mut self) -> Vec<(u8, String)> {
        let mut ops = Vec::new();
        let braced = self.eat(&TokenKind::LBrace);
        while !self.check(&TokenKind::Eof) {
            if braced && self.check(&TokenKind::RBrace) {
                break;
            }
            if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "io_out") {
                self.bump();
                if self.eat(&TokenKind::LParen) {
                    let port = match self.bump().kind {
                        TokenKind::IntLit { value, .. } => value as u8,
                        _ => 0,
                    };
                    self.eat(&TokenKind::Comma);
                    let mut expr_txt = String::new();
                    while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                        match self.bump().kind {
                            TokenKind::Ident(s) => expr_txt.push_str(&s),
                            TokenKind::IntLit { value, .. } => {
                                expr_txt.push_str(&format!("0x{value:02X}"));
                            }
                            TokenKind::Pipe => expr_txt.push_str(" | "),
                            TokenKind::Amp => expr_txt.push_str(" & "),
                            _ => {}
                        }
                    }
                    self.eat(&TokenKind::RParen);
                    self.eat(&TokenKind::Semi);
                    ops.push((port, expr_txt.trim().to_string()));
                }
            } else {
                self.bump();
            }
            if !braced {
                break;
            }
        }
        if braced {
            self.eat(&TokenKind::RBrace);
        }
        ops
    }

    fn parse_bank_group(&mut self) -> Option<BankGroupDecl> {
        let start = self.bump().span; // bank_group
        let (name, _) = self.expect_ident("expected bank_group name")?;
        self.expect(&TokenKind::At, "expected `@`")?;
        let (lo, hi) = self.parse_addr_range()?;
        self.expect(&TokenKind::LBrace, "expected `{`")?;

        let mut banks = Vec::new();
        let mut default_banks = Vec::new();
        let mut switches = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            match self.peek_kind() {
                TokenKind::Bank => {
                    let bsp = self.bump().span;
                    let (bname, _) = self.expect_ident("expected bank name")?;
                    self.expect(&TokenKind::At, "expected `@`")?;
                    let (blo, bhi) = self.parse_addr_range()?;
                    let requires_di = if self.eat(&TokenKind::Requires) {
                        if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "di") {
                            self.bump();
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    self.expect(&TokenKind::Semi, "expected `;`")?;
                    banks.push((bname, blo, bhi, requires_di, bsp));
                }
                TokenKind::Default => {
                    self.bump();
                    default_banks = self.parse_bank_combo()?;
                    self.expect(&TokenKind::Semi, "expected `;`")?;
                }
                TokenKind::Switch => {
                    self.bump();
                    // skip `(to)`
                    if self.eat(&TokenKind::LParen) {
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            self.bump();
                        }
                        self.eat(&TokenKind::RParen);
                    }
                    self.expect(&TokenKind::LBrace, "expected `{` in `switch`")?;
                    while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                        let combo = self.parse_bank_combo()?;
                        self.expect(&TokenKind::FatArrow, "expected `=>` in `switch` arm")?;
                        let ops = self.parse_port_writes_block();
                        switches.push((combo, ops));
                    }
                    self.expect(&TokenKind::RBrace, "expected `}`")?;
                }
                _ => {
                    self.bump();
                }
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(BankGroupDecl {
            name,
            start: lo,
            end: hi,
            banks,
            default_banks,
            switches,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_interrupt_controller(&mut self) -> Option<IntCtrlDecl> {
        let start = self.bump().span; // interrupt_controller
        let (name, _) = self.expect_ident("expected interrupt_controller name")?;
        self.expect(&TokenKind::LBrace, "expected `{`")?;
        let mut disable_asm: Option<String> = None;
        let mut enable_asm: Option<String> = None;
        let mut vector_table: Option<(u32, u32, Span)> = None;
        let mut default_rearm: Vec<(u8, String)> = Vec::new();
        let mut sources = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if let TokenKind::Ident(kw) = self.peek_kind().clone() {
                let sp = self.bump().span;
                match kw.as_str() {
                    "disable" | "enable" => {
                        self.expect(&TokenKind::FatArrow, "expected `=>`")?;
                        let mut tmpl: Option<String> = None;
                        if self.eat(&TokenKind::Asm) {
                            self.eat(&TokenKind::Bang);
                            self.eat(&TokenKind::LParen);
                            if let TokenKind::StrLit(s) = self.bump().kind {
                                tmpl = Some(s);
                            }
                            self.eat(&TokenKind::RParen);
                        }
                        self.eat(&TokenKind::Semi);
                        if kw == "disable" {
                            disable_asm = tmpl;
                        } else {
                            enable_asm = tmpl;
                        }
                    }
                    "vector_table" => {
                        self.expect(&TokenKind::At, "expected `@` after `vector_table`")?;
                        let base_addr = match self.bump().kind {
                            TokenKind::IntLit { value, .. } => value as u32,
                            other => {
                                self.diagnostics.push(Diagnostic::error(
                                    format!("expected integer address after `vector_table @`, found `{other:?}`"),
                                    sp,
                                ));
                                0
                            }
                        };
                        self.expect(
                            &TokenKind::Comma,
                            "expected `, count = <N>` in `vector_table`",
                        )?;
                        let (ckw, csp) = self.expect_ident("expected `count` in `vector_table`")?;
                        if ckw != "count" {
                            self.diagnostics.push(Diagnostic::error(
                                format!("expected `count` in `vector_table`, found `{ckw}`"),
                                csp,
                            ));
                        }
                        self.expect(&TokenKind::Eq, "expected `=` after `count`")?;
                        let count = match self.bump().kind {
                            TokenKind::IntLit { value, .. } => value as u32,
                            other => {
                                self.diagnostics.push(Diagnostic::error(
                                    format!("expected integer entry count after `count =`, found `{other:?}`"),
                                    csp,
                                ));
                                0
                            }
                        };
                        self.eat(&TokenKind::Semi);
                        vector_table = Some((base_addr, count, sp));
                    }
                    "rearm" => {
                        self.expect(&TokenKind::FatArrow, "expected `=>` after `rearm`")?;
                        default_rearm = self.parse_port_writes_block();
                    }
                    "source" => {
                        let (sname, _) = self.expect_ident("expected interrupt source name")?;
                        self.expect(&TokenKind::At, "expected `@`")?;
                        let mode = self
                            .expect_ident("expected interrupt mode (e.g. `im2` or `irq`)")
                            .map(|(m, _)| m)
                            .unwrap_or_else(|| "im2".to_string());
                        self.expect(&TokenKind::LParen, "expected `(`")?;
                        let vec_addr = match self.bump().kind {
                            TokenKind::IntLit { value, .. } => value as u32,
                            _ => 0,
                        };
                        self.expect(&TokenKind::RParen, "expected `)`")?;
                        let mut rearm = Vec::new();
                        if self.eat(&TokenKind::LBrace) {
                            if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "rearm") {
                                self.bump();
                                self.expect(&TokenKind::FatArrow, "expected `=>`")?;
                                rearm = self.parse_port_writes_block();
                            }
                            self.expect(&TokenKind::RBrace, "expected `}`")?;
                        } else {
                            self.eat(&TokenKind::Semi);
                        }
                        sources.push((sname, mode, vec_addr, rearm, sp));
                    }
                    _ => {}
                }
            } else {
                self.bump();
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(IntCtrlDecl {
            name,
            disable_asm,
            enable_asm,
            vector_table,
            default_rearm,
            sources,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_state_path(&mut self) -> Option<(String, Span)> {
        let (mut path, start_span) = self.expect_ident("expected state name")?;
        let mut end = start_span.end;
        while self.eat(&TokenKind::ColonColon) {
            let (seg, sspan) = self.expect_ident("expected child state name after `::`")?;
            path.push_str("::");
            path.push_str(&seg);
            end = sspan.end;
        }
        Some((path, Span::new(start_span.file_id, start_span.start, end)))
    }

    fn parse_state_decl(&mut self, attrs: Vec<Attr>) -> Option<StateDecl> {
        let sstart = self.bump().span; // state
        let (sname, _) = self.expect_ident("expected state name")?;
        let mut fields = Vec::new();
        let mut children = Vec::new();
        let mut initial_child = None;
        let mut statics = Vec::new();
        let mut consts = Vec::new();
        let mut fns = Vec::new();
        let mut extern_asms = Vec::new();
        if self.eat(&TokenKind::LBrace) {
            while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                let child_attrs = self.parse_attrs();
                let pre_volatile = matches!(self.peek_kind(), TokenKind::Ident(s) if s == "volatile")
                    && matches!(self.peek_at(1), TokenKind::Static);
                if pre_volatile {
                    self.bump();
                }
                if self.check(&TokenKind::Static) {
                    if let Some(st) = self.parse_static(child_attrs, false, false, pre_volatile) {
                        statics.push(st);
                    }
                    continue;
                }
                if self.check(&TokenKind::Const) {
                    if let Some(c) = self.parse_const(child_attrs, false, false) {
                        consts.push(c);
                    }
                    continue;
                }
                if self.check(&TokenKind::Extern) {
                    if let Some(blk) = self.parse_extern_asm(child_attrs) {
                        extern_asms.push(blk);
                    }
                    continue;
                }
                if self.check(&TokenKind::State) {
                    if let Some(ch) = self.parse_state_decl(child_attrs) {
                        children.push(ch);
                    }
                    continue;
                }
                if self.check(&TokenKind::Fn)
                    || matches!(self.peek_kind(), TokenKind::Pub | TokenKind::Unsafe)
                {
                    let (fpub, fexp) = self.eat_visibility();
                    let funsafe = self.eat(&TokenKind::Unsafe);
                    if self.check(&TokenKind::Fn) {
                        if let Some(f) = self.parse_fn(child_attrs, fpub, fexp, funsafe) {
                            fns.push(f);
                        }
                        continue;
                    }
                    let span = self.peek().span;
                    self.diagnostics.push(Diagnostic::error(
                        format!(
                            "expected `fn` after visibility/unsafe inside `state`, found `{:?}`",
                            self.peek_kind()
                        ),
                        span,
                    ));
                    self.bump();
                    continue;
                }
                if matches!(self.peek_kind(), TokenKind::Ident(id) if id == "initial") {
                    self.bump();
                    let (iname, _) = self.parse_state_path()?;
                    self.expect(&TokenKind::Semi, "expected `;` after initial state")?;
                    initial_child = Some(iname);
                    continue;
                }
                let (fname, fspan) = self.expect_ident("expected state field name")?;
                self.expect(&TokenKind::Colon, "expected `:`")?;
                let fty = self.parse_type()?;
                fields.push((fname, fty, fspan));
                self.eat(&TokenKind::Comma);
            }
            self.expect(&TokenKind::RBrace, "expected `}`")?;
            self.eat(&TokenKind::Semi);
        } else {
            self.expect(&TokenKind::Semi, "expected `;` or `{` after state name")?;
        }
        let end = self.tokens[self.pos.saturating_sub(1)].span.end;
        Some(StateDecl {
            attrs,
            name: sname,
            fields,
            children,
            initial_child,
            statics,
            consts,
            fns,
            extern_asms,
            span: Span::new(sstart.file_id, sstart.start, end),
        })
    }

    fn parse_on_block_into(&mut self, on_blocks: &mut Vec<OnStateBlock>) -> Option<()> {
        let on_start = self.bump().span; // on
        let mut state_names = Vec::new();
        let (first_name, _) = self.parse_state_path()?;
        state_names.push(first_name);
        while self.eat(&TokenKind::Pipe) {
            let (next_name, _) = self.parse_state_path()?;
            state_names.push(next_name);
        }
        self.expect(&TokenKind::LBrace, "expected `{`")?;
        let mut smethods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let mattrs = self.parse_attrs();
            let (mpub, mexp) = self.eat_visibility();
            let munsafe = self.eat(&TokenKind::Unsafe);
            if let Some(m) = self.parse_fn(mattrs, mpub, mexp, munsafe) {
                smethods.push(m);
            } else {
                self.bump();
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        let span = Span::new(on_start.file_id, on_start.start, end.end);
        for sname in state_names {
            on_blocks.push(OnStateBlock {
                state_name: sname,
                methods: smethods.clone(),
                span,
            });
        }
        Some(())
    }

    fn parse_machine(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<MachineDecl> {
        let start = self.bump().span; // machine
        let (name, _) = self.expect_ident("expected machine name")?;
        self.expect(&TokenKind::LBrace, "expected `{` after machine name")?;

        let mut shared_fields = Vec::new();
        let mut states = Vec::new();
        let mut initial_state = None;
        let mut transitions = Vec::new();
        let mut methods = Vec::new();
        let mut on_blocks = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let item_attrs = self.parse_attrs();
            match self.peek_kind() {
                TokenKind::State => {
                    if let Some(st) = self.parse_state_decl(item_attrs) {
                        states.push(st);
                    }
                }
                TokenKind::Transitions => {
                    self.bump();
                    self.expect(&TokenKind::LBrace, "expected `{` after `transitions`")?;
                    while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                        let (from, tspan) = self.parse_state_path()?;
                        self.expect(&TokenKind::Arrow, "expected `->` in transition rule")?;
                        let mut targets = Vec::new();
                        let (first_to, _) = self.parse_state_path()?;
                        targets.push(first_to);
                        while self.eat(&TokenKind::Pipe) {
                            let (next_to, _) = self.parse_state_path()?;
                            targets.push(next_to);
                        }
                        self.expect(&TokenKind::Semi, "expected `;` after transition rule")?;
                        transitions.push((from, targets, tspan));
                    }
                    self.expect(&TokenKind::RBrace, "expected `}`")?;
                }
                TokenKind::On => {
                    if !item_attrs.is_empty() {
                        self.diagnostics.push(Diagnostic::error(
                            "attributes are not supported on `on` blocks (place attributes on methods inside `on`)",
                            item_attrs[0].span,
                        ));
                    }
                    self.parse_on_block_into(&mut on_blocks);
                }
                TokenKind::Fn | TokenKind::Pub | TokenKind::Unsafe => {
                    let (mpub, mexp) = self.eat_visibility();
                    let munsafe = self.eat(&TokenKind::Unsafe);
                    if let Some(m) = self.parse_fn(item_attrs, mpub, mexp, munsafe) {
                        methods.push(m);
                    }
                }
                TokenKind::Ident(id) if id == "initial" => {
                    self.bump();
                    let (iname, _) = self.parse_state_path()?;
                    self.expect(&TokenKind::Semi, "expected `;` after initial state")?;
                    initial_state = Some(iname);
                }
                TokenKind::Ident(_) => {
                    let (fname, fspan) = self.expect_ident("expected shared field name")?;
                    self.expect(&TokenKind::Colon, "expected `:`")?;
                    let fty = self.parse_type()?;
                    self.eat(&TokenKind::Comma);
                    shared_fields.push((fname, fty, fspan));
                }
                other => {
                    let span = self.peek().span;
                    self.diagnostics.push(Diagnostic::error(
                        format!("unexpected token `{other:?}` in `machine {name}`"),
                        span,
                    ));
                    self.bump();
                }
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(MachineDecl {
            attrs,
            is_pub,
            name,
            shared_fields,
            states,
            initial_state,
            transitions,
            methods,
            on_blocks,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_enum(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<EnumDecl> {
        let start = self.bump().span; // enum
        let (name, _) = self.expect_ident("expected enum name")?;
        let repr = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::LBrace, "expected `{`")?;
        let mut variants = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (vname, vspan) = self.expect_ident("expected variant name")?;
            let val = if self.eat(&TokenKind::Eq) {
                match self.bump().kind {
                    TokenKind::IntLit { value, .. } => Some(value),
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            format!("expected integer discriminant, found `{other:?}`"),
                            vspan,
                        ));
                        None
                    }
                }
            } else {
                None
            };
            variants.push((vname, val, vspan));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(EnumDecl {
            attrs,
            is_pub,
            name,
            repr,
            variants,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn eat_volatile(&mut self) -> bool {
        if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "volatile") {
            self.bump();
            true
        } else {
            false
        }
    }

    fn parse_static(
        &mut self,
        attrs: Vec<Attr>,
        is_pub: bool,
        is_exported: bool,
        pre_volatile: bool,
    ) -> Option<StaticDecl> {
        let start = self.bump().span; // static
        let post_vol_span = self.peek().span;
        let post_volatile = self.eat_volatile();
        if post_volatile {
            self.diagnostics.push(Diagnostic::error(
                "use `volatile static mut` instead of `static volatile mut`",
                post_vol_span,
            ));
        }
        let is_volatile = pre_volatile || post_volatile;
        let is_mut = self.eat(&TokenKind::Mut);
        let (name, _) = self.expect_ident("expected static variable name")?;
        self.expect(&TokenKind::Colon, "expected `:`")?;
        let ty = self.parse_type()?;
        let fixed_addr = if self.eat(&TokenKind::At) {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        let init = if self.eat(&TokenKind::Eq) {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        let end = self.expect(&TokenKind::Semi, "expected `;`")?.span;
        Some(StaticDecl {
            attrs,
            is_pub,
            is_exported,
            is_volatile,
            is_mut,
            name,
            ty,
            fixed_addr,
            init,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_const(
        &mut self,
        attrs: Vec<Attr>,
        is_pub: bool,
        is_exported: bool,
    ) -> Option<ConstDecl> {
        let start = self.bump().span; // const
        let (name, _) = self.expect_ident("expected const name")?;
        self.expect(&TokenKind::Colon, "expected `:`")?;
        let ty = self.parse_type()?;
        self.expect(&TokenKind::Eq, "expected `=`")?;
        let value = self.parse_expr(0)?;
        let end = self.expect(&TokenKind::Semi, "expected `;`")?.span;
        Some(ConstDecl {
            attrs,
            is_pub,
            is_exported,
            name,
            ty,
            value,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_extern_asm(&mut self, attrs: Vec<Attr>) -> Option<ExternAsmBlock> {
        let start = self.bump().span; // extern
        let is_plain_extern = self.check(&TokenKind::LBrace);
        if !is_plain_extern {
            match self.bump().kind {
                TokenKind::StrLit(ref s) if s == "asm" => {}
                other => {
                    self.diagnostics.push(Diagnostic::error(
                        format!("expected `\"asm\"` or `{{` after `extern`, found `{other:?}`"),
                        start,
                    ));
                    return None;
                }
            }
        }
        self.expect(&TokenKind::LBrace, "expected `{` after `extern`")?;
        let mut fns = Vec::new();
        let mut statics = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let item_attrs = self.parse_attrs();
            let ext_pre_vol = matches!(self.peek_kind(), TokenKind::Ident(s) if s == "volatile")
                && self
                    .tokens
                    .get(self.pos + 1)
                    .is_some_and(|t| t.kind == TokenKind::Static);
            if ext_pre_vol {
                self.bump();
            }
            if self.check(&TokenKind::Static) {
                let mut space = None;
                for attr in &item_attrs {
                    if attr.name == "space" && attr.args.len() == 1 {
                        space = Some(attr.args[0].clone());
                    } else {
                        self.diagnostics.push(Diagnostic::error(
                            "only `#[space(Name)]` is supported on `static` inside `extern`",
                            attr.span,
                        ));
                    }
                }
                let sstart = self.bump().span;
                let ext_post_vol_span = self.peek().span;
                let ext_post_vol = self.eat_volatile();
                if ext_post_vol {
                    self.diagnostics.push(Diagnostic::error(
                        "use `volatile static mut` instead of `static volatile mut`",
                        ext_post_vol_span,
                    ));
                }
                let is_volatile = ext_pre_vol || ext_post_vol;
                let is_mut = self.eat(&TokenKind::Mut);
                let (name, _) = self.expect_ident("expected extern static name")?;
                self.expect(&TokenKind::Colon, "expected `:`")?;
                let ty = self.parse_type()?;
                let send = self
                    .expect(&TokenKind::Semi, "expected `;` after extern static")?
                    .span;
                statics.push(ExternStaticDecl {
                    name,
                    is_volatile,
                    is_mut,
                    in_rom: false,
                    space,
                    ty,
                    span: Span::new(sstart.file_id, sstart.start, send.end),
                });
                continue;
            }
            if self.check(&TokenKind::Const) {
                let mut space = None;
                for attr in &item_attrs {
                    if attr.name == "space" && attr.args.len() == 1 {
                        space = Some(attr.args[0].clone());
                    } else {
                        self.diagnostics.push(Diagnostic::error(
                            "only `#[space(Name)]` is supported on `const` inside `extern`",
                            attr.span,
                        ));
                    }
                }
                let cstart = self.bump().span;
                let (name, _) = self.expect_ident("expected extern const name")?;
                self.expect(&TokenKind::Colon, "expected `:`")?;
                let ty = self.parse_type()?;
                let cend = self
                    .expect(&TokenKind::Semi, "expected `;` after extern const")?
                    .span;
                statics.push(ExternStaticDecl {
                    name,
                    is_volatile: false,
                    is_mut: false,
                    in_rom: true,
                    space,
                    ty,
                    span: Span::new(cstart.file_id, cstart.start, cend.end),
                });
                continue;
            }
            if is_plain_extern && self.check(&TokenKind::Fn) {
                let fspan = self.peek().span;
                self.diagnostics.push(Diagnostic::error(
                    "`fn` declarations require `extern \"asm\" { ... }`; plain `extern { ... }` is only for `static` and `const` declarations",
                    fspan,
                ));
                return None;
            }
            let fstart = self
                .expect(
                    &TokenKind::Fn,
                    "expected `fn`, `static`, or `const` in `extern \"asm\"`",
                )?
                .span;
            let (name, _) = self.expect_ident("expected extern function name")?;
            self.expect(&TokenKind::LParen, "expected `(`")?;
            let mut params = Vec::new();
            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                let (pname, pspan) = self.expect_ident("expected parameter name")?;
                self.expect(&TokenKind::Colon, "expected `:`")?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::In, "expected `in <REG>` for extern parameter")?;
                let reg = if self.eat(&TokenKind::Stack) {
                    "stack".to_string()
                } else {
                    self.expect_ident("expected register name")?.0
                };
                params.push(ExternParam {
                    name: pname,
                    ty,
                    reg,
                    span: pspan,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "expected `)`")?;
            let ret = if self.eat(&TokenKind::Arrow) {
                let rty = self.parse_type()?;
                self.expect(&TokenKind::In, "expected `in <REG>` for extern return type")?;
                let (reg, _) = self.expect_ident("expected return register name")?;
                Some((rty, reg))
            } else {
                None
            };
            let mut requires_banks = Vec::new();
            let mut requires_di = false;
            let mut has_clobbers = false;
            let mut clobbers = Vec::new();
            let mut fixed_addr = None;
            loop {
                if self.eat(&TokenKind::Requires) {
                    loop {
                        if self.eat(&TokenKind::Bank) {
                            self.expect(&TokenKind::LParen, "expected `(` after `bank`")?;
                            let (bname, _) = self.expect_ident("expected bank name")?;
                            requires_banks.push(bname);
                            self.expect(&TokenKind::RParen, "expected `)`")?;
                        } else if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "di") {
                            self.bump();
                            requires_di = true;
                        } else {
                            break;
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                } else if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "clobbers") {
                    has_clobbers = true;
                    self.bump();
                    self.expect(&TokenKind::LParen, "expected `(` after `clobbers`")?;
                    while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                        let (reg, _) =
                            self.expect_reg_ident("expected register name in `clobbers`")?;
                        clobbers.push(reg);
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    self.expect(&TokenKind::RParen, "expected `)`")?;
                } else if self.eat(&TokenKind::At) {
                    fixed_addr = Some(self.parse_expr(0)?);
                } else {
                    break;
                }
            }
            let clobbers = if has_clobbers { Some(clobbers) } else { None };
            let fend = self
                .expect(&TokenKind::Semi, "expected `;` after extern fn")?
                .span;
            fns.push(ExternFnDecl {
                attrs: item_attrs,
                name,
                params,
                ret,
                requires_banks,
                requires_di,
                clobbers,
                fixed_addr,
                span: Span::new(fstart.file_id, fstart.start, fend.end),
            });
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(ExternAsmBlock {
            attrs,
            fns,
            statics,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_include(&mut self) -> Option<Item> {
        let start = self.bump().span; // include
        self.expect(&TokenKind::Bang, "expected `!` after `include`")?;
        self.expect(&TokenKind::LParen, "expected `(` after `include!`")?;
        let tok = self.bump();
        let path = match tok.kind {
            TokenKind::StrLit(s) => s,
            other => {
                self.diagnostics.push(Diagnostic::error(
                    format!("expected string literal path in `include!`, found `{other:?}`"),
                    tok.span,
                ));
                return None;
            }
        };
        self.expect(&TokenKind::RParen, "expected `)` after include path")?;
        let end = self
            .expect(&TokenKind::Semi, "expected `;` after `include!(...)`")?
            .span;
        Some(Item::Include {
            path,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn expect_path_seg(&mut self, msg: &str) -> Option<(String, Span)> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(name) => {
                self.bump();
                Some((name, tok.span))
            }
            TokenKind::SelfLower => {
                self.bump();
                Some(("self".to_string(), tok.span))
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    format!("{msg}, found `{:?}`", tok.kind),
                    tok.span,
                ));
                None
            }
        }
    }

    fn parse_mod(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<Item> {
        let start = self.bump().span; // mod
        let (name, _) = self.expect_ident("expected module name")?;
        if let Some(semi) = self.check(&TokenKind::Semi).then(|| self.bump().span) {
            return Some(Item::Mod {
                attrs,
                is_pub,
                name,
                items: None,
                span: Span::new(start.file_id, start.start, semi.end),
            });
        }
        self.expect(&TokenKind::LBrace, "expected `;` or `{` after module name")?;
        let mut items = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if let Some(item) = self.parse_item() {
                items.push(item);
            } else {
                self.bump();
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(Item::Mod {
            attrs,
            is_pub,
            name,
            items: Some(items),
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_use(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<Item> {
        let start = self.bump().span; // use
        let tree = self.parse_use_tree()?;
        let end = self
            .expect(&TokenKind::Semi, "expected `;` after `use`")?
            .span;
        Some(Item::Use(UseDecl {
            attrs,
            is_pub,
            tree,
            span: Span::new(start.file_id, start.start, end.end),
        }))
    }

    fn parse_use_tree(&mut self) -> Option<UseTree> {
        if self.eat(&TokenKind::Star) {
            return Some(UseTree::Glob);
        }
        if self.eat(&TokenKind::LBrace) {
            let mut items = Vec::new();
            while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                items.push(self.parse_use_tree()?);
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace, "expected `}` in `use` group")?;
            return Some(UseTree::Group(items));
        }
        let (seg, _) = self.expect_path_seg("expected path segment in `use`")?;
        if self.eat(&TokenKind::ColonColon) {
            let rest = self.parse_use_tree()?;
            Some(UseTree::Path {
                seg,
                rest: Box::new(rest),
            })
        } else {
            let alias = if self.eat(&TokenKind::As) {
                Some(self.expect_ident("expected alias after `as`")?.0)
            } else {
                None
            };
            Some(UseTree::Name { name: seg, alias })
        }
    }

    fn parse_array_len(&mut self) -> Option<u32> {
        match self.bump() {
            Token {
                kind: TokenKind::IntLit { value, .. },
                ..
            } => Some(value as u32),
            other => {
                self.diagnostics.push(Diagnostic::error(
                    format!("expected array length integer, found `{:?}`", other.kind),
                    other.span,
                ));
                None
            }
        }
    }

    fn parse_type_alias(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<TypeAliasDecl> {
        let start = self.expect(&TokenKind::Type, "expected `type`")?.span;
        let (name, _) = self.expect_ident("expected type alias name")?;
        let generics = self.parse_optional_generic_params()?;
        self.expect(&TokenKind::Eq, "expected `=` after type alias name")?;
        let ty = self.parse_type()?;
        let semi = self.expect(&TokenKind::Semi, "expected `;` after type alias")?;
        Some(TypeAliasDecl {
            attrs,
            is_pub,
            name,
            generics,
            ty,
            span: Span::new(start.file_id, start.start, semi.span.end),
        })
    }

    fn parse_range_bound(&mut self, msg: &str) -> Option<RangeBound> {
        let neg = self.eat(&TokenKind::Minus);
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit { value, .. } => {
                self.bump();
                let v = if neg {
                    (value as i64).checked_neg().or_else(|| {
                        if value == (i64::MIN as u64) {
                            Some(i64::MIN)
                        } else {
                            self.diagnostics
                                .push(Diagnostic::error("range bound out of i64 range", tok.span));
                            None
                        }
                    })?
                } else if value <= i64::MAX as u64 {
                    value as i64
                } else {
                    self.diagnostics
                        .push(Diagnostic::error("range bound out of i64 range", tok.span));
                    return None;
                };
                Some(RangeBound::Int(v))
            }
            TokenKind::FixedLit { text, .. } => {
                self.bump();
                Some(RangeBound::Fixed { neg, text })
            }
            TokenKind::Ident(name) => {
                self.bump();
                Some(RangeBound::Const { neg, name })
            }
            _ => {
                self.diagnostics.push(Diagnostic::error(
                    format!("{msg}, found `{:?}`", tok.kind),
                    tok.span,
                ));
                None
            }
        }
    }

    fn parse_type(&mut self) -> Option<TypeExpr> {
        let base = self.parse_base_type()?;
        // Parse optional range annotation: `T in a..=b` or `T in a..b`
        // (Only when `in` is followed by a literal, `-`, or `Ident ..`/`Ident ..=`, so
        // `extern "asm"` register bindings like `u8 in A` are untouched.)
        let is_range_annot = self.check(&TokenKind::In)
            && (matches!(
                self.peek_at(1),
                TokenKind::IntLit { .. } | TokenKind::FixedLit { .. } | TokenKind::Minus
            ) || (matches!(self.peek_at(1), TokenKind::Ident(_))
                && matches!(self.peek_at(2), TokenKind::DotDotEq | TokenKind::DotDot)));
        if is_range_annot {
            self.bump(); // `in`
            let min = self.parse_range_bound("expected range lower bound")?;
            let inclusive = if self.eat(&TokenKind::DotDotEq) {
                true
            } else if self.eat(&TokenKind::DotDot) {
                false
            } else {
                let span = self.peek().span;
                self.diagnostics.push(Diagnostic::error(
                    "expected `..=` or `..` in range type annotation",
                    span,
                ));
                return None;
            };
            let max = self.parse_range_bound("expected range upper bound")?;
            return Some(TypeExpr::Ranged {
                base: Box::new(base),
                min,
                max,
                inclusive,
            });
        }
        Some(base)
    }

    fn parse_base_type(&mut self) -> Option<TypeExpr> {
        match self.peek_kind().clone() {
            TokenKind::LParen => {
                self.bump();
                self.expect(&TokenKind::RParen, "expected `)` for unit type")?;
                Some(TypeExpr::Unit)
            }
            TokenKind::Bang => {
                self.bump();
                Some(TypeExpr::Never)
            }
            TokenKind::Bool => {
                self.bump();
                Some(TypeExpr::Named("bool".into()))
            }
            TokenKind::Amp => {
                self.bump();
                if self.eat(&TokenKind::Const) {
                    self.expect(&TokenKind::LBracket, "expected `[` after `&const`")?;
                    let inner = self.parse_type()?;
                    if self.eat(&TokenKind::Semi) {
                        let len = self.parse_array_len()?;
                        self.expect(&TokenKind::RBracket, "expected `]`")?;
                        return Some(TypeExpr::Ref {
                            mutable: false,
                            inner: Box::new(TypeExpr::Array {
                                elem: Box::new(inner),
                                len,
                            }),
                        });
                    }
                    self.expect(&TokenKind::RBracket, "expected `]`")?;
                    return Some(TypeExpr::ConstSlice(Box::new(inner)));
                }
                let mutable = self.eat(&TokenKind::Mut);
                if self.eat_volatile() {
                    let inner = self.parse_type()?;
                    return Some(TypeExpr::VolatileRef {
                        mutable,
                        inner: Box::new(inner),
                    });
                }
                if self.eat(&TokenKind::LBracket) {
                    let inner = self.parse_type()?;
                    if self.eat(&TokenKind::Semi) {
                        let len = self.parse_array_len()?;
                        self.expect(&TokenKind::RBracket, "expected `]`")?;
                        Some(TypeExpr::Ref {
                            mutable,
                            inner: Box::new(TypeExpr::Array {
                                elem: Box::new(inner),
                                len,
                            }),
                        })
                    } else {
                        self.expect(&TokenKind::RBracket, "expected `]`")?;
                        Some(TypeExpr::Slice {
                            mutable,
                            inner: Box::new(inner),
                        })
                    }
                } else {
                    let inner = self.parse_type()?;
                    Some(TypeExpr::Ref {
                        mutable,
                        inner: Box::new(inner),
                    })
                }
            }
            TokenKind::Extern => {
                let start = self.bump().span; // extern
                match self.bump().kind {
                    TokenKind::StrLit(ref s) if s == "asm" => {}
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            format!("expected `\"asm\"` after `extern` in function pointer type, found `{other:?}`"),
                            start,
                        ));
                        return None;
                    }
                }
                self.expect(&TokenKind::Fn, "expected `fn` after `extern \"asm\"`")?;
                self.expect(&TokenKind::LParen, "expected `(` in function pointer type")?;
                let mut params = Vec::new();
                while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                    if matches!(self.peek_kind(), TokenKind::Ident(_))
                        && matches!(self.peek_at(1), TokenKind::Colon)
                    {
                        self.bump(); // param name
                        self.bump(); // :
                    }
                    let ty = self.parse_type()?;
                    self.expect(
                        &TokenKind::In,
                        "expected `in <REG>` for extern fn ptr parameter",
                    )?;
                    let reg = if self.eat(&TokenKind::Stack) {
                        "stack".to_string()
                    } else {
                        self.expect_ident("expected register name")?.0
                    };
                    params.push((ty, reg));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "expected `)` in function pointer type")?;
                let ret = if self.eat(&TokenKind::Arrow) {
                    let rty = self.parse_type()?;
                    self.expect(
                        &TokenKind::In,
                        "expected `in <REG>` for extern fn ptr return",
                    )?;
                    let (rreg, _) = self.expect_ident("expected return register")?;
                    Some((Box::new(rty), rreg))
                } else {
                    None
                };
                let mut requires_di = false;
                let mut requires_banks = Vec::new();
                let mut clobbers = Vec::new();
                let mut has_clobbers = false;
                loop {
                    if self.eat(&TokenKind::Requires) {
                        loop {
                            if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "di") {
                                self.bump();
                                requires_di = true;
                            } else if self.eat(&TokenKind::Bank) {
                                self.expect(&TokenKind::LParen, "expected `(` after `bank`")?;
                                let (bname, _) = self.expect_ident("expected bank name")?;
                                self.expect(&TokenKind::RParen, "expected `)`")?;
                                requires_banks.push(bname);
                            } else {
                                break;
                            }
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                    } else if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "clobbers") {
                        self.bump();
                        has_clobbers = true;
                        self.expect(&TokenKind::LParen, "expected `(` after `clobbers`")?;
                        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                            let (r, _) =
                                self.expect_reg_ident("expected register name in clobbers")?;
                            clobbers.push(r);
                            if !self.eat(&TokenKind::Comma) {
                                break;
                            }
                        }
                        self.expect(&TokenKind::RParen, "expected `)`")?;
                    } else {
                        break;
                    }
                }
                Some(TypeExpr::FnPtr {
                    is_extern_asm: true,
                    params,
                    ret,
                    requires_di,
                    requires_banks,
                    clobbers: has_clobbers.then_some(clobbers),
                })
            }
            TokenKind::Fn => {
                self.bump(); // fn
                self.expect(&TokenKind::LParen, "expected `(` in function pointer type")?;
                let mut params = Vec::new();
                while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                    if matches!(self.peek_kind(), TokenKind::Ident(_))
                        && matches!(self.peek_at(1), TokenKind::Colon)
                    {
                        self.bump(); // optional param name
                        self.bump(); // :
                    }
                    let ty = self.parse_type()?;
                    if self.check(&TokenKind::In) {
                        let sp = self.peek().span;
                        self.diagnostics.push(Diagnostic::error(
                            "register bindings (`in <REG>`) are only allowed on `extern \"asm\" fn(...)` pointers; omit `in` for target-independent `fn(...)` pointers",
                            sp,
                        ));
                        return None;
                    }
                    params.push((ty, String::new()));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RParen, "expected `)` in function pointer type")?;
                let ret = if self.eat(&TokenKind::Arrow) {
                    let rty = self.parse_type()?;
                    if self.check(&TokenKind::In) {
                        let sp = self.peek().span;
                        self.diagnostics.push(Diagnostic::error(
                            "register bindings (`in <REG>`) are only allowed on `extern \"asm\" fn(...)` pointers; omit `in` for target-independent `fn(...)` pointers",
                            sp,
                        ));
                        return None;
                    }
                    Some((Box::new(rty), String::new()))
                } else {
                    None
                };
                let mut requires_di = false;
                let mut requires_banks = Vec::new();
                while self.eat(&TokenKind::Requires) {
                    loop {
                        if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "di") {
                            self.bump();
                            requires_di = true;
                        } else if self.eat(&TokenKind::Bank) {
                            self.expect(&TokenKind::LParen, "expected `(` after `bank`")?;
                            let (bname, _) = self.expect_ident("expected bank name")?;
                            self.expect(&TokenKind::RParen, "expected `)`")?;
                            requires_banks.push(bname);
                        } else {
                            break;
                        }
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                }
                Some(TypeExpr::FnPtr {
                    is_extern_asm: false,
                    params,
                    ret,
                    requires_di,
                    requires_banks,
                    clobbers: None,
                })
            }
            TokenKind::LBracket => {
                self.bump();
                let elem = self.parse_type()?;
                self.expect(&TokenKind::Semi, "expected `;` in array type")?;
                let len_expr = self.parse_const_ast_expr(0)?;
                self.expect(&TokenKind::RBracket, "expected `]`")?;
                match len_expr {
                    ConstAstExpr::Int(n) if n >= 0 => Some(TypeExpr::Array {
                        elem: Box::new(elem),
                        len: n as u32,
                    }),
                    other => Some(TypeExpr::ArrayConst {
                        elem: Box::new(elem),
                        len: other,
                    }),
                }
            }
            TokenKind::Ident(name) => {
                self.bump();
                if name == "_" {
                    return Some(TypeExpr::Infer);
                }
                if name == "bcd" && self.eat(&TokenKind::Lt) {
                    let token = self.bump();
                    let TokenKind::IntLit { value, .. } = token.kind else {
                        self.diagnostics.push(Diagnostic::error(
                            "expected decimal digit count in bcd<N>",
                            token.span,
                        ));
                        return None;
                    };
                    if !(1..=16).contains(&value) {
                        self.diagnostics.push(Diagnostic::error(
                            "bcd<N> requires 1..=16 decimal digits",
                            token.span,
                        ));
                        return None;
                    }
                    if self.check(&TokenKind::GtEq) {
                        self.tokens[self.pos].kind = TokenKind::Eq;
                        self.tokens[self.pos].span.start += 1;
                    } else {
                        self.expect(&TokenKind::Gt, "expected `>`")?;
                    }
                    Some(TypeExpr::Bcd {
                        digits: value as u8,
                    })
                } else if name == "fixed" && self.eat(&TokenKind::Lt) {
                    let base = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "expected `,` in `fixed<Base, Frac>`")?;
                    let frac_bits = match self.bump() {
                        Token {
                            kind: TokenKind::IntLit { value, .. },
                            ..
                        } => value as u8,
                        other => {
                            self.diagnostics.push(Diagnostic::error(
                                format!("expected fractional bit count, found `{:?}`", other.kind),
                                other.span,
                            ));
                            return None;
                        }
                    };
                    self.expect(&TokenKind::Gt, "expected `>`")?;
                    Some(TypeExpr::Fixed {
                        base: Box::new(base),
                        frac_bits,
                    })
                } else if name == "Pool" && self.eat(&TokenKind::Lt) {
                    let elem = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "expected `,` in `Pool<T, N>`")?;
                    let capacity = match self.bump() {
                        Token {
                            kind: TokenKind::IntLit { value, .. },
                            ..
                        } => value as u16,
                        other => {
                            self.diagnostics.push(Diagnostic::error(
                                format!("expected Pool capacity integer, found `{:?}`", other.kind),
                                other.span,
                            ));
                            return None;
                        }
                    };
                    self.expect(&TokenKind::Gt, "expected `>`")?;
                    Some(TypeExpr::Pool {
                        elem: Box::new(elem),
                        capacity,
                    })
                } else if name == "Queue" && self.eat(&TokenKind::Lt) {
                    let elem = self.parse_type()?;
                    self.expect(&TokenKind::Comma, "expected `,` in `Queue<T, N>`")?;
                    let capacity = match self.bump() {
                        Token {
                            kind: TokenKind::IntLit { value, .. },
                            ..
                        } => u16::try_from(value).unwrap_or(u16::MAX),
                        other => {
                            self.diagnostics.push(Diagnostic::error(
                                format!(
                                    "expected Queue capacity integer, found `{:?}`",
                                    other.kind
                                ),
                                other.span,
                            ));
                            return None;
                        }
                    };
                    self.expect(&TokenKind::Gt, "expected `>`")?;
                    Some(TypeExpr::Queue {
                        elem: Box::new(elem),
                        capacity,
                    })
                } else if name == "Handle" && self.eat(&TokenKind::Lt) {
                    let elem = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "expected `>`")?;
                    Some(TypeExpr::Handle(Box::new(elem)))
                } else if self.check(&TokenKind::ColonColon) {
                    let mut segs = vec![name];
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, _) = self.expect_path_seg("expected type path segment")?;
                        segs.push(seg);
                    }
                    let full = segs.join("::");
                    if self.eat(&TokenKind::Lt) {
                        let args = self.parse_generic_args_after_lt()?;
                        Some(TypeExpr::Generic { name: full, args })
                    } else {
                        Some(TypeExpr::Named(full))
                    }
                } else if self.eat(&TokenKind::Lt) {
                    let args = self.parse_generic_args_after_lt()?;
                    Some(TypeExpr::Generic { name, args })
                } else {
                    Some(TypeExpr::Named(name))
                }
            }
            TokenKind::SelfUpper => {
                self.bump();
                Some(TypeExpr::Named("Self".into()))
            }
            TokenKind::SelfLower => {
                let tok = self.bump();
                if self.check(&TokenKind::ColonColon) {
                    let mut segs = vec!["self".to_string()];
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, _) = self.expect_path_seg("expected type path segment")?;
                        segs.push(seg);
                    }
                    Some(TypeExpr::Named(segs.join("::")))
                } else {
                    self.diagnostics.push(Diagnostic::error(
                        "expected type, found `self` (did you mean `Self`?)",
                        tok.span,
                    ));
                    None
                }
            }
            other => {
                let span = self.peek().span;
                self.diagnostics.push(Diagnostic::error(
                    format!("expected type, found `{other:?}`"),
                    span,
                ));
                None
            }
        }
    }
}
