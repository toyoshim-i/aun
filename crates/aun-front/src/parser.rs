//! Recursive-descent + Pratt parser for Aun.

use crate::ast::*;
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
        let tokens = Lexer::new(file_id, src).tokenize()?;
        let mut parser = Self {
            tokens,
            pos: 0,
            diagnostics: Vec::new(),
        };
        let file = parser.parse_file();
        if parser.diagnostics.is_empty() {
            Ok(file)
        } else {
            Err(parser.diagnostics)
        }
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
            if self.expect(&TokenKind::LBracket, "expected `[` after `#`").is_none() {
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
            if self.eat(&TokenKind::Eq) {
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
                while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                    let mut arg = String::new();
                    let mut depth = 0usize;
                    while !self.check(&TokenKind::Eof) {
                        if depth == 0 && matches!(self.peek_kind(), TokenKind::Comma | TokenKind::RParen) {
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
                            TokenKind::StrLit(s) => arg.push_str(&s),
                            TokenKind::Di => arg.push_str("di"),
                            TokenKind::ColonColon => arg.push_str("::"),
                            TokenKind::IntLit { value, suffix } => {
                                arg.push_str(&value.to_string());
                                if let Some(suf) = suffix {
                                    arg.push_str(&suf);
                                }
                            }
                            TokenKind::Eq => arg.push('='),
                            TokenKind::Comma => arg.push(','),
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
            TokenKind::Fn => self.parse_fn(attrs, is_pub, is_exported, false).map(Item::Fn),
            TokenKind::Unsafe => {
                self.bump();
                if !self.check(&TokenKind::Fn) {
                    let span = self.peek().span;
                    self.diagnostics.push(Diagnostic::error(
                        format!("expected `fn` after `unsafe`, found `{:?}`", self.peek_kind()),
                        span,
                    ));
                    return None;
                }
                self.parse_fn(attrs, is_pub, is_exported, true).map(Item::Fn)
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
            TokenKind::Const => self.parse_const(attrs, is_pub, is_exported).map(Item::Const),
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
                Some(self.expect_ident("expected return register name after `in`")?.0)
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
                let (r, _) = self.expect_ident("expected register name in `clobbers(...)`")?;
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
        let (first, _) = self.expect_path_seg("expected type name after `impl`")?;
        let mut segs = vec![first];
        while self.eat(&TokenKind::ColonColon) {
            let (seg, _) = self.expect_path_seg("expected type path segment")?;
            segs.push(seg);
        }
        let target = segs.join("::");
        self.expect(&TokenKind::LBrace, "expected `{` after `impl` target type")?;
        let mut methods = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let m_attrs = self.parse_attrs();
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
                    format!("expected `fn` inside `impl` block, found `{:?}`", self.peek_kind()),
                    span,
                ));
                self.bump();
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}` after `impl` block")?.span;
        Some(ImplDecl {
            attrs,
            target,
            methods,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_struct(&mut self, attrs: Vec<Attr>, is_pub: bool) -> Option<StructDecl> {
        let start = self.bump().span; // struct
        let (name, _) = self.expect_ident("expected struct name")?;
        self.expect(&TokenKind::LBrace, "expected `{`")?;
        let mut fields = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let (fname, fspan) = self.expect_ident("expected field name")?;
            self.expect(&TokenKind::Colon, "expected `:` after field name")?;
            let fty = self.parse_type()?;
            let default = if self.eat(&TokenKind::Eq) {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            fields.push((fname, fty, default, fspan));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(StructDecl {
            attrs,
            is_pub,
            name,
            fields,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_target(&mut self) -> Option<TargetDecl> {
        let start = self.bump().span; // target
        let (name, _) = self.expect_ident("expected target name")?;
        self.expect(&TokenKind::Colon, "expected `:` after target name")?;
        let (arch, _) = self.expect_ident("expected target architecture (e.g. `z80`)")?;
        self.expect(&TokenKind::LBrace, "expected `{`")?;

        let mut spaces = Vec::new();
        let mut stacks = Vec::new();
        let mut bank_groups = Vec::new();
        let mut interrupt_controllers = Vec::new();
        let mut overlay_slots = Vec::new();
        let mut on_swap_fn = None;
        let mut reserved_regs = Vec::new();
        let mut allow_regs = Vec::new();

        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            match self.peek_kind() {
                TokenKind::Space => {
                    let sp = self.bump().span;
                    let (sname, _) = self.expect_ident("expected space name")?;
                    let kind = if self.eat(&TokenKind::Colon) {
                        Some(self.expect_ident("expected space kind (e.g. `xdata`, `sfr`, `bit`)")?.0)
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
                TokenKind::OverlaySlot => {
                    if let Some(os) = self.parse_overlay_slot() {
                        overlay_slots.push(os);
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
            name,
            arch,
            spaces,
            stacks,
            bank_groups,
            interrupt_controllers,
            overlay_slots,
            on_swap_fn,
            reserved_regs,
            allow_regs,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_addr_range(&mut self) -> Option<(u16, u16)> {
        let lo = match self.bump() {
            Token {
                kind: TokenKind::IntLit { value, .. },
                ..
            } => value as u16,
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
            } => value as u16,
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
                        self.eat(&TokenKind::Di)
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
                    "source" => {
                        let (sname, _) = self.expect_ident("expected interrupt source name")?;
                        self.expect(&TokenKind::At, "expected `@`")?;
                        let mode = self
                            .expect_ident("expected interrupt mode (e.g. `im2` or `irq`)")
                            .map(|(m, _)| m)
                            .unwrap_or_else(|| "im2".to_string());
                        self.expect(&TokenKind::LParen, "expected `(`")?;
                        let vec_addr = match self.bump().kind {
                            TokenKind::IntLit { value, .. } => value as u16,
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
            sources,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_overlay_slot(&mut self) -> Option<OverlaySlotDecl> {
        let start = self.bump().span; // overlay_slot
        let (name, _) = self.expect_ident("expected overlay_slot name")?;
        self.expect(&TokenKind::At, "expected `@`")?;
        let (lo, hi) = self.parse_addr_range()?;
        let space = if self.eat(&TokenKind::In) {
            Some(self.expect_ident("expected space or bank name")?.0)
        } else {
            None
        };
        let mut load_fn = None;
        if self.eat(&TokenKind::LBrace) {
            while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                if matches!(self.peek_kind(), TokenKind::Ident(s) if s == "load") {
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
                        load_fn = Some(fn_name);
                    }
                    while !self.check(&TokenKind::Semi)
                        && !self.check(&TokenKind::RBrace)
                        && !self.check(&TokenKind::Eof)
                    {
                        self.bump();
                    }
                    self.eat(&TokenKind::Semi);
                } else {
                    self.bump();
                }
            }
            self.expect(&TokenKind::RBrace, "expected `}`")?;
        } else {
            self.eat(&TokenKind::Semi);
        }
        let end = self.tokens[self.pos.saturating_sub(1)].span.end;
        Some(OverlaySlotDecl {
            name,
            start: lo,
            end: hi,
            space,
            load_fn,
            span: Span::new(start.file_id, start.start, end),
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
                if self.check(&TokenKind::State) {
                    if let Some(ch) = self.parse_state_decl(child_attrs) {
                        children.push(ch);
                    }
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
            span: Span::new(sstart.file_id, sstart.start, end),
        })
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
                    self.bump();
                    let (sname, _) = self.parse_state_path()?;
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
                    self.expect(&TokenKind::RBrace, "expected `}`")?;
                    on_blocks.push(OnStateBlock {
                        state_name: sname,
                        methods: smethods,
                        span: start,
                    });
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
        let is_volatile = pre_volatile || self.eat_volatile();
        let is_mut = self.eat(&TokenKind::Mut);
        let (name, _) = self.expect_ident("expected static variable name")?;
        self.expect(&TokenKind::Colon, "expected `:`")?;
        let ty = self.parse_type()?;
        let mut space = None;
        let mut fixed_addr = None;
        loop {
            if self.eat(&TokenKind::In) {
                space = Some(self.expect_ident("expected memory space or bank name")?.0);
            } else if self.eat(&TokenKind::At) {
                fixed_addr = Some(self.parse_expr(0)?);
            } else {
                break;
            }
        }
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
            space,
            fixed_addr,
            init,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_const(&mut self, attrs: Vec<Attr>, is_pub: bool, is_exported: bool) -> Option<ConstDecl> {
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
                if let Some(attr) = item_attrs.first() {
                    self.diagnostics.push(Diagnostic::error(
                        "attributes are only supported on `fn` inside `extern \"asm\"`",
                        attr.span,
                    ));
                }
                let sstart = self.bump().span;
                let is_volatile = ext_pre_vol || self.eat_volatile();
                let is_mut = self.eat(&TokenKind::Mut);
                let (name, _) = self.expect_ident("expected extern static name")?;
                self.expect(&TokenKind::Colon, "expected `:`")?;
                let ty = self.parse_type()?;
                let space = if self.eat(&TokenKind::In) {
                    Some(self.expect_ident("expected address space name")?.0)
                } else {
                    None
                };
                let send = self.expect(&TokenKind::Semi, "expected `;` after extern static")?.span;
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
                if let Some(attr) = item_attrs.first() {
                    self.diagnostics.push(Diagnostic::error(
                        "attributes are only supported on `fn` inside `extern \"asm\"`",
                        attr.span,
                    ));
                }
                let cstart = self.bump().span;
                let (name, _) = self.expect_ident("expected extern const name")?;
                self.expect(&TokenKind::Colon, "expected `:`")?;
                let ty = self.parse_type()?;
                let space = if self.eat(&TokenKind::In) {
                    Some(self.expect_ident("expected address space name")?.0)
                } else {
                    None
                };
                let cend = self.expect(&TokenKind::Semi, "expected `;` after extern const")?.span;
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
                .expect(&TokenKind::Fn, "expected `fn`, `static`, or `const` in `extern \"asm\"`")?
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
                        } else if self.eat(&TokenKind::Di) {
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
                            self.expect_ident("expected register name in `clobbers`")?;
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
            let fend = self.expect(&TokenKind::Semi, "expected `;` after extern fn")?.span;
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
        let end = self.expect(&TokenKind::Semi, "expected `;` after `include!(...)`")?.span;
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
        let end = self.expect(&TokenKind::Semi, "expected `;` after `use`")?.span;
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

    fn parse_array_len(&mut self) -> Option<u16> {
        match self.bump() {
            Token {
                kind: TokenKind::IntLit { value, .. },
                ..
            } => Some(value as u16),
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
        self.expect(&TokenKind::Eq, "expected `=` after type alias name")?;
        let ty = self.parse_type()?;
        let semi = self.expect(&TokenKind::Semi, "expected `;` after type alias")?;
        Some(TypeAliasDecl {
            attrs,
            is_pub,
            name,
            ty,
            span: Span::new(start.file_id, start.start, semi.span.end),
        })
    }

    fn parse_signed_int_lit(&mut self, msg: &str) -> Option<i64> {
        let neg = self.eat(&TokenKind::Minus);
        let tok = self.bump();
        let TokenKind::IntLit { value, .. } = tok.kind else {
            self.diagnostics.push(Diagnostic::error(
                format!("{msg}, found `{:?}`", tok.kind),
                tok.span,
            ));
            return None;
        };
        if neg {
            (value as i64).checked_neg().or_else(|| {
                if value == (i64::MIN as u64) {
                    Some(i64::MIN)
                } else {
                    self.diagnostics
                        .push(Diagnostic::error("range bound out of i64 range", tok.span));
                    None
                }
            })
        } else if value <= i64::MAX as u64 {
            Some(value as i64)
        } else {
            self.diagnostics
                .push(Diagnostic::error("range bound out of i64 range", tok.span));
            None
        }
    }

    fn parse_type(&mut self) -> Option<TypeExpr> {
        let base = self.parse_base_type()?;
        // Parse optional range annotation: `T in a..=b` or `T in a..b`
        // (Only when `in` is followed by an integer literal or `-`, so `extern "asm"` `u8 in A` is untouched.)
        if self.check(&TokenKind::In)
            && matches!(
                self.peek_at(1),
                TokenKind::IntLit { .. } | TokenKind::Minus
            )
        {
            self.bump(); // `in`
            let min = self.parse_signed_int_lit("expected range lower bound")?;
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
            let raw_max = self.parse_signed_int_lit("expected range upper bound")?;
            let max = if inclusive {
                raw_max
            } else {
                raw_max.saturating_sub(1)
            };
            return Some(TypeExpr::Ranged {
                base: Box::new(base),
                min,
                max,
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
                    self.expect(&TokenKind::In, "expected `in <REG>` for extern fn ptr parameter")?;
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
                    self.expect(&TokenKind::In, "expected `in <REG>` for extern fn ptr return")?;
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
                            if self.eat(&TokenKind::Di) {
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
                            let (r, _) = self.expect_ident("expected register name in clobbers")?;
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
                    params,
                    ret,
                    requires_di,
                    requires_banks,
                    clobbers: has_clobbers.then_some(clobbers),
                })
            }
            TokenKind::LBracket => {
                self.bump();
                let elem = self.parse_type()?;
                self.expect(&TokenKind::Semi, "expected `;` in array type")?;
                let len = self.parse_array_len()?;
                self.expect(&TokenKind::RBracket, "expected `]`")?;
                Some(TypeExpr::Array {
                    elem: Box::new(elem),
                    len,
                })
            }
            TokenKind::Ident(name) => {
                self.bump();
                if name == "_" {
                    return Some(TypeExpr::Infer);
                }
                if name == "bcd" && self.eat(&TokenKind::Lt) {
                    let token = self.bump();
                    let TokenKind::IntLit { value, .. } = token.kind else {
                        self.diagnostics.push(Diagnostic::error("expected decimal digit count in bcd<N>", token.span));
                        return None;
                    };
                    if !(1..=16).contains(&value) {
                        self.diagnostics.push(Diagnostic::error("bcd<N> requires 1..=16 decimal digits", token.span));
                        return None;
                    }
                    if self.check(&TokenKind::GtEq) {
                        self.tokens[self.pos].kind=TokenKind::Eq;
                        self.tokens[self.pos].span.start+=1;
                    } else { self.expect(&TokenKind::Gt, "expected `>`")?; }
                    Some(TypeExpr::Bcd { digits: value as u8 })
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
                                format!("expected Queue capacity integer, found `{:?}`", other.kind),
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
                    Some(TypeExpr::Named(segs.join("::")))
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

    fn parse_loop_max_iters(&mut self, attrs: &[Attr]) -> Option<u32> {
        let mut max_iters = None;
        for attr in attrs {
            if attr.name == "max_iters" {
                if attr.args.len() != 1 {
                    self.diagnostics.push(Diagnostic::error(
                        "`#[max_iters(N)]` expects a single non-negative integer argument",
                        attr.span,
                    ));
                    continue;
                }
                match attr.args[0].parse::<u32>() {
                    Ok(n) => max_iters = Some(n),
                    Err(_) => {
                        self.diagnostics.push(Diagnostic::error(
                            format!(
                                "invalid iteration bound `{}` in `#[max_iters(...)]`",
                                attr.args[0]
                            ),
                            attr.span,
                        ));
                    }
                }
            } else {
                self.diagnostics.push(Diagnostic::error(
                    format!("unsupported statement attribute `#[{}]`", attr.name),
                    attr.span,
                ));
            }
        }
        max_iters
    }

    fn parse_block(&mut self) -> Option<Block> {
        let start = self.expect(&TokenKind::LBrace, "expected `{`")?.span;
        let mut stmts = Vec::new();
        let mut tail = None;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let stmt_attrs = if self.check(&TokenKind::Hash) {
                self.parse_attrs()
            } else {
                Vec::new()
            };
            if !stmt_attrs.is_empty()
                && !matches!(
                    self.peek_kind(),
                    TokenKind::While | TokenKind::Loop | TokenKind::For
                )
            {
                self.diagnostics.push(Diagnostic::error(
                    "statement attributes are only supported before `while`, `loop`, or `for`",
                    stmt_attrs[0].span,
                ));
            }
            let max_iters = if stmt_attrs.is_empty() {
                None
            } else {
                self.parse_loop_max_iters(&stmt_attrs)
            };
            match self.peek_kind() {
                TokenKind::Let => {
                    if let Some(s) = self.parse_let() {
                        stmts.push(s);
                    }
                }
                TokenKind::Return => {
                    let rstart = self.bump().span;
                    let val = if self.check(&TokenKind::Semi) {
                        None
                    } else {
                        Some(self.parse_expr(0)?)
                    };
                    let end = self.expect(&TokenKind::Semi, "expected `;` after `return`")?.span;
                    stmts.push(Stmt::Return(
                        val,
                        Span::new(rstart.file_id, rstart.start, end.end),
                    ));
                }
                TokenKind::Break => {
                    let bstart = self.bump().span;
                    let end = self.expect(&TokenKind::Semi, "expected `;` after `break`")?.span;
                    stmts.push(Stmt::Break(Span::new(bstart.file_id, bstart.start, end.end)));
                }
                TokenKind::Continue => {
                    let cstart = self.bump().span;
                    let end = self.expect(&TokenKind::Semi, "expected `;` after `continue`")?.span;
                    stmts.push(Stmt::Continue(Span::new(cstart.file_id, cstart.start, end.end)));
                }
                TokenKind::While => {
                    let wstart = self.bump().span;
                    let cond = self.parse_expr_no_struct()?;
                    let body = self.parse_block()?;
                    let span = Span::new(wstart.file_id, wstart.start, body.span.end);
                    stmts.push(Stmt::While {
                        cond,
                        body,
                        max_iters,
                        span,
                    });
                }
                TokenKind::Loop => {
                    let lstart = self.bump().span;
                    let body = self.parse_block()?;
                    let span = Span::new(lstart.file_id, lstart.start, body.span.end);
                    stmts.push(Stmt::Loop {
                        body,
                        max_iters,
                        span,
                    });
                }
                TokenKind::For => {
                    let fstart = self.bump().span;
                    let (var, _) = self.expect_ident("expected loop variable name")?;
                    self.expect(&TokenKind::In, "expected `in` after loop variable")?;
                    let start_expr = self.parse_expr_no_struct()?;
                    if self.check(&TokenKind::LBrace)
                        && let ExprKind::MethodCall { receiver, method, args } = &start_expr.kind
                        && args.is_empty()
                        && matches!(method.as_str(), "digits_msd" | "digits_lsd" | "digits_msd_padded" | "digits_lsd_padded")
                    {
                        let value=(**receiver).clone();
                        let msd=method.starts_with("digits_msd");
                        let padded=method.ends_with("_padded");
                        let body=self.parse_block()?;
                        let span=Span::new(fstart.file_id,fstart.start,body.span.end);
                        stmts.push(Stmt::ForBcd{var,value,msd,padded,body,max_iters,span});
                        continue;
                    }
                    if self.check(&TokenKind::LBrace)
                        && let ExprKind::MethodCall { receiver, method, args } = &start_expr.kind
                        && args.is_empty()
                        && matches!(method.as_str(), "iter_handles" | "iter_mut")
                    {
                        let by_ref = method == "iter_mut";
                        let pool = (**receiver).clone();
                        let body = self.parse_block()?;
                        let span = Span::new(fstart.file_id, fstart.start, body.span.end);
                        stmts.push(Stmt::ForPool { var, pool, by_ref, body, max_iters, span });
                        continue;
                    }
                    let inclusive = if self.eat(&TokenKind::DotDotEq) {
                        true
                    } else {
                        self.expect(&TokenKind::DotDot, "expected `..` or `..=` in `for` range")?;
                        false
                    };
                    let end_expr = self.parse_expr_no_struct()?;
                    let body = self.parse_block()?;
                    let span = Span::new(fstart.file_id, fstart.start, body.span.end);
                    stmts.push(Stmt::For {
                        var,
                        start: start_expr,
                        end: end_expr,
                        inclusive,
                        body,
                        max_iters,
                        span,
                    });
                }
                _ => {
                    let expr = self.parse_expr(0)?;
                    if let Some(op) = self.try_parse_assign_op() {
                        let value = self.parse_expr(0)?;
                        let end = self.expect(&TokenKind::Semi, "expected `;` after assignment")?.span;
                        let span = Span::new(expr.span.file_id, expr.span.start, end.end);
                        stmts.push(Stmt::Assign {
                            target: expr,
                            op,
                            value,
                            span,
                        });
                    } else if self.eat(&TokenKind::Semi) {
                        stmts.push(Stmt::Expr(expr));
                    } else if self.check(&TokenKind::RBrace) {
                        tail = Some(Box::new(expr));
                    } else if matches!(
                        expr.kind,
                        ExprKind::If { .. }
                            | ExprKind::Match { .. }
                            | ExprKind::Block(_)
                            | ExprKind::WithBank { .. }
                            | ExprKind::Critical { .. }
                            | ExprKind::Unsafe { .. }
                    ) {
                        stmts.push(Stmt::Expr(expr));
                    } else {
                        let span = self.peek().span;
                        self.diagnostics
                            .push(Diagnostic::error("expected `;` or `}`", span));
                        break;
                    }
                }
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(Block {
            stmts,
            tail,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_let(&mut self) -> Option<Stmt> {
        let start = self.bump().span; // let
        let mutable = self.eat(&TokenKind::Mut);
        let (name, _) = self.expect_ident("expected variable name")?;
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "expected `=` in `let` binding")?;
        let init = self.parse_expr(0)?;
        let end = self.expect(&TokenKind::Semi, "expected `;` after `let`")?.span;
        Some(Stmt::Let {
            mutable,
            name,
            ty,
            init,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn try_parse_assign_op(&mut self) -> Option<AssignOp> {
        let op = match self.peek_kind() {
            TokenKind::Eq => AssignOp::Assign,
            TokenKind::PlusEq => AssignOp::AddAssign,
            TokenKind::MinusEq => AssignOp::SubAssign,
            TokenKind::StarEq => AssignOp::MulAssign,
            TokenKind::SlashEq => AssignOp::DivAssign,
            TokenKind::AmpEq => AssignOp::BitAndAssign,
            TokenKind::PipeEq => AssignOp::BitOrAssign,
            TokenKind::CaretEq => AssignOp::BitXorAssign,
            TokenKind::ShlEq => AssignOp::ShlAssign,
            TokenKind::ShrEq => AssignOp::ShrAssign,
            _ => return None,
        };
        self.bump();
        Some(op)
    }

    fn parse_expr_no_struct(&mut self) -> Option<Expr> {
        self.parse_expr_inner(0, false)
    }

    fn parse_expr(&mut self, min_bp: u8) -> Option<Expr> {
        self.parse_expr_inner(min_bp, true)
    }

    fn parse_expr_inner(&mut self, min_bp: u8, allow_struct_lit: bool) -> Option<Expr> {
        let mut lhs = self.parse_prefix(allow_struct_lit)?;

        loop {
            // Postfix cast: `expr as T`, `expr as| T`, `expr as% T`, `expr as! T`
            if self.check(&TokenKind::As) && 11 >= min_bp {
                let as_tok = self.bump();
                let mode = if self.peek().span.start == as_tok.span.end {
                    match self.peek_kind() {
                        TokenKind::Pipe => {
                            self.bump();
                            CastMode::Saturating
                        }
                        TokenKind::Percent => {
                            self.bump();
                            CastMode::Wrapping
                        }
                        TokenKind::Bang => {
                            self.bump();
                            CastMode::Checked
                        }
                        _ => CastMode::Plain,
                    }
                } else {
                    CastMode::Plain
                };
                let ty = self.parse_type()?;
                let end = self.tokens[self.pos.saturating_sub(1)].span.end;
                let span = Span::new(lhs.span.file_id, lhs.span.start, end);
                lhs = Expr {
                    kind: ExprKind::Cast {
                        expr: Box::new(lhs),
                        ty,
                        mode,
                    },
                    span,
                };
                continue;
            }

            let Some((l_bp, r_bp, op, mode)) = infix_bp(self.peek_kind()) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.bump();
            let rhs = self.parse_expr_inner(r_bp, allow_struct_lit)?;
            let span = Span::new(lhs.span.file_id, lhs.span.start, rhs.span.end);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    mode,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }

        Some(lhs)
    }

    fn parse_prefix(&mut self, allow_struct_lit: bool) -> Option<Expr> {
        let expr = match self.peek_kind().clone() {
            TokenKind::Minus => {
                let start = self.bump().span;
                let inner = self.parse_prefix(allow_struct_lit)?;
                let span = Span::new(start.file_id, start.start, inner.span.end);
                Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(inner),
                    },
                    span,
                }
            }
            TokenKind::Bang => {
                let start = self.bump().span;
                let inner = self.parse_prefix(allow_struct_lit)?;
                let span = Span::new(start.file_id, start.start, inner.span.end);
                Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(inner),
                    },
                    span,
                }
            }
            TokenKind::Amp => {
                let start = self.bump().span;
                let mutable = self.eat(&TokenKind::Mut);
                let inner = self.parse_prefix(allow_struct_lit)?;
                let span = Span::new(start.file_id, start.start, inner.span.end);
                Expr {
                    kind: ExprKind::Ref {
                        mutable,
                        expr: Box::new(inner),
                    },
                    span,
                }
            }
            TokenKind::Star => {
                let start = self.bump().span;
                let inner = self.parse_prefix(allow_struct_lit)?;
                let span = Span::new(start.file_id, start.start, inner.span.end);
                Expr {
                    kind: ExprKind::Deref(Box::new(inner)),
                    span,
                }
            }
            _ => self.parse_primary(allow_struct_lit)?,
        };

        self.parse_postfix(expr)
    }

    fn can_start_struct_lit(&self, allow_struct_lit: bool) -> bool {
        allow_struct_lit
            && self.check(&TokenKind::LBrace)
            && (matches!(self.peek_at(1), TokenKind::RBrace | TokenKind::DotDot)
                || (matches!(self.peek_at(1), TokenKind::Ident(_))
                    && matches!(self.peek_at(2), TokenKind::Colon)))
    }

    fn parse_struct_lit(&mut self, name: String, start_span: Span) -> Option<Expr> {
        self.bump(); // {
        let mut fields = Vec::new();
        let mut rest = StructLitRest::None;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.eat(&TokenKind::DotDot) {
                if self.check(&TokenKind::RBrace) {
                    rest = StructLitRest::Default;
                } else {
                    let base = self.parse_expr(0)?;
                    rest = StructLitRest::Base(Box::new(base));
                    let _ = self.eat(&TokenKind::Comma);
                }
                break;
            }
            let (fname, _) = self.expect_ident("expected field name")?;
            self.expect(&TokenKind::Colon, "expected `:`")?;
            let val = self.parse_expr(0)?;
            fields.push((fname, val));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}`")?.span;
        Some(Expr {
            kind: ExprKind::StructLit { name, fields, rest },
            span: Span::new(start_span.file_id, start_span.start, end.end),
        })
    }

    fn parse_primary(&mut self, allow_struct_lit: bool) -> Option<Expr> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Unsafe => {
                self.bump();
                let body = self.parse_block()?;
                let end = body.span.end;
                Some(Expr {
                    kind: ExprKind::Unsafe { body },
                    span: Span::new(tok.span.file_id, tok.span.start, end),
                })
            }
            TokenKind::IntLit { value, suffix } => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::IntLit { value, suffix },
                    span: tok.span,
                })
            }
            TokenKind::FixedLit { text, suffix } => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::FixedLit { text, suffix },
                    span: tok.span,
                })
            }
            TokenKind::True => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::BoolLit(true),
                    span: tok.span,
                })
            }
            TokenKind::False => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::BoolLit(false),
                    span: tok.span,
                })
            }
            TokenKind::ByteLit(b) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::ByteLit(b),
                    span: tok.span,
                })
            }
            TokenKind::StrLit(s) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::StrLit(s),
                    span: tok.span,
                })
            }
            TokenKind::ByteStrLit(bytes) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::ByteStrLit(bytes),
                    span: tok.span,
                })
            }
            TokenKind::Asm => {
                self.bump();
                self.expect(&TokenKind::Bang, "expected `!` after `asm`")?;
                self.expect(&TokenKind::LParen, "expected `(`")?;
                let mut template = match self.bump().kind {
                    TokenKind::StrLit(s) => s,
                    other => {
                        self.diagnostics.push(Diagnostic::error(
                            format!("expected assembly string literal, found `{other:?}`"),
                            tok.span,
                        ));
                        return None;
                    }
                };
                let mut inputs = Vec::new();
                let mut outputs = Vec::new();
                let mut clobbers = Vec::new();
                while self.eat(&TokenKind::Comma) {
                    if self.check(&TokenKind::RParen) || self.check(&TokenKind::Eof) {
                        break;
                    }
                    match self.peek_kind().clone() {
                        TokenKind::StrLit(s) => {
                            self.bump();
                            template.push('\n');
                            template.push_str(&s);
                        }
                        TokenKind::In => {
                            let op_start = self.bump().span;
                            self.expect(&TokenKind::LParen, "expected `(` after `in`")?;
                            let reg = match self.bump().kind {
                                TokenKind::StrLit(r) | TokenKind::Ident(r) => r,
                                other => {
                                    self.diagnostics.push(Diagnostic::error(
                                        format!(
                                            "expected register name in `in(...)`, found `{other:?}`"
                                        ),
                                        op_start,
                                    ));
                                    return None;
                                }
                            };
                            self.expect(&TokenKind::RParen, "expected `)` after register name")?;
                            let expr = self.parse_expr(0)?;
                            let op_span = Span::new(op_start.file_id, op_start.start, expr.span.end);
                            inputs.push(AsmOperand {
                                reg,
                                expr,
                                span: op_span,
                            });
                        }
                        TokenKind::Ident(ref kw) if kw == "out" => {
                            let op_start = self.bump().span;
                            self.expect(&TokenKind::LParen, "expected `(` after `out`")?;
                            let reg = match self.bump().kind {
                                TokenKind::StrLit(r) | TokenKind::Ident(r) => r,
                                other => {
                                    self.diagnostics.push(Diagnostic::error(
                                        format!(
                                            "expected register name in `out(...)`, found `{other:?}`"
                                        ),
                                        op_start,
                                    ));
                                    return None;
                                }
                            };
                            self.expect(&TokenKind::RParen, "expected `)` after register name")?;
                            let expr = self.parse_expr(0)?;
                            let op_span = Span::new(op_start.file_id, op_start.start, expr.span.end);
                            outputs.push(AsmOperand {
                                reg,
                                expr,
                                span: op_span,
                            });
                        }
                        TokenKind::Ident(ref kw) if kw == "clobbers" => {
                            self.bump();
                            self.expect(&TokenKind::LParen, "expected `(` after `clobbers`")?;
                            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                                let (r, _) = self.expect_ident("expected register name")?;
                                clobbers.push(r);
                                if !self.eat(&TokenKind::Comma) {
                                    break;
                                }
                            }
                            self.expect(&TokenKind::RParen, "expected `)`")?;
                        }
                        other => {
                            let sp = self.peek().span;
                            self.diagnostics.push(Diagnostic::error(
                                format!(
                                    "expected `in(...)`, `out(...)`, `clobbers(...)`, or string literal in `asm!`, found `{other:?}`"
                                ),
                                sp,
                            ));
                            return None;
                        }
                    }
                }
                let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                Some(Expr {
                    kind: ExprKind::InlineAsm {
                        template,
                        inputs,
                        outputs,
                        clobbers,
                    },
                    span: Span::new(tok.span.file_id, tok.span.start, end.end),
                })
            }
            TokenKind::With => {
                self.bump();
                self.expect(&TokenKind::Bank, "expected `bank` after `with`")?;
                self.expect(&TokenKind::LParen, "expected `(` after `bank`")?;
                let banks = self.parse_bank_combo()?;
                self.expect(&TokenKind::RParen, "expected `)`")?;
                let body = self.parse_block()?;
                let end = body.span.end;
                Some(Expr {
                    kind: ExprKind::WithBank { banks, body },
                    span: Span::new(tok.span.file_id, tok.span.start, end),
                })
            }
            TokenKind::Goto => {
                self.bump();
                let (state_name, sspan) = self.parse_state_path()?;
                let mut fields = Vec::new();
                let mut end = sspan.end;
                if self.eat(&TokenKind::LBrace) {
                    while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
                        let (fname, _) = self.expect_ident("expected state field name")?;
                        self.expect(&TokenKind::Colon, "expected `:`")?;
                        let val = self.parse_expr(0)?;
                        fields.push((fname, val));
                        if !self.eat(&TokenKind::Comma) {
                            break;
                        }
                    }
                    end = self.expect(&TokenKind::RBrace, "expected `}`")?.span.end;
                }
                Some(Expr {
                    kind: ExprKind::Goto { state_name, fields },
                    span: Span::new(tok.span.file_id, tok.span.start, end),
                })
            }
            TokenKind::SelfUpper => {
                self.bump();
                if self.check(&TokenKind::ColonColon) {
                    let mut segs = vec!["Self".to_string()];
                    let mut end = tok.span.end;
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, sspan) = self.expect_path_seg("expected path segment")?;
                        end = sspan.end;
                        segs.push(seg);
                    }
                    if self.can_start_struct_lit(allow_struct_lit) {
                        return self.parse_struct_lit(segs.join("::"), tok.span);
                    }
                    return Some(Expr {
                        kind: ExprKind::Path(segs),
                        span: Span::new(tok.span.file_id, tok.span.start, end),
                    });
                }
                if self.can_start_struct_lit(allow_struct_lit) {
                    return self.parse_struct_lit("Self".into(), tok.span);
                }
                Some(Expr {
                    kind: ExprKind::Ident("Self".into()),
                    span: tok.span,
                })
            }
            TokenKind::SelfLower => {
                self.bump();
                if self.check(&TokenKind::ColonColon) {
                    let mut segs = vec!["self".to_string()];
                    let mut end = tok.span.end;
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, sspan) = self.expect_path_seg("expected path segment")?;
                        end = sspan.end;
                        segs.push(seg);
                    }
                    if self.can_start_struct_lit(allow_struct_lit) {
                        return self.parse_struct_lit(segs.join("::"), tok.span);
                    }
                    return Some(Expr {
                        kind: ExprKind::Path(segs),
                        span: Span::new(tok.span.file_id, tok.span.start, end),
                    });
                }
                Some(Expr {
                    kind: ExprKind::Ident("self".into()),
                    span: tok.span,
                })
            }
            TokenKind::Ident(name) => {
                self.bump();
                if name=="bcd" && self.check(&TokenKind::Lt) && self.peek_at(2)==&TokenKind::Gt && self.peek_at(3)==&TokenKind::ColonColon {
                    self.bump();let digit=self.bump();let TokenKind::IntLit{value,..}=digit.kind else{self.diagnostics.push(Diagnostic::error("expected BCD digit count",digit.span));return None;};
                    if !(1..=16).contains(&value){self.diagnostics.push(Diagnostic::error("bcd<N> requires 1..=16 decimal digits",digit.span));return None;}
                    self.expect(&TokenKind::Gt,"expected `>`")?;self.expect(&TokenKind::ColonColon,"expected `::`")?;
                    let (method,span)=self.expect_ident("expected BCD constructor")?;if method!="from"{self.diagnostics.push(Diagnostic::error("expected `bcd<N>::from`",span));return None;}
                    self.expect(&TokenKind::LParen,"expected `(`")?;let bytes=self.parse_expr(0)?;let end=self.expect(&TokenKind::RParen,"expected `)`")?.span;
                    return Some(Expr{kind:ExprKind::BcdFrom{digits:value as u8,bytes:Box::new(bytes)},span:Span::new(tok.span.file_id,tok.span.start,end.end)});
                }
                // Contextual `critical { ... }` block
                if allow_struct_lit && name == "critical" && self.check(&TokenKind::LBrace) {
                    let body = self.parse_block()?;
                    let end = body.span.end;
                    return Some(Expr {
                        kind: ExprKind::Critical { body },
                        span: Span::new(tok.span.file_id, tok.span.start, end),
                    });
                }
                // assert!(cond)
                if name == "assert" && self.eat(&TokenKind::Bang) {
                    self.expect(&TokenKind::LParen, "expected `(` after `assert!`")?;
                    let cond = self.parse_expr(0)?;
                    let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                    return Some(Expr {
                        kind: ExprKind::Assert {
                            cond: Box::new(cond),
                        },
                        span: Span::new(tok.span.file_id, tok.span.start, end.end),
                    });
                }
                // is_state!(expr, [mod::]Machine::State)
                if name == "is_state" && self.eat(&TokenKind::Bang) {
                    self.expect(&TokenKind::LParen, "expected `(` after `is_state!`")?;
                    let target = self.parse_expr(0)?;
                    self.expect(&TokenKind::Comma, "expected `,` in `is_state!`")?;
                    let (first, _) = self.expect_path_seg("expected machine name")?;
                    let mut segs = vec![first];
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, _) =
                            self.expect_path_seg("expected state or machine path segment")?;
                        segs.push(seg);
                    }
                    if segs.len() < 2 {
                        self.diagnostics.push(Diagnostic::error(
                            "expected `Machine::State` in `is_state!`",
                            tok.span,
                        ));
                        return None;
                    }
                    let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                    return Some(Expr {
                        kind: ExprKind::IsState {
                            expr: Box::new(target),
                            segments: segs,
                        },
                        span: Span::new(tok.span.file_id, tok.span.start, end.end),
                    });
                }
                // Path: [mod::]Foo::Bar or qualified struct literal mod::Point { ... }
                if self.check(&TokenKind::ColonColon) {
                    let mut segs = vec![name];
                    let mut end = tok.span.end;
                    while self.eat(&TokenKind::ColonColon) {
                        let (seg, sspan) = self.expect_path_seg("expected path segment")?;
                        end = sspan.end;
                        segs.push(seg);
                    }
                    if self.can_start_struct_lit(allow_struct_lit) {
                        return self.parse_struct_lit(segs.join("::"), tok.span);
                    }
                    return Some(Expr {
                        kind: ExprKind::Path(segs),
                        span: Span::new(tok.span.file_id, tok.span.start, end),
                    });
                }
                // Struct literal: Name { field: val, ... }
                if self.can_start_struct_lit(allow_struct_lit) {
                    return self.parse_struct_lit(name, tok.span);
                }
                Some(Expr {
                    kind: ExprKind::Ident(name),
                    span: tok.span,
                })
            }
            TokenKind::LParen => {
                self.bump();
                let expr = self.parse_expr(0)?;
                self.expect(&TokenKind::RParen, "expected `)`")?;
                Some(expr)
            }
            TokenKind::LBracket => {
                self.bump();
                if self.eat(&TokenKind::RBracket) {
                    return Some(Expr {
                        kind: ExprKind::ArrayLit(Vec::new()),
                        span: tok.span,
                    });
                }
                let first = self.parse_expr(0)?;
                if self.eat(&TokenKind::Semi) {
                    let len = match self.bump() {
                        Token {
                            kind: TokenKind::IntLit { value, .. },
                            ..
                        } => value as u16,
                        other => {
                            self.diagnostics.push(Diagnostic::error(
                                format!("expected array repeat length, found `{:?}`", other.kind),
                                other.span,
                            ));
                            return None;
                        }
                    };
                    let end = self.expect(&TokenKind::RBracket, "expected `]`")?.span;
                    return Some(Expr {
                        kind: ExprKind::ArrayRepeat {
                            val: Box::new(first),
                            len,
                        },
                        span: Span::new(tok.span.file_id, tok.span.start, end.end),
                    });
                }
                let mut elems = vec![first];
                while self.eat(&TokenKind::Comma) {
                    if self.check(&TokenKind::RBracket) {
                        break;
                    }
                    elems.push(self.parse_expr(0)?);
                }
                let end = self.expect(&TokenKind::RBracket, "expected `]`")?.span;
                Some(Expr {
                    kind: ExprKind::ArrayLit(elems),
                    span: Span::new(tok.span.file_id, tok.span.start, end.end),
                })
            }
            TokenKind::If => self.parse_if(),
            TokenKind::Match => self.parse_match(),
            TokenKind::LBrace => {
                let block = self.parse_block()?;
                let span = block.span;
                Some(Expr {
                    kind: ExprKind::Block(block),
                    span,
                })
            }
            other => {
                self.diagnostics.push(Diagnostic::error(
                    format!("expected expression, found `{other:?}`"),
                    tok.span,
                ));
                None
            }
        }
    }

    fn parse_match(&mut self) -> Option<Expr> {
        let start = self.bump().span;
        let scrutinee = self.parse_expr_no_struct()?;
        self.expect(&TokenKind::LBrace, "expected `{` after match scrutinee")?;
        let mut arms = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let pattern = self.parse_expr_no_struct()?;
            self.expect(&TokenKind::FatArrow, "expected `=>` after match pattern")?;
            let value = self.parse_expr(0)?;
            let block_arm = matches!(value.kind, ExprKind::Block(_) | ExprKind::If { .. } | ExprKind::Match { .. });
            arms.push((pattern, value));
            if !self.eat(&TokenKind::Comma) && !self.check(&TokenKind::RBrace) && !block_arm {
                self.expect(&TokenKind::Comma, "expected `,` after match arm")?;
            }
        }
        let end = self.expect(&TokenKind::RBrace, "expected `}` after match arms")?.span;
        Some(Expr { kind: ExprKind::Match { scrutinee: Box::new(scrutinee), arms },
            span: Span::new(start.file_id, start.start, end.end) })
    }

    fn parse_if(&mut self) -> Option<Expr> {
        let start = self.bump().span; // if
        let cond = self.parse_expr_no_struct()?;
        let then_block = self.parse_block()?;
        let mut end = then_block.span.end;
        let else_branch = if self.eat(&TokenKind::Else) {
            let e = if self.check(&TokenKind::If) {
                self.parse_if()?
            } else {
                let b = self.parse_block()?;
                let bspan = b.span;
                Expr {
                    kind: ExprKind::Block(b),
                    span: bspan,
                }
            };
            end = e.span.end;
            Some(Box::new(e))
        } else {
            None
        };
        Some(Expr {
            kind: ExprKind::If {
                cond: Box::new(cond),
                then_block,
                else_branch,
            },
            span: Span::new(start.file_id, start.start, end),
        })
    }

    fn parse_postfix(&mut self, mut expr: Expr) -> Option<Expr> {
        loop {
            match self.peek_kind() {
                TokenKind::LParen => {
                    self.bump();
                    let args = self.parse_call_args()?;
                    let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                    let span = Span::new(expr.span.file_id, expr.span.start, end.end);
                    expr = Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(expr),
                            args,
                        },
                        span,
                    };
                }
                TokenKind::Dot => {
                    self.bump();
                    let (field, fspan) = if self.check(&TokenKind::Goto) {
                        let t = self.bump();
                        ("goto".to_string(), t.span)
                    } else if self.check(&TokenKind::Space) {
                        let t = self.bump();
                        ("space".to_string(), t.span)
                    } else {
                        self.expect_ident("expected field or method name")?
                    };
                    if self.eat(&TokenKind::LParen) {
                        let args = self.parse_call_args()?;
                        let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                        let span = Span::new(expr.span.file_id, expr.span.start, end.end);
                        expr = Expr {
                            kind: ExprKind::MethodCall {
                                receiver: Box::new(expr),
                                method: field,
                                args,
                            },
                            span,
                        };
                    } else {
                        let span = Span::new(expr.span.file_id, expr.span.start, fspan.end);
                        expr = Expr {
                            kind: ExprKind::Field {
                                base: Box::new(expr),
                                field,
                            },
                            span,
                        };
                    }
                }
                TokenKind::LBracket => {
                    self.bump();
                    let kind = if self.eat(&TokenKind::DotDotEq) {
                        let end = self.parse_expr(0)?;
                        ExprKind::SliceIndex {
                            base: Box::new(expr),
                            start: None,
                            end: Some(Box::new(end)),
                            inclusive: true,
                        }
                    } else if self.eat(&TokenKind::DotDot) {
                        let end = if self.check(&TokenKind::RBracket) {
                            None
                        } else {
                            Some(Box::new(self.parse_expr(0)?))
                        };
                        ExprKind::SliceIndex {
                            base: Box::new(expr),
                            start: None,
                            end,
                            inclusive: false,
                        }
                    } else {
                        let first = self.parse_expr(0)?;
                        if self.eat(&TokenKind::DotDotEq) {
                            let end = self.parse_expr(0)?;
                            ExprKind::SliceIndex {
                                base: Box::new(expr),
                                start: Some(Box::new(first)),
                                end: Some(Box::new(end)),
                                inclusive: true,
                            }
                        } else if self.eat(&TokenKind::DotDot) {
                            let end = if self.check(&TokenKind::RBracket) {
                                None
                            } else {
                                Some(Box::new(self.parse_expr(0)?))
                            };
                            ExprKind::SliceIndex {
                                base: Box::new(expr),
                                start: Some(Box::new(first)),
                                end,
                                inclusive: false,
                            }
                        } else {
                            ExprKind::Index {
                                base: Box::new(expr),
                                index: Box::new(first),
                            }
                        }
                    };
                    let end = self.expect(&TokenKind::RBracket, "expected `]`")?.span;
                    let base_span = match &kind {
                        ExprKind::Index { base, .. } | ExprKind::SliceIndex { base, .. } => {
                            base.span
                        }
                        _ => unreachable!(),
                    };
                    let span = Span::new(base_span.file_id, base_span.start, end.end);
                    expr = Expr { kind, span };
                }
                _ => break,
            }
        }
        Some(expr)
    }

    fn parse_call_args(&mut self) -> Option<Vec<Expr>> {
        let mut args = Vec::new();
        while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
            args.push(self.parse_expr(0)?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Some(args)
    }
}

fn infix_bp(kind: &TokenKind) -> Option<(u8, u8, BinOp, ArithMode)> {
    use ArithMode::*;
    use BinOp::*;
    let res = match kind {
        TokenKind::PipePipe => (1, 2, Or, Checked),
        TokenKind::AmpAmp => (3, 4, And, Checked),
        TokenKind::EqEq => (5, 6, Eq, Checked),
        TokenKind::BangEq => (5, 6, Ne, Checked),
        TokenKind::Lt => (5, 6, Lt, Checked),
        TokenKind::LtEq => (5, 6, Le, Checked),
        TokenKind::Gt => (5, 6, Gt, Checked),
        TokenKind::GtEq => (5, 6, Ge, Checked),
        TokenKind::Pipe => (7, 8, BitOr, Checked),
        TokenKind::Caret => (9, 10, BitXor, Checked),
        TokenKind::Amp => (11, 12, BitAnd, Checked),
        TokenKind::Shl => (13, 14, Shl, Checked),
        TokenKind::Shr => (13, 14, Shr, Checked),
        TokenKind::Plus => (15, 16, Add, Checked),
        TokenKind::Minus => (15, 16, Sub, Checked),
        TokenKind::PlusPipe => (15, 16, Add, Saturating),
        TokenKind::MinusPipe => (15, 16, Sub, Saturating),
        TokenKind::PlusPercent => (15, 16, Add, Wrapping),
        TokenKind::MinusPercent => (15, 16, Sub, Wrapping),
        TokenKind::Star => (17, 18, Mul, Checked),
        TokenKind::StarPipe => (17, 18, Mul, Saturating),
        TokenKind::StarPercent => (17, 18, Mul, Wrapping),
        TokenKind::Slash => (17, 18, Div, Checked),
        TokenKind::Percent => (17, 18, Rem, Checked),
        _ => return None,
    };
    Some(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_phase1_program() {
        let src = r#"
            struct Vec2 {
                x: q8_8,
                y: q8_8,
            }

            extern "asm" {
                fn hal_wait_vsync(prev: u8 in A) -> u16 in DE
                    clobbers(BC, HL, F);
                fn gfx_fill_rect_alu(col: u8 in A, y: u8 in L)
                    requires bank(VramAlu), di
                    clobbers(AF, BC, DE, HL);
            }

            #[test]
            fn add_vec(a: &Vec2, out: &mut Vec2) {
                out.x = a.x +| 1.5q8_8;
                out.y = a.y +% 0.25q8_8;
                io_out(0xFE, 1u8);
                assert!(out.x.int() >= 0);
            }
        "#;

        let file = Parser::parse_str(0, src).expect("parse should succeed");
        assert_eq!(file.items.len(), 3);
        assert!(matches!(file.items[0], Item::Struct(_)));
        assert!(matches!(file.items[1], Item::ExternAsm(_)));
        assert!(matches!(file.items[2], Item::Fn(_)));
    }

    #[test]
    fn extern_asm_omitted_clobbers_defaults_to_caller_saved_and_empty_is_preserved() {
        let src = r#"
            extern "asm" {
                fn omitted_clobbers(x: u8 in A) -> u16 in DE;
                fn explicit_empty() clobbers();
            }
        "#;
        let file = Parser::parse_str(0, src).expect("parse should succeed");
        let Item::ExternAsm(ext) = &file.items[0] else {
            panic!("expected ExternAsm item");
        };
        assert_eq!(ext.fns.len(), 2);
        assert_eq!(ext.fns[0].clobbers, None);
        assert_eq!(ext.fns[1].clobbers.as_deref(), Some(&[][..]));
    }

    #[test]
    fn extern_asm_parses_no_callback_on_block_and_fn() {
        let src = r#"
            #[no_callback]
            extern "asm" {
                fn block_leaf(x: u8 in A) clobbers(BC);
            }
            extern "asm" {
                #[no_callback]
                fn fn_leaf(x: u8 in A) clobbers(BC);
                fn normal_cb(x: u8 in A) clobbers(BC);
            }
        "#;
        let file = Parser::parse_str(0, src).expect("parse should succeed");
        let Item::ExternAsm(b0) = &file.items[0] else {
            panic!("expected ExternAsm item 0");
        };
        assert_eq!(b0.attrs.len(), 1);
        assert_eq!(b0.attrs[0].name, "no_callback");
        let Item::ExternAsm(b1) = &file.items[1] else {
            panic!("expected ExternAsm item 1");
        };
        assert!(b1.attrs.is_empty());
        assert_eq!(b1.fns[0].attrs.len(), 1);
        assert_eq!(b1.fns[0].attrs[0].name, "no_callback");
        assert!(b1.fns[1].attrs.is_empty());
    }

    #[test]
    fn parses_budget_suffix_and_loop_max_iters() {
        let src = r#"
            #[budget(8000T)]
            fn a() {}

            #[budget(vblank = 4500T)]
            fn b() {
                #[max_iters(16)]
                while true {
                    break;
                }
                #[max_iters(4)]
                loop {
                    break;
                }
                #[max_iters(8)]
                for i in 0u8..8u8 {
                }
            }
        "#;
        let file = Parser::parse_str(0, src).expect("parse should succeed");
        let Item::Fn(fa) = &file.items[0] else { panic!() };
        assert_eq!(fa.attrs[0].name, "budget");
        assert_eq!(fa.attrs[0].args, vec!["8000T"]);

        let Item::Fn(fb) = &file.items[1] else { panic!() };
        assert_eq!(fb.attrs[0].name, "budget");
        assert_eq!(fb.attrs[0].args, vec!["vblank=4500T"]);
        assert!(matches!(fb.body.stmts[0], Stmt::While { max_iters: Some(16), .. }));
        assert!(matches!(fb.body.stmts[1], Stmt::Loop { max_iters: Some(4), .. }));
        assert!(matches!(fb.body.stmts[2], Stmt::For { max_iters: Some(8), .. }));
    }
}
