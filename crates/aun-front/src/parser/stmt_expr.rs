use super::*;

const GOTO_RENAMED: &str =
    "`goto` has been renamed: use `transit` to change the state of a machine";

enum BlockItem {
    Stmt(Box<Stmt>),
    Tail(Box<Expr>),
}

impl Parser {
    fn parse_loop_attrs(&mut self, attrs: &[Attr]) -> (Option<u32>, Option<u8>) {
        let mut max_iters = None;
        let mut unroll_pct = None;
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
            } else if attr.name == "unroll" {
                if attr.args.len() != 1 {
                    self.diagnostics.push(Diagnostic::error(
                        "`#[unroll(P%)]` expects a single integer percentage `0%..=100%`",
                        attr.span,
                    ));
                    continue;
                }
                let raw = &attr.args[0];
                match raw.strip_suffix('%').and_then(|s| s.parse::<u8>().ok()) {
                    Some(p) if p <= 100 => unroll_pct = Some(p),
                    _ => {
                        self.diagnostics.push(Diagnostic::error(
                            format!(
                                "invalid unroll target `{raw}` in `#[unroll(...)]`; expected an integer percentage `0%..=100%`"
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
        (max_iters, unroll_pct)
    }

    fn parse_let_space(&mut self, attrs: &[Attr]) -> Option<String> {
        let mut space = None;
        for attr in attrs {
            if attr.name == "space" {
                if attr.args.len() != 1 {
                    self.diagnostics.push(Diagnostic::error(
                        "`#[space(Name)]` expects a single memory space name",
                        attr.span,
                    ));
                    continue;
                }
                space = Some(attr.args[0].clone());
            } else {
                self.diagnostics.push(Diagnostic::error(
                    format!("unsupported attribute `#[{}]` on `let` binding", attr.name),
                    attr.span,
                ));
            }
        }
        space
    }

    fn recover_to_stmt_boundary(&mut self, before_pos: usize) {
        if self.pos == before_pos && !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof)
        {
            self.bump();
        }
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            if self.eat(&TokenKind::Semi) {
                break;
            }
            if matches!(
                self.peek_kind(),
                TokenKind::Let
                    | TokenKind::Return
                    | TokenKind::Break
                    | TokenKind::Continue
                    | TokenKind::While
                    | TokenKind::Loop
                    | TokenKind::For
                    | TokenKind::Fn
                    | TokenKind::Pub
                    | TokenKind::Struct
                    | TokenKind::Enum
                    | TokenKind::Machine
            ) {
                break;
            }
            self.bump();
        }
    }

    pub(super) fn parse_block(&mut self) -> Option<Block> {
        let start = self.expect(&TokenKind::LBrace, "expected `{`")?.span;
        let mut stmts = Vec::new();
        let mut tail = None;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            let before_pos = self.pos;
            match self.parse_block_item() {
                Some(BlockItem::Stmt(s)) => stmts.push(*s),
                Some(BlockItem::Tail(e)) => {
                    tail = Some(e);
                    break;
                }
                None => {
                    self.recover_to_stmt_boundary(before_pos);
                }
            }
        }
        let end = if let Some(tok) = self.expect(&TokenKind::RBrace, "expected `}`") {
            tok.span
        } else {
            self.peek().span
        };
        Some(Block {
            stmts,
            tail,
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_block_item(&mut self) -> Option<BlockItem> {
        let stmt_attrs = if self.check(&TokenKind::Hash) {
            self.parse_attrs()
        } else {
            Vec::new()
        };
        let is_let = matches!(self.peek_kind(), TokenKind::Let);
        let is_loop = matches!(
            self.peek_kind(),
            TokenKind::While | TokenKind::Loop | TokenKind::For
        );
        if !stmt_attrs.is_empty() && !is_let && !is_loop {
            self.diagnostics.push(Diagnostic::error(
                "statement attributes are only supported before `let`, `while`, `loop`, or `for`",
                stmt_attrs[0].span,
            ));
        }
        let let_space = if !stmt_attrs.is_empty() && is_let {
            self.parse_let_space(&stmt_attrs)
        } else {
            None
        };
        let (max_iters, unroll_pct) = if !stmt_attrs.is_empty() && is_loop {
            self.parse_loop_attrs(&stmt_attrs)
        } else {
            (None, None)
        };
        let at_concat = self.at_concat();
        match self.peek_kind() {
            TokenKind::Let => self
                .parse_let(let_space)
                .map(|s| BlockItem::Stmt(Box::new(s))),
            TokenKind::Return => {
                let rstart = self.bump().span;
                let val = if self.check(&TokenKind::Semi) {
                    None
                } else {
                    Some(self.parse_expr(0)?)
                };
                let end = self
                    .expect(&TokenKind::Semi, "expected `;` after `return`")?
                    .span;
                Some(BlockItem::Stmt(Box::new(Stmt::Return(
                    val,
                    Span::new(rstart.file_id, rstart.start, end.end),
                ))))
            }
            TokenKind::Break => {
                let bstart = self.bump().span;
                let end = self
                    .expect(&TokenKind::Semi, "expected `;` after `break`")?
                    .span;
                Some(BlockItem::Stmt(Box::new(Stmt::Break(Span::new(
                    bstart.file_id,
                    bstart.start,
                    end.end,
                )))))
            }
            TokenKind::Continue => {
                let cstart = self.bump().span;
                let end = self
                    .expect(&TokenKind::Semi, "expected `;` after `continue`")?
                    .span;
                Some(BlockItem::Stmt(Box::new(Stmt::Continue(Span::new(
                    cstart.file_id,
                    cstart.start,
                    end.end,
                )))))
            }
            TokenKind::While => {
                let wstart = self.bump().span;
                let cond = self.parse_expr_no_struct()?;
                let body = self.parse_block()?;
                let span = Span::new(wstart.file_id, wstart.start, body.span.end);
                Some(BlockItem::Stmt(Box::new(Stmt::While {
                    cond,
                    body,
                    max_iters,
                    unroll_pct,
                    span,
                })))
            }
            TokenKind::Loop => {
                let lstart = self.bump().span;
                let body = self.parse_block()?;
                let span = Span::new(lstart.file_id, lstart.start, body.span.end);
                Some(BlockItem::Stmt(Box::new(Stmt::Loop {
                    body,
                    max_iters,
                    unroll_pct,
                    span,
                })))
            }
            TokenKind::For => {
                let fstart = self.bump().span;
                let (var, _) = self.expect_ident("expected loop variable name")?;
                self.expect(&TokenKind::In, "expected `in` after loop variable")?;
                let start_expr = self.parse_expr_no_struct()?;
                if self.check(&TokenKind::LBrace)
                    && let ExprKind::ArrayLit(elems) = &start_expr.kind
                    && !elems.is_empty()
                    && elems.iter().all(|e| matches!(e.kind, ExprKind::Ident(_)))
                {
                    let banks: Vec<String> = elems
                        .iter()
                        .filter_map(|e| match &e.kind {
                            ExprKind::Ident(s) => Some(s.clone()),
                            _ => None,
                        })
                        .collect();
                    let body = self.parse_block()?;
                    let span = Span::new(fstart.file_id, fstart.start, body.span.end);
                    return Some(BlockItem::Stmt(Box::new(Stmt::ForBank {
                        var,
                        banks,
                        body,
                        span,
                    })));
                }
                if self.check(&TokenKind::LBrace)
                    && let ExprKind::MethodCall {
                        receiver,
                        method,
                        args,
                    } = &start_expr.kind
                    && args.is_empty()
                    && matches!(
                        method.as_str(),
                        "digits_msd" | "digits_lsd" | "digits_msd_padded" | "digits_lsd_padded"
                    )
                {
                    let value = (**receiver).clone();
                    let msd = method.starts_with("digits_msd");
                    let padded = method.ends_with("_padded");
                    let body = self.parse_block()?;
                    let span = Span::new(fstart.file_id, fstart.start, body.span.end);
                    return Some(BlockItem::Stmt(Box::new(Stmt::ForBcd {
                        var,
                        value,
                        msd,
                        padded,
                        body,
                        max_iters,
                        unroll_pct,
                        span,
                    })));
                }
                if self.check(&TokenKind::LBrace)
                    && let ExprKind::MethodCall {
                        receiver,
                        method,
                        args,
                    } = &start_expr.kind
                    && args.is_empty()
                    && matches!(method.as_str(), "iter_handles" | "iter_mut")
                {
                    let by_ref = method == "iter_mut";
                    let pool = (**receiver).clone();
                    let body = self.parse_block()?;
                    let span = Span::new(fstart.file_id, fstart.start, body.span.end);
                    return Some(BlockItem::Stmt(Box::new(Stmt::ForPool {
                        var,
                        pool,
                        by_ref,
                        body,
                        max_iters,
                        unroll_pct,
                        span,
                    })));
                }
                if self.check(&TokenKind::LBrace) {
                    let iterable = match &start_expr.kind {
                        ExprKind::MethodCall {
                            receiver,
                            method,
                            args,
                        } if args.is_empty() && method == "iter" => (**receiver).clone(),
                        _ => start_expr,
                    };
                    let body = self.parse_block()?;
                    let span = Span::new(fstart.file_id, fstart.start, body.span.end);
                    return Some(BlockItem::Stmt(Box::new(Stmt::ForIterable {
                        var,
                        iterable,
                        by_ref_mut: false,
                        body,
                        max_iters,
                        unroll_pct,
                        span,
                    })));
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
                Some(BlockItem::Stmt(Box::new(Stmt::For {
                    var,
                    start: start_expr,
                    end: end_expr,
                    inclusive,
                    body,
                    max_iters,
                    unroll_pct,
                    span,
                })))
            }
            TokenKind::If
            | TokenKind::Match
            | TokenKind::LBrace
            | TokenKind::With
            | TokenKind::Unsafe
                if !at_concat =>
            {
                // Block-like expression statements end at their closing `}` (as in Rust)
                // so a following `*x = v;` is not parsed as binary multiplication (#210).
                let expr = self.parse_primary(true)?;
                if self.eat(&TokenKind::Semi) {
                    Some(BlockItem::Stmt(Box::new(Stmt::Expr(expr))))
                } else if self.check(&TokenKind::RBrace) {
                    Some(BlockItem::Tail(Box::new(expr)))
                } else {
                    Some(BlockItem::Stmt(Box::new(Stmt::Expr(expr))))
                }
            }
            TokenKind::Ident(s)
                if s == "critical" && matches!(self.peek_at(1), TokenKind::LBrace) =>
            {
                let expr = self.parse_primary(true)?;
                if self.eat(&TokenKind::Semi) {
                    Some(BlockItem::Stmt(Box::new(Stmt::Expr(expr))))
                } else if self.check(&TokenKind::RBrace) {
                    Some(BlockItem::Tail(Box::new(expr)))
                } else {
                    Some(BlockItem::Stmt(Box::new(Stmt::Expr(expr))))
                }
            }
            _ => {
                let expr = self.parse_expr(0)?;
                if let Some(op) = self.try_parse_assign_op() {
                    let value = self.parse_expr(0)?;
                    let end = self
                        .expect(&TokenKind::Semi, "expected `;` after assignment")?
                        .span;
                    let span = Span::new(expr.span.file_id, expr.span.start, end.end);
                    Some(BlockItem::Stmt(Box::new(Stmt::Assign {
                        target: expr,
                        op,
                        value,
                        span,
                    })))
                } else if self.eat(&TokenKind::Semi) {
                    Some(BlockItem::Stmt(Box::new(Stmt::Expr(expr))))
                } else if self.check(&TokenKind::RBrace) {
                    Some(BlockItem::Tail(Box::new(expr)))
                } else {
                    let span = self.peek().span;
                    self.diagnostics
                        .push(Diagnostic::error("expected `;` or `}`", span));
                    None
                }
            }
        }
    }

    fn parse_let(&mut self, space: Option<String>) -> Option<Stmt> {
        let start = self.bump().span; // let
        if self.eat(&TokenKind::LBrace) {
            if space.is_some() {
                self.diagnostics.push(Diagnostic::error(
                    "space attributes require a single binding",
                    start,
                ));
            }
            let mut bindings = Vec::new();
            let mut seen = std::collections::HashSet::new();
            while !self.check(&TokenKind::RBrace) {
                let mutable = self.eat(&TokenKind::Mut);
                let (name, span) = self.expect_ident("expected binding name")?;
                if !seen.insert(name.clone()) {
                    self.diagnostics
                        .push(Diagnostic::error("duplicate concatenation binding", span));
                }
                self.expect(
                    &TokenKind::Colon,
                    "expected explicit type for concatenation binding",
                )?;
                let ty = self.parse_type()?;
                bindings.push(ConcatBinding {
                    name,
                    span,
                    ty,
                    mutable,
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace, "expected closing brace in binding")?;
            self.expect(&TokenKind::Eq, "expected assignment in binding")?;
            let init = self.parse_expr(0)?;
            let end = self
                .expect(&TokenKind::Semi, "expected semicolon after binding")?
                .span;
            return Some(Stmt::LetConcat {
                bindings,
                init,
                span: Span::new(start.file_id, start.start, end.end),
            });
        }
        let mutable = self.eat(&TokenKind::Mut);
        let (name, _) = self.expect_ident("expected variable name")?;
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "expected `=` in `let` binding")?;
        let init = self.parse_expr(0)?;
        let end = self
            .expect(&TokenKind::Semi, "expected `;` after `let`")?
            .span;
        Some(Stmt::Let {
            mutable,
            name,
            ty,
            space,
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
            TokenKind::RotLEq => AssignOp::RotLAssign,
            TokenKind::RotREq => AssignOp::RotRAssign,
            _ => return None,
        };
        self.bump();
        Some(op)
    }

    fn parse_expr_no_struct(&mut self) -> Option<Expr> {
        self.parse_expr_inner(0, false)
    }

    pub(super) fn parse_expr(&mut self, min_bp: u8) -> Option<Expr> {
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
                    && matches!(
                        self.peek_at(2),
                        TokenKind::Colon | TokenKind::Comma | TokenKind::RBrace
                    )))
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
            let (fname, fspan) = self.expect_ident("expected field name")?;
            let val = if self.eat(&TokenKind::Colon) {
                self.parse_expr(0)?
            } else {
                Expr {
                    kind: ExprKind::Ident(fname.clone()),
                    span: fspan,
                }
            };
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
            TokenKind::DataString(s) => {
                self.bump();
                Some(Expr {
                    kind: ExprKind::StrLit(s),
                    span: tok.span,
                })
            }
            TokenKind::StrLit(s) => {
                let s = TextLiteral {
                    encoding: None,
                    parts: vec![TextPart::Text(s)],
                };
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
                let mut clobbers: Option<Vec<String>> = None;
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
                            let op_span =
                                Span::new(op_start.file_id, op_start.start, expr.span.end);
                            inputs.push(AsmOperand {
                                reg,
                                pos: inputs.len() + outputs.len(),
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
                            let op_span =
                                Span::new(op_start.file_id, op_start.start, expr.span.end);
                            outputs.push(AsmOperand {
                                reg,
                                pos: inputs.len() + outputs.len(),
                                expr,
                                span: op_span,
                            });
                        }
                        TokenKind::Ident(ref kw) if kw == "clobbers" => {
                            self.bump();
                            self.expect(&TokenKind::LParen, "expected `(` after `clobbers`")?;
                            let list = clobbers.get_or_insert_with(Vec::new);
                            while !self.check(&TokenKind::RParen) && !self.check(&TokenKind::Eof) {
                                let (r, _) = self.expect_reg_ident("expected register name")?;
                                list.push(r);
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
            TokenKind::Transit | TokenKind::Goto => {
                if self.check(&TokenKind::Goto) {
                    self.diagnostics
                        .push(Diagnostic::error(GOTO_RENAMED, tok.span));
                }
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
                    kind: ExprKind::Transit { state_name, fields },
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
                if name == "bcd"
                    && self.check(&TokenKind::Lt)
                    && self.peek_at(2) == &TokenKind::Gt
                    && self.peek_at(3) == &TokenKind::ColonColon
                {
                    self.bump();
                    let digit = self.bump();
                    let TokenKind::IntLit { value, .. } = digit.kind else {
                        self.diagnostics
                            .push(Diagnostic::error("expected BCD digit count", digit.span));
                        return None;
                    };
                    if !(1..=16).contains(&value) {
                        self.diagnostics.push(Diagnostic::error(
                            "bcd<N> requires 1..=16 decimal digits",
                            digit.span,
                        ));
                        return None;
                    }
                    self.expect(&TokenKind::Gt, "expected `>`")?;
                    self.expect(&TokenKind::ColonColon, "expected `::`")?;
                    let (method, span) = self.expect_ident("expected BCD constructor")?;
                    if method != "from" {
                        self.diagnostics
                            .push(Diagnostic::error("expected `bcd<N>::from`", span));
                        return None;
                    }
                    self.expect(&TokenKind::LParen, "expected `(`")?;
                    let bytes = self.parse_expr(0)?;
                    let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                    return Some(Expr {
                        kind: ExprKind::BcdFrom {
                            digits: value as u8,
                            bytes: Box::new(bytes),
                        },
                        span: Span::new(tok.span.file_id, tok.span.start, end.end),
                    });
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
                // const_assert!(cond) / const_assert!(cond, "message")
                if name == "const_assert" && self.eat(&TokenKind::Bang) {
                    self.expect(&TokenKind::LParen, "expected `(` after `const_assert!`")?;
                    let cond = self.parse_expr(0)?;
                    let message = if self.eat(&TokenKind::Comma) {
                        match self.bump().kind {
                            TokenKind::StrLit(s) => Some(s),
                            other => {
                                self.diagnostics.push(Diagnostic::error(
                                    format!(
                                        "expected string literal message in `const_assert!`, found `{other:?}`"
                                    ),
                                    tok.span,
                                ));
                                return None;
                            }
                        }
                    } else {
                        None
                    };
                    let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                    return Some(Expr {
                        kind: ExprKind::ConstAssert {
                            cond: Box::new(cond),
                            message,
                        },
                        span: Span::new(tok.span.file_id, tok.span.start, end.end),
                    });
                }
                // Type-parameterized built-in intrinsics: sizeof::<T>(), enum_count::<E>(), enum_is_dense_zero::<E>(), default::<T>()
                if matches!(
                    name.as_str(),
                    "sizeof" | "enum_count" | "enum_is_dense_zero" | "default"
                ) && self.check(&TokenKind::ColonColon)
                    && matches!(self.peek_at(1), TokenKind::Lt)
                {
                    self.bump(); // ::
                    self.bump(); // <
                    let ty = self.parse_type()?;
                    self.expect(&TokenKind::Gt, "expected `>` after type argument")?;
                    self.expect(&TokenKind::LParen, "expected `(` after type argument")?;
                    let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                    return Some(Expr {
                        kind: ExprKind::TypeIntrinsic { name, ty },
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
                // Path: [mod::]Foo::Bar, turbofish [mod::]Foo::<T, N>[::Bar], or qualified struct literal
                if self.check(&TokenKind::ColonColon) {
                    let mut segs = vec![name];
                    let mut end = tok.span.end;
                    while self.check(&TokenKind::ColonColon)
                        && !matches!(self.peek_at(1), TokenKind::Lt)
                    {
                        self.bump(); // ::
                        let (seg, sspan) = self.expect_path_seg("expected path segment")?;
                        end = sspan.end;
                        segs.push(seg);
                    }
                    if self.check(&TokenKind::ColonColon)
                        && matches!(self.peek_at(1), TokenKind::Lt)
                    {
                        self.bump(); // ::
                        self.bump(); // <
                        let args = self.parse_generic_args_after_lt()?;
                        let mut tail = Vec::new();
                        while self.eat(&TokenKind::ColonColon) {
                            let (seg, sspan) = self.expect_path_seg("expected path segment")?;
                            end = sspan.end;
                            tail.push(seg);
                        }
                        return Some(Expr {
                            kind: ExprKind::GenericPath {
                                base: segs,
                                args,
                                tail,
                            },
                            span: Span::new(tok.span.file_id, tok.span.start, end),
                        });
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
                        } => value as u32,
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
            TokenKind::Default => {
                let tok = self.bump();
                self.expect(&TokenKind::ColonColon, "expected `::` after `default`")?;
                self.expect(&TokenKind::Lt, "expected `<` after `default::`")?;
                let ty = self.parse_type()?;
                self.expect(&TokenKind::Gt, "expected `>` after type argument")?;
                self.expect(&TokenKind::LParen, "expected `(` after `default::<T>`")?;
                let end = self.expect(&TokenKind::RParen, "expected `)`")?.span;
                Some(Expr {
                    kind: ExprKind::TypeIntrinsic {
                        name: "default".to_string(),
                        ty,
                    },
                    span: Span::new(tok.span.file_id, tok.span.start, end.end),
                })
            }
            TokenKind::Match => self.parse_match(),
            TokenKind::LBrace if self.at_concat() => self.parse_concat(),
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
            let block_arm = matches!(
                value.kind,
                ExprKind::Block(_) | ExprKind::If { .. } | ExprKind::Match { .. }
            );
            arms.push((pattern, value));
            if !self.eat(&TokenKind::Comma) && !self.check(&TokenKind::RBrace) && !block_arm {
                self.expect(&TokenKind::Comma, "expected `,` after match arm")?;
            }
        }
        let end = self
            .expect(&TokenKind::RBrace, "expected `}` after match arms")?
            .span;
        Some(Expr {
            kind: ExprKind::Match {
                scrutinee: Box::new(scrutinee),
                arms,
            },
            span: Span::new(start.file_id, start.start, end.end),
        })
    }

    fn parse_if(&mut self) -> Option<Expr> {
        let start = self.bump().span; // if
        let is_const = self.eat(&TokenKind::Const);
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
        let kind = if is_const {
            ExprKind::IfConst {
                cond: Box::new(cond),
                then_block,
                else_branch,
            }
        } else {
            ExprKind::If {
                cond: Box::new(cond),
                then_block,
                else_branch,
            }
        };
        Some(Expr {
            kind,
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
                    let (field, fspan) =
                        if self.check(&TokenKind::Transit) || self.check(&TokenKind::Goto) {
                            if self.check(&TokenKind::Goto) {
                                let span = self.peek().span;
                                self.diagnostics.push(Diagnostic::error(GOTO_RENAMED, span));
                            }
                            let t = self.bump();
                            ("transit".to_string(), t.span)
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

    /// `true` when the `{` at the cursor opens a concatenation `{high, .., low}` rather than a
    /// block. A block never has a `,` right after its first expression, so the comma decides.
    fn at_concat(&mut self) -> bool {
        if !self.check(&TokenKind::LBrace) || !self.has_comma_before_semi() {
            return false;
        }
        // Statements and block-like expressions never start an element; ruling them out here
        // also keeps nested blocks from being parsed speculatively at every level.
        if matches!(
            self.peek_at(1),
            TokenKind::LBrace
                | TokenKind::Hash
                | TokenKind::Let
                | TokenKind::If
                | TokenKind::Match
                | TokenKind::With
                | TokenKind::Unsafe
                | TokenKind::While
                | TokenKind::Loop
                | TokenKind::For
                | TokenKind::Return
                | TokenKind::Break
                | TokenKind::Continue
                | TokenKind::Transit
                | TokenKind::Goto
        ) {
            return false;
        }
        let (pos, diags) = (self.pos, self.diagnostics.len());
        self.bump();
        // Parsing can split a `>>` that closes nested generics, so restore those tokens too.
        let saved = self
            .tokens
            .get(pos..self.concat_scan_end(pos))
            .map(<[_]>::to_vec);
        let found = self.parse_expr(0).is_some() && self.check(&TokenKind::Comma);
        if let Some(saved) = saved {
            self.tokens[pos..pos + saved.len()].clone_from_slice(&saved);
        }
        self.pos = pos;
        self.diagnostics.truncate(diags);
        found
    }

    /// End (exclusive) of the bracketed token group opening at `open`.
    fn concat_scan_end(&self, open: usize) -> usize {
        let mut depth = 0usize;
        for (i, tok) in self.tokens.iter().enumerate().skip(open) {
            match tok.kind {
                TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => depth += 1,
                TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return i + 1;
                    }
                }
                _ => {}
            }
        }
        self.tokens.len()
    }

    /// Cheap filter for [`Self::at_concat`]: a `,` directly inside the braces before any `;`.
    fn has_comma_before_semi(&self) -> bool {
        let mut depth = 0usize;
        for tok in &self.tokens[self.pos..] {
            match tok.kind {
                TokenKind::LBrace | TokenKind::LParen | TokenKind::LBracket => depth += 1,
                TokenKind::RBrace | TokenKind::RParen | TokenKind::RBracket => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return false;
                    }
                }
                TokenKind::Comma if depth == 1 => return true,
                TokenKind::Semi if depth == 1 => return false,
                TokenKind::Eof => return false,
                _ => {}
            }
        }
        false
    }

    fn parse_concat(&mut self) -> Option<Expr> {
        let start = self.bump().span; // {
        let mut elems = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            elems.push(self.parse_expr(0)?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        let end = self
            .expect(&TokenKind::RBrace, "expected `}` after concatenation")?
            .span;
        Some(Expr {
            kind: ExprKind::Concat(elems),
            span: Span::new(start.file_id, start.start, end.end),
        })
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
        TokenKind::RotL => (13, 14, RotL, Wrapping),
        TokenKind::RotR => (13, 14, RotR, Wrapping),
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
