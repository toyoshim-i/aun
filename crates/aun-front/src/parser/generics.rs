//! Parsing helpers for generic parameter lists, generic argument lists, and const type expressions.

use super::*;

impl Parser {
    /// Consumes a closing `>` in a generic list, splitting `>>` (`Shr`) or `>=` (`GtEq`) if needed.
    pub(super) fn expect_generic_gt(&mut self, msg: &str) -> Option<Span> {
        if self.check(&TokenKind::Gt) {
            return Some(self.bump().span);
        }
        if self.check(&TokenKind::Shr) {
            let sp = self.tokens[self.pos].span;
            self.tokens[self.pos].kind = TokenKind::Gt;
            self.tokens[self.pos].span.start += 1;
            return Some(Span::new(sp.file_id, sp.start, sp.start + 1));
        }
        if self.check(&TokenKind::GtEq) {
            let sp = self.tokens[self.pos].span;
            self.tokens[self.pos].kind = TokenKind::Eq;
            self.tokens[self.pos].span.start += 1;
            return Some(Span::new(sp.file_id, sp.start, sp.start + 1));
        }
        let tok = self.peek().clone();
        self.diagnostics.push(Diagnostic::error(
            format!("{msg}, found `{:?}`", tok.kind),
            tok.span,
        ));
        None
    }

    /// Parses an optional generic parameter list `<T, U, const N: u8>`.
    pub(super) fn parse_optional_generic_params(&mut self) -> Option<Vec<GenericParam>> {
        if !self.eat(&TokenKind::Lt) {
            return Some(Vec::new());
        }
        let mut params = Vec::new();
        while !self.check(&TokenKind::Gt)
            && !self.check(&TokenKind::Shr)
            && !self.check(&TokenKind::Eof)
        {
            if self.eat(&TokenKind::Const) {
                let (name, span) = self.expect_ident("expected const generic parameter name")?;
                self.expect(&TokenKind::Colon, "expected `:` after const generic name")?;
                let (ty, _) = self.expect_ident("expected integer type for const generic")?;
                params.push(GenericParam::Const { name, ty, span });
            } else {
                let (name, span) = self.expect_ident("expected generic type parameter name")?;
                params.push(GenericParam::Type { name, span });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_generic_gt("expected `>` after generic parameters")?;
        Some(params)
    }

    /// Parses a generic argument list `<u8, 16, (N + 7) / 8>` after `<` has been consumed.
    pub(super) fn parse_generic_args_after_lt(&mut self) -> Option<Vec<GenericArg>> {
        let mut args = Vec::new();
        while !self.check(&TokenKind::Gt)
            && !self.check(&TokenKind::Shr)
            && !self.check(&TokenKind::GtEq)
            && !self.check(&TokenKind::Eof)
        {
            let arg = if self.starts_const_generic_arg() {
                GenericArg::Const(self.parse_const_ast_expr(0)?)
            } else {
                GenericArg::Type(self.parse_type()?)
            };
            args.push(arg);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect_generic_gt("expected `>` after generic arguments")?;
        Some(args)
    }

    fn starts_const_generic_arg(&self) -> bool {
        match self.peek_kind() {
            TokenKind::IntLit { .. } | TokenKind::Minus | TokenKind::LParen => true,
            TokenKind::Ident(name) => {
                if name == "enum_count" && matches!(self.peek_at(1), TokenKind::ColonColon) {
                    return true;
                }
                matches!(
                    self.peek_at(1),
                    TokenKind::Plus
                        | TokenKind::Minus
                        | TokenKind::Star
                        | TokenKind::Slash
                        | TokenKind::Percent
                        | TokenKind::Amp
                        | TokenKind::Pipe
                        | TokenKind::Caret
                        | TokenKind::Shl
                )
            }
            _ => false,
        }
    }

    /// Parses a lightweight constant integer expression for array lengths and const generic args.
    pub(super) fn parse_const_ast_expr(&mut self, min_prec: u8) -> Option<ConstAstExpr> {
        let mut lhs = match self.peek_kind().clone() {
            TokenKind::IntLit { value, .. } => {
                self.bump();
                ConstAstExpr::Int(value as i64)
            }
            TokenKind::Minus => {
                self.bump();
                let inner = self.parse_const_ast_expr(10)?;
                ConstAstExpr::Neg(Box::new(inner))
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_const_ast_expr(0)?;
                self.expect(&TokenKind::RParen, "expected `)` in const expression")?;
                inner
            }
            TokenKind::Ident(name) => {
                self.bump();
                if name == "enum_count"
                    && self.check(&TokenKind::ColonColon)
                    && matches!(self.peek_at(1), TokenKind::Lt)
                {
                    self.bump(); // ::
                    self.bump(); // <
                    let ty = self.parse_type()?;
                    self.expect_generic_gt("expected `>` after `enum_count` type argument")?;
                    self.expect(&TokenKind::LParen, "expected `(` after `enum_count::<E>`")?;
                    self.expect(&TokenKind::RParen, "expected `)` after `enum_count::<E>(`")?;
                    ConstAstExpr::EnumCount(Box::new(ty))
                } else {
                    ConstAstExpr::Name(name)
                }
            }
            other => {
                let sp = self.peek().span;
                self.diagnostics.push(Diagnostic::error(
                    format!("expected constant integer expression, found `{other:?}`"),
                    sp,
                ));
                return None;
            }
        };

        loop {
            let (op, prec) = match self.peek_kind() {
                TokenKind::Pipe => (BinOp::BitOr, 1),
                TokenKind::Caret => (BinOp::BitXor, 2),
                TokenKind::Amp => (BinOp::BitAnd, 3),
                TokenKind::Shl => (BinOp::Shl, 4),
                TokenKind::Plus => (BinOp::Add, 5),
                TokenKind::Minus => (BinOp::Sub, 5),
                TokenKind::Star => (BinOp::Mul, 6),
                TokenKind::Slash => (BinOp::Div, 6),
                TokenKind::Percent => (BinOp::Rem, 6),
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            self.bump();
            let rhs = self.parse_const_ast_expr(prec + 1)?;
            lhs = ConstAstExpr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Some(lhs)
    }
}
