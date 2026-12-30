//! Lowering of boolean conditions into control-flow jumps.

use super::super::*;

impl<'a> FnLowerer<'a> {
    /// Lowers a boolean condition directly into control-flow jumps (`then_bb` / `else_bb`),
    /// eliminating `__logic_tmp` materialization for short-circuit `&&`, `||`, and `!`.
    pub(in crate::check) fn lower_cond(
        &mut self,
        expr: &Expr,
        then_bb: BlockId,
        else_bb: BlockId,
        err_msg: &str,
        err_span: Span,
    ) {
        self.lower_cond_with_hint(expr, then_bb, else_bb, err_msg, err_span, None);
    }

    fn lower_cond_with_hint(
        &mut self,
        expr: &Expr,
        then_bb: BlockId,
        else_bb: BlockId,
        err_msg: &str,
        err_span: Span,
        hint: Option<BranchHint>,
    ) {
        match &expr.kind {
            ExprKind::Call { callee, args } if matches!(&callee.kind, ExprKind::Ident(n) if n == "likely" || n == "unlikely") =>
            {
                let name = match &callee.kind {
                    ExprKind::Ident(n) => n.as_str(),
                    _ => unreachable!(),
                };
                if args.len() != 1 {
                    self.checker.error(
                        format!("`{name}()` expects exactly 1 `bool` argument"),
                        expr.span,
                    );
                    return;
                }
                let h = if name == "likely" {
                    BranchHint::Likely
                } else {
                    BranchHint::Unlikely
                };
                self.lower_cond_with_hint(&args[0], then_bb, else_bb, err_msg, err_span, Some(h));
            }
            ExprKind::Binary {
                op: BinOp::And,
                lhs,
                rhs,
                ..
            } => {
                let rhs_bb = self.new_block();
                self.lower_cond_with_hint(
                    lhs,
                    rhs_bb,
                    else_bb,
                    "logical operator requires `bool`",
                    lhs.span,
                    hint,
                );
                self.cur_bb = rhs_bb;
                self.lower_cond_with_hint(
                    rhs,
                    then_bb,
                    else_bb,
                    "logical operator requires `bool`",
                    rhs.span,
                    hint,
                );
            }
            ExprKind::Binary {
                op: BinOp::Or,
                lhs,
                rhs,
                ..
            } => {
                let rhs_bb = self.new_block();
                let lhs_hint = match hint {
                    Some(BranchHint::Unlikely) => Some(BranchHint::Unlikely),
                    _ => None,
                };
                self.lower_cond_with_hint(
                    lhs,
                    then_bb,
                    rhs_bb,
                    "logical operator requires `bool`",
                    lhs.span,
                    lhs_hint,
                );
                self.cur_bb = rhs_bb;
                self.lower_cond_with_hint(
                    rhs,
                    then_bb,
                    else_bb,
                    "logical operator requires `bool`",
                    rhs.span,
                    hint,
                );
            }
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => {
                self.lower_cond_with_hint(
                    inner,
                    else_bb,
                    then_bb,
                    err_msg,
                    err_span,
                    hint.map(BranchHint::inverted),
                );
            }
            ExprKind::Binary {
                op: op @ (BinOp::Eq | BinOp::Ne),
                mode,
                lhs,
                rhs,
            } if !matches!(&lhs.kind, ExprKind::Path(p) if p.as_slice() == ["Handle", "NONE"]) => {
                if let Some(left) = self.lower_expr(lhs, None) {
                    if let IrType::Array { elem, len } = left.1.clone() {
                        self.lower_array_eq_cond_from_lhs(
                            left.0,
                            (&elem, len),
                            rhs,
                            *op == BinOp::Ne,
                            (then_bb, else_bb),
                            expr.span,
                        );
                    } else if let IrType::Struct(sid) = left.1
                        && self.checker.bit_structs.contains_key(&sid)
                    {
                        let lvol = self.expr_is_volatile_place(lhs);
                        self.lower_bits_eq_cond_from_lhs(
                            left.0,
                            lvol,
                            sid,
                            rhs,
                            *op == BinOp::Ne,
                            (then_bb, else_bb),
                            hint,
                            expr.span,
                        );
                    } else if let Some(right) = self.lower_expr(rhs, Some(&left.1))
                        && let Some((cval, cty)) =
                            self.finish_binary_expr(left, right, *op, *mode, expr.span)
                    {
                        if cty != IrType::Bool {
                            self.checker.error(err_msg, err_span);
                        }
                        if let Some(h) = hint {
                            let cur = self.cur_bb;
                            self.func_mut().branch_hints.insert(cur, h);
                        }
                        self.set_term(Terminator::Branch {
                            cond: cval,
                            then_bb,
                            else_bb,
                        });
                    }
                }
            }
            _ => {
                if let Some((cval, cty)) = self.lower_expr(expr, Some(&IrType::Bool)) {
                    if cty != IrType::Bool {
                        self.checker.error(err_msg, err_span);
                    }
                    if let Some(h) = hint {
                        let cur = self.cur_bb;
                        self.func_mut().branch_hints.insert(cur, h);
                    }
                    self.set_term(Terminator::Branch {
                        cond: cval,
                        then_bb,
                        else_bb,
                    });
                }
            }
        }
    }
}
