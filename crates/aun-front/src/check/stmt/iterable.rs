//! Scalar-state `#[iterable]` `for` loop lowering.

use super::super::*;

impl<'a> FnLowerer<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_for_iterable(
        &mut self,
        var: &str,
        iterable: &Expr,
        by_ref_mut: bool,
        body: &Block,
        max_iters: Option<u32>,
        unroll_pct: Option<u8>,
        span: Span,
    ) {
        let mut rty = match self.peek_expr_ty(iterable) {
            Some(t) => t,
            None => {
                self.checker.error(
                    "`for ... in <expr>` requires a range, pool, BCD digits, or `#[iterable]` struct",
                    span,
                );
                return;
            }
        };
        while let IrType::Ref { inner, .. } = rty {
            rty = *inner;
        }
        let IrType::Struct(sid) = rty else {
            self.checker
                .error(format!("type `{rty:?}` is not `#[iterable]`"), span);
            return;
        };
        let sname = self.checker.program.structs[sid as usize].name.clone();
        if !self.checker.iterable_structs.contains(&sname) {
            self.checker.error(
                format!("struct `{sname}` does not have an `#[iterable]` impl block"),
                span,
            );
            return;
        }
        let getter = if by_ref_mut {
            "__iter_get_mut"
        } else {
            "__iter_get"
        };
        let uid = self.func().next_val;
        let st_name = format!("__iter_st_{uid}");
        let cur_name = format!("__iter_cur_{uid}");
        let st_ident = Expr {
            kind: ExprKind::Ident(st_name.clone()),
            span,
        };
        let cur_ident = Expr {
            kind: ExprKind::Ident(cur_name.clone()),
            span,
        };
        let init_call = Expr {
            kind: ExprKind::MethodCall {
                receiver: Box::new(iterable.clone()),
                method: "__iter_init".to_string(),
                args: Vec::new(),
            },
            span,
        };
        let has_call = Expr {
            kind: ExprKind::MethodCall {
                receiver: Box::new(iterable.clone()),
                method: "__iter_has".to_string(),
                args: vec![st_ident.clone()],
            },
            span,
        };
        let next_call = Expr {
            kind: ExprKind::MethodCall {
                receiver: Box::new(iterable.clone()),
                method: "__iter_next".to_string(),
                args: vec![cur_ident.clone()],
            },
            span,
        };
        let get_call = Expr {
            kind: ExprKind::MethodCall {
                receiver: Box::new(iterable.clone()),
                method: getter.to_string(),
                args: vec![cur_ident.clone()],
            },
            span,
        };

        let mut while_stmts = vec![
            Stmt::Let {
                mutable: false,
                name: cur_name,
                ty: None,
                space: None,
                init: st_ident.clone(),
                span,
            },
            Stmt::Assign {
                target: st_ident,
                op: AssignOp::Assign,
                value: next_call,
                span,
            },
            Stmt::Let {
                mutable: false,
                name: var.to_string(),
                ty: None,
                space: None,
                init: get_call,
                span,
            },
        ];
        while_stmts.extend(body.stmts.clone());
        let while_body = Block {
            stmts: while_stmts,
            tail: body.tail.clone(),
            span: body.span,
        };
        let outer = Block {
            stmts: vec![
                Stmt::Let {
                    mutable: true,
                    name: st_name,
                    ty: None,
                    space: None,
                    init: init_call,
                    span,
                },
                Stmt::While {
                    cond: has_call,
                    body: while_body,
                    max_iters,
                    unroll_pct,
                    span,
                },
            ],
            tail: None,
            span,
        };
        self.lower_block(&outer, None);
    }
}
