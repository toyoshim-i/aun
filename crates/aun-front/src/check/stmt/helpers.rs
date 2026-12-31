use super::super::*;

pub(super) fn same_pure_index_expr(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (
            ExprKind::IntLit {
                value: x,
                suffix: sx,
            },
            ExprKind::IntLit {
                value: y,
                suffix: sy,
            },
        ) => x == y && sx == sy,
        _ => same_pure_place(a, b),
    }
}

pub(super) fn same_pure_place(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::Ident(x), ExprKind::Ident(y)) => x == y,
        (
            ExprKind::Field {
                base: ba,
                field: fa,
            },
            ExprKind::Field {
                base: bb,
                field: fb,
            },
        ) => fa == fb && same_pure_place(ba, bb),
        (
            ExprKind::Index {
                base: ba,
                index: ia,
            },
            ExprKind::Index {
                base: bb,
                index: ib,
            },
        ) => same_pure_place(ba, bb) && same_pure_index_expr(ia, ib),
        (ExprKind::Deref(da), ExprKind::Deref(db)) => same_pure_place(da, db),
        _ => false,
    }
}

pub(super) fn is_recursion_budget_ok_call(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Call { callee, args }
            if args.is_empty() && matches!(&callee.kind, ExprKind::Ident(n) if n == "recursion_budget_ok")
    )
}

pub(in crate::check) fn expr_has_fn_call(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { .. } | ExprKind::MethodCall { .. } => true,
        ExprKind::Unary { expr: inner, .. }
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::Ref { expr: inner, .. }
        | ExprKind::Deref(inner)
        | ExprKind::Field { base: inner, .. }
        | ExprKind::BcdFrom { bytes: inner, .. }
        | ExprKind::IsState { expr: inner, .. } => expr_has_fn_call(inner),
        ExprKind::Binary { lhs, rhs, .. } => expr_has_fn_call(lhs) || expr_has_fn_call(rhs),
        ExprKind::Index { base, index } => expr_has_fn_call(base) || expr_has_fn_call(index),
        ExprKind::SliceIndex {
            base, start, end, ..
        } => {
            expr_has_fn_call(base)
                || start.as_deref().is_some_and(expr_has_fn_call)
                || end.as_deref().is_some_and(expr_has_fn_call)
        }
        ExprKind::StructLit { fields, rest, .. } => {
            fields.iter().any(|(_, e)| expr_has_fn_call(e))
                || matches!(rest, StructLitRest::Base(b) if expr_has_fn_call(b))
        }
        ExprKind::ArrayLit(es) | ExprKind::Concat(es) => es.iter().any(expr_has_fn_call),
        ExprKind::ArrayRepeat { val, .. } => expr_has_fn_call(val),
        ExprKind::Match { scrutinee, arms } => {
            expr_has_fn_call(scrutinee) || arms.iter().any(|(_, b)| expr_has_fn_call(b))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_has_fn_call(cond)
                || block_has_fn_call(then_block)
                || else_branch.as_deref().is_some_and(expr_has_fn_call)
        }
        ExprKind::Block(b)
        | ExprKind::WithBank { body: b, .. }
        | ExprKind::Critical { body: b }
        | ExprKind::Unsafe { body: b } => block_has_fn_call(b),
        ExprKind::Transit { fields, .. } => fields.iter().any(|(_, e)| expr_has_fn_call(e)),
        _ => false,
    }
}

pub(super) fn block_has_fn_call(block: &Block) -> bool {
    block.stmts.iter().any(|s| match s {
        Stmt::Let { init, .. } | Stmt::LetConcat { init, .. } => expr_has_fn_call(init),
        Stmt::Assign { target, value, .. } => expr_has_fn_call(target) || expr_has_fn_call(value),
        Stmt::Return(e, _) => e.as_ref().is_some_and(expr_has_fn_call),
        Stmt::Expr(e) => expr_has_fn_call(e),
        Stmt::While { cond, body, .. } => expr_has_fn_call(cond) || block_has_fn_call(body),
        Stmt::Loop { body, .. } => block_has_fn_call(body),
        Stmt::For { body, .. }
        | Stmt::ForBcd { body, .. }
        | Stmt::ForPool { body, .. }
        | Stmt::ForIterable { body, .. }
        | Stmt::ForBank { body, .. } => block_has_fn_call(body),
        Stmt::Break(_) | Stmt::Continue(_) => false,
    }) || block.tail.as_deref().is_some_and(expr_has_fn_call)
}

pub(super) fn block_unconditionally_returns_without_calls(block: &Block) -> bool {
    if block_has_fn_call(block) {
        return false;
    }
    block.stmts.iter().any(|s| matches!(s, Stmt::Return(..)))
}

/// Whether every path through `stmt` runs one of the transitions in `ending`.
pub(super) fn always_transits(stmt: &Stmt, ending: &[Span]) -> bool {
    fn block(b: &Block, ending: &[Span]) -> bool {
        b.stmts.last().is_some_and(|s| always_transits(s, ending))
            || b.tail.as_deref().is_some_and(|e| expr(e, ending))
    }
    fn expr(e: &Expr, ending: &[Span]) -> bool {
        match &e.kind {
            ExprKind::Transit { .. } | ExprKind::MethodCall { .. } => ending.contains(&e.span),
            ExprKind::Match { arms, .. } => {
                !arms.is_empty() && arms.iter().all(|(_, b)| expr(b, ending))
            }
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                block(then_block, ending) && else_branch.as_deref().is_some_and(|e| expr(e, ending))
            }
            ExprKind::Block(b)
            | ExprKind::WithBank { body: b, .. }
            | ExprKind::Critical { body: b }
            | ExprKind::Unsafe { body: b } => block(b, ending),
            _ => false,
        }
    }
    !ending.is_empty() && matches!(stmt, Stmt::Expr(e) if expr(e, ending))
}

pub(super) fn stmt_span(stmt: &Stmt) -> Span {
    match stmt {
        Stmt::Expr(e) => e.span,
        Stmt::Return(_, span)
        | Stmt::Break(span)
        | Stmt::Continue(span)
        | Stmt::LetConcat { span, .. }
        | Stmt::Let { span, .. }
        | Stmt::Assign { span, .. }
        | Stmt::While { span, .. }
        | Stmt::Loop { span, .. }
        | Stmt::For { span, .. }
        | Stmt::ForBcd { span, .. }
        | Stmt::ForPool { span, .. }
        | Stmt::ForIterable { span, .. }
        | Stmt::ForBank { span, .. } => *span,
    }
}
