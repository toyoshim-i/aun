//! Level-1 reference return validation and AD-3 active borrow tracking.

use super::*;

impl<'a> FnLowerer<'a> {
    /// Infers the concrete `IrType` of a place/receiver expression without emitting IR,
    /// used to resolve Level-1 reference-returning method calls during borrow provenance analysis.
    pub(in crate::check) fn peek_expr_ty(&self, expr: &Expr) -> Option<IrType> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name) {
                    return Some(v.ty);
                }
                if let Some((_, ty, _)) = self.checker.global_ids.get(name) {
                    return Some(ty.clone());
                }
                if let Some((mid, Some(sid), _)) = self.machine_ctx
                    && let Some((_, ty, _)) =
                        self.checker.state_globals.get(&(mid, sid, name.clone()))
                {
                    return Some(ty.clone());
                }
                None
            }
            ExprKind::Deref(inner) => match self.peek_expr_ty(inner)? {
                IrType::Ref { inner, .. } | IrType::VolatileRef { inner, .. } => Some(*inner),
                _ => None,
            },
            ExprKind::Ref { mutable, expr } => {
                let inner = self.peek_expr_ty(expr)?;
                Some(IrType::Ref {
                    mutable: *mutable,
                    inner: Box::new(inner),
                })
            }
            ExprKind::Field { base, field } => {
                let mut base_ty = self.peek_expr_ty(base)?;
                while let IrType::Ref { inner, .. } = base_ty {
                    base_ty = *inner;
                }
                match base_ty {
                    IrType::Struct(sid) => self
                        .checker
                        .program
                        .structs
                        .get(sid as usize)?
                        .fields
                        .iter()
                        .find(|(f, _, _)| f == field)
                        .map(|(_, ty, _)| ty.clone())
                        .or_else(|| {
                            let bits = self.checker.bit_structs.get(&sid)?;
                            bits.iter().find(|b| &b.name == field).map(|b| b.ty.clone())
                        }),
                    IrType::Machine(mid) => self
                        .checker
                        .program
                        .machines
                        .get(mid as usize)?
                        .shared_fields
                        .iter()
                        .find(|(f, _, _)| f == field)
                        .map(|(_, ty, _)| ty.clone()),
                    _ => None,
                }
            }
            ExprKind::Index { base, .. } => {
                let mut base_ty = self.peek_expr_ty(base)?;
                while let IrType::Ref { inner, .. } = base_ty {
                    base_ty = *inner;
                }
                match base_ty {
                    IrType::Array { elem, .. }
                    | IrType::Slice { elem, .. }
                    | IrType::ConstSlice(elem) => Some(*elem),
                    _ => None,
                }
            }
            ExprKind::Call { callee, .. } => {
                if let ExprKind::Ident(fname) = &callee.kind {
                    return self.checker.fn_sigs.get(fname).map(|s| s.ret_ty.clone());
                }
                None
            }
            ExprKind::MethodCall {
                receiver, method, ..
            } => {
                let mut rty = self.peek_expr_ty(receiver)?;
                while let IrType::Ref { inner, .. } = rty {
                    rty = *inner;
                }
                match rty {
                    IrType::Pool { elem, .. } if method == "get" || method == "get_mut" => {
                        Some(IrType::Ref {
                            mutable: method == "get_mut",
                            inner: elem,
                        })
                    }
                    IrType::Struct(sid) => {
                        let sname = &self.checker.program.structs[sid as usize].name;
                        let mangled = format!("{sname}::{method}");
                        self.checker.fn_sigs.get(&mangled).map(|s| s.ret_ty.clone())
                    }
                    IrType::Machine(mid) => {
                        let mname = &self.checker.program.machines[mid as usize].name;
                        let mangled = format!("{mname}::{method}");
                        self.checker.fn_sigs.get(&mangled).map(|s| s.ret_ty.clone())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(in crate::check) fn extract_borrow_places(&self, expr: &Expr) -> Vec<BorrowPlace> {
        match &expr.kind {
            ExprKind::Ref { mutable, expr } => {
                let mut places = self.extract_place_paths(expr);
                for p in &mut places {
                    p.mutable = *mutable;
                }
                places
            }
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name) {
                    if let Some(aliases) = self.ref_aliases.get(&v.slot) {
                        return aliases.clone();
                    }
                    match v.ty {
                        IrType::Ref { mutable, .. }
                        | IrType::Slice { mutable, .. }
                        | IrType::VolatileRef { mutable, .. } => {
                            return vec![BorrowPlace {
                                root: name.clone(),
                                fields: Vec::new(),
                                mutable,
                            }];
                        }
                        _ => {}
                    }
                }
                Vec::new()
            }
            ExprKind::Call { callee, args } => {
                if let ExprKind::Ident(fname) = &callee.kind
                    && let Some(sig) = self.checker.fn_sigs.get(fname)
                    && let Some(&(param_idx, _, ret_mut)) =
                        self.checker.fn_ref_return_param.get(&sig.id)
                    && let Some(arg) = args.get(param_idx)
                {
                    let mut places = self.extract_borrow_places(arg);
                    for p in &mut places {
                        p.mutable = ret_mut;
                    }
                    return places;
                }
                Vec::new()
            }
            ExprKind::MethodCall {
                receiver, method, ..
            } => {
                let Some(mut rty) = self.peek_expr_ty(receiver) else {
                    return Vec::new();
                };
                while let IrType::Ref { inner, .. } = rty {
                    rty = *inner;
                }
                match rty {
                    IrType::Pool { .. } if method == "get" || method == "get_mut" => {
                        let mut places = self.extract_place_paths(receiver);
                        let is_mut = method == "get_mut";
                        for p in &mut places {
                            p.mutable = is_mut;
                        }
                        places
                    }
                    IrType::Struct(sid) => {
                        let sname = &self.checker.program.structs[sid as usize].name;
                        let mangled = format!("{sname}::{method}");
                        if let Some(sig) = self.checker.fn_sigs.get(&mangled)
                            && let Some(&(_, _, ret_mut)) =
                                self.checker.fn_ref_return_param.get(&sig.id)
                        {
                            let mut places = self.extract_place_paths(receiver);
                            for p in &mut places {
                                p.mutable = ret_mut;
                            }
                            return places;
                        }
                        Vec::new()
                    }
                    IrType::Machine(mid) => {
                        let mname = &self.checker.program.machines[mid as usize].name;
                        let mangled = format!("{mname}::{method}");
                        if let Some(sig) = self.checker.fn_sigs.get(&mangled)
                            && let Some(&(_, _, ret_mut)) =
                                self.checker.fn_ref_return_param.get(&sig.id)
                        {
                            let mut places = self.extract_place_paths(receiver);
                            for p in &mut places {
                                p.mutable = ret_mut;
                            }
                            return places;
                        }
                        Vec::new()
                    }
                    _ => Vec::new(),
                }
            }
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                let mut places = Vec::new();
                if let Some(t) = &then_block.tail {
                    places.extend(self.extract_borrow_places(t));
                }
                if let Some(e) = else_branch {
                    places.extend(self.extract_borrow_places(e));
                }
                places
            }
            ExprKind::Match { arms, .. } => {
                let mut places = Vec::new();
                for (_, body) in arms {
                    places.extend(self.extract_borrow_places(body));
                }
                places
            }
            ExprKind::Block(b)
            | ExprKind::Unsafe { body: b }
            | ExprKind::Critical { body: b }
            | ExprKind::WithBank { body: b, .. } => b
                .tail
                .as_ref()
                .map(|t| self.extract_borrow_places(t))
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    pub(in crate::check) fn extract_place_paths(&self, expr: &Expr) -> Vec<BorrowPlace> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name)
                    && let Some(aliases) = self.ref_aliases.get(&v.slot)
                {
                    return aliases.clone();
                }
                vec![BorrowPlace {
                    root: name.clone(),
                    fields: Vec::new(),
                    mutable: false,
                }]
            }
            ExprKind::Field { base, field } => {
                let mut ps = self.extract_place_paths(base);
                for p in &mut ps {
                    p.fields.push(field.clone());
                }
                ps
            }
            ExprKind::Deref(inner)
            | ExprKind::SliceIndex { base: inner, .. }
            | ExprKind::Index { base: inner, .. } => self.extract_place_paths(inner),
            ExprKind::MethodCall { .. } | ExprKind::Call { .. } => self.extract_borrow_places(expr),
            _ => Vec::new(),
        }
    }

    /// Validates that a returned reference expression in a Level-1 reference-returning function
    /// derives exclusively from the function's sole input reference parameter (no dangling locals
    /// or static references).
    pub(in crate::check) fn validate_ref_return_expr(&mut self, expr: &Expr, span: Span) {
        let fid = self.func().id;
        let Some((_, expected_root, _)) = self.checker.fn_ref_return_param.get(&fid).cloned()
        else {
            return;
        };
        if !self.expr_derives_from_param(expr, &expected_root) {
            self.checker.error(
                format!(
                    "dangling reference: returned reference must derive from parameter `{expected_root}` (AD-3)"
                ),
                span,
            );
        }
    }

    fn expr_derives_from_param(&self, expr: &Expr, expected_root: &str) -> bool {
        match &expr.kind {
            ExprKind::Transit { .. } => true,
            ExprKind::If {
                then_block,
                else_branch,
                ..
            } => {
                let then_ok = then_block
                    .tail
                    .as_ref()
                    .is_none_or(|t| self.expr_derives_from_param(t, expected_root));
                let else_ok = else_branch
                    .as_ref()
                    .is_none_or(|e| self.expr_derives_from_param(e, expected_root));
                then_ok && else_ok
            }
            ExprKind::Match { arms, .. } => arms
                .iter()
                .all(|(_, body)| self.expr_derives_from_param(body, expected_root)),
            ExprKind::Block(b)
            | ExprKind::Unsafe { body: b }
            | ExprKind::Critical { body: b }
            | ExprKind::WithBank { body: b, .. } => b
                .tail
                .as_ref()
                .is_none_or(|t| self.expr_derives_from_param(t, expected_root)),
            _ => {
                let places = self.extract_borrow_places(expr);
                !places.is_empty() && places.iter().all(|p| p.root == expected_root)
            }
        }
    }

    /// Drops local reference borrows from `active_ref_borrows` whose variable name is no longer
    /// referenced in the remaining statements, block tail, or any enclosing loop body.
    pub(in crate::check) fn prune_dead_active_borrows(
        &mut self,
        remaining_stmts: &[Stmt],
        remaining_tail: Option<&Expr>,
    ) {
        self.active_ref_borrows.retain(|(name, _, _)| {
            stmts_mention_ident(remaining_stmts, name)
                || remaining_tail.is_some_and(|t| expr_mentions_ident(t, name))
                || self
                    .loop_body_stack
                    .iter()
                    .any(|body| stmts_mention_ident(body, name))
        });
    }

    /// Checks whether accessing/borrowing `accessed` conflicts with any currently live local
    /// reference borrow in `active_ref_borrows`.
    pub(in crate::check) fn check_active_borrow_conflict(
        &mut self,
        accessed: &BorrowPlace,
        span: Span,
        exclude_slot: Option<SlotId>,
    ) {
        for (ref_name, slot, places) in &self.active_ref_borrows {
            if exclude_slot == Some(*slot) {
                continue;
            }
            if places.iter().any(|ap| ap.conflicts_with(accessed)) {
                self.checker.error(
                    format!(
                        "aliasing violation: cannot borrow or mutate `{}` while active reference `{ref_name}` is still in use (AD-3)",
                        accessed.root
                    ),
                    span,
                );
                return;
            }
        }
    }

    /// Returns the root local `SlotId` if `expr` accesses directly through a local reference
    /// variable (e.g., `*r`, `r.field`, `r[i]`, `&*r`), so accesses through `r` itself are not
    /// flagged as conflicting with `r`'s own borrow entry.
    pub(in crate::check) fn direct_ref_var_slot(&self, expr: &Expr) -> Option<SlotId> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                let v = self.lookup_var(name)?;
                self.ref_aliases.contains_key(&v.slot).then_some(v.slot)
            }
            ExprKind::Deref(inner)
            | ExprKind::Field { base: inner, .. }
            | ExprKind::Index { base: inner, .. }
            | ExprKind::SliceIndex { base: inner, .. }
            | ExprKind::Ref { expr: inner, .. } => self.direct_ref_var_slot(inner),
            _ => None,
        }
    }
}

pub(in crate::check) fn stmts_mention_ident(stmts: &[Stmt], name: &str) -> bool {
    stmts.iter().any(|s| stmt_mentions_ident(s, name))
}

fn block_mentions_ident(b: &Block, name: &str) -> bool {
    stmts_mention_ident(&b.stmts, name)
        || b.tail
            .as_ref()
            .is_some_and(|t| expr_mentions_ident(t, name))
}

fn stmt_mentions_ident(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Let { init, .. } | Stmt::LetConcat { init, .. } => expr_mentions_ident(init, name),
        Stmt::Assign { target, value, .. } => {
            expr_mentions_ident(target, name) || expr_mentions_ident(value, name)
        }
        Stmt::Expr(e) => expr_mentions_ident(e, name),
        Stmt::Return(e, _) => e.as_ref().is_some_and(|e| expr_mentions_ident(e, name)),
        Stmt::While { cond, body, .. } => {
            expr_mentions_ident(cond, name) || block_mentions_ident(body, name)
        }
        Stmt::Loop { body, .. } => block_mentions_ident(body, name),
        Stmt::For {
            start, end, body, ..
        } => {
            expr_mentions_ident(start, name)
                || expr_mentions_ident(end, name)
                || block_mentions_ident(body, name)
        }
        Stmt::ForPool { pool, body, .. } => {
            expr_mentions_ident(pool, name) || block_mentions_ident(body, name)
        }
        Stmt::ForIterable { iterable, body, .. } => {
            expr_mentions_ident(iterable, name) || block_mentions_ident(body, name)
        }
        Stmt::ForBcd { value, body, .. } => {
            expr_mentions_ident(value, name) || block_mentions_ident(body, name)
        }
        Stmt::ForBank { body, .. } => block_mentions_ident(body, name),
        Stmt::Break(_) | Stmt::Continue(_) => false,
    }
}

pub(in crate::check) fn expr_mentions_ident(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(n) => n == name,
        ExprKind::Unary { expr, .. }
        | ExprKind::Cast { expr, .. }
        | ExprKind::Ref { expr, .. }
        | ExprKind::Deref(expr)
        | ExprKind::IsState { expr, .. } => expr_mentions_ident(expr, name),
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_ident(lhs, name) || expr_mentions_ident(rhs, name)
        }
        ExprKind::Call { callee, args } => {
            expr_mentions_ident(callee, name) || args.iter().any(|a| expr_mentions_ident(a, name))
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_mentions_ident(receiver, name) || args.iter().any(|a| expr_mentions_ident(a, name))
        }
        ExprKind::Field { base, .. } => expr_mentions_ident(base, name),
        ExprKind::Index { base, index } => {
            expr_mentions_ident(base, name) || expr_mentions_ident(index, name)
        }
        ExprKind::SliceIndex {
            base, start, end, ..
        } => {
            expr_mentions_ident(base, name)
                || start.as_ref().is_some_and(|s| expr_mentions_ident(s, name))
                || end.as_ref().is_some_and(|e| expr_mentions_ident(e, name))
        }
        ExprKind::StructLit { fields, rest, .. } => {
            fields.iter().any(|(_, e)| expr_mentions_ident(e, name))
                || match rest {
                    StructLitRest::Base(b) => expr_mentions_ident(b, name),
                    _ => false,
                }
        }
        ExprKind::ArrayLit(es) | ExprKind::Concat(es) => {
            es.iter().any(|e| expr_mentions_ident(e, name))
        }
        ExprKind::ArrayRepeat { val, .. } => expr_mentions_ident(val, name),
        ExprKind::Match { scrutinee, arms } => {
            expr_mentions_ident(scrutinee, name)
                || arms.iter().any(|(_, body)| expr_mentions_ident(body, name))
        }
        ExprKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            expr_mentions_ident(cond, name)
                || block_mentions_ident(then_block, name)
                || else_branch
                    .as_ref()
                    .is_some_and(|e| expr_mentions_ident(e, name))
        }
        ExprKind::Block(b)
        | ExprKind::WithBank { body: b, .. }
        | ExprKind::Critical { body: b }
        | ExprKind::Unsafe { body: b } => block_mentions_ident(b, name),
        ExprKind::Transit { fields, .. } => {
            fields.iter().any(|(_, e)| expr_mentions_ident(e, name))
        }
        _ => false,
    }
}
