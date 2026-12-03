use super::*;

fn same_pure_index_expr(a: &Expr, b: &Expr) -> bool {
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

fn same_pure_place(a: &Expr, b: &Expr) -> bool {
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

fn is_recursion_budget_ok_call(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Call { callee, args }
            if args.is_empty() && matches!(&callee.kind, ExprKind::Ident(n) if n == "recursion_budget_ok")
    )
}

fn expr_has_fn_call(expr: &Expr) -> bool {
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
        ExprKind::ArrayLit(es) => es.iter().any(expr_has_fn_call),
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
        ExprKind::Goto { fields, .. } => fields.iter().any(|(_, e)| expr_has_fn_call(e)),
        _ => false,
    }
}

fn block_has_fn_call(block: &Block) -> bool {
    block.stmts.iter().any(|s| match s {
        Stmt::Let { init, .. } => expr_has_fn_call(init),
        Stmt::Assign { target, value, .. } => expr_has_fn_call(target) || expr_has_fn_call(value),
        Stmt::Return(e, _) => e.as_ref().is_some_and(expr_has_fn_call),
        Stmt::Expr(e) => expr_has_fn_call(e),
        Stmt::While { cond, body, .. } => expr_has_fn_call(cond) || block_has_fn_call(body),
        Stmt::Loop { body, .. } => block_has_fn_call(body),
        Stmt::For { body, .. } | Stmt::ForBcd { body, .. } | Stmt::ForPool { body, .. } => {
            block_has_fn_call(body)
        }
        Stmt::Break(_) | Stmt::Continue(_) => false,
    }) || block.tail.as_deref().is_some_and(expr_has_fn_call)
}

fn block_unconditionally_returns_without_calls(block: &Block) -> bool {
    if block_has_fn_call(block) {
        return false;
    }
    block.stmts.iter().any(|s| matches!(s, Stmt::Return(..)))
}

fn extract_enforced_recursion_entry_guard<'a>(body: &'a Block) -> Option<&'a Block> {
    let first_expr = match body.stmts.first() {
        Some(Stmt::Expr(e)) => Some(e),
        _ => None,
    };
    let Expr {
        kind:
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            },
        ..
    } = first_expr?
    else {
        return None;
    };
    if let ExprKind::Unary {
        op: UnaryOp::Not,
        expr: inner,
    } = &cond.kind
        && is_recursion_budget_ok_call(inner)
        && else_branch.is_none()
        && block_unconditionally_returns_without_calls(then_block)
    {
        return Some(then_block);
    }
    None
}

impl<'a> FnLowerer<'a> {
    pub(super) fn emit_rdepth_exit(&mut self) {
        let Some((gid, _, entered_slot_opt)) = self.rdepth_active else {
            return;
        };
        let done_bb = if let Some(entered_slot) = entered_slot_opt {
            let entered = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: entered,
                slot: entered_slot,
                ty: IrType::Bool,
            });
            let dec_bb = self.new_block();
            let done_bb = self.new_block();
            self.set_term(Terminator::Branch {
                cond: entered,
                then_bb: dec_bb,
                else_bb: done_bb,
            });
            self.cur_bb = dec_bb;
            Some(done_bb)
        } else {
            None
        };
        let gaddr = self.fresh_val();
        self.emit(IrInst::AddrGlobal {
            dst: gaddr,
            global: gid,
        });
        let cur = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: cur,
            addr: gaddr,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        });
        let one = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: one,
            ty: IrType::Int(IntType::U8),
            val: 1,
        });
        let next = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: next,
            op: IrBinOp::Sub,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U8),
            lhs: cur,
            rhs: one,
            site_id: 0,
        });
        self.emit(IrInst::StorePtr {
            addr: gaddr,
            val: next,
            ty: IrType::Int(IntType::U8),
            volatile: false,
        });
        if let Some(done_bb) = done_bb {
            self.set_term(Terminator::Goto(done_bb));
            self.cur_bb = done_bb;
        }
    }

    pub(super) fn emit_return(&mut self, val: Option<ValueId>) {
        self.emit_rdepth_exit();
        self.set_term(Terminator::Return(val));
    }

    fn emit_load_sret_ptr(&mut self, sret_slot: SlotId, agg_ty: &IrType) -> ValueId {
        let ptr = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: ptr,
            slot: sret_slot,
            ty: IrType::Ref {
                mutable: true,
                inner: Box::new(agg_ty.clone()),
            },
        });
        ptr
    }

    pub(super) fn lower_fn(&mut self, f: &FnDecl) {
        self.unsafe_depth = usize::from(f.is_unsafe);
        self.fixed_rounding_trunc = false;
        for attr in &f.attrs {
            if attr.name == "fixed_rounding" {
                match attr.args.as_slice() {
                    [arg] if arg.trim() == "trunc" => self.fixed_rounding_trunc = true,
                    [arg] if arg.trim() == "floor" => self.fixed_rounding_trunc = false,
                    _ => self.checker.error(
                        "`#[fixed_rounding(...)]` expects `trunc` or `floor`",
                        attr.span,
                    ),
                }
            }
        }
        self.emit_param_range_asserts(f.span);
        let fid_for_rdepth = self.func().id;
        let mut rdepth_skip_first_stmt = false;
        if let Some(&(gid, max_depth)) = self.checker.reentrant_depth_globals.get(&fid_for_rdepth) {
            if let Some(reject_block) = extract_enforced_recursion_entry_guard(&f.body) {
                if let Some(b) = self.checker.program.reentrant_budgets.get_mut(&fid_for_rdepth) {
                    b.enforced = true;
                }
                let gaddr = self.fresh_val();
                self.emit(IrInst::AddrGlobal {
                    dst: gaddr,
                    global: gid,
                });
                let cur = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: cur,
                    addr: gaddr,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                });
                let lim = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: lim,
                    ty: IrType::Int(IntType::U8),
                    val: max_depth as i64,
                });
                let ok = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: ok,
                    op: IrBinOp::Lt,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs: cur,
                    rhs: lim,
                    site_id: 0,
                });
                let enter_bb = self.new_block();
                let reject_bb = self.new_block();
                self.set_term(Terminator::Branch {
                    cond: ok,
                    then_bb: enter_bb,
                    else_bb: reject_bb,
                });
                // Rejection branch: depth was NOT incremented, so returns do NOT decrement.
                self.cur_bb = reject_bb;
                self.rdepth_active = None;
                let _ = self.lower_block(reject_block, None);
                if !self.is_terminated() {
                    self.set_term(Terminator::Return(None));
                }
                // Enter branch: increment depth counter and mark active unconditionally.
                self.cur_bb = enter_bb;
                let gaddr2 = self.fresh_val();
                self.emit(IrInst::AddrGlobal {
                    dst: gaddr2,
                    global: gid,
                });
                let cur2 = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: cur2,
                    addr: gaddr2,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                });
                let one = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one,
                    ty: IrType::Int(IntType::U8),
                    val: 1,
                });
                let next = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::U8),
                    lhs: cur2,
                    rhs: one,
                    site_id: 0,
                });
                self.emit(IrInst::StorePtr {
                    addr: gaddr2,
                    val: next,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                });
                self.rdepth_active = Some((gid, max_depth, None));
                rdepth_skip_first_stmt = true;
            } else {
                let entered_slot =
                    self.alloc_local_slot("__aun_rdepth_entered".to_string(), IrType::Bool, true);
                let init_false = self.fresh_val();
                self.emit(IrInst::ConstBool {
                    dst: init_false,
                    val: false,
                });
                self.emit(IrInst::StoreLocal {
                    slot: entered_slot,
                    val: init_false,
                    ty: IrType::Bool,
                });
                self.rdepth_active = Some((gid, max_depth, Some(entered_slot)));
            }
        }
        // BCD values use the aggregate ABI but parameters retain value semantics.
        for p in &f.params {
            let ty = self.checker.resolve_type(&p.ty, p.span, true);
            if matches!(ty, IrType::Bcd { .. }) {
                let old = self.scopes[0][&p.name].slot;
                let src = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: src,
                    slot: old,
                    ty: IrType::Ref {
                        mutable: false,
                        inner: Box::new(ty.clone()),
                    },
                });
                let slot = self.alloc_local_slot(format!("__bcd_param_{}", p.name), ty.clone(), false);
                let dst = self.fresh_val();
                self.emit(IrInst::AddrLocal { dst, slot });
                self.emit_aggregate_copy_to_addr(dst, src, &ty);
                self.scopes[0].insert(
                    p.name.clone(),
                    VarInfo {
                        slot,
                        ty,
                        mutable: false,
                    },
                );
            }
        }
        let body_stmts = if rdepth_skip_first_stmt {
            &f.body.stmts[1..]
        } else {
            &f.body.stmts[..]
        };
        if let Some((sret_slot, agg_ty)) = self.sret.clone() {
            self.scopes.push(HashMap::new());
            for stmt in body_stmts {
                if self.is_terminated() {
                    break;
                }
                self.lower_stmt(stmt);
            }
            if !self.is_terminated() {
                match &f.body.tail {
                    Some(tail_expr) => {
                        let sret_ptr = self.emit_load_sret_ptr(sret_slot, &agg_ty);
                        let _ = self.lower_expr_into(tail_expr, sret_ptr, &agg_ty);
                        if !self.is_terminated() {
                            self.emit_return(None);
                        }
                    }
                    None => {
                        self.checker.error(
                            format!("function `{}` must return a value of type `{agg_ty:?}`", f.name),
                            f.span,
                        );
                        self.emit_return(None);
                    }
                }
            }
            self.scopes.pop();
            return;
        }
        let ret_ty = self.logical_ret_ty();
        let fid = self.func().id;
        let ret_range = self.checker.fn_ret_ranges.get(&fid).copied();
        let prev_exp_range = self.expected_range.replace(ret_range.unwrap_or(IntRange::new(0, 0)));
        if ret_range.is_none() {
            self.expected_range = None;
        }
        let tail = if rdepth_skip_first_stmt {
            let trimmed = Block {
                stmts: body_stmts.to_vec(),
                tail: f.body.tail.clone(),
                span: f.body.span,
            };
            self.lower_block(&trimmed, Some(&ret_ty))
        } else {
            self.lower_block(&f.body, Some(&ret_ty))
        };
        self.expected_range = prev_exp_range;
        if !self.is_terminated() {
            match tail {
                Some((val, ty)) => {
                    if ret_ty != IrType::Unit && ty != ret_ty && ty != IrType::Never {
                        self.checker.error(
                            format!("function `{}` returns `{ty:?}`, expected `{ret_ty:?}`", f.name),
                            f.span,
                        );
                    } else if ty != IrType::Never {
                        self.check_range_assign(val, &ret_ty, ret_range, f.span);
                    }
                    if ret_ty == IrType::Unit {
                        self.emit_return(None);
                    } else {
                        self.emit_return(Some(val));
                    }
                }
                None => {
                    if ret_ty != IrType::Unit {
                        self.checker.error(
                            format!("function `{}` must return a value of type `{ret_ty:?}`", f.name),
                            f.span,
                        );
                    }
                    self.emit_return(None);
                }
            }
        }
    }

    pub(super) fn lower_block(&mut self, block: &Block, expected: Option<&IrType>) -> Option<(ValueId, IrType)> {
        self.scopes.push(HashMap::new());
        for stmt in &block.stmts {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt);
        }
        let res = if !self.is_terminated() {
            block
                .tail
                .as_ref()
                .and_then(|e| self.lower_expr(e, expected))
        } else {
            None
        };
        self.scopes.pop();
        res
    }

    /// Lowers `X = X as| T in lo..=hi` on a non-volatile memory place `X` of integer
    /// type `T` by sinking the store into the clamping branch(es), avoiding an
    /// unconditional store-back and value-copy detour when `X` is already in range (#178).
    fn try_lower_inplace_saturating_assign(
        &mut self,
        target: &Expr,
        addr: ValueId,
        target_ty: &IrType,
        field_range: Option<IntRange>,
        value: &Expr,
        span: Span,
    ) -> bool {
        let IrType::Int(to_it) = *target_ty else {
            return false;
        };
        let ExprKind::Cast {
            expr: src_expr,
            ty: cast_ty,
            mode: CastMode::Saturating,
        } = &value.kind
        else {
            return false;
        };
        if !same_pure_place(target, src_expr) {
            return false;
        }
        let (resolved_ty, resolved_range) =
            self.checker.resolve_type_with_range(cast_ty, value.span, true);
        if resolved_ty != *target_ty {
            return false;
        }
        let tr = resolved_range.unwrap_or_else(|| IntRange::full(to_it));
        if let Some(req) = field_range
            && (tr.min < req.min || tr.max > req.max)
        {
            return false;
        }
        let from_range = field_range.unwrap_or_else(|| IntRange::full(to_it));
        let need_lo = from_range.min < tr.min;
        let need_hi = from_range.max > tr.max;
        if !need_lo && !need_hi {
            return true;
        }

        let ty = IrType::Int(to_it);
        let site_id = self.checker.program.intern_site(span);
        let cur = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: cur,
            addr,
            ty: ty.clone(),
            volatile: false,
        });

        let done_bb = self.new_block();
        if need_lo {
            let (lo_op, lo_imm) = if !to_it.is_signed() && tr.min == 1 {
                (IrBinOp::Eq, 0)
            } else {
                (IrBinOp::Lt, tr.min)
            };
            let c_lo_cmp = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c_lo_cmp,
                ty: ty.clone(),
                val: lo_imm,
            });
            let cond_lo = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cond_lo,
                op: lo_op,
                mode: ArithMode::Wrapping,
                ty: ty.clone(),
                lhs: cur,
                rhs: c_lo_cmp,
                site_id,
            });
            let lo_bb = self.new_block();
            let next_bb = if need_hi { self.new_block() } else { done_bb };
            self.set_term(Terminator::Branch {
                cond: cond_lo,
                then_bb: lo_bb,
                else_bb: next_bb,
            });
            self.cur_bb = lo_bb;
            let c_lo = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c_lo,
                ty: ty.clone(),
                val: tr.min,
            });
            self.emit(IrInst::StorePtr {
                addr,
                val: c_lo,
                ty: ty.clone(),
                volatile: false,
            });
            self.set_term(Terminator::Goto(done_bb));
            self.cur_bb = next_bb;
        }

        if need_hi {
            let c_hi = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c_hi,
                ty: ty.clone(),
                val: tr.max,
            });
            let cond_hi = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cond_hi,
                op: IrBinOp::Gt,
                mode: ArithMode::Wrapping,
                ty: ty.clone(),
                lhs: cur,
                rhs: c_hi,
                site_id,
            });
            let hi_bb = self.new_block();
            self.set_term(Terminator::Branch {
                cond: cond_hi,
                then_bb: hi_bb,
                else_bb: done_bb,
            });
            self.cur_bb = hi_bb;
            self.emit(IrInst::StorePtr {
                addr,
                val: c_hi,
                ty,
                volatile: false,
            });
            self.set_term(Terminator::Goto(done_bb));
            self.cur_bb = done_bb;
        }

        true
    }

    fn lower_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let {
                mutable,
                name,
                ty,
                init,
                span,
            } => {
                let (declared, declared_range) = match ty.as_ref() {
                    Some(t) => {
                        let (dt, dr) = self.checker.resolve_type_with_range(t, *span, true);
                        (Some(dt), dr)
                    }
                    None => (None, None),
                };
                let direct_agg_ty = if let Some(ref exp) = declared {
                    if !exp.is_scalar() {
                        Some(exp.clone())
                    } else {
                        None
                    }
                } else if let ExprKind::StructLit { name: sname, .. } = &init.kind {
                    let resolved = self.checker.resolve_self_name(sname);
                    self.checker
                        .struct_ids
                        .get(resolved)
                        .map(|&sid| IrType::Struct(sid))
                } else {
                    None
                };
                if let Some(agg_ty) = direct_agg_ty {
                    let slot = self.alloc_local_slot(name.clone(), agg_ty.clone(), *mutable);
                    let dst_addr = self.fresh_val();
                    self.emit(IrInst::AddrLocal {
                        dst: dst_addr,
                        slot,
                    });
                    if self.lower_expr_into(init, dst_addr, &agg_ty).is_none() {
                        return;
                    }
                    // Bind only after lowering `init` so shadowing preserves old bindings cleanly.
                    self.bind_local(name.clone(), slot, agg_ty, *mutable);
                    return;
                }
                let prev_exp_range = self.expected_range;
                self.expected_range = declared_range;
                let init_res = self.lower_expr(init, declared.as_ref());
                self.expected_range = prev_exp_range;
                let Some((raw_val, init_ty)) = init_res else {
                    return;
                };
                let (val, final_ty) = if let Some(exp) = declared {
                    if init_ty == IrType::Never {
                        (raw_val, exp)
                    } else if let Some((cval, cty)) =
                        self.coerce_value(raw_val, init_ty.clone(), &exp, *span)
                    {
                        self.check_range_assign(cval, &cty, declared_range, *span);
                        (cval, cty)
                    } else {
                        self.checker.error(
                            format!("type mismatch in `let {name}`: expected `{exp:?}`, found `{init_ty:?}`"),
                            *span,
                        );
                        (raw_val, exp)
                    }
                } else {
                    (raw_val, init_ty)
                };
                let slot = self.alloc_local(name.clone(), final_ty.clone(), *mutable);
                if let Some(r) = declared_range {
                    self.local_ranges.insert(slot, r);
                } else if !*mutable
                    && let Some(&r) = self.val_ranges.get(&val)
                {
                    self.local_ranges.insert(slot, r);
                }
                if final_ty.is_scalar() {
                    self.emit(IrInst::StoreLocal {
                        slot,
                        val,
                        ty: final_ty,
                    });
                } else {
                    // Aggregate copy: val holds address of temporary slot
                    self.emit_aggregate_copy_to_local(slot, val, &final_ty);
                }
            }
            Stmt::Assign {
                target,
                op,
                value,
                span,
            } => {
                if let ExprKind::Ident(name) = &target.kind
                    && let Some(v) = self.lookup_var(name)
                    && v.ty.is_scalar()
                {
                    if !v.mutable {
                        self.checker.error("cannot assign to immutable place", *span);
                        return;
                    }
                    let target_range = self.local_ranges.get(&v.slot).copied();
                    let prev_exp_range = self.expected_range;
                    self.expected_range = if *op == AssignOp::Assign {
                        target_range
                    } else {
                        None
                    };
                    let rhs_res = self.lower_expr(value, Some(&v.ty));
                    self.expected_range = prev_exp_range;
                    let Some((rhs_val, rhs_ty)) = rhs_res else {
                        return;
                    };
                    if rhs_ty != v.ty && rhs_ty != IrType::Never {
                        self.checker.error(
                            format!("type mismatch in assignment: expected `{:?}`, found `{rhs_ty:?}`", v.ty),
                            *span,
                        );
                        return;
                    }
                    let final_val = if *op == AssignOp::Assign {
                        rhs_val
                    } else {
                        let cur = self.fresh_val();
                        self.emit(IrInst::LoadLocal {
                            dst: cur,
                            slot: v.slot,
                            ty: v.ty.clone(),
                        });
                        let bin_op = match op {
                            AssignOp::AddAssign => IrBinOp::Add,
                            AssignOp::SubAssign => IrBinOp::Sub,
                            AssignOp::MulAssign => IrBinOp::Mul,
                            AssignOp::DivAssign => IrBinOp::Div,
                            AssignOp::BitAndAssign => IrBinOp::BitAnd,
                            AssignOp::BitOrAssign => IrBinOp::BitOr,
                            AssignOp::BitXorAssign => IrBinOp::BitXor,
                            AssignOp::ShlAssign => IrBinOp::Shl,
                            AssignOp::ShrAssign => IrBinOp::Shr,
                            AssignOp::Assign => unreachable!(),
                        };
                        let dst = self.fresh_val();
                        let site_id = self.checker.program.intern_site(*span);
                        self.emit(IrInst::BinOp {
                            dst,
                            op: bin_op,
                            mode: ArithMode::Checked,
                            ty: v.ty.clone(),
                            lhs: cur,
                            rhs: rhs_val,
                            site_id,
                        });
                        dst
                    };
                    self.check_range_assign(final_val, &v.ty, target_range, *span);
                    self.narrowed_locals.remove(&v.slot);
                    self.emit(IrInst::StoreLocal {
                        slot: v.slot,
                        val: final_val,
                        ty: v.ty,
                    });
                    return;
                }
                let (addr, target_ty, is_mut, is_volatile) =
                    if let ExprKind::Field { base, field } = &target.kind {
                        if let Some(soa_res) =
                            self.try_lower_soa_field_lvalue(base, field, target.span)
                        {
                            let Some(res) = soa_res else {
                                return;
                            };
                            res
                        } else {
                            let Some((base_addr, base_ty, b_mut, b_vol)) =
                                self.lower_field_base(base)
                            else {
                                return;
                            };
                            if let IrType::Struct(sid) = base_ty
                                && let Some(bfields) = self.checker.bit_structs.get(&sid).cloned()
                            {
                                if !b_mut {
                                    self.checker.error("cannot assign to immutable place", *span);
                                    return;
                                }
                                let Some(bf) = bfields.iter().find(|f| &f.name == field).cloned()
                                else {
                                    let sname =
                                        self.checker.program.structs[sid as usize].name.clone();
                                    self.checker.error(
                                        format!("struct `{sname}` has no field `{field}`"),
                                        target.span,
                                    );
                                    return;
                                };
                                self.lower_bitfield_assign(
                                    base_addr, &bf, *op, value, b_vol, *span,
                                );
                                return;
                            }
                            let Some(res) = self.resolve_field_lvalue(
                                base,
                                base_addr,
                                base_ty,
                                b_mut,
                                b_vol,
                                field,
                                target.span,
                            ) else {
                                return;
                            };
                            res
                        }
                    } else {
                        let Some(res) = self.lower_lvalue_ext(target) else {
                            return;
                        };
                        res
                    };
                if !is_mut {
                    self.checker.error("cannot assign to immutable place", *span);
                    return;
                }
                if !is_volatile
                    && *op == AssignOp::Assign
                    && (matches!(target_ty, IrType::Bcd { .. })
                        || (matches!(value.kind, ExprKind::ArrayRepeat { .. })
                            && matches!(&target_ty, IrType::Array { elem, .. } if elem.is_scalar()))
                        || (matches!(
                            &value.kind,
                            ExprKind::StructLit { fields, .. }
                                if fields.iter().all(|(_, e)| !matches!(e.kind, ExprKind::StructLit { .. } | ExprKind::ArrayLit(_) | ExprKind::ArrayRepeat { .. }))
                        ) && matches!(target_ty, IrType::Struct(_))
                            && self.can_lower_struct_lit_in_place(target, value, &target_ty)))
                {
                    self.lower_expr_into_place(value, addr, &target_ty, Some(target));
                    return;
                }
                if let IrType::Bcd { digits } = target_ty
                    && *op != AssignOp::Assign
                {
                    let bin = match op {
                        AssignOp::AddAssign => BinOp::Add,
                        AssignOp::SubAssign => BinOp::Sub,
                        AssignOp::ShlAssign => BinOp::Shl,
                        AssignOp::ShrAssign => BinOp::Shr,
                        _ => {
                            self.checker
                                .error("unsupported BCD compound assignment", *span);
                            return;
                        }
                    };
                    let exp = if matches!(bin, BinOp::Shl | BinOp::Shr) {
                        IrType::Int(IntType::U8)
                    } else {
                        target_ty.clone()
                    };
                    let Some((rhs, rty)) = self.lower_expr(value, Some(&exp)) else {
                        return;
                    };
                    if let Some((out, _)) =
                        self.bcd_binary(addr, digits, rhs, rty, bin, ArithMode::Checked, *span)
                    {
                        self.emit_aggregate_copy_to_addr(addr, out, &target_ty);
                    }
                    return;
                }
                let field_range = self.struct_field_range_of_expr(target);
                if !is_volatile
                    && *op == AssignOp::Assign
                    && self.try_lower_inplace_saturating_assign(
                        target,
                        addr,
                        &target_ty,
                        field_range,
                        value,
                        *span,
                    )
                {
                    return;
                }
                let prev_exp_range = self.expected_range;
                self.expected_range = if *op == AssignOp::Assign {
                    field_range
                } else {
                    None
                };
                let rhs_res = self.lower_expr(value, Some(&target_ty));
                self.expected_range = prev_exp_range;
                let Some((raw_rhs, rhs_ty)) = rhs_res else {
                    return;
                };
                let rhs_val = if rhs_ty == IrType::Never {
                    raw_rhs
                } else if let Some((cval, _)) =
                    self.coerce_value(raw_rhs, rhs_ty.clone(), &target_ty, *span)
                {
                    if *op == AssignOp::Assign {
                        self.check_range_assign(cval, &target_ty, field_range, *span);
                    }
                    cval
                } else {
                    self.checker.error(
                        format!("type mismatch in assignment: expected `{target_ty:?}`, found `{rhs_ty:?}`"),
                        *span,
                    );
                    return;
                };
                let final_val = if *op == AssignOp::Assign {
                    rhs_val
                } else {
                    let cur = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: cur,
                        addr,
                        ty: target_ty.clone(),
                        volatile: is_volatile,
                    });
                    let bin_op = match op {
                        AssignOp::AddAssign => IrBinOp::Add,
                        AssignOp::SubAssign => IrBinOp::Sub,
                        AssignOp::MulAssign => IrBinOp::Mul,
                        AssignOp::DivAssign => IrBinOp::Div,
                        AssignOp::BitAndAssign => IrBinOp::BitAnd,
                        AssignOp::BitOrAssign => IrBinOp::BitOr,
                        AssignOp::BitXorAssign => IrBinOp::BitXor,
                        AssignOp::ShlAssign => IrBinOp::Shl,
                        AssignOp::ShrAssign => IrBinOp::Shr,
                        AssignOp::Assign => unreachable!(),
                    };
                    let dst = self.fresh_val();
                    let site_id = self.checker.program.intern_site(*span);
                    self.emit(IrInst::BinOp {
                        dst,
                        op: bin_op,
                        mode: ArithMode::Checked,
                        ty: target_ty.clone(),
                        lhs: cur,
                        rhs: rhs_val,
                        site_id,
                    });
                    dst
                };
                if !target_ty.is_scalar() && *op == AssignOp::Assign {
                    self.emit_aggregate_copy_to_addr(addr, rhs_val, &target_ty);
                    return;
                }
                self.emit(IrInst::StorePtr {
                    addr,
                    val: final_val,
                    ty: target_ty,
                    volatile: is_volatile,
                });
            }
            Stmt::Expr(expr) => {
                self.lower_expr(expr, None);
            }
            Stmt::Return(expr, span) => {
                if let Some((sret_slot, agg_ty)) = self.sret.clone() {
                    match expr {
                        Some(e) => {
                            let sret_ptr = self.emit_load_sret_ptr(sret_slot, &agg_ty);
                            if self.lower_expr_into(e, sret_ptr, &agg_ty).is_some()
                                && !self.is_terminated()
                            {
                                self.unwind_bank_scopes(0);
                                self.emit_return(None);
                            }
                        }
                        None => {
                            self.checker.error(
                                format!("missing return value of type `{agg_ty:?}`"),
                                *span,
                            );
                            self.unwind_bank_scopes(0);
                            self.emit_return(None);
                        }
                    }
                    return;
                }
                let ret_ty = self.func().ret_ty.clone();
                let fid = self.func().id;
                let ret_range = self.checker.fn_ret_ranges.get(&fid).copied();
                match expr {
                    Some(e) => {
                        let prev_exp_range = self.expected_range;
                        self.expected_range = ret_range;
                        let expr_res = self.lower_expr(e, Some(&ret_ty));
                        self.expected_range = prev_exp_range;
                        if let Some((raw_val, ty)) = expr_res {
                            let val = if ty == IrType::Never {
                                raw_val
                            } else if let Some((cval, _)) =
                                self.coerce_value(raw_val, ty.clone(), &ret_ty, *span)
                            {
                                self.check_range_assign(cval, &ret_ty, ret_range, *span);
                                cval
                            } else {
                                self.checker.error(
                                    format!("return type mismatch: expected `{ret_ty:?}`, found `{ty:?}`"),
                                    *span,
                                );
                                raw_val
                            };
                            self.unwind_bank_scopes(0);
                            self.emit_return(Some(val));
                        }
                    }
                    None => {
                        if ret_ty != IrType::Unit {
                            self.checker.error(
                                format!("missing return value of type `{ret_ty:?}`"),
                                *span,
                            );
                        }
                        self.unwind_bank_scopes(0);
                        self.emit_return(None);
                    }
                }
            }
            Stmt::Break(span) => {
                if let Some(&(_, break_bb)) = self.loop_stack.last() {
                    self.unwind_bank_scopes(self.loop_stack.len());
                    self.set_term(Terminator::Goto(break_bb));
                } else {
                    self.checker.error("`break` outside of loop", *span);
                }
            }
            Stmt::Continue(span) => {
                if let Some(&(cont_bb, _)) = self.loop_stack.last() {
                    self.unwind_bank_scopes(self.loop_stack.len());
                    self.set_term(Terminator::Goto(cont_bb));
                } else {
                    self.checker.error("`continue` outside of loop", *span);
                }
            }
            Stmt::While {
                cond,
                body,
                max_iters,
                span,
            } => {
                let cond_bb = self.new_block();
                if let Some(n) = max_iters {
                    self.func_mut().loop_bounds.insert(cond_bb, *n);
                }
                let body_bb = self.new_block();
                let exit_bb = self.new_block();
                self.set_term(Terminator::Goto(cond_bb));

                self.cur_bb = cond_bb;
                self.lower_cond(cond, body_bb, exit_bb, "`while` condition must be `bool`", *span);

                self.cur_bb = body_bb;
                self.loop_stack.push((cond_bb, exit_bb));
                self.lower_block(body, None);
                self.loop_stack.pop();
                if !self.is_terminated() {
                    self.set_term(Terminator::Goto(cond_bb));
                }
                self.cur_bb = exit_bb;
            }
            Stmt::Loop {
                body, max_iters, ..
            } => {
                let body_bb = self.new_block();
                if let Some(n) = max_iters {
                    self.func_mut().loop_bounds.insert(body_bb, *n);
                }
                let exit_bb = self.new_block();
                self.set_term(Terminator::Goto(body_bb));
                self.cur_bb = body_bb;
                self.loop_stack.push((body_bb, exit_bb));
                self.lower_block(body, None);
                self.loop_stack.pop();
                if !self.is_terminated() {
                    self.set_term(Terminator::Goto(body_bb));
                }
                self.cur_bb = exit_bb;
            }
            Stmt::For {
                var,
                start,
                end,
                inclusive,
                body,
                max_iters,
                span,
            } => {
                let Some((sval, sty)) = self.lower_expr(start, None) else {
                    return;
                };
                let Some((eval, ety)) = self.lower_expr(end, Some(&sty)) else {
                    return;
                };
                if sty != ety {
                    self.checker.error(
                        format!("`for` range bounds must have identical types (`{sty:?}` vs `{ety:?}`)"),
                        *span,
                    );
                    return;
                }
                self.scopes.push(HashMap::new());
                let idx_slot = self.alloc_local(var.clone(), sty.clone(), true);
                self.emit(IrInst::StoreLocal {
                    slot: idx_slot,
                    val: sval,
                    ty: sty.clone(),
                });
                let end_slot = self.alloc_local(format!("__end_{var}"), sty.clone(), false);
                self.emit(IrInst::StoreLocal {
                    slot: end_slot,
                    val: eval,
                    ty: sty.clone(),
                });

                let cond_bb = self.new_block();
                let bound_opt = (*max_iters).or_else(|| {
                    let s_val = self.checker.eval_const_expr(start, &sty)?;
                    let e_val = self.checker.eval_const_expr(end, &ety)?;
                    let trips: i128 = if *inclusive {
                        (e_val as i128) - (s_val as i128) + 1
                    } else {
                        (e_val as i128) - (s_val as i128)
                    };
                    if trips <= 0 {
                        Some(0)
                    } else {
                        u32::try_from(trips).ok()
                    }
                });
                if let Some(n) = bound_opt {
                    self.func_mut().loop_bounds.insert(cond_bb, n);
                }
                let body_bb = self.new_block();
                let step_bb = self.new_block();
                let exit_bb = self.new_block();
                self.set_term(Terminator::Goto(cond_bb));

                self.cur_bb = cond_bb;
                let cur_v = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: cur_v,
                    slot: idx_slot,
                    ty: sty.clone(),
                });
                let end_v = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: end_v,
                    slot: end_slot,
                    ty: sty.clone(),
                });
                let cmp = self.fresh_val();
                let site_id = self.checker.program.intern_site(*span);
                self.emit(IrInst::BinOp {
                    dst: cmp,
                    op: if *inclusive { IrBinOp::Le } else { IrBinOp::Lt },
                    mode: ArithMode::Checked,
                    ty: sty.clone(),
                    lhs: cur_v,
                    rhs: end_v,
                    site_id,
                });
                self.set_term(Terminator::Branch {
                    cond: cmp,
                    then_bb: body_bb,
                    else_bb: exit_bb,
                });

                self.cur_bb = body_bb;
                self.loop_stack.push((step_bb, exit_bb));
                self.lower_block(body, None);
                self.loop_stack.pop();
                if !self.is_terminated() {
                    self.set_term(Terminator::Goto(step_bb));
                }

                self.cur_bb = step_bb;
                let cur2 = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: cur2,
                    slot: idx_slot,
                    ty: sty.clone(),
                });
                let one = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one,
                    ty: sty.clone(),
                    val: 1,
                });
                let next = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: sty.clone(),
                    lhs: cur2,
                    rhs: one,
                    site_id,
                });
                self.emit(IrInst::StoreLocal {
                    slot: idx_slot,
                    val: next,
                    ty: sty,
                });
                self.set_term(Terminator::Goto(cond_bb));

                self.scopes.pop();
                self.cur_bb = exit_bb;
            }
            Stmt::ForBcd { var, value, msd, padded, body, max_iters, span } =>
                self.lower_for_bcd(var,value,*msd,*padded,body,*max_iters,*span),
            Stmt::ForPool {
                var,
                pool,
                by_ref,
                body,
                max_iters,
                span,
            } => self.lower_for_pool(var, pool, *by_ref, body, *max_iters, *span),
        }
    }

    /// Walks the live slots of a pool in ascending order by testing the alive bitmap
    /// that follows the element storage. Liveness is read when a slot is reached, so
    /// the body may free (or allocate) slots.
    fn lower_for_pool(
        &mut self,
        var: &str,
        pool: &Expr,
        by_ref: bool,
        body: &Block,
        max_iters: Option<u32>,
        span: Span,
    ) {
        let method = if by_ref { "iter_mut" } else { "iter_handles" };
        let is_place = matches!(
            pool.kind,
            ExprKind::Ident(_) | ExprKind::Field { .. } | ExprKind::Index { .. } | ExprKind::Deref(_)
        );
        if !is_place {
            self.checker
                .error(format!("`.{method}()` requires a `Pool` variable"), pool.span);
            return;
        }
        let Some((mut addr, mut ty, mut is_mut, mut is_vol)) = self.lower_lvalue_ext(pool) else {
            return;
        };
        if let IrType::Ref { mutable, inner } = ty {
            let loaded = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: loaded,
                addr,
                ty: IrType::Ref { mutable, inner: inner.clone() },
                volatile: is_vol,
            });
            (addr, ty, is_mut, is_vol) = (loaded, *inner, mutable, false);
        }
        let IrType::Pool { elem, capacity } = ty.clone() else {
            self.checker.error(
                format!("`.{method}()` requires a `Pool`, found `{ty:?}`"),
                pool.span,
            );
            return;
        };
        if by_ref && !is_mut {
            self.checker
                .error("cannot call `.iter_mut()` on immutable pool", pool.span);
            return;
        }
        let soa_pool_gid = self.resolve_soa_pool_gid(pool);
        let elem_size = if soa_pool_gid.is_some() {
            0
        } else {
            self.checker.program.type_size(&elem)
        };
        let site_id = self.checker.program.intern_site(span);
        let u8_ty = IrType::Int(IntType::U8);
        let pool_ty = IrType::Ref { mutable: is_mut, inner: Box::new(ty) };
        let var_ty = if by_ref {
            IrType::Ref { mutable: true, inner: elem.clone() }
        } else {
            IrType::Handle(elem.clone())
        };

        self.scopes.push(HashMap::new());
        let pool_slot = self.alloc_local_slot(format!("__pool_{var}"), pool_ty.clone(), false);
        self.emit(IrInst::StoreLocal { slot: pool_slot, val: addr, ty: pool_ty.clone() });
        let idx_slot = self.alloc_local_slot(format!("__idx_{var}"), u8_ty.clone(), true);
        let mask_slot = self.alloc_local_slot(format!("__mask_{var}"), u8_ty.clone(), true);
        for (slot, init) in [(idx_slot, 0), (mask_slot, 1)] {
            let val = self.emit_u8_const(init);
            self.emit(IrInst::StoreLocal { slot, val, ty: u8_ty.clone() });
        }
        let var_slot = self.alloc_local(var.to_string(), var_ty.clone(), false);

        let cond_bb = self.new_block();
        self.func_mut()
            .loop_bounds
            .insert(cond_bb, max_iters.unwrap_or(u32::from(capacity)));
        let test_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();
        self.set_term(Terminator::Goto(cond_bb));

        self.cur_bb = cond_bb;
        let idx = self.emit_load_u8(idx_slot);
        let cap = self.emit_u8_const(i64::from(capacity));
        let in_range = self.emit_u8_op(IrBinOp::Lt, idx, cap, site_id);
        self.set_term(Terminator::Branch { cond: in_range, then_bb: test_bb, else_bb: exit_bb });

        self.cur_bb = test_bb;
        let base = self.fresh_val();
        self.emit(IrInst::LoadLocal { dst: base, slot: pool_slot, ty: pool_ty.clone() });
        let bitmap = self.fresh_val();
        self.emit(IrInst::FieldAddr { dst: bitmap, base, byte_offset: elem_size * capacity });
        let idx = self.emit_load_u8(idx_slot);
        let three = self.emit_u8_const(3);
        let byte_index = self.emit_u8_op(IrBinOp::Shr, idx, three, site_id);
        let byte_addr = self.fresh_val();
        self.emit(IrInst::IndexAddr {
            dst: byte_addr,
            base: bitmap,
            index: byte_index,
            elem_size: 1,
            len: capacity.div_ceil(8),
            site_id,
        });
        let byte = self.fresh_val();
        self.emit(IrInst::LoadPtr { dst: byte, addr: byte_addr, ty: u8_ty.clone(), volatile: is_vol });
        let mask = self.emit_load_u8(mask_slot);
        let bit = self.emit_u8_op(IrBinOp::BitAnd, byte, mask, site_id);
        let zero = self.emit_u8_const(0);
        let live = self.emit_u8_op(IrBinOp::Ne, bit, zero, site_id);
        self.set_term(Terminator::Branch { cond: live, then_bb: body_bb, else_bb: step_bb });

        self.cur_bb = body_bb;
        let idx = self.emit_load_u8(idx_slot);
        let mut prev_soa_var: Option<(u32, SlotId, bool)> = None;
        if let Some(pgid) = soa_pool_gid
            && by_ref
        {
            prev_soa_var = self
                .soa_elem_vars
                .insert(var.to_string(), (pgid, idx_slot, is_mut));
        } else {
            let item = self.fresh_val();
            if by_ref {
                let base = self.fresh_val();
                self.emit(IrInst::LoadLocal { dst: base, slot: pool_slot, ty: pool_ty });
                self.emit(IrInst::PoolElemAddr {
                    dst: item,
                    pool_addr: base,
                    handle: idx,
                    elem_size,
                    capacity,
                    site_id,
                });
            } else {
                self.emit(IrInst::Cast { dst: item, val: idx, from_ty: u8_ty.clone(), to_ty: var_ty.clone() });
            }
            self.emit(IrInst::StoreLocal { slot: var_slot, val: item, ty: var_ty });
        }
        self.loop_stack.push((step_bb, exit_bb));
        self.lower_block(body, None);
        self.loop_stack.pop();
        if soa_pool_gid.is_some() && by_ref {
            if let Some(prev) = prev_soa_var {
                self.soa_elem_vars.insert(var.to_string(), prev);
            } else {
                self.soa_elem_vars.remove(var);
            }
        }
        if !self.is_terminated() {
            self.set_term(Terminator::Goto(step_bb));
        }

        self.cur_bb = step_bb;
        let idx = self.emit_load_u8(idx_slot);
        let one = self.emit_u8_const(1);
        let next = self.emit_u8_op(IrBinOp::Add, idx, one, site_id);
        self.emit(IrInst::StoreLocal { slot: idx_slot, val: next, ty: u8_ty.clone() });
        // Rotate the bit mask left so it wraps back to bit 0 at each bitmap byte.
        let mask = self.emit_load_u8(mask_slot);
        let one = self.emit_u8_const(1);
        let seven = self.emit_u8_const(7);
        let high = self.emit_u8_op(IrBinOp::Shl, mask, one, site_id);
        let low = self.emit_u8_op(IrBinOp::Shr, mask, seven, site_id);
        let rotated = self.emit_u8_op(IrBinOp::BitOr, high, low, site_id);
        self.emit(IrInst::StoreLocal { slot: mask_slot, val: rotated, ty: u8_ty });
        self.set_term(Terminator::Goto(cond_bb));

        self.scopes.pop();
        self.cur_bb = exit_bb;
    }

    pub(super) fn emit_u8_const(&mut self, val: i64) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::ConstInt { dst, ty: IrType::Int(IntType::U8), val });
        dst
    }

    pub(super) fn emit_load_u8(&mut self, slot: SlotId) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::LoadLocal { dst, slot, ty: IrType::Int(IntType::U8) });
        dst
    }

    pub(super) fn emit_u8_op(&mut self, op: IrBinOp, lhs: ValueId, rhs: ValueId, site_id: u16) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U8),
            lhs,
            rhs,
            site_id,
        });
        dst
    }

    pub(super) fn emit_aggregate_copy_to_addr(
        &mut self,
        dst_base: ValueId,
        src_addr: ValueId,
        ty: &IrType,
    ) {
        let size = self.checker.program.type_size(ty);
        if size >= 4 || matches!(ty, IrType::Bcd { .. }) {
            self.emit(IrInst::MemCopy {
                dst_addr: dst_base,
                src_addr,
                len: size,
            });
            return;
        }
        for off in 0..size {
            let s_addr = if off == 0 {
                src_addr
            } else {
                let a = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: a,
                    base: src_addr,
                    byte_offset: off,
                });
                a
            };
            let d_addr = if off == 0 {
                dst_base
            } else {
                let a = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: a,
                    base: dst_base,
                    byte_offset: off,
                });
                a
            };
            let byte = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: byte,
                addr: s_addr,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
            self.emit(IrInst::StorePtr {
                addr: d_addr,
                val: byte,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
        }
    }

    pub(super) fn emit_aggregate_copy_to_local(&mut self, dst_slot: SlotId, src_addr: ValueId, ty: &IrType) {
        let dst_base = self.fresh_val();
        self.emit(IrInst::AddrLocal {
            dst: dst_base,
            slot: dst_slot,
        });
        self.emit_aggregate_copy_to_addr(dst_base, src_addr, ty);
    }

    /// Lowers an addressable expression to `(addr_val, element_ty, is_mutable)`.
    pub(super) fn lower_lvalue(&mut self, expr: &Expr) -> Option<(ValueId, IrType, bool)> {
        let (addr, ty, is_mut, _) = self.lower_lvalue_ext(expr)?;
        Some((addr, ty, is_mut))
    }

    /// Lowers an addressable expression to `(addr_val, element_ty, is_mutable, is_volatile)`.
    pub(super) fn lower_lvalue_ext(
        &mut self,
        expr: &Expr,
    ) -> Option<(ValueId, IrType, bool, bool)> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name) {
                    let addr = self.fresh_val();
                    self.emit(IrInst::AddrLocal {
                        dst: addr,
                        slot: v.slot,
                    });
                    Some((addr, v.ty, v.mutable, false))
                } else if let Some((gid, gty, gmut)) = self.lookup_state_global(name) {
                    self.check_global_irq_ownership(gid, name, expr.span);
                    let is_vol = self.checker.program.globals[gid as usize].volatile;
                    if let Some(space) = self.checker.program.globals[gid as usize].space.clone() {
                        self.check_bank_mapped(&space, &format!("accessing `{name}`"), expr.span);
                    }
                    let addr = self.fresh_val();
                    self.emit(IrInst::AddrGlobal {
                        dst: addr,
                        global: gid,
                    });
                    Some((addr, gty, gmut, is_vol))
                } else if let Some(&(gid, ref gty, gmut)) = self.checker.global_ids.get(name) {
                    let gty = gty.clone();
                    self.check_global_irq_ownership(gid, name, expr.span);
                    let is_vol = self.checker.program.globals[gid as usize].volatile;
                    if let Some(space) = self.checker.program.globals[gid as usize].space.clone() {
                        self.check_bank_mapped(&space, &format!("accessing `{name}`"), expr.span);
                    }
                    let addr = self.fresh_val();
                    self.emit(IrInst::AddrGlobal {
                        dst: addr,
                        global: gid,
                    });
                    Some((addr, gty, gmut, is_vol))
                } else {
                    if self
                        .checker
                        .state_globals
                        .keys()
                        .any(|(_, _, n)| n == name)
                    {
                        self.checker.error(
                            format!(
                                "state-scoped buffer `{name}` cannot be accessed outside its owning state subtree"
                            ),
                            expr.span,
                        );
                    } else {
                        self.checker
                            .error(format!("undefined variable `{name}`"), expr.span);
                    }
                    None
                }
            }
            ExprKind::Deref(inner) => {
                let (ptr_val, ptr_ty) = self.lower_expr(inner, None)?;
                match ptr_ty {
                    IrType::Ref { mutable, inner } => Some((ptr_val, *inner, mutable, false)),
                    other => {
                        self.checker.error(
                            format!("cannot dereference non-reference type `{other:?}`"),
                            expr.span,
                        );
                        None
                    }
                }
            }
            ExprKind::Field { base, field } => {
                if let Some(soa_res) = self.try_lower_soa_field_lvalue(base, field, expr.span) {
                    return soa_res;
                }
                let (base_addr, base_ty, is_mut, is_vol) = self.lower_field_base(base)?;
                if let IrType::Struct(sid) = base_ty
                    && self.checker.bit_structs.contains_key(&sid)
                {
                    let sname = self.checker.program.structs[sid as usize].name.clone();
                    self.checker.error(
                        format!(
                            "cannot take reference to bitfield `{field}` of `#[bits]` struct `{sname}`"
                        ),
                        expr.span,
                    );
                    return None;
                }
                self.resolve_field_lvalue(
                    base, base_addr, base_ty, is_mut, is_vol, field, expr.span,
                )
            }
            ExprKind::Index { base, index } => {
                let (mut base_addr, base_ty, mut is_mut, is_vol) =
                    if let Some((baddr, bty, bmut, bvol)) = self.lower_lvalue_if_place_ext(base) {
                        match bty {
                            IrType::Ref { mutable, inner } => {
                                let loaded = self.fresh_val();
                                self.emit(IrInst::LoadPtr {
                                    dst: loaded,
                                    addr: baddr,
                                    ty: IrType::Ref {
                                        mutable,
                                        inner: inner.clone(),
                                    },
                                    volatile: bvol,
                                });
                                (loaded, *inner, mutable, false)
                            }
                            ref sty @ (IrType::Slice { mutable: _, ref elem }
                            | IrType::ConstSlice(ref elem)) => {
                                let mutable = matches!(sty, IrType::Slice { mutable: true, .. });
                                let elem = elem.clone();
                                let fat = self.fresh_val();
                                self.emit(IrInst::LoadPtr {
                                    dst: fat,
                                    addr: baddr,
                                    ty: sty.clone(),
                                    volatile: bvol,
                                });
                                let ptr = self.fresh_val();
                                let ptr_ty = IrType::Ref {
                                    mutable,
                                    inner: Box::new(IrType::Array {
                                        elem: elem.clone(),
                                        len: 0,
                                    }),
                                };
                                self.emit(IrInst::SlicePtr {
                                    dst: ptr,
                                    slice: fat,
                                    ty: ptr_ty,
                                });
                                (
                                    ptr,
                                    IrType::Array { elem, len: 0 },
                                    mutable,
                                    false,
                                )
                            }
                            other => (baddr, other, bmut, bvol),
                        }
                    } else {
                        let (val, ty) = self.lower_expr(base, None)?;
                        match ty {
                            IrType::Ref { mutable, inner } => (val, *inner, mutable, false),
                            ref sty @ (IrType::Slice { mutable: _, ref elem }
                            | IrType::ConstSlice(ref elem)) => {
                                let mutable = matches!(sty, IrType::Slice { mutable: true, .. });
                                let elem = elem.clone();
                                let ptr = self.fresh_val();
                                let ptr_ty = IrType::Ref {
                                    mutable,
                                    inner: Box::new(IrType::Array {
                                        elem: elem.clone(),
                                        len: 0,
                                    }),
                                };
                                self.emit(IrInst::SlicePtr {
                                    dst: ptr,
                                    slice: val,
                                    ty: ptr_ty,
                                });
                                (
                                    ptr,
                                    IrType::Array { elem, len: 0 },
                                    mutable,
                                    false,
                                )
                            }
                            other => (val, other, false, false),
                        }
                    };
                let _ = (&mut base_addr, &mut is_mut);
                match base_ty {
                    IrType::Array { elem, len } => {
                        let (idx_val, idx_ty) = self.lower_expr(index, None)?;
                        if !matches!(idx_ty, IrType::Int(_)) {
                            self.checker.error("array index must be an integer", index.span);
                            return None;
                        }
                        let elem_size = self.checker.program.type_size(&elem);
                        let site_id = self.checker.program.intern_site(expr.span);
                        let dst = self.fresh_val();
                        self.emit(IrInst::IndexAddr {
                            dst,
                            base: base_addr,
                            index: idx_val,
                            elem_size,
                            len,
                            site_id,
                        });
                        Some((dst, *elem, is_mut, is_vol))
                    }
                    other => {
                        self.checker.error(
                            format!("indexing non-array type `{other:?}`"),
                            expr.span,
                        );
                        None
                    }
                }
            }
            _ => {
                self.checker
                    .error("expression is not an addressable place", expr.span);
                None
            }
        }
    }

    pub(super) fn extract_borrow_place(expr: &Expr) -> Option<BorrowPlace> {
        match &expr.kind {
            ExprKind::Ref { mutable, expr } => {
                let mut place = Self::extract_place_path(expr)?;
                place.mutable = *mutable;
                Some(place)
            }
            _ => None,
        }
    }

    fn extract_place_path(expr: &Expr) -> Option<BorrowPlace> {
        match &expr.kind {
            ExprKind::Ident(name) => Some(BorrowPlace {
                root: name.clone(),
                fields: Vec::new(),
                mutable: false,
            }),
            ExprKind::Field { base, field } => {
                let mut p = Self::extract_place_path(base)?;
                p.fields.push(field.clone());
                Some(p)
            }
            ExprKind::Deref(inner) | ExprKind::SliceIndex { base: inner, .. } => {
                Self::extract_place_path(inner)
            }
            _ => None,
        }
    }

    /// Lowers a boolean condition directly into control-flow jumps (`then_bb` / `else_bb`),
    /// eliminating `__logic_tmp` materialization for short-circuit `&&`, `||`, and `!`.
    pub(super) fn lower_cond(
        &mut self,
        expr: &Expr,
        then_bb: BlockId,
        else_bb: BlockId,
        err_msg: &str,
        err_span: Span,
    ) {
        match &expr.kind {
            ExprKind::Binary {
                op: BinOp::And,
                lhs,
                rhs,
                ..
            } => {
                let rhs_bb = self.new_block();
                self.lower_cond(lhs, rhs_bb, else_bb, "logical operator requires `bool`", lhs.span);
                self.cur_bb = rhs_bb;
                self.lower_cond(rhs, then_bb, else_bb, "logical operator requires `bool`", rhs.span);
            }
            ExprKind::Binary {
                op: BinOp::Or,
                lhs,
                rhs,
                ..
            } => {
                let rhs_bb = self.new_block();
                self.lower_cond(lhs, then_bb, rhs_bb, "logical operator requires `bool`", lhs.span);
                self.cur_bb = rhs_bb;
                self.lower_cond(rhs, then_bb, else_bb, "logical operator requires `bool`", rhs.span);
            }
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => {
                self.lower_cond(inner, else_bb, then_bb, err_msg, err_span);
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
                            &elem,
                            len,
                            rhs,
                            *op == BinOp::Ne,
                            then_bb,
                            else_bb,
                            expr.span,
                        );
                    } else if let Some(right) = self.lower_expr(rhs, Some(&left.1))
                        && let Some((cval, cty)) =
                            self.finish_binary_expr(left, right, *op, *mode, expr.span)
                    {
                        if cty != IrType::Bool {
                            self.checker.error(err_msg, err_span);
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
                    self.set_term(Terminator::Branch {
                        cond: cval,
                        then_bb,
                        else_bb,
                    });
                }
            }
        }
    }

    pub(super) fn lower_lvalue_if_place_ext(
        &mut self,
        expr: &Expr,
    ) -> Option<(ValueId, IrType, bool, bool)> {
        if matches!(
            expr.kind,
            ExprKind::Ident(_) | ExprKind::Field { .. } | ExprKind::Index { .. } | ExprKind::Deref(_)
        ) {
            self.lower_lvalue_ext(expr)
        } else {
            None
        }
    }

    pub(super) fn extract_receiver_global_id(&self, expr: &Expr) -> Option<u32> {
        let mut cur = expr;
        loop {
            match &cur.kind {
                ExprKind::Ident(name) => {
                    if self.lookup_var(name).is_some() {
                        return None;
                    }
                    if let Some((gid, _, _)) = self.lookup_state_global(name) {
                        return Some(gid);
                    }
                    return self.checker.global_ids.get(name).map(|&(gid, _, _)| gid);
                }
                ExprKind::Field { base, .. }
                | ExprKind::Index { base, .. }
                | ExprKind::Deref(base) => cur = base.as_ref(),
                _ => return None,
            }
        }
    }

    pub(super) fn lookup_state_global(&self, name: &str) -> Option<(u32, IrType, bool)> {
        let (mid, sid) = self
            .machine_ctx
            .and_then(|(m, s, _)| s.map(|id| (m, id)))
            .or_else(|| self.func().owner_state)?;
        let mdef = &self.checker.program.machines[mid as usize];
        for anc in mdef.ancestors(sid).into_iter().rev() {
            if let Some(found) = self
                .checker
                .state_globals
                .get(&(mid, anc, name.to_string()))
            {
                return Some(found.clone());
            }
        }
        None
    }

    pub(super) fn lower_state_payload(
        &mut self,
        mdef: &MachineDef,
        entered_states: &[u8],
        target_name: &str,
        fields: &[(String, Expr)],
        span: Span,
    ) -> Option<Vec<(u16, ValueId, IrType)>> {
        let mut expected_fields: Vec<(String, IrType, u16)> = Vec::new();
        for &sid in entered_states {
            for f in &mdef.states[sid as usize].fields {
                expected_fields.push(f.clone());
            }
        }
        let mut out = Vec::with_capacity(fields.len());
        let mut seen = std::collections::HashSet::new();
        for (fname, fexpr) in fields {
            if !seen.insert(fname.as_str()) {
                self.checker.error(
                    format!("duplicate field `{fname}` in state `{target_name}` initializer"),
                    fexpr.span,
                );
                return None;
            }
            let Some((_, fty, rel_off)) =
                expected_fields.iter().find(|(n, _, _)| n == fname).cloned()
            else {
                self.checker.error(
                    format!("state `{target_name}` has no field `{fname}`"),
                    fexpr.span,
                );
                return None;
            };
            let (fval, actual_ty) = self.lower_expr(fexpr, Some(&fty))?;
            if actual_ty != fty {
                self.checker.error(
                    format!(
                        "state field `{fname}` type mismatch: expected `{fty:?}`, found `{actual_ty:?}`"
                    ),
                    fexpr.span,
                );
                return None;
            }
            out.push((rel_off, fval, fty));
        }
        if out.len() != expected_fields.len() {
            self.checker.error(
                format!(
                    "state `{target_name}` requires {} field(s), got {}",
                    expected_fields.len(),
                    out.len()
                ),
                span,
            );
            return None;
        }
        Some(out)
    }

    pub(super) fn lower_field_base(
        &mut self,
        base: &Expr,
    ) -> Option<(ValueId, IrType, bool, bool)> {
        if let Some((addr, ty, is_mut, is_vol)) = self.lower_lvalue_if_place_ext(base) {
            match ty {
                IrType::Ref { mutable, inner } => {
                    let loaded = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: loaded,
                        addr,
                        ty: IrType::Ref {
                            mutable,
                            inner: inner.clone(),
                        },
                        volatile: is_vol,
                    });
                    Some((loaded, *inner, mutable, false))
                }
                other => Some((addr, other, is_mut, is_vol)),
            }
        } else {
            match self.lower_expr(base, None)? {
                (val, IrType::Ref { mutable, inner }) => Some((val, *inner, mutable, false)),
                (val, other) => Some((val, other, false, false)),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_field_lvalue(
        &mut self,
        base: &Expr,
        base_addr: ValueId,
        base_ty: IrType,
        is_mut: bool,
        is_vol: bool,
        field: &str,
        span: Span,
    ) -> Option<(ValueId, IrType, bool, bool)> {
        match base_ty {
            IrType::Struct(sid) => {
                let sdef = &self.checker.program.structs[sid as usize];
                if let Some((_, fty, offset)) =
                    sdef.fields.iter().find(|(n, _, _)| n == field).cloned()
                {
                    let faddr = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: faddr,
                        base: base_addr,
                        byte_offset: offset,
                    });
                    Some((faddr, fty, is_mut, is_vol))
                } else {
                    self.checker.error(
                        format!("struct `{}` has no field `{field}`", sdef.name),
                        span,
                    );
                    None
                }
            }
            IrType::Machine(mid) => {
                let mdef = self.checker.program.machines[mid as usize].clone();
                if let Some((_, fty, offset)) = mdef
                    .shared_fields
                    .iter()
                    .find(|(n, _, _)| n == field)
                    .cloned()
                {
                    let faddr = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: faddr,
                        base: base_addr,
                        byte_offset: offset,
                    });
                    return Some((faddr, fty, is_mut, is_vol));
                }
                let state_ctx = self
                    .match_view_for_expr(base)
                    .map(|(mid, sid, _, _)| (mid, Some(sid), false))
                    .or(self.machine_ctx);
                if let Some((ctx_mid, Some(sid), _)) = state_ctx
                    && ctx_mid == mid
                {
                    let mut found = None;
                    for anc_id in mdef.ancestors(sid).into_iter().rev() {
                        if let Some((_, fty, rel_off)) = mdef.states[anc_id as usize]
                            .fields
                            .iter()
                            .find(|(n, _, _)| n == field)
                            .cloned()
                        {
                            found = Some((fty, rel_off));
                            break;
                        }
                    }
                    if let Some((fty, rel_off)) = found {
                        let faddr = self.fresh_val();
                        self.emit(IrInst::FieldAddr {
                            dst: faddr,
                            base: base_addr,
                            byte_offset: mdef.payload_offset + rel_off,
                        });
                        return Some((faddr, fty, is_mut, is_vol));
                    }
                }
                self.checker.error(
                    format!(
                        "machine `{}` has no accessible field `{field}` in this state",
                        mdef.name
                    ),
                    span,
                );
                None
            }
            other => {
                self.checker.error(
                    format!("field access on non-struct type `{other:?}`"),
                    span,
                );
                None
            }
        }
    }

    pub(super) fn eval_const_bitfield_val(&self, expr: &Expr, ty: &IrType) -> Option<u8> {
        match &expr.kind {
            ExprKind::BoolLit(b) if *ty == IrType::Bool => Some(u8::from(*b)),
            ExprKind::IntLit { value, .. } => Some(*value as u8),
            ExprKind::Path(segs) if segs.len() == 2 => {
                let head = self.checker.resolve_self_name(&segs[0]);
                self.checker
                    .enums
                    .get(head)
                    .and_then(|(_, vs)| vs.get(&segs[1]))
                    .map(|&v| v as u8)
            }
            _ => None,
        }
    }

    pub(super) fn pack_bitfield_value(
        &mut self,
        val: ValueId,
        bf: &BitFieldInfo,
        site_id: u16,
    ) -> ValueId {
        let u8_ty = IrType::Int(IntType::U8);
        let mut v = match &bf.ty {
            IrType::Bool => {
                let c = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst: c,
                    val,
                    from_ty: IrType::Bool,
                    to_ty: u8_ty.clone(),
                });
                c
            }
            IrType::Int(IntType::U8) => val,
            IrType::Int(IntType::U16) => {
                let c = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst: c,
                    val,
                    from_ty: IrType::Int(IntType::U16),
                    to_ty: u8_ty.clone(),
                });
                c
            }
            IrType::Enum { repr, .. } => {
                if *repr == IntType::U8 {
                    val
                } else {
                    let c = self.fresh_val();
                    self.emit(IrInst::Cast {
                        dst: c,
                        val,
                        from_ty: bf.ty.clone(),
                        to_ty: u8_ty.clone(),
                    });
                    c
                }
            }
            _ => val,
        };
        if bf.bit_width < 8 && bf.ty != IrType::Bool {
            let mask_val = ((1u16 << bf.bit_width) - 1) as i64;
            let m = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: m,
                ty: u8_ty.clone(),
                val: mask_val,
            });
            let masked = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: masked,
                op: IrBinOp::BitAnd,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: v,
                rhs: m,
                site_id,
            });
            v = masked;
        }
        if bf.bit_offset > 0 {
            let sh = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: sh,
                ty: u8_ty.clone(),
                val: i64::from(bf.bit_offset),
            });
            let shifted = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: shifted,
                op: IrBinOp::Shl,
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: v,
                rhs: sh,
                site_id,
            });
            v = shifted;
        }
        v
    }

    pub(super) fn emit_bitfield_read(
        &mut self,
        base_addr: ValueId,
        bf: &BitFieldInfo,
        is_vol: bool,
        span: Span,
    ) -> (ValueId, IrType) {
        let u8_ty = IrType::Int(IntType::U8);
        let site_id = self.checker.program.intern_site(span);
        let baddr = if bf.byte_offset == 0 {
            base_addr
        } else {
            let a = self.fresh_val();
            self.emit(IrInst::FieldAddr {
                dst: a,
                base: base_addr,
                byte_offset: bf.byte_offset,
            });
            a
        };
        let raw_byte = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: raw_byte,
            addr: baddr,
            ty: u8_ty.clone(),
            volatile: is_vol,
        });
        if bf.ty == IrType::Bool {
            let mask_c = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: mask_c,
                ty: u8_ty.clone(),
                val: 1i64 << bf.bit_offset,
            });
            let masked = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: masked,
                op: IrBinOp::BitAnd,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: raw_byte,
                rhs: mask_c,
                site_id,
            });
            let zero = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: zero,
                ty: u8_ty.clone(),
                val: 0,
            });
            let dst = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst,
                op: IrBinOp::Ne,
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: masked,
                rhs: zero,
                site_id,
            });
            return (dst, IrType::Bool);
        }
        let mut v = raw_byte;
        if bf.bit_offset > 0 {
            let sh = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: sh,
                ty: u8_ty.clone(),
                val: i64::from(bf.bit_offset),
            });
            let shifted = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: shifted,
                op: IrBinOp::Shr,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: v,
                rhs: sh,
                site_id,
            });
            v = shifted;
        }
        if bf.bit_offset + bf.bit_width < 8 {
            let mask_c = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: mask_c,
                ty: u8_ty.clone(),
                val: ((1u16 << bf.bit_width) - 1) as i64,
            });
            let masked = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: masked,
                op: IrBinOp::BitAnd,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: v,
                rhs: mask_c,
                site_id,
            });
            v = masked;
        }
        let out_val = match &bf.ty {
            IrType::Int(IntType::U8) => v,
            IrType::Int(IntType::U16) => {
                let c = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst: c,
                    val: v,
                    from_ty: u8_ty,
                    to_ty: IrType::Int(IntType::U16),
                });
                c
            }
            IrType::Enum { repr, .. } => {
                if *repr == IntType::U8 {
                    v
                } else {
                    let c = self.fresh_val();
                    self.emit(IrInst::Cast {
                        dst: c,
                        val: v,
                        from_ty: u8_ty,
                        to_ty: bf.ty.clone(),
                    });
                    c
                }
            }
            _ => v,
        };
        if let Some(r) = bf.value_range {
            self.val_ranges.insert(out_val, r);
        }
        (out_val, bf.ty.clone())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_bitfield_assign(
        &mut self,
        base_addr: ValueId,
        bf: &BitFieldInfo,
        op: AssignOp,
        value: &Expr,
        is_vol: bool,
        span: Span,
    ) {
        let u8_ty = IrType::Int(IntType::U8);
        let site_id = self.checker.program.intern_site(span);
        let prev_exp_range = self.expected_range;
        self.expected_range = if op == AssignOp::Assign {
            bf.declared_range
        } else {
            None
        };
        let rhs_res = self.lower_expr(value, Some(&bf.ty));
        self.expected_range = prev_exp_range;
        let Some((rhs_val, rhs_ty)) = rhs_res else {
            return;
        };
        let coerced_rhs = if rhs_ty == IrType::Never {
            rhs_val
        } else if let Some((cv, _)) = self.coerce_value(rhs_val, rhs_ty.clone(), &bf.ty, value.span)
        {
            cv
        } else {
            self.checker.error(
                format!(
                    "type mismatch in assignment: expected `{:?}`, found `{rhs_ty:?}`",
                    bf.ty
                ),
                span,
            );
            return;
        };
        let final_val = if op == AssignOp::Assign {
            coerced_rhs
        } else {
            let (cur, _) = self.emit_bitfield_read(base_addr, bf, is_vol, span);
            let bin_op = match op {
                AssignOp::AddAssign => IrBinOp::Add,
                AssignOp::SubAssign => IrBinOp::Sub,
                AssignOp::MulAssign => IrBinOp::Mul,
                AssignOp::DivAssign => IrBinOp::Div,
                AssignOp::BitAndAssign => IrBinOp::BitAnd,
                AssignOp::BitOrAssign => IrBinOp::BitOr,
                AssignOp::BitXorAssign => IrBinOp::BitXor,
                AssignOp::ShlAssign => IrBinOp::Shl,
                AssignOp::ShrAssign => IrBinOp::Shr,
                AssignOp::Assign => unreachable!(),
            };
            let dst = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst,
                op: bin_op,
                mode: ArithMode::Checked,
                ty: bf.ty.clone(),
                lhs: cur,
                rhs: coerced_rhs,
                site_id,
            });
            dst
        };
        self.check_range_assign(final_val, &bf.ty, bf.declared_range, span);
        let baddr = if bf.byte_offset == 0 {
            base_addr
        } else {
            let a = self.fresh_val();
            self.emit(IrInst::FieldAddr {
                dst: a,
                base: base_addr,
                byte_offset: bf.byte_offset,
            });
            a
        };
        if bf.bit_width == 8 && bf.bit_offset == 0 {
            let packed = self.pack_bitfield_value(final_val, bf, site_id);
            self.emit(IrInst::StorePtr {
                addr: baddr,
                val: packed,
                ty: u8_ty,
                volatile: is_vol,
            });
            return;
        }
        let cur_byte = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: cur_byte,
            addr: baddr,
            ty: u8_ty.clone(),
            volatile: is_vol,
        });
        let new_byte = if bf.ty == IrType::Bool
            && op == AssignOp::Assign
            && let ExprKind::BoolLit(b) = &value.kind
        {
            if *b {
                let mask_c = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: mask_c,
                    ty: u8_ty.clone(),
                    val: 1i64 << bf.bit_offset,
                });
                let set_v = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: set_v,
                    op: IrBinOp::BitOr,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: cur_byte,
                    rhs: mask_c,
                    site_id,
                });
                set_v
            } else {
                let mask_c = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: mask_c,
                    ty: u8_ty.clone(),
                    val: i64::from(!(1u8 << bf.bit_offset)),
                });
                let res_v = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: res_v,
                    op: IrBinOp::BitAnd,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: cur_byte,
                    rhs: mask_c,
                    site_id,
                });
                res_v
            }
        } else {
            let field_mask = (((1u16 << bf.bit_width) - 1) as u8) << bf.bit_offset;
            let clear_c = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: clear_c,
                ty: u8_ty.clone(),
                val: i64::from(!field_mask),
            });
            let cleared = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cleared,
                op: IrBinOp::BitAnd,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: cur_byte,
                rhs: clear_c,
                site_id,
            });
            let packed = self.pack_bitfield_value(final_val, bf, site_id);
            let merged = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: merged,
                op: IrBinOp::BitOr,
                mode: ArithMode::Wrapping,
                ty: u8_ty.clone(),
                lhs: cleared,
                rhs: packed,
                site_id,
            });
            merged
        };
        self.emit(IrInst::StorePtr {
            addr: baddr,
            val: new_byte,
            ty: u8_ty,
            volatile: is_vol,
        });
    }
}
