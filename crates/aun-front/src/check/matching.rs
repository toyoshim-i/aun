//! Exhaustive match expressions lowered to the existing comparison CFG.
use super::*;
use std::collections::HashSet;

struct Case {
    ranges: Option<Vec<(i64, i64)>>,
    view: Option<(u32, u8, Option<String>)>,
}

fn flatten_or_pattern<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    if let ExprKind::Binary {
        op: BinOp::BitOr,
        lhs,
        rhs,
        ..
    } = &expr.kind
    {
        flatten_or_pattern(lhs, out);
        flatten_or_pattern(rhs, out);
    } else {
        out.push(expr);
    }
}

impl FnLowerer<'_> {
    pub(super) fn match_view_for_expr(&self, e: &Expr) -> Option<(u32, u8, SlotId, bool)> {
        match &e.kind {
            ExprKind::Ident(name) => {
                let v = self.lookup_var(name)?;
                let &(mid, sid) = self.match_views.get(&v.slot)?;
                Some((
                    mid,
                    sid,
                    v.slot,
                    matches!(v.ty, IrType::Ref { mutable: true, .. }),
                ))
            }
            ExprKind::Deref(inner) => self.match_view_for_expr(inner),
            _ => None,
        }
    }

    pub(super) fn lower_match_transit(
        &mut self,
        receiver: &Expr,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if args.len() != 1 {
            self.checker
                .error("`.transit()` expects 1 target state argument", span);
            return None;
        }
        let (state_name, fields) = match &args[0].kind {
            ExprKind::Ident(n) => (n.clone(), vec![]),
            ExprKind::Path(p) => (p.join("::"), vec![]),
            ExprKind::StructLit { name, fields, .. } => (name.clone(), fields.clone()),
            _ => {
                self.checker
                    .error("expected state initializer in `.transit(...)`", span);
                return None;
            }
        };
        let old = self.match_ctx;
        self.match_ctx = self.match_view_for_expr(receiver);
        let result = self.lower_expr(
            &Expr {
                kind: ExprKind::Transit { state_name, fields },
                span,
            },
            None,
        );
        self.match_ctx = old;
        result
    }

    fn mutable_match_place(&self, e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Ident(n) => self
                .lookup_var(n)
                .map(|v| match v.ty {
                    IrType::Ref { mutable, .. } => mutable,
                    _ => v.mutable,
                })
                .unwrap_or_else(|| self.checker.global_ids.get(n).is_some_and(|(_, _, m)| *m)),
            ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
                self.mutable_match_place(base)
            }
            ExprKind::Deref(inner) => self.mutable_match_place(inner),
            ExprKind::Ref { mutable, .. } => *mutable,
            _ => false,
        }
    }

    pub(super) fn lower_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[(Expr, Expr)],
        expected: Option<&IrType>,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let (input, input_ty) = self.lower_expr(scrutinee, None)?;
        let machine = match &input_ty {
            IrType::Machine(mid) => Some((*mid, input, self.mutable_match_place(scrutinee))),
            IrType::Ref { mutable, inner } => match **inner {
                IrType::Machine(mid) => Some((mid, input, *mutable)),
                _ => None,
            },
            _ => None,
        };
        let (value, ty) = if let Some((mid, addr, _)) = machine {
            let tag = self.fresh_val();
            self.emit(IrInst::StateTag {
                dst: tag,
                machine_addr: addr,
                machine_id: mid,
            });
            (tag, IrType::Int(IntType::U8))
        } else {
            (input, input_ty.clone())
        };
        if !matches!(
            ty,
            IrType::Int(_) | IrType::Bool | IrType::U1 | IrType::Enum { .. }
        ) {
            self.checker.error(
                "match requires an integer, bool, enum or machine scrutinee",
                span,
            );
            return None;
        }
        if matches!(ty, IrType::Enum { .. }) {
            self.checker.program.functions[self.fn_idx].has_enum_match = true;
        }
        let mut cases = Vec::new();
        let mut covered = HashSet::new();
        let mut wildcard = false;
        for (pattern, _) in arms {
            if wildcard {
                self.checker
                    .error("unreachable match arm after `_`", pattern.span);
                return None;
            }
            if matches!(&pattern.kind, ExprKind::Ident(n) if n == "_") {
                wildcard = true;
                cases.push(Case {
                    ranges: None,
                    view: None,
                });
                continue;
            }
            let mut alts = Vec::new();
            flatten_or_pattern(pattern, &mut alts);
            let mut arm_ranges = Vec::with_capacity(alts.len());
            let mut arm_view = None;
            let mut arm_new = false;
            for alt in &alts {
                if matches!(&alt.kind, ExprKind::Ident(n) if n == "_") {
                    self.checker.error(
                        "`_` cannot be combined with other patterns using `|`",
                        alt.span,
                    );
                    return None;
                }
                let (lo, hi, view) = if let Some((mid, _, _)) = machine {
                    let (state, binding) = match &alt.kind {
                        ExprKind::Call { callee, args } if args.len() == 1 => {
                            if alts.len() > 1 {
                                self.checker
                                    .error("OR-patterns cannot bind a state view", alt.span);
                                return None;
                            }
                            let ExprKind::Ident(name) = &args[0].kind else {
                                self.checker
                                    .error("state patterns bind a name or `_`", alt.span);
                                return None;
                            };
                            (callee.as_ref(), (name != "_").then(|| name.clone()))
                        }
                        ExprKind::Ident(_) | ExprKind::Path(_) => (*alt, None),
                        _ => {
                            self.checker
                                .error("expected a machine state pattern", alt.span);
                            return None;
                        }
                    };
                    let name = match &state.kind {
                        ExprKind::Ident(n) => n.clone(),
                        ExprKind::Path(path) => {
                            let machine_name = &self.checker.program.machines[mid as usize].name;
                            if path.first() == Some(machine_name) {
                                path[1..].join("::")
                            } else {
                                path.join("::")
                            }
                        }
                        _ => {
                            self.checker
                                .error("expected a machine state name", state.span);
                            return None;
                        }
                    };
                    let m = &self.checker.program.machines[mid as usize];
                    let Some(st) = m.states.iter().find(|s| s.name == name) else {
                        self.checker.error(
                            format!("unknown state pattern `{name}` for `{}`", m.name),
                            alt.span,
                        );
                        return None;
                    };
                    (
                        i64::from(st.leaf_range.0),
                        i64::from(st.leaf_range.1),
                        if alts.len() == 1 {
                            Some((mid, st.id, binding))
                        } else {
                            None
                        },
                    )
                } else {
                    let actual = self.checker.const_scalar_type(alt, &ty);
                    if actual.as_ref().is_some_and(|actual| actual != &ty) {
                        self.checker.error(
                            format!("match pattern type mismatch: `{actual:?}` vs `{ty:?}`"),
                            alt.span,
                        );
                        return None;
                    }
                    let Some(v) = self.checker.eval_const_expr(alt, &ty) else {
                        self.checker
                            .error("match patterns must be compile-time constants", alt.span);
                        return None;
                    };
                    let repr = match &ty {
                        IrType::Int(i) | IrType::Enum { repr: i, .. } => *i,
                        _ => IntType::U8,
                    };
                    if v < repr.min_i64()
                        || v > repr.max_i64()
                        || (matches!(ty, IrType::Bool | IrType::U1) && v > 1)
                    {
                        self.checker
                            .error("match pattern is out of range", alt.span);
                        return None;
                    }
                    (v, v, None)
                };
                let mut alt_new = false;
                for v in lo..=hi {
                    alt_new |= covered.insert(v);
                }
                if !alt_new {
                    self.checker
                        .error("unreachable or duplicate match pattern", alt.span);
                    return None;
                }
                arm_new |= alt_new;
                arm_ranges.push((lo, hi));
                if arm_view.is_none() {
                    arm_view = view;
                }
            }
            if !arm_new {
                self.checker
                    .error("unreachable or duplicate match pattern", pattern.span);
                return None;
            }
            cases.push(Case {
                ranges: Some(arm_ranges),
                view: arm_view,
            });
        }
        let exhaustive = if wildcard {
            true
        } else if let Some((mid, _, _)) = machine {
            self.checker.program.machines[mid as usize]
                .states
                .iter()
                .filter(|s| s.is_leaf)
                .all(|s| covered.contains(&i64::from(s.id)))
        } else {
            match &ty {
                IrType::Enum { name, .. } => self.checker.enums[name]
                    .1
                    .values()
                    .all(|v| covered.contains(v)),
                IrType::Bool | IrType::U1 => covered.contains(&0) && covered.contains(&1),
                IrType::Int(it) => covered.len() as u64 == (it.max_i64() - it.min_i64()) as u64 + 1,
                _ => false,
            }
        };
        if !exhaustive || arms.is_empty() {
            self.checker.error(
                "non-exhaustive match: cover every value/state or add `_`",
                span,
            );
            return None;
        }
        let site_id = self.checker.program.intern_site(span);
        let join = self.new_block();
        let mut result_ty = expected.cloned();
        let mut result_slot = None;
        let mut falls_through = false;
        for ((_, arm), case) in arms.iter().zip(cases) {
            let arm_bb = self.new_block();
            let next = self.new_block();
            if let Some(ranges) = case.ranges {
                for (r_idx, &(lo, hi)) in ranges.iter().enumerate() {
                    let low = self.fresh_val();
                    if matches!(ty, IrType::Bool | IrType::U1) {
                        self.emit(IrInst::ConstBool {
                            dst: low,
                            val: lo != 0,
                        });
                    } else {
                        self.emit(IrInst::ConstInt {
                            dst: low,
                            ty: ty.clone(),
                            val: lo,
                        });
                    }
                    let cond = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: cond,
                        op: if lo == hi { IrBinOp::Eq } else { IrBinOp::Ge },
                        mode: ArithMode::Wrapping,
                        ty: ty.clone(),
                        lhs: value,
                        rhs: low,
                        site_id,
                    });
                    let cond = if lo == hi {
                        cond
                    } else {
                        let upper = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: upper,
                            ty: ty.clone(),
                            val: hi,
                        });
                        let below = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: below,
                            op: IrBinOp::Le,
                            mode: ArithMode::Wrapping,
                            ty: ty.clone(),
                            lhs: value,
                            rhs: upper,
                            site_id,
                        });
                        let both = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: both,
                            op: IrBinOp::BitAnd,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            lhs: cond,
                            rhs: below,
                            site_id,
                        });
                        both
                    };
                    let else_bb = if r_idx + 1 < ranges.len() {
                        self.new_block()
                    } else {
                        next
                    };
                    self.set_term(Terminator::Branch {
                        cond,
                        then_bb: arm_bb,
                        else_bb,
                    });
                    if r_idx + 1 < ranges.len() {
                        self.cur_bb = else_bb;
                    }
                }
            } else {
                self.set_term(Terminator::Goto(arm_bb));
            }
            self.cur_bb = arm_bb;
            self.scopes.push(HashMap::new());
            let old_ctx = self.match_ctx;
            let old_views = self.match_views.clone();
            if let Some((mid, sid, binding)) = case.view {
                let (_, addr, mutable) = machine.unwrap();
                let ref_ty = IrType::Ref {
                    mutable,
                    inner: Box::new(IrType::Machine(mid)),
                };
                let name = binding.unwrap_or_else(|| "__match_view".to_string());
                let slot = self.alloc_local(name, ref_ty.clone(), false);
                self.emit(IrInst::StoreLocal {
                    slot,
                    val: addr,
                    ty: ref_ty,
                });
                self.match_views.insert(slot, (mid, sid));
                self.match_ctx = Some((mid, sid, slot, mutable));
            }
            let mut arm_value = self.lower_expr(arm, result_ty.as_ref());
            if !self.is_terminated() {
                if let Some(exp) = &result_ty
                    && let Some((v, t)) = arm_value.clone()
                    && let Some(coerced) = self.coerce_value(v, t, exp, arm.span)
                {
                    arm_value = Some(coerced);
                }
                let actual = arm_value
                    .as_ref()
                    .map(|(_, t)| t.clone())
                    .unwrap_or(IrType::Unit);
                if let Some(expected) = &result_ty {
                    if expected != &actual {
                        self.checker.error(
                            format!(
                                "match arm type mismatch: `{}` vs `{}`",
                                crate::check::expr::control::fmt_ir_type(&actual),
                                crate::check::expr::control::fmt_ir_type(expected)
                            ),
                            arm.span,
                        );
                    }
                } else {
                    result_ty = Some(actual.clone());
                }
                if actual != IrType::Unit {
                    let slot = *result_slot.get_or_insert_with(|| {
                        self.alloc_local_slot("__match_result".into(), actual.clone(), true)
                    });
                    if let Some((v, _)) = arm_value {
                        if actual.is_scalar() {
                            self.emit(IrInst::StoreLocal {
                                slot,
                                val: v,
                                ty: actual,
                            });
                        } else {
                            self.emit_aggregate_copy_to_local(slot, v, &actual);
                        }
                    }
                }
                self.set_term(Terminator::Goto(join));
                falls_through = true;
            }
            self.match_ctx = old_ctx;
            self.match_views = old_views;
            self.scopes.pop();
            self.cur_bb = next;
        }
        // Explicit casts can construct an undeclared enum discriminant. Keep
        // the unmatched path a trap instead of selecting an arbitrary arm.
        self.emit(IrInst::Panic {
            code: if matches!(ty, IrType::Enum { .. }) {
                PanicCode::InvalidEnum
            } else {
                PanicCode::UserPanic
            },
            site_id,
        });
        self.set_term(Terminator::Unreachable);
        self.cur_bb = join;
        if !falls_through {
            self.set_term(Terminator::Unreachable);
            return Some((0, IrType::Never));
        }
        let ty = result_ty.unwrap_or(IrType::Unit);
        if let Some(slot) = result_slot {
            let dst = self.fresh_val();
            if ty.is_scalar() {
                self.emit(IrInst::LoadLocal {
                    dst,
                    slot,
                    ty: ty.clone(),
                });
            } else {
                self.emit(IrInst::AddrLocal { dst, slot });
            }
            Some((dst, ty))
        } else {
            Some((0, IrType::Unit))
        }
    }
}
