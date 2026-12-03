use super::*;

impl<'a> FnLowerer<'a> {
    /// If `expr` is a struct field access `base.field` whose struct has a declared
    /// range on `field`, returns that `IntRange`.
    pub(super) fn struct_field_range_of_expr(&self, expr: &Expr) -> Option<IntRange> {
        let ExprKind::Field { base, field } = &expr.kind else {
            return None;
        };
        let sid = self.infer_struct_id(base)?;
        self.checker
            .struct_field_ranges
            .get(&(sid, field.clone()))
            .copied()
    }

    fn infer_struct_id(&self, expr: &Expr) -> Option<u32> {
        let peel = |ty: &IrType| -> Option<u32> {
            match ty {
                IrType::Struct(sid) => Some(*sid),
                IrType::Ref { inner, .. } => match inner.as_ref() {
                    IrType::Struct(sid) => Some(*sid),
                    _ => None,
                },
                _ => None,
            }
        };
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name) {
                    return peel(&v.ty);
                }
                if let Some((_, gty, _)) = self.checker.global_ids.get(name) {
                    return peel(gty);
                }
                None
            }
            ExprKind::Field { base, field } => {
                let psid = self.infer_struct_id(base)?;
                let sdef = self.checker.program.structs.get(psid as usize)?;
                let (_, fty, _) = sdef.fields.iter().find(|(n, _, _)| n == field)?;
                peel(fty)
            }
            ExprKind::Index { base, .. } => {
                let elem_ty = match &base.kind {
                    ExprKind::Ident(name) => {
                        let ty = self
                            .lookup_var(name)
                            .map(|v| v.ty)
                            .or_else(|| self.checker.global_ids.get(name).map(|(_, t, _)| t.clone()))?;
                        match ty {
                            IrType::Array { elem, .. }
                            | IrType::Slice { elem, .. }
                            | IrType::ConstSlice(elem) => *elem,
                            IrType::Ref { inner, .. } => match *inner {
                                IrType::Array { elem, .. } => *elem,
                                _ => return None,
                            },
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                peel(&elem_ty)
            }
            _ => None,
        }
    }

    pub(super) fn pack_fat_slice(
        &mut self,
        ptr_val: ValueId,
        len: u16,
        slice_ty: IrType,
        _span: Span,
    ) -> (ValueId, IrType) {
        let len_val = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: len_val,
            ty: IrType::Int(IntType::U16),
            val: len as i64,
        });
        let fat = self.fresh_val();
        self.emit(IrInst::MakeSlice {
            dst: fat,
            ptr: ptr_val,
            len: len_val,
            ty: slice_ty.clone(),
        });
        (fat, slice_ty)
    }

    pub(super) fn coerce_value(
        &mut self,
        val: ValueId,
        from_ty: IrType,
        expected: &IrType,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if &from_ty == expected {
            return Some((val, expected.clone()));
        }
        match (from_ty, expected) {
            (
                IrType::Ref {
                    mutable: true,
                    inner: f_in,
                },
                IrType::Ref {
                    mutable: false,
                    inner: e_in,
                },
            ) if f_in == *e_in => Some((val, expected.clone())),
            (
                IrType::VolatileRef {
                    mutable: true,
                    inner: f_in,
                },
                IrType::VolatileRef {
                    mutable: false,
                    inner: e_in,
                },
            ) if f_in == *e_in => Some((val, expected.clone())),
            (
                IrType::Ref {
                    mutable: f_mut,
                    inner,
                },
                IrType::Slice {
                    mutable: e_mut,
                    elem: e_elem,
                },
            ) if (f_mut || !*e_mut)
                && matches!(
                    inner.as_ref(),
                    IrType::Array { elem, .. } if elem == e_elem
                ) =>
            {
                let IrType::Array { len, .. } = *inner else {
                    unreachable!();
                };
                Some(self.pack_fat_slice(val, len, expected.clone(), span))
            }
            (IrType::Ref { inner, .. }, IrType::ConstSlice(e_elem))
                if matches!(inner.as_ref(), IrType::Array { elem, .. } if elem == e_elem) =>
            {
                let IrType::Array { len, .. } = *inner else {
                    unreachable!();
                };
                Some(self.pack_fat_slice(val, len, expected.clone(), span))
            }
            (
                IrType::ConstSlice(f_elem),
                IrType::Slice {
                    mutable: false,
                    elem: e_elem,
                },
            ) if f_elem == *e_elem => Some((val, expected.clone())),
            (
                IrType::Slice {
                    mutable: f_mut,
                    elem: f_elem,
                },
                IrType::Slice {
                    mutable: e_mut,
                    elem: e_elem,
                },
            ) if (f_mut || !*e_mut) && f_elem == *e_elem => Some((val, expected.clone())),
            (IrType::Slice { elem: f_elem, .. }, IrType::ConstSlice(e_elem))
                if f_elem == *e_elem =>
            {
                Some((val, expected.clone()))
            }
            _ => None,
        }
    }

    fn lower_rom_bytes_expr(
        &mut self,
        bytes: &[u8],
        expected: Option<&IrType>,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let Ok(len) = u16::try_from(bytes.len()) else {
            self.checker
                .error("byte/string literal exceeds 65535 bytes", span);
            return None;
        };
        let gid = self.checker.intern_rom_bytes(bytes);
        let addr = self.fresh_val();
        self.emit(IrInst::AddrGlobal {
            dst: addr,
            global: gid,
        });
        let u8_ty = IrType::Int(IntType::U8);
        if let Some(IrType::Array { elem, len: elen }) = expected
            && **elem == u8_ty
            && *elen == len
        {
            return Some((
                addr,
                IrType::Array {
                    elem: Box::new(u8_ty),
                    len,
                },
            ));
        }
        let nat_ty = IrType::Ref {
            mutable: false,
            inner: Box::new(IrType::Array {
                elem: Box::new(u8_ty),
                len,
            }),
        };
        if let Some(exp) = expected
            && let Some(coerced) = self.coerce_value(addr, nat_ty.clone(), exp, span)
        {
            return Some(coerced);
        }
        Some((addr, nat_ty))
    }

    pub(super) fn lower_expr(&mut self, expr: &Expr, expected: Option<&IrType>) -> Option<(ValueId, IrType)> {
        let (addr, ty) = self.lower_expr_inner(expr, expected)?;
        if let IrType::Bcd { digits } = ty
            && matches!(expr.kind, ExprKind::Ident(_) | ExprKind::Field { .. }
                | ExprKind::Index { .. } | ExprKind::Deref(_))
        {
            // Snapshot a value before evaluating a later, potentially mutating operand.
            let copy = self.bcd_snapshot(addr, digits);
            return Some((copy, ty));
        }
        Some((addr, ty))
    }

    fn lower_expr_inner(&mut self, expr: &Expr, expected: Option<&IrType>) -> Option<(ValueId, IrType)> {
        match &expr.kind {
            ExprKind::BcdFrom{digits,bytes}=>self.bcd_from_packed(*digits,bytes,expr.span),
            ExprKind::IntLit { value, suffix } => {
                if suffix.is_none() && let Some(IrType::Bcd { digits }) = expected {
                    let bytes = self.checker.bcd_constant(expr, *digits)?;
                    return Some(self.bcd_literal(bytes, *digits));
                }
                let ty = if let Some(suf) = suffix {
                    self.checker
                        .resolve_type(&TypeExpr::Named(suf.clone()), expr.span, false)
                } else if let Some(exp @ IrType::Int(_)) = expected {
                    exp.clone()
                } else {
                    IrType::Int(IntType::U8)
                };
                if matches!(ty, IrType::Enum { .. }) {
                    self.checker.error("integer literals require an explicit `as Enum` cast", expr.span);
                    return None;
                }
                if let IrType::Int(it) = ty {
                    let v = *value as i64;
                    if v < it.min_i64() || v > it.max_i64() {
                        self.checker.error(
                            format!("integer literal `{value}` out of range for `{it}`"),
                            expr.span,
                        );
                    }
                }
                let dst = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst,
                    ty: ty.clone(),
                    val: *value as i64,
                });
                if matches!(ty, IrType::Int(_)) {
                    self.val_ranges.insert(dst, IntRange::singleton(*value as i64));
                }
                Some((dst, ty))
            }
            ExprKind::FixedLit { text, suffix } => {
                let ty = if let Some(suf) = suffix {
                    self.checker
                        .resolve_type(&TypeExpr::Named(suf.clone()), expr.span, false)
                } else if let Some(exp @ IrType::Fixed { .. }) = expected {
                    exp.clone()
                } else {
                    IrType::Fixed {
                        base: IntType::I16,
                        frac_bits: 8,
                    }
                };
                let IrType::Fixed { base, frac_bits } = ty else {
                    self.checker
                        .error("fixed-point literal requires a fixed-point type", expr.span);
                    return None;
                };
                let scaled = self
                    .checker
                    .parse_fixed_scaled(text, base, frac_bits, expr.span)
                    .unwrap_or(0);
                let dst = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst,
                    ty: ty.clone(),
                    val: scaled,
                });
                Some((dst, ty))
            }
            ExprKind::BoolLit(b) => {
                let dst = self.fresh_val();
                self.emit(IrInst::ConstBool { dst, val: *b });
                Some((dst, IrType::Bool))
            }
            ExprKind::ByteLit(b) => {
                let dst = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(IntType::U8),
                    val: *b as i64,
                });
                self.val_ranges.insert(dst, IntRange::singleton(*b as i64));
                Some((dst, IrType::Int(IntType::U8)))
            }
            ExprKind::StrLit(s) => self.lower_rom_bytes_expr(s.as_bytes(), expected, expr.span),
            ExprKind::ByteStrLit(bytes) => self.lower_rom_bytes_expr(bytes, expected, expr.span),
            ExprKind::Ident(name) => {
                if self.soa_elem_vars.contains_key(name) {
                    self.checker.error(
                        format!(
                            "cannot take whole-struct reference to element `{name}` of `#[layout(soa)]` pool; access individual fields (e.g. `{name}.field`)"
                        ),
                        expr.span,
                    );
                    return None;
                }
                if let Some((cty, cval)) = self.checker.consts.get(name).cloned() {
                    let dst = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: cty.clone(),
                        val: cval,
                    });
                    if matches!(cty, IrType::Int(_)) {
                        self.val_ranges.insert(dst, IntRange::singleton(cval));
                    }
                    return Some((dst, cty));
                }
                if let Some(v) = self.lookup_var(name) {
                    if v.ty.is_scalar() {
                        let dst = self.fresh_val();
                        self.emit(IrInst::LoadLocal {
                            dst,
                            slot: v.slot,
                            ty: v.ty.clone(),
                        });
                        if let Some(r) = self.slot_range(v.slot, &v.ty) {
                            self.val_ranges.insert(dst, r);
                        }
                        return Some((dst, v.ty));
                    } else {
                        let addr = self.fresh_val();
                        self.emit(IrInst::AddrLocal {
                            dst: addr,
                            slot: v.slot,
                        });
                        return Some((addr, v.ty));
                    }
                }
                if let Some(&(gid, ref gty, _)) = self.checker.global_ids.get(name) {
                    let gty = gty.clone();
                    self.check_global_irq_ownership(gid, name, expr.span);
                    if let Some(space) = self.checker.program.globals[gid as usize].space.clone() {
                        self.check_bank_mapped(&space, &format!("reading `{name}`"), expr.span);
                    }
                    let addr = self.fresh_val();
                    self.emit(IrInst::AddrGlobal {
                        dst: addr,
                        global: gid,
                    });
                    if gty.is_scalar() {
                        let is_vol = self.checker.program.globals[gid as usize].volatile;
                        let dst = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst,
                            addr,
                            ty: gty.clone(),
                            volatile: is_vol,
                        });
                        return Some((dst, gty));
                    } else {
                        return Some((addr, gty));
                    }
                }
                if let Some(&IrType::FnPtr(sig_id)) = expected
                    && let Some(fn_sig) = self.checker.fn_sigs.get(name).cloned()
                {
                    return self.lower_fn_as_fn_ptr(name, &fn_sig, sig_id, expr.span);
                }
                self.checker
                    .error(format!("undefined identifier `{name}`"), expr.span);
                None
            }
            ExprKind::Path(segs) => {
                if segs.as_slice() == ["Handle", "NONE"] {
                    let Some(ty @ IrType::Handle(_)) = expected else {
                        self.checker.error("`Handle::NONE` requires a `Handle<T>` type context", expr.span);
                        return None;
                    };
                    let dst = self.fresh_val();
                    self.emit(IrInst::ConstInt { dst, ty: ty.clone(), val: 255 });
                    return Some((dst, ty.clone()));
                }
                if segs.len() == 2 {
                    let head = self.checker.resolve_self_name(&segs[0]).to_string();
                    if let Some((repr, variants)) = self.checker.enums.get(&head)
                        && let Some(&val) = variants.get(&segs[1])
                    {
                        let ty = IrType::Enum { name: head, repr: *repr };
                        let dst = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst,
                            ty: ty.clone(),
                            val,
                        });
                        return Some((dst, ty));
                    }
                }
                self.checker
                    .error(format!("unresolved path `{}`", segs.join("::")), expr.span);
                None
            }
            ExprKind::Ref { mutable, expr: inner } => {
                if let ExprKind::SliceIndex {
                    base,
                    start,
                    end,
                    inclusive,
                } = &inner.kind
                {
                    return self.lower_subslice(
                        *mutable,
                        base,
                        start.as_deref(),
                        end.as_deref(),
                        *inclusive,
                        expected,
                        expr.span,
                    );
                }
                let (addr, ty, place_mut, place_vol) = self.lower_lvalue_ext(inner)?;
                let mut cur = inner.as_ref();
                while let ExprKind::Field { base, .. } | ExprKind::Index { base, .. } = &cur.kind {
                    cur = base.as_ref();
                }
                if let ExprKind::Ident(gname) = &cur.kind
                    && let Some(&(gid, _, _)) = self.checker.global_ids.get(gname)
                    && let Some(sname) = &self.checker.program.globals[gid as usize].space
                    && matches!(
                        self.checker.resolve_addr_space(sname),
                        Some(IrAddrSpace::Sfr | IrAddrSpace::Bit)
                    )
                {
                    self.checker.error(
                        format!("cannot take reference to `{sname}` address-space static `{gname}`"),
                        expr.span,
                    );
                }
                if place_vol {
                    if matches!(
                        ty,
                        IrType::Bool
                            | IrType::Int(_)
                            | IrType::Enum { .. }
                            | IrType::Fixed { .. }
                            | IrType::Handle(_)
                    ) {
                        if *mutable && !place_mut {
                            self.checker.error(
                                "cannot take mutable volatile reference `&mut` of immutable place",
                                expr.span,
                            );
                        }
                        return Some((
                            addr,
                            IrType::VolatileRef {
                                mutable: *mutable,
                                inner: Box::new(ty),
                            },
                        ));
                    }
                    self.checker.error(
                        "cannot take reference `&` / `&mut` to non-scalar `volatile` place (access volatile statics directly or via `addr_of`)",
                        expr.span,
                    );
                }
                if *mutable && !place_mut {
                    self.checker.error(
                        "cannot take mutable reference `&mut` of immutable variable or place",
                        expr.span,
                    );
                }
                Some((
                    addr,
                    IrType::Ref {
                        mutable: *mutable,
                        inner: Box::new(ty),
                    },
                ))
            }
            ExprKind::Deref(inner) => {
                let (ptr_val, ptr_ty) = self.lower_expr(inner, None)?;
                let IrType::Ref { inner: elem_ty, .. } = ptr_ty else {
                    self.checker
                        .error("cannot dereference non-reference", expr.span);
                    return None;
                };
                if elem_ty.is_scalar() {
                    let dst = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst,
                        addr: ptr_val,
                        ty: (*elem_ty).clone(),
                        volatile: false,
                    });
                    Some((dst, *elem_ty))
                } else {
                    Some((ptr_val, *elem_ty))
                }
            }
            ExprKind::Field { base, field } => {
                if let Some(soa_res) = self.try_lower_soa_field_lvalue(base, field, expr.span) {
                    let (addr, ty, _, is_vol) = soa_res?;
                    if ty.is_scalar() {
                        let dst = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst,
                            addr,
                            ty: ty.clone(),
                            volatile: is_vol,
                        });
                        return Some((dst, ty));
                    }
                    return Some((addr, ty));
                }
                let field_range = self.struct_field_range_of_expr(expr);
                let (base_addr, base_ty, is_mut, is_vol) = self.lower_field_base(base)?;
                if let IrType::Struct(sid) = base_ty
                    && let Some(bfields) = self.checker.bit_structs.get(&sid).cloned()
                {
                    let Some(bf) = bfields.iter().find(|f| &f.name == field).cloned() else {
                        let sname = self.checker.program.structs[sid as usize].name.clone();
                        self.checker.error(
                            format!("struct `{sname}` has no field `{field}`"),
                            expr.span,
                        );
                        return None;
                    };
                    return Some(self.emit_bitfield_read(base_addr, &bf, is_vol, expr.span));
                }
                let (addr, ty, _, is_vol) = self.resolve_field_lvalue(
                    base, base_addr, base_ty, is_mut, is_vol, field, expr.span,
                )?;
                if ty.is_scalar() {
                    let dst = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst,
                        addr,
                        ty: ty.clone(),
                        volatile: is_vol,
                    });
                    if let Some(r) = field_range {
                        self.val_ranges.insert(dst, r);
                    }
                    Some((dst, ty))
                } else {
                    Some((addr, ty))
                }
            }
            ExprKind::Index { .. } => {
                let field_range = self.struct_field_range_of_expr(expr);
                let (addr, ty, _, is_vol) = self.lower_lvalue_ext(expr)?;
                if ty.is_scalar() {
                    let dst = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst,
                        addr,
                        ty: ty.clone(),
                        volatile: is_vol,
                    });
                    if let Some(r) = field_range {
                        self.val_ranges.insert(dst, r);
                    }
                    Some((dst, ty))
                } else {
                    Some((addr, ty))
                }
            }
            ExprKind::SliceIndex { .. } => {
                self.checker.error(
                    "sub-slice expression must be borrowed with `&` or `&mut` (e.g. `&arr[a..b]`)",
                    expr.span,
                );
                None
            }
            ExprKind::Unary { op, expr: inner } => {
                let (val, ty) = self.lower_expr(inner, expected)?;
                if matches!(ty, IrType::Enum { .. }) {
                    self.checker.error("enum arithmetic requires an explicit integer cast", expr.span);
                    return None;
                }
                if matches!(ty, IrType::Bcd { .. }) {
                    self.checker.error("BCD does not support unary operators", expr.span);
                    return None;
                }
                let ir_op = match op {
                    UnaryOp::Neg => IrUnOp::Neg,
                    UnaryOp::Not => IrUnOp::Not,
                };
                let dst = self.fresh_val();
                let site_id = self.checker.program.intern_site(expr.span);
                self.emit(IrInst::UnOp {
                    dst,
                    op: ir_op,
                    mode: ArithMode::Checked,
                    ty: ty.clone(),
                    val,
                    site_id,
                });
                Some((dst, ty))
            }
            ExprKind::Binary { op, mode, lhs, rhs } => {
                // Short-circuiting logical && / ||
                if matches!(op, BinOp::And | BinOp::Or) {
                    let (lval, lty) = self.lower_expr(lhs, Some(&IrType::Bool))?;
                    if lty != IrType::Bool {
                        self.checker.error("logical operator requires `bool`", lhs.span);
                    }
                    let res_slot = self.alloc_local("__logic_tmp".into(), IrType::Bool, true);
                    let short_val = self.fresh_val();
                    self.emit(IrInst::ConstBool {
                        dst: short_val,
                        val: *op == BinOp::Or,
                    });
                    self.emit(IrInst::StoreLocal {
                        slot: res_slot,
                        val: short_val,
                        ty: IrType::Bool,
                    });
                    let rhs_bb = self.new_block();
                    let join_bb = self.new_block();
                    if *op == BinOp::And {
                        self.set_term(Terminator::Branch {
                            cond: lval,
                            then_bb: rhs_bb,
                            else_bb: join_bb,
                        });
                    } else {
                        self.set_term(Terminator::Branch {
                            cond: lval,
                            then_bb: join_bb,
                            else_bb: rhs_bb,
                        });
                    }
                    self.cur_bb = rhs_bb;
                    if let Some((rval, rty)) = self.lower_expr(rhs, Some(&IrType::Bool)) {
                        if rty != IrType::Bool {
                            self.checker.error("logical operator requires `bool`", rhs.span);
                        }
                        self.emit(IrInst::StoreLocal {
                            slot: res_slot,
                            val: rval,
                            ty: IrType::Bool,
                        });
                    }
                    self.set_term(Terminator::Goto(join_bb));
                    self.cur_bb = join_bb;
                    let dst = self.fresh_val();
                    self.emit(IrInst::LoadLocal {
                        dst,
                        slot: res_slot,
                        ty: IrType::Bool,
                    });
                    return Some((dst, IrType::Bool));
                }

                let is_cmp = matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                let operand_expected = if is_cmp { None } else { expected };
                if is_cmp
                    && matches!(&lhs.kind, ExprKind::Path(p) if p.as_slice() == ["Handle", "NONE"])
                {
                    let right = self.lower_expr(rhs, None)?;
                    let left = self.lower_expr(lhs, Some(&right.1))?;
                    return self.finish_binary_expr(left, right, *op, *mode, expr.span);
                }
                let left = self.lower_expr(lhs, operand_expected)?;
                if matches!(op, BinOp::Eq | BinOp::Ne)
                    && let IrType::Array { elem, len } = left.1.clone()
                {
                    return self.lower_array_eq_value_from_lhs(
                        left.0,
                        &elem,
                        len,
                        rhs,
                        *op == BinOp::Ne,
                        expr.span,
                    );
                }
                let shift_ty = IrType::Int(IntType::U8);
                let rhs_expected = if matches!(left.1, IrType::Bcd { .. })
                    && matches!(op, BinOp::Shl | BinOp::Shr)
                {
                    &shift_ty
                } else {
                    &left.1
                };
                let right = self.lower_expr(rhs, Some(rhs_expected))?;
                self.finish_binary_expr(left, right, *op, *mode, expr.span)
            }
            ExprKind::Cast {
                expr: inner,
                ty,
                mode,
            } => {
                let (to_ty, to_range) = if matches!(ty, TypeExpr::Infer) {
                    if *mode == CastMode::Plain {
                        self.checker.error(
                            "`_` target type requires `as|`, `as%`, or `as!`",
                            expr.span,
                        );
                        return None;
                    }
                    let Some(exp) = expected.cloned() else {
                        self.checker.error(
                            "cannot infer target type for `as|`/`as%`/`as! _` without type context",
                            expr.span,
                        );
                        return None;
                    };
                    (exp, self.expected_range)
                } else {
                    self.checker.resolve_type_with_range(ty, expr.span, false)
                };
                if *mode != CastMode::Plain {
                    return self.lower_ranged_cast(inner, to_ty, to_range, *mode, expr.span);
                }
                if let IrType::Bcd { digits } = to_ty
                    && let Some(bytes) = self.checker.bcd_constant(expr, digits)
                {
                    return Some(self.bcd_literal(bytes, digits));
                }
                let (val, from_ty) = self.lower_expr(inner, None)?;
                if matches!(from_ty, IrType::Bcd { .. }) || matches!(to_ty, IrType::Bcd { .. }) {
                    return self.bcd_cast(val, from_ty, to_ty, expr.span);
                }
                if (matches!(from_ty, IrType::Enum { .. }) || matches!(to_ty, IrType::Enum { .. }))
                    && (!matches!(from_ty, IrType::Int(_) | IrType::Enum { .. })
                        || !matches!(to_ty, IrType::Int(_) | IrType::Enum { .. }))
                {
                    self.checker.error("enum casts require integer or enum types", expr.span);
                    return None;
                }
                let in_range = self.val_range(val, &from_ty);
                let dst = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty: to_ty.clone(),
                });
                if let (IrType::Int(to_it), Some(ir)) = (&to_ty, in_range) {
                    let full = IntRange::full(*to_it);
                    if full.contains(ir) {
                        self.val_ranges.insert(dst, ir);
                    }
                }
                if let Some(tr) = to_range {
                    self.check_range_assign(dst, &to_ty, Some(tr), expr.span);
                    self.val_ranges.insert(dst, tr);
                }
                Some((dst, to_ty))
            }
            ExprKind::Call { callee, args } => {
                // Check second-class borrow aliasing across call arguments (AD-3)
                let borrows: Vec<(BorrowPlace, Span)> = args
                    .iter()
                    .filter_map(|a| Self::extract_borrow_place(a).map(|p| (p, a.span)))
                    .collect();
                for i in 0..borrows.len() {
                    for j in (i + 1)..borrows.len() {
                        if borrows[i].0.conflicts_with(&borrows[j].0) {
                            self.checker.error(
                                format!(
                                    "aliasing violation: conflicting borrow of `{}` in function call (AD-3)",
                                    borrows[i].0.root
                                ),
                                borrows[j].1,
                            );
                        }
                    }
                }

                // Built-in port I/O intrinsics: io_out(port, val) / io_in(port)
                if let ExprKind::Ident(name) = &callee.kind {
                    if matches!(name.as_str(), "__aun_bcd_byte_add" | "__aun_bcd_byte_sub" | "__aun_bcd_chain_add" | "__aun_bcd_chain_sub"
                        | "__aun_bcd_shift_left" | "__aun_bcd_shift_right"
                        | "__aun_bcd_valid" | "__aun_bcd_overflow")
                    {
                        return self.bcd_intrinsic(name, args, expr.span);
                    }
                    if name == "recursion_budget_ok" {
                        if !args.is_empty() {
                            self.checker.error(
                                "`recursion_budget_ok()` takes no arguments",
                                expr.span,
                            );
                            return None;
                        }
                        let Some((gid, max_depth, entered_slot_opt)) = self.rdepth_active else {
                            self.checker.error(
                                "`recursion_budget_ok()` can only be called inside a `#[reentrant(max_depth = N)]` function",
                                expr.span,
                            );
                            return None;
                        };
                        let Some(entered_slot) = entered_slot_opt else {
                            // Entry guard already passed; budget is already acquired.
                            let dst = self.fresh_val();
                            self.emit(IrInst::ConstBool { dst, val: true });
                            return Some((dst, IrType::Bool));
                        };
                        let res_slot = self.alloc_local_slot(
                            "__aun_rbudget_ok".to_string(),
                            IrType::Bool,
                            true,
                        );
                        let c_false = self.fresh_val();
                        self.emit(IrInst::ConstBool {
                            dst: c_false,
                            val: false,
                        });
                        self.emit(IrInst::StoreLocal {
                            slot: res_slot,
                            val: c_false,
                            ty: IrType::Bool,
                        });
                        let entered = self.fresh_val();
                        self.emit(IrInst::LoadLocal {
                            dst: entered,
                            slot: entered_slot,
                            ty: IrType::Bool,
                        });
                        let already_bb = self.new_block();
                        let check_bb = self.new_block();
                        let inc_bb = self.new_block();
                        let join_bb = self.new_block();
                        self.set_term(Terminator::Branch {
                            cond: entered,
                            then_bb: already_bb,
                            else_bb: check_bb,
                        });
                        // Already entered on this invocation -> true without double-incrementing.
                        self.cur_bb = already_bb;
                        let c_true0 = self.fresh_val();
                        self.emit(IrInst::ConstBool {
                            dst: c_true0,
                            val: true,
                        });
                        self.emit(IrInst::StoreLocal {
                            slot: res_slot,
                            val: c_true0,
                            ty: IrType::Bool,
                        });
                        self.set_term(Terminator::Goto(join_bb));
                        // Check `depth < max_depth`.
                        self.cur_bb = check_bb;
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
                        self.set_term(Terminator::Branch {
                            cond: ok,
                            then_bb: inc_bb,
                            else_bb: join_bb,
                        });
                        // Budget available: increment depth and mark entered.
                        self.cur_bb = inc_bb;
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
                        let c_true1 = self.fresh_val();
                        self.emit(IrInst::ConstBool {
                            dst: c_true1,
                            val: true,
                        });
                        self.emit(IrInst::StoreLocal {
                            slot: entered_slot,
                            val: c_true1,
                            ty: IrType::Bool,
                        });
                        self.emit(IrInst::StoreLocal {
                            slot: res_slot,
                            val: c_true1,
                            ty: IrType::Bool,
                        });
                        self.set_term(Terminator::Goto(join_bb));
                        // Join.
                        self.cur_bb = join_bb;
                        let res = self.fresh_val();
                        self.emit(IrInst::LoadLocal {
                            dst: res,
                            slot: res_slot,
                            ty: IrType::Bool,
                        });
                        return Some((res, IrType::Bool));
                    }
                    if name == "io_out" {
                        if self
                            .checker
                            .program
                            .target
                            .as_ref()
                            .is_some_and(|t| t.resolved_arch() != Ok(TargetArch::Z80))
                        {
                            self.checker.error(
                                "`io_out` port instruction is only supported on `z80` targets",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 2 {
                            self.checker
                                .error("`io_out` expects 2 arguments (port: u8, val: u8)", expr.span);
                            return None;
                        }
                        let (p, _) = self.lower_expr(&args[0], Some(&IrType::Int(IntType::U8)))?;
                        let (v, _) = self.lower_expr(&args[1], Some(&IrType::Int(IntType::U8)))?;
                        self.emit(IrInst::PortOut { port: p, val: v });
                        return Some((0, IrType::Unit));
                    }
                    if name == "io_in" {
                        if self
                            .checker
                            .program
                            .target
                            .as_ref()
                            .is_some_and(|t| t.resolved_arch() != Ok(TargetArch::Z80))
                        {
                            self.checker.error(
                                "`io_in` port instruction is only supported on `z80` targets",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 1 {
                            self.checker
                                .error("`io_in` expects 1 argument (port: u8)", expr.span);
                            return None;
                        }
                        let (p, _) = self.lower_expr(&args[0], Some(&IrType::Int(IntType::U8)))?;
                        let dst = self.fresh_val();
                        self.emit(IrInst::PortIn { dst, port: p });
                        return Some((dst, IrType::Int(IntType::U8)));
                    }
                    if matches!(
                        name.as_str(),
                        "mem_read_u8"
                            | "mem_read_u8_volatile"
                            | "mem_read_u16"
                            | "mem_read_u16_volatile"
                    ) {
                        if self.unsafe_depth == 0 {
                            self.checker.error(
                                format!(
                                    "`{name}` is unsafe and requires an `unsafe {{ ... }}` block or `unsafe fn`"
                                ),
                                expr.span,
                            );
                        }
                        let volatile = name.ends_with("_volatile");
                        let read_ty = if name.starts_with("mem_read_u16") {
                            IrType::Int(IntType::U16)
                        } else {
                            IrType::Int(IntType::U8)
                        };
                        if args.len() != 1 {
                            self.checker.error(
                                format!("`{name}` expects 1 argument (addr: u16)"),
                                expr.span,
                            );
                            return None;
                        }
                        let (a, _) = self.lower_expr(&args[0], Some(&IrType::Int(IntType::U16)))?;
                        let dst = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst,
                            addr: a,
                            ty: read_ty.clone(),
                            volatile,
                        });
                        return Some((dst, read_ty));
                    }
                    if matches!(
                        name.as_str(),
                        "mem_write_u8"
                            | "mem_write_u8_volatile"
                            | "mem_write_u16"
                            | "mem_write_u16_volatile"
                    ) {
                        if self.unsafe_depth == 0 {
                            self.checker.error(
                                format!(
                                    "`{name}` is unsafe and requires an `unsafe {{ ... }}` block or `unsafe fn`"
                                ),
                                expr.span,
                            );
                        }
                        let volatile = name.ends_with("_volatile");
                        let val_ty = if name.starts_with("mem_write_u16") {
                            IrType::Int(IntType::U16)
                        } else {
                            IrType::Int(IntType::U8)
                        };
                        if args.len() != 2 {
                            self.checker.error(
                                format!("`{name}` expects 2 arguments (addr: u16, val)"),
                                expr.span,
                            );
                            return None;
                        }
                        let (a, _) = self.lower_expr(&args[0], Some(&IrType::Int(IntType::U16)))?;
                        let (v, _) = self.lower_expr(&args[1], Some(&val_ty))?;
                        self.emit(IrInst::StorePtr {
                            addr: a,
                            val: v,
                            ty: val_ty,
                            volatile,
                        });
                        return Some((0, IrType::Unit));
                    }
                    if name == "addr_of" {
                        if args.len() != 1 {
                            self.checker
                                .error("`addr_of` expects 1 lvalue or function argument", expr.span);
                            return None;
                        }
                        if let ExprKind::Ident(ref fname) = args[0].kind
                            && self.lookup_var(fname).is_none()
                            && !self.checker.global_ids.contains_key(fname)
                            && let Some(sig) = self.checker.fn_sigs.get(fname).cloned()
                        {
                            if let Some(&IrType::FnPtr(sig_id)) = expected {
                                return self.lower_fn_as_fn_ptr(fname, &sig, sig_id, expr.span);
                            }
                            let dst = self.fresh_val();
                            if sig.is_extern {
                                if let Some(fixed) =
                                    self.checker.program.externs[sig.id as usize].fixed_addr
                                {
                                    self.emit(IrInst::ConstInt {
                                        dst,
                                        ty: IrType::Int(IntType::U16),
                                        val: fixed as i64,
                                    });
                                } else {
                                    self.emit(IrInst::AddrFn {
                                        dst,
                                        target: IrFnTarget::Extern(sig.id),
                                    });
                                }
                            } else {
                                self.emit(IrInst::AddrFn {
                                    dst,
                                    target: IrFnTarget::Fn(sig.id),
                                });
                            }
                            return Some((dst, IrType::Int(IntType::U16)));
                        }
                        let (addr, _, _) = self.lower_lvalue(&args[0])?;
                        return Some((addr, IrType::Int(IntType::U16)));
                    }
                    if name == "call_u16" {
                        if self.unsafe_depth == 0 {
                            self.checker.error(
                                "`call_u16` is unsafe and requires an `unsafe { ... }` block or `unsafe fn`",
                                expr.span,
                            );
                        }
                        if !(1..=3).contains(&args.len()) {
                            self.checker.error(
                                "`call_u16` expects 1 to 3 arguments (addr: u16, [arg0], [arg1])",
                                expr.span,
                            );
                            return None;
                        }
                        let u16_ty = IrType::Int(IntType::U16);
                        let (raw_addr, aty) = self.lower_expr(&args[0], Some(&u16_ty))?;
                        let Some((addr, _)) =
                            self.coerce_value(raw_addr, aty.clone(), &u16_ty, args[0].span)
                        else {
                            self.checker.error(
                                format!("`call_u16` target must be `u16`, found `{aty:?}`"),
                                args[0].span,
                            );
                            return None;
                        };
                        let mut call_args = Vec::with_capacity(args.len() - 1);
                        for (idx, aexpr) in args[1..].iter().enumerate() {
                            let (av, at) = self.lower_expr(aexpr, None)?;
                            let sz = self.checker.program.type_size(&at);
                            let valid = if idx == 0 {
                                matches!(sz, 1 | 2 | 4)
                            } else {
                                matches!(sz, 1 | 2)
                            };
                            if !valid {
                                self.checker.error(
                                    format!("unsupported argument size {sz}B for `call_u16`"),
                                    aexpr.span,
                                );
                                return None;
                            }
                            call_args.push((av, at));
                        }
                        self.emit(IrInst::CallIndirect {
                            dst: None,
                            addr,
                            args: call_args,
                            sig: None,
                        });
                        return Some((0, IrType::Unit));
                    }

                    if self.lookup_var(name).is_some_and(|v| matches!(v.ty, IrType::FnPtr(_)))
                        || self
                            .checker
                            .global_ids
                            .get(name)
                            .is_some_and(|(_, ty, _)| matches!(ty, IrType::FnPtr(_)))
                    {
                        let (fp_val, fp_ty) = self.lower_expr(callee, None)?;
                        if let IrType::FnPtr(sig_id) = fp_ty {
                            return self.lower_fn_ptr_call(fp_val, sig_id, args, expr.span);
                        }
                    }

                    let Some(sig) = self.checker.fn_sigs.get(name).cloned() else {
                        self.checker
                            .error(format!("undefined function `{name}`"), expr.span);
                        return None;
                    };
                    return self.lower_fn_sig_call(name, sig, Vec::new(), args, 0, expr.span);
                }

                // Fixed-point / FnPtr / VolatileRef constructor path: q8_8::from_raw(x) / SfxFn::from_raw(x) / Machine::new()
                if let ExprKind::Path(segs) = &callee.kind && segs.len() == 2 {
                    if segs[1] == "from_raw"
                        && let Some((alias_ty, _)) = self.checker.type_aliases.get(&segs[0]).cloned()
                        && matches!(alias_ty, IrType::FnPtr(_) | IrType::VolatileRef { .. })
                    {
                        if self.unsafe_depth == 0 {
                            self.checker.error(
                                format!(
                                    "`{}::from_raw` is unsafe and requires an `unsafe {{ ... }}` block or `unsafe fn`",
                                    segs[0]
                                ),
                                expr.span,
                            );
                        }
                        if args.len() != 1 {
                            self.checker.error(
                                format!("`{}::from_raw` expects 1 `u16` address argument", segs[0]),
                                expr.span,
                            );
                            return None;
                        }
                        let u16t = IrType::Int(IntType::U16);
                        let (av, at) = self.lower_expr(&args[0], Some(&u16t))?;
                        if at != u16t {
                            self.checker.error(
                                format!(
                                    "`{}::from_raw` expects `u16`, found `{at:?}`",
                                    segs[0]
                                ),
                                args[0].span,
                            );
                            return None;
                        }
                        return Some((av, alias_ty));
                    }
                    let head = self.checker.resolve_self_name(&segs[0]).to_string();
                    let mangled = format!("{head}::{}", segs[1]);
                    if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                        return self.lower_fn_sig_call(
                            &mangled,
                            sig,
                            Vec::new(),
                            args,
                            0,
                            expr.span,
                        );
                    }
                    if segs[1] == "from_raw" {
                        let target_ty =
                            self.checker
                                .resolve_type(&TypeExpr::Named(segs[0].clone()), expr.span, false);
                        if let IrType::Fixed { base, .. } = target_ty {
                            if args.len() != 1 {
                                self.checker
                                    .error("`from_raw` expects 1 argument", expr.span);
                                return None;
                            }
                            let (v, _) = self.lower_expr(&args[0], Some(&IrType::Int(base)))?;
                            return Some((v, target_ty));
                        }
                    }
                    if segs[1] == "new"
                        && let Some(&mid) = self.checker.machine_ids.get(&segs[0])
                    {
                        let mdef = self.checker.program.machines[mid as usize].clone();
                        let tmp_slot = self.alloc_local(
                            format!("__machine_new_{mid}"),
                            IrType::Machine(mid),
                            true,
                        );
                        let base_addr = self.fresh_val();
                        self.emit(IrInst::AddrLocal {
                            dst: base_addr,
                            slot: tmp_slot,
                        });
                        // Zero-initialize all bytes of the machine (shared fields + payload)
                        let zero_u8 = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: zero_u8,
                            ty: IrType::Int(IntType::U8),
                            val: 0,
                        });
                        if mdef.total_size >= 4 {
                            self.emit(IrInst::MemSet {
                                dst_addr: base_addr,
                                val: zero_u8,
                                len: mdef.total_size,
                            });
                        } else {
                            for off in 0..mdef.total_size {
                                let baddr = if off == 0 {
                                    base_addr
                                } else {
                                    let a = self.fresh_val();
                                    self.emit(IrInst::FieldAddr {
                                        dst: a,
                                        base: base_addr,
                                        byte_offset: off,
                                    });
                                    a
                                };
                                self.emit(IrInst::StorePtr {
                                    addr: baddr,
                                    val: zero_u8,
                                    ty: IrType::Int(IntType::U8),
                                    volatile: false,
                                });
                            }
                        }
                        if mdef.initial_state != 0 {
                            // Write initial state tag
                            let tag_addr = self.fresh_val();
                            self.emit(IrInst::FieldAddr {
                                dst: tag_addr,
                                base: base_addr,
                                byte_offset: mdef.tag_offset,
                            });
                            let init_tag = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst: init_tag,
                                ty: IrType::Int(IntType::U16),
                                val: mdef.initial_state as i64,
                            });
                            self.emit(IrInst::StorePtr {
                                addr: tag_addr,
                                val: init_tag,
                                ty: IrType::Int(IntType::U16),
                                volatile: false,
                            });
                        }
                        // Call initial state's ancestor chain `on_enter` hooks top-down.
                        for anc_id in mdef.ancestors(mdef.initial_state) {
                            if let Some(enter_fn) = mdef
                                .states
                                .get(anc_id as usize)
                                .and_then(|s| s.on_enter)
                            {
                                self.emit(IrInst::Call {
                                    dst: None,
                                    func: enter_fn,
                                    args: vec![base_addr],
                                });
                            }
                        }
                        return Some((base_addr, IrType::Machine(mid)));
                    }
                }

                if let Some((fp_val, IrType::FnPtr(sig_id))) = self.lower_expr(callee, None) {
                    return self.lower_fn_ptr_call(fp_val, sig_id, args, expr.span);
                }

                self.checker
                    .error("unsupported call target", expr.span);
                None
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                if method == "goto" && self.match_view_for_expr(receiver).is_some() {
                    return self.lower_match_goto(receiver, args, expr.span);
                }
                // Check receiver type (handle machine & pool methods by address!)
                // A reference-valued receiver such as `pool.get_mut(h)` already is the address
                // of its target. Other values are kept so they are evaluated only once.
                let mut value = None;
                let place = if matches!(
                    receiver.kind,
                    ExprKind::Ident(_) | ExprKind::Field { .. } | ExprKind::Index { .. } | ExprKind::Deref(_)
                ) {
                    self.lower_lvalue_if_place_ext(receiver)
                } else {
                    match self.lower_expr(receiver, None)? {
                        (addr, IrType::Ref { mutable, inner })
                            if matches!(
                                *inner,
                                IrType::Machine(_)
                                    | IrType::Pool { .. }
                                    | IrType::Queue { .. }
                                    | IrType::Bcd { .. }
                                    | IrType::Struct(_)
                                    | IrType::Enum { .. }
                            ) =>
                        {
                            Some((addr, *inner, mutable, false))
                        }
                        other => {
                            value = Some(other);
                            None
                        }
                    }
                };
                if let Some((addr, IrType::Bcd { digits })) = value.clone() {
                    return self.bcd_method(addr, digits, method, args, expr.span);
                }
                if let Some((mut raddr, mut rty, mut rmut, rvol)) = place {
                    if let IrType::Ref { mutable, inner } = rty {
                        let loaded = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst: loaded,
                            addr: raddr,
                            ty: IrType::Ref {
                                mutable,
                                inner: inner.clone(),
                            },
                            volatile: rvol,
                        });
                        raddr = loaded;
                        rty = *inner;
                        rmut = mutable;
                    }
                    match rty {
                        IrType::Bcd { digits } => return self.bcd_method(raddr, digits, method, args, expr.span),
                        IrType::Machine(mid) => {
                            if let Some(disp_eid) = self
                                .checker
                                .program
                                .naked_dispatch_externs
                                .get(&(mid, method.clone()))
                                .copied()
                            {
                                let ef = self.checker.program.externs[disp_eid as usize].clone();
                                if ef.requires_di && !self.irq_disabled {
                                    self.checker.error(
                                        format!(
                                            "calling `#[requires(di)]` method `{method}` requires interrupts disabled (`critical {{ ... }}` or `#[requires(di)]`)"
                                        ),
                                        expr.span,
                                    );
                                }
                                if args.len() != ef.params.len() {
                                    self.checker.error(
                                        format!(
                                            "`#[naked]` state method `{method}` expects {} argument(s), found {}",
                                            ef.params.len(),
                                            args.len()
                                        ),
                                        expr.span,
                                    );
                                    return None;
                                }
                                let mut arg_vals = Vec::with_capacity(args.len());
                                for (arg, (_, pty, _)) in args.iter().zip(ef.params.iter()) {
                                    let (av, aty) = self.lower_expr(arg, Some(pty))?;
                                    if aty != *pty && aty != IrType::Never {
                                        self.checker.error(
                                            format!(
                                                "type mismatch in `{method}` argument: expected `{pty:?}`, found `{aty:?}`"
                                            ),
                                            arg.span,
                                        );
                                        return None;
                                    }
                                    arg_vals.push(av);
                                }
                                let ret_ty = ef
                                    .ret
                                    .as_ref()
                                    .map(|(t, _)| t.clone())
                                    .unwrap_or(IrType::Unit);
                                let dst = (ret_ty != IrType::Unit).then(|| self.fresh_val());
                                self.emit(IrInst::ExternCall {
                                    dst,
                                    extern_fn: disp_eid,
                                    args: arg_vals,
                                });
                                return Some((dst.unwrap_or(0), ret_ty));
                            }
                            let mdef = self.checker.program.machines[mid as usize].clone();
                            // Dynamic transition: `ball.goto(StateB { ... })` or `ball.goto(StateB)`
                            if method == "goto" {
                                if !rmut {
                                    self.checker.error("cannot call `.goto()` on immutable machine", expr.span);
                                    return None;
                                }
                                if mdef.strict_transitions {
                                    self.checker.error(
                                        format!("dynamic `.goto()` is forbidden on `#[strict_transitions]` machine `{}`", mdef.name),
                                        expr.span,
                                    );
                                    return None;
                                }
                                if args.len() != 1 {
                                    self.checker.error("`.goto()` expects 1 target state argument", expr.span);
                                    return None;
                                }
                                let (tname, tfields) = match &args[0].kind {
                                    ExprKind::Ident(n) => (n.clone(), &[][..]),
                                    ExprKind::Path(segs) => (segs.join("::"), &[][..]),
                                    ExprKind::StructLit { name, fields, .. } => (name.clone(), fields.as_slice()),
                                    _ => {
                                        self.checker.error("expected state initializer in `.goto(...)`", args[0].span);
                                        return None;
                                    }
                                };
                                let Some(raw_target) = mdef.states.iter().find(|s| s.name == tname) else {
                                    self.checker.error(
                                        format!("unknown state `{tname}` for machine `{}`", mdef.name),
                                        args[0].span,
                                    );
                                    return None;
                                };
                                let to_leaf = mdef.resolve_to_leaf(raw_target.id);
                                // For dynamic transitions, require fields of newly entered states;
                                // if an ancestor also has fields and caller supplied parent fields, allow full ancestor chain,
                                // else if only leaf fields are supplied and ancestors have fields, lower_state_payload catches missing ones cleanly.
                                let entered = mdef.ancestors(to_leaf);
                                let field_vals = self.lower_state_payload(
                                    &mdef,
                                    &entered,
                                    &tname,
                                    tfields,
                                    args[0].span,
                                )?;
                                let site_id = self.checker.program.intern_site(expr.span);
                                self.emit(IrInst::StateTransition {
                                    machine_addr: raddr,
                                    machine_id: mid,
                                    from_state: None,
                                    to_state: to_leaf,
                                    field_vals,
                                    site_id,
                                });
                                return Some((0, IrType::Unit));
                            }
                            // Shared machine method `Machine::method`
                            let shared_name = format!("{}::{method}", mdef.name);
                            if let Some(sig) = self.checker.fn_sigs.get(&shared_name).cloned() {
                                let mut call_args = vec![raddr];
                                for (arg, exp) in args.iter().zip(sig.params.iter().skip(1)) {
                                    let (av, _) = self.lower_expr(arg, Some(exp))?;
                                    call_args.push(av);
                                }
                                if sig.ret_ty.is_aggregate() {
                                    let ret_slot = self.alloc_local_slot(
                                        "__sret_tmp".into(),
                                        sig.ret_ty.clone(),
                                        true,
                                    );
                                    let ret_addr = self.fresh_val();
                                    self.emit(IrInst::AddrLocal {
                                        dst: ret_addr,
                                        slot: ret_slot,
                                    });
                                    call_args.push(ret_addr);
                                    self.emit(IrInst::Call {
                                        dst: None,
                                        func: sig.id,
                                        args: call_args,
                                    });
                                    return Some((ret_addr, sig.ret_ty));
                                }
                                let dst = if sig.ret_ty == IrType::Unit {
                                    None
                                } else {
                                    Some(self.fresh_val())
                                };
                                self.emit(IrInst::Call {
                                    dst,
                                    func: sig.id,
                                    args: call_args,
                                });
                                return Some((dst.unwrap_or(0), sig.ret_ty));
                            }
                            // Dispatched state method
                            let (ret_ty, is_sret) = mdef
                                .states
                                .iter()
                                .find_map(|st| st.methods.get(method))
                                .map(|&fid| {
                                    if let Some((_, agg_ty)) = self.checker.fn_sret.get(&fid) {
                                        (agg_ty.clone(), true)
                                    } else {
                                        (
                                            self.checker.program.functions[fid as usize]
                                                .ret_ty
                                                .clone(),
                                            false,
                                        )
                                    }
                                })
                                .unwrap_or((IrType::Unit, false));
                            let mut disp_args = Vec::with_capacity(args.len() + usize::from(is_sret));
                            for arg in args {
                                let (av, _) = self.lower_expr(arg, None)?;
                                disp_args.push(av);
                            }
                            if is_sret {
                                let ret_slot = self.alloc_local_slot(
                                    "__sret_tmp".into(),
                                    ret_ty.clone(),
                                    true,
                                );
                                let ret_addr = self.fresh_val();
                                self.emit(IrInst::AddrLocal {
                                    dst: ret_addr,
                                    slot: ret_slot,
                                });
                                disp_args.push(ret_addr);
                                self.emit(IrInst::StateDispatch {
                                    dst: None,
                                    machine_addr: raddr,
                                    machine_id: mid,
                                    method: method.clone(),
                                    args: disp_args,
                                });
                                return Some((ret_addr, ret_ty));
                            }
                            let dst = if ret_ty == IrType::Unit {
                                None
                            } else {
                                Some(self.fresh_val())
                            };
                            self.emit(IrInst::StateDispatch {
                                dst,
                                machine_addr: raddr,
                                machine_id: mid,
                                method: method.clone(),
                                args: disp_args,
                            });
                            return Some((dst.unwrap_or(0), ret_ty));
                        }
                        IrType::Pool { elem, capacity } => {
                            let elem_size = self.checker.program.type_size(&elem);
                            match method.as_str() {
                                "alloc" | "alloc_or_panic" => {
                                    if !rmut {
                                        self.checker.error("cannot call `.alloc()` on immutable pool", expr.span);
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error("`pool.alloc(init)` expects 1 argument", expr.span);
                                        return None;
                                    }
                                    let (init_val, init_ty) = self.lower_expr(&args[0], Some(&elem))?;
                                    if init_ty != *elem {
                                        self.checker.error(
                                            format!(
                                                "`pool.alloc()` type mismatch: expected `{elem:?}`, found `{init_ty:?}`"
                                            ),
                                            args[0].span,
                                        );
                                        return None;
                                    }
                                    let init_addr = if init_ty.is_scalar() {
                                        let tmp = self.alloc_local("__pool_init".into(), init_ty.clone(), true);
                                        self.emit(IrInst::StoreLocal { slot: tmp, val: init_val, ty: init_ty });
                                        let a = self.fresh_val();
                                        self.emit(IrInst::AddrLocal { dst: a, slot: tmp });
                                        a
                                    } else {
                                        init_val
                                    };
                                    let dst = self.fresh_val();
                                    let soa_info = self
                                        .resolve_soa_pool_gid(receiver)
                                        .and_then(|gid| self.checker.soa_pools.get(&gid).cloned());
                                    let alloc_elem_size = if soa_info.is_some() { 0 } else { elem_size };
                                    self.emit(IrInst::PoolAlloc {
                                        dst,
                                        pool_addr: raddr,
                                        init_addr,
                                        elem_size: alloc_elem_size,
                                        capacity,
                                    });
                                    let handle_ty = IrType::Handle(elem);
                                    if method == "alloc_or_panic" {
                                        let none = self.fresh_val();
                                        self.emit(IrInst::ConstInt { dst: none, ty: handle_ty.clone(), val: 255 });
                                        let valid = self.fresh_val();
                                        let site_id = self.checker.program.intern_site(expr.span);
                                        self.emit(IrInst::BinOp { dst: valid, op: IrBinOp::Ne,
                                            mode: ArithMode::Wrapping, ty: handle_ty.clone(), lhs: dst, rhs: none, site_id });
                                        let ok = self.new_block();
                                        let fail = self.new_block();
                                        self.set_term(Terminator::Branch { cond: valid, then_bb: ok, else_bb: fail });
                                        self.cur_bb = fail;
                                        self.emit(IrInst::Panic { code: PanicCode::InvalidHandle, site_id });
                                        self.set_term(Terminator::Unreachable);
                                        self.cur_bb = ok;
                                        if let Some(soa) = soa_info {
                                            self.emit_soa_scatter_init(&soa, dst, init_addr, site_id);
                                        }
                                    } else if let Some(soa) = soa_info {
                                        let site_id = self.checker.program.intern_site(expr.span);
                                        let none = self.fresh_val();
                                        self.emit(IrInst::ConstInt { dst: none, ty: handle_ty.clone(), val: 255 });
                                        let valid = self.fresh_val();
                                        self.emit(IrInst::BinOp { dst: valid, op: IrBinOp::Ne,
                                            mode: ArithMode::Wrapping, ty: handle_ty.clone(), lhs: dst, rhs: none, site_id });
                                        let scatter_bb = self.new_block();
                                        let done_bb = self.new_block();
                                        self.set_term(Terminator::Branch { cond: valid, then_bb: scatter_bb, else_bb: done_bb });
                                        self.cur_bb = scatter_bb;
                                        self.emit_soa_scatter_init(&soa, dst, init_addr, site_id);
                                        self.set_term(Terminator::Goto(done_bb));
                                        self.cur_bb = done_bb;
                                    }
                                    return Some((dst, handle_ty));
                                }
                                "free" => {
                                    if !rmut {
                                        self.checker.error("cannot call `.free()` on immutable pool", expr.span);
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error("`pool.free(handle)` expects 1 argument", expr.span);
                                        return None;
                                    }
                                    let expected_h = IrType::Handle(elem.clone());
                                    let (hval, hty) = self.lower_expr(&args[0], Some(&expected_h))?;
                                    if hty != expected_h {
                                        self.checker.error(
                                            format!(
                                                "`pool.free()` handle type mismatch: expected `{expected_h:?}`, found `{hty:?}`"
                                            ),
                                            args[0].span,
                                        );
                                        return None;
                                    }
                                    let site_id = self.checker.program.intern_site(expr.span);
                                    if self.resolve_soa_pool_gid(receiver).is_some() {
                                        self.emit(IrInst::PoolFree {
                                            pool_addr: raddr,
                                            handle: hval,
                                            elem_size: 0,
                                            capacity,
                                            site_id,
                                        });
                                        return Some((0, IrType::Unit));
                                    }
                                    let (pool_addr, handle) = self.emit_pool_exit_hooks(
                                        &elem, raddr, hval, elem_size, capacity, site_id,
                                    );
                                    self.emit(IrInst::PoolFree {
                                        pool_addr,
                                        handle,
                                        elem_size,
                                        capacity,
                                        site_id,
                                    });
                                    return Some((0, IrType::Unit));
                                }
                                "get" | "get_mut" => {
                                    if self.resolve_soa_pool_gid(receiver).is_some() {
                                        self.checker.error(
                                            format!(
                                                "cannot take whole-struct reference via `.{method}()` on `#[layout(soa)]` pool; access individual fields (e.g. `pool.{method}(h).field`)"
                                            ),
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let want_mut = method == "get_mut";
                                    if want_mut && !rmut {
                                        self.checker.error("cannot call `.get_mut()` on immutable pool", expr.span);
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error("`pool.get(handle)` expects 1 argument", expr.span);
                                        return None;
                                    }
                                    let expected_h = IrType::Handle(elem.clone());
                                    let (hval, hty) = self.lower_expr(&args[0], Some(&expected_h))?;
                                    if hty != expected_h {
                                        self.checker.error(
                                            format!(
                                                "`pool.{method}()` handle type mismatch: expected `{expected_h:?}`, found `{hty:?}`"
                                            ),
                                            args[0].span,
                                        );
                                        return None;
                                    }
                                    let site_id = self.checker.program.intern_site(expr.span);
                                    let dst = self.fresh_val();
                                    self.emit(IrInst::PoolElemAddr {
                                        dst,
                                        pool_addr: raddr,
                                        handle: hval,
                                        elem_size,
                                        capacity,
                                        site_id,
                                    });
                                    return Some((
                                        dst,
                                        IrType::Ref {
                                            mutable: want_mut,
                                            inner: elem,
                                        },
                                    ));
                                }
                                _ => {}
                            }
                        }
                        IrType::Queue { elem, capacity } => {
                            let elem_size = self.checker.program.type_size(&elem);
                            match method.as_str() {
                                "push" => {
                                    if !rmut {
                                        self.checker.error(
                                            "cannot call `.push()` on immutable queue",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error(
                                            "`queue.push(val)` expects 1 argument",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let (val_id, val_ty) =
                                        self.lower_expr(&args[0], Some(&elem))?;
                                    let coerced = if let Some((cv, _)) = self.coerce_value(
                                        val_id,
                                        val_ty.clone(),
                                        &elem,
                                        args[0].span,
                                    ) {
                                        cv
                                    } else {
                                        self.checker.error(
                                            format!(
                                                "`queue.push()` type mismatch: expected `{elem:?}`, found `{val_ty:?}`"
                                            ),
                                            args[0].span,
                                        );
                                        return None;
                                    };
                                    if let Some(gid) = self.extract_receiver_global_id(receiver)
                                        && (self.current_isr_source.is_some() || !self.irq_disabled)
                                    {
                                        self.checker.queue_spsc_accesses.push((
                                            self.fn_idx,
                                            gid,
                                            true,
                                            expr.span,
                                        ));
                                    }
                                    let dst = self.fresh_val();
                                    self.emit(IrInst::QueuePush {
                                        dst,
                                        queue_addr: raddr,
                                        val: coerced,
                                        elem_ty: *elem,
                                        capacity,
                                    });
                                    return Some((dst, IrType::Bool));
                                }
                                "pop" => {
                                    if !rmut {
                                        self.checker.error(
                                            "cannot call `.pop()` on immutable queue",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error(
                                            "`queue.pop(&mut out)` expects 1 argument",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let expected_ref = IrType::Ref {
                                        mutable: true,
                                        inner: elem.clone(),
                                    };
                                    let (out_addr, out_ty) =
                                        self.lower_expr(&args[0], Some(&expected_ref))?;
                                    if out_ty != expected_ref {
                                        self.checker.error(
                                            format!(
                                                "`queue.pop()` argument must be `&mut {elem:?}`, found `{out_ty:?}`"
                                            ),
                                            args[0].span,
                                        );
                                        return None;
                                    }
                                    if let Some(gid) = self.extract_receiver_global_id(receiver)
                                        && (self.current_isr_source.is_some() || !self.irq_disabled)
                                    {
                                        self.checker.queue_spsc_accesses.push((
                                            self.fn_idx,
                                            gid,
                                            false,
                                            expr.span,
                                        ));
                                    }
                                    let dst = self.fresh_val();
                                    self.emit(IrInst::QueuePop {
                                        dst,
                                        queue_addr: raddr,
                                        out_addr,
                                        elem_size,
                                        capacity,
                                    });
                                    return Some((dst, IrType::Bool));
                                }
                                "is_empty" => {
                                    if !args.is_empty() {
                                        self.checker.error(
                                            "`queue.is_empty()` expects 0 arguments",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let dst = self.fresh_val();
                                    self.emit(IrInst::QueueIsEmpty {
                                        dst,
                                        queue_addr: raddr,
                                        elem_size,
                                        capacity,
                                    });
                                    return Some((dst, IrType::Bool));
                                }
                                "len" => {
                                    if !args.is_empty() {
                                        self.checker.error(
                                            "`queue.len()` expects 0 arguments",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let dst = self.fresh_val();
                                    self.emit(IrInst::QueueLen {
                                        dst,
                                        queue_addr: raddr,
                                        elem_size,
                                        capacity,
                                    });
                                    return Some((dst, IrType::Int(IntType::U8)));
                                }
                                _ => {}
                            }
                        }
                        IrType::Struct(sid) => {
                            let sdef = self.checker.program.structs[sid as usize].clone();
                            let mangled = format!("{}::{method}", sdef.name);
                            if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                                return self.lower_impl_method_call(
                                    &sdef.name,
                                    method,
                                    &mangled,
                                    sig,
                                    &IrType::Struct(sid),
                                    Some((raddr, rmut, rvol)),
                                    None,
                                    args,
                                    expr.span,
                                );
                            }
                            if let Some((_, IrType::FnPtr(sig_id), offset)) =
                                sdef.fields.iter().find(|(n, _, _)| n == method)
                            {
                                let faddr = if *offset == 0 {
                                    raddr
                                } else {
                                    let a = self.fresh_val();
                                    self.emit(IrInst::FieldAddr {
                                        dst: a,
                                        base: raddr,
                                        byte_offset: *offset,
                                    });
                                    a
                                };
                                let fp_val = self.fresh_val();
                                self.emit(IrInst::LoadPtr {
                                    dst: fp_val,
                                    addr: faddr,
                                    ty: IrType::FnPtr(*sig_id),
                                    volatile: rvol,
                                });
                                return self.lower_fn_ptr_call(
                                    fp_val,
                                    *sig_id,
                                    args,
                                    expr.span,
                                );
                            }
                        }
                        IrType::Enum { ref name, repr } => {
                            let tname = name.clone();
                            let mangled = format!("{tname}::{method}");
                            if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                                let ety = IrType::Enum {
                                    name: tname.clone(),
                                    repr,
                                };
                                return self.lower_impl_method_call(
                                    &tname,
                                    method,
                                    &mangled,
                                    sig,
                                    &ety,
                                    Some((raddr, rmut, rvol)),
                                    None,
                                    args,
                                    expr.span,
                                );
                            }
                        }
                        _ => {}
                    }
                }

                let (rval, rty) = match value {
                    Some(value) => value,
                    None => self.lower_expr(receiver, None)?,
                };
                match &rty {
                    IrType::Struct(sid) => {
                        let sdef = self.checker.program.structs[*sid as usize].clone();
                        let mangled = format!("{}::{method}", sdef.name);
                        if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                            return self.lower_impl_method_call(
                                &sdef.name,
                                method,
                                &mangled,
                                sig,
                                &rty,
                                None,
                                Some(rval),
                                args,
                                expr.span,
                            );
                        }
                        if let Some((_, IrType::FnPtr(sig_id), offset)) =
                            sdef.fields.iter().find(|(n, _, _)| n == method)
                        {
                            let faddr = if *offset == 0 {
                                rval
                            } else {
                                let a = self.fresh_val();
                                self.emit(IrInst::FieldAddr {
                                    dst: a,
                                    base: rval,
                                    byte_offset: *offset,
                                });
                                a
                            };
                            let fp_val = self.fresh_val();
                            self.emit(IrInst::LoadPtr {
                                dst: fp_val,
                                addr: faddr,
                                ty: IrType::FnPtr(*sig_id),
                                volatile: false,
                            });
                            return self.lower_fn_ptr_call(fp_val, *sig_id, args, expr.span);
                        }
                    }
                    IrType::Enum { name, .. } => {
                        let tname = name.clone();
                        let mangled = format!("{tname}::{method}");
                        if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                            return self.lower_impl_method_call(
                                &tname,
                                method,
                                &mangled,
                                sig,
                                &rty,
                                None,
                                Some(rval),
                                args,
                                expr.span,
                            );
                        }
                    }
                    _ => {}
                }
                if method == "len" && args.is_empty() {
                    match &rty {
                        IrType::Array { len, .. } => {
                            let dst = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst,
                                ty: IrType::Int(IntType::U16),
                                val: *len as i64,
                            });
                            return Some((dst, IrType::Int(IntType::U16)));
                        }
                        IrType::Ref { inner, .. }
                            if matches!(inner.as_ref(), IrType::Array { .. }) =>
                        {
                            let IrType::Array { len, .. } = inner.as_ref() else {
                                unreachable!();
                            };
                            let dst = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst,
                                ty: IrType::Int(IntType::U16),
                                val: *len as i64,
                            });
                            return Some((dst, IrType::Int(IntType::U16)));
                        }
                        IrType::Slice { .. } | IrType::ConstSlice(_) => {
                            let dst = self.fresh_val();
                            self.emit(IrInst::SliceLen { dst, slice: rval });
                            return Some((dst, IrType::Int(IntType::U16)));
                        }
                        _ => {}
                    }
                }
                if let IrType::Fixed { base, frac_bits } = rty {
                    if method == "int" && args.is_empty() {
                        let dst = self.fresh_val();
                        self.emit(IrInst::FixedInt {
                            dst,
                            val: rval,
                            base,
                            frac_bits,
                        });
                        return Some((dst, IrType::Int(base)));
                    }
                    if method == "raw" && args.is_empty() {
                        return Some((rval, IrType::Int(base)));
                    }
                }
                if let IrType::VolatileRef { mutable, ref inner } = rty {
                    if method == "read" && args.is_empty() {
                        let dst = self.fresh_val();
                        let inner_ty = (**inner).clone();
                        self.emit(IrInst::LoadPtr {
                            dst,
                            addr: rval,
                            ty: inner_ty.clone(),
                            volatile: true,
                        });
                        return Some((dst, inner_ty));
                    }
                    if method == "write" {
                        if !mutable {
                            self.checker.error(
                                "cannot call `.write()` on immutable `&volatile` pointer",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 1 {
                            self.checker.error(
                                format!("`.write()` expects 1 argument, found {}", args.len()),
                                expr.span,
                            );
                            return None;
                        }
                        let inner_ty = (**inner).clone();
                        let (v, vt) = self.lower_expr(&args[0], Some(&inner_ty))?;
                        let final_v = if let Some((cv, _)) =
                            self.coerce_value(v, vt.clone(), &inner_ty, args[0].span)
                        {
                            cv
                        } else {
                            self.checker.error(
                                format!(
                                    "`.write()` argument type mismatch: expected `{inner_ty:?}`, found `{vt:?}`"
                                ),
                                args[0].span,
                            );
                            v
                        };
                        self.emit(IrInst::StorePtr {
                            addr: rval,
                            val: final_v,
                            ty: inner_ty,
                            volatile: true,
                        });
                        return Some((0, IrType::Unit));
                    }
                    if method == "addr" && args.is_empty() {
                        return Some((rval, IrType::Int(IntType::U16)));
                    }
                }
                if matches!(rty, IrType::FnPtr(_)) && method == "addr" && args.is_empty() {
                    return Some((rval, IrType::Int(IntType::U16)));
                }
                self.checker.error(
                    format!("unknown method `{method}` on type `{rty:?}`"),
                    expr.span,
                );
                None
            }
            ExprKind::StructLit { name, .. } => {
                let resolved = self.checker.resolve_self_name(name).to_string();
                let Some(&sid) = self.checker.struct_ids.get(&resolved) else {
                    self.checker
                        .error(format!("unknown struct `{name}`"), expr.span);
                    return None;
                };
                let sty = IrType::Struct(sid);
                let tmp_slot = self.alloc_local_slot(
                    format!("__struct_tmp_{sid}"),
                    sty.clone(),
                    true,
                );
                let base_addr = self.fresh_val();
                self.emit(IrInst::AddrLocal {
                    dst: base_addr,
                    slot: tmp_slot,
                });
                self.lower_expr_into(expr, base_addr, &sty)?;
                Some((base_addr, sty))
            }
            ExprKind::ArrayLit(elems) => {
                let expected_elem = match expected {
                    Some(IrType::Array { elem, .. }) => Some(elem.as_ref().clone()),
                    _ => None,
                };
                let len = elems.len() as u16;
                let mut lowered = Vec::with_capacity(elems.len());
                let mut elem_ty = expected_elem.clone().unwrap_or(IrType::Int(IntType::U8));
                for (i, e) in elems.iter().enumerate() {
                    let (v, t) = self.lower_expr(e, if i == 0 { expected_elem.as_ref() } else { Some(&elem_ty) })?;
                    if i == 0 { elem_ty = t; }
                    else if t != elem_ty {
                        self.checker.error(format!("array element type mismatch: `{elem_ty:?}` vs `{t:?}`"), e.span);
                        return None;
                    }
                    lowered.push(v);
                }
                let arr_ty = IrType::Array {
                    elem: Box::new(elem_ty.clone()),
                    len,
                };
                let tmp_slot = self.alloc_local_slot("__arr_tmp".into(), arr_ty.clone(), true);
                let base_addr = self.fresh_val();
                self.emit(IrInst::AddrLocal {
                    dst: base_addr,
                    slot: tmp_slot,
                });
                let esize = self.checker.program.type_size(&elem_ty);
                for (i, v) in lowered.into_iter().enumerate() {
                    let eaddr = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: eaddr,
                        base: base_addr,
                        byte_offset: (i as u16) * esize,
                    });
                    if elem_ty.is_scalar() {
                        self.emit(IrInst::StorePtr {
                            addr: eaddr,
                            val: v,
                            ty: elem_ty.clone(),
                            volatile: false,
                        });
                    } else {
                        self.emit_aggregate_copy_to_addr(eaddr, v, &elem_ty);
                    }
                }
                Some((base_addr, arr_ty))
            }
            ExprKind::ArrayRepeat { val, len } => {
                let expected_elem = match expected {
                    Some(IrType::Array { elem, .. }) => Some(elem.as_ref().clone()),
                    _ => None,
                };
                let (v, elem_ty) = self.lower_expr(val, expected_elem.as_ref())?;
                let arr_ty = IrType::Array {
                    elem: Box::new(elem_ty.clone()),
                    len: *len,
                };
                let tmp_slot = self.alloc_local_slot("__arr_rep".into(), arr_ty.clone(), true);
                let base_addr = self.fresh_val();
                self.emit(IrInst::AddrLocal {
                    dst: base_addr,
                    slot: tmp_slot,
                });
                let esize = self.checker.program.type_size(&elem_ty);
                self.emit_repeat_into(base_addr, v, &elem_ty, esize, *len);
                Some((base_addr, arr_ty))
            }
            ExprKind::Match { scrutinee, arms } => self.lower_match(scrutinee, arms, expected, expr.span),
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let narrow_cmp = self.extract_const_cmp_narrowing(cond);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.lower_cond(cond, then_bb, else_bb, "`if` condition must be `bool`", cond.span);

                let saved_narrow = self.narrowed_locals.clone();
                if let Some((slot, op, c, cur)) = narrow_cmp
                    && let Some(refined) = IntRange::refine_cmp(cur, op, c, true)
                {
                    self.narrowed_locals.insert(slot, refined);
                }
                self.cur_bb = then_bb;
                let then_val = self.lower_block(then_block, expected);
                let then_end_bb = self.cur_bb;
                let then_falls_through = !self.is_terminated();
                let then_range = then_val
                    .as_ref()
                    .and_then(|(v, t)| self.val_range(*v, t));
                self.narrowed_locals = saved_narrow.clone();

                let res_ty = then_val
                    .as_ref()
                    .map(|(_, t)| t.clone())
                    .unwrap_or(IrType::Unit);
                let res_slot = if res_ty != IrType::Unit && else_branch.is_some() {
                    Some(self.alloc_local("__if_tmp".into(), res_ty.clone(), true))
                } else {
                    None
                };

                if then_falls_through {
                    self.cur_bb = then_end_bb;
                    if let (Some(slot), Some((v, _))) = (res_slot, then_val) {
                        if res_ty.is_scalar() {
                            self.emit(IrInst::StoreLocal {
                                slot,
                                val: v,
                                ty: res_ty.clone(),
                            });
                        } else {
                            self.emit_aggregate_copy_to_local(slot, v, &res_ty);
                        }
                    }
                    self.set_term(Terminator::Goto(join_bb));
                }

                if let Some((slot, op, c, cur)) = narrow_cmp
                    && let Some(refined) = IntRange::refine_cmp(cur, op, c, false)
                {
                    self.narrowed_locals.insert(slot, refined);
                }
                self.cur_bb = else_bb;
                let else_val = else_branch
                    .as_ref()
                    .and_then(|eb| self.lower_expr(eb, Some(&res_ty)));
                let else_range = else_val
                    .as_ref()
                    .and_then(|(v, t)| self.val_range(*v, t));
                self.narrowed_locals = saved_narrow;
                if let Some((_, ty)) = &else_val
                    && then_falls_through && *ty != res_ty && *ty != IrType::Never
                {
                    self.checker.error(format!("if branches have incompatible types: `{res_ty:?}` vs `{ty:?}`"), expr.span);
                }
                if !self.is_terminated() {
                    if let (Some(slot), Some((v, _))) = (res_slot, else_val) {
                        if res_ty.is_scalar() {
                            self.emit(IrInst::StoreLocal {
                                slot,
                                val: v,
                                ty: res_ty.clone(),
                            });
                        } else {
                            self.emit_aggregate_copy_to_local(slot, v, &res_ty);
                        }
                    }
                    self.set_term(Terminator::Goto(join_bb));
                }

                self.cur_bb = join_bb;
                if let Some(slot) = res_slot {
                    let dst = self.fresh_val();
                    if res_ty.is_scalar() {
                        self.emit(IrInst::LoadLocal {
                            dst,
                            slot,
                            ty: res_ty.clone(),
                        });
                        match (then_range, else_range) {
                            (Some(tr), Some(er)) => {
                                self.val_ranges.insert(dst, tr.union(er));
                            }
                            (Some(r), None) | (None, Some(r)) => {
                                self.val_ranges.insert(dst, r);
                            }
                            (None, None) => {}
                        }
                    } else {
                        self.emit(IrInst::AddrLocal { dst, slot });
                    }
                    Some((dst, res_ty))
                } else {
                    Some((0, IrType::Unit))
                }
            }
            ExprKind::Block(block) => self.lower_block(block, expected),
            ExprKind::WithBank { banks, body } => {
                let target = self.checker.program.target.clone();
                let mut found_group: Option<(String, bool)> = None;
                if let Some(t) = target {
                    for bg in &t.bank_groups {
                        if banks.iter().all(|b| bg.banks.iter().any(|d| &d.name == b)) {
                            // Check duplicate or overlapping banks in combination (e.g. HighMainRam + VramAlu)
                            let mut resolved_defs: Vec<&BankDef> = Vec::with_capacity(banks.len());
                            let mut seen_b = std::collections::HashSet::new();
                            for b in banks {
                                if !seen_b.insert(b.as_str()) {
                                    self.checker.error(
                                        format!("duplicate bank `{b}` in `with bank(...)`"),
                                        expr.span,
                                    );
                                }
                                if let Some(def) = bg.banks.iter().find(|d| &d.name == b) {
                                    resolved_defs.push(def);
                                }
                            }
                            for i in 0..resolved_defs.len() {
                                for j in (i + 1)..resolved_defs.len() {
                                    if resolved_defs[i].overlaps(resolved_defs[j]) {
                                        self.checker.error(
                                            format!(
                                                "overlapping banks `{}` and `{}` cannot be mapped simultaneously in `{}`",
                                                resolved_defs[i].name, resolved_defs[j].name, bg.name
                                            ),
                                            expr.span,
                                        );
                                    }
                                }
                            }
                            let mut sorted_req = banks.clone();
                            sorted_req.sort();
                            let has_switch = bg.switches.iter().any(|(combo, _)| {
                                let mut s = combo.clone();
                                s.sort();
                                s == sorted_req
                            });
                            if !has_switch {
                                self.checker.error(
                                    format!(
                                        "bank combination `{}` has no matching `switch` arm in `{}`",
                                        banks.join(" + "),
                                        bg.name
                                    ),
                                    expr.span,
                                );
                            }
                            let req_di = resolved_defs.iter().any(|d| d.requires_di);
                            found_group = Some((bg.name.clone(), req_di));
                            break;
                        }
                    }
                }
                let Some((group_name, req_di)) = found_group else {
                    self.checker.error(
                        format!(
                            "unknown bank combination `{}` in `with bank(...)`",
                            banks.join(" + ")
                        ),
                        expr.span,
                    );
                    return self.lower_block(body, expected);
                };

                let prev_banks = self
                    .active_banks
                    .get(&group_name)
                    .cloned()
                    .unwrap_or_default();
                let prev_di = self.irq_disabled;
                let needs_di = req_di && !prev_di;

                self.emit(IrInst::BankEnter {
                    group: group_name.clone(),
                    banks: banks.clone(),
                    needs_di,
                });
                self.active_banks.insert(group_name.clone(), banks.clone());
                if req_di {
                    self.irq_disabled = true;
                }
                self.scope_unwind_stack.push(ScopeUnwindEntry {
                    kind: ScopeUnwindKind::Bank {
                        group: group_name.clone(),
                        prev_banks: prev_banks.clone(),
                        restore_ei: needs_di,
                    },
                    loop_depth: self.loop_stack.len(),
                });

                let res = self.lower_block(body, expected);

                self.scope_unwind_stack.pop();
                self.active_banks.insert(group_name.clone(), prev_banks.clone());
                self.irq_disabled = prev_di;
                if !self.is_terminated() {
                    self.emit(IrInst::BankExit {
                        group: group_name,
                        restore_banks: prev_banks,
                        restore_ei: needs_di,
                    });
                }
                res.or(Some((0, IrType::Unit)))
            }
            ExprKind::Critical { body } => {
                let prev_di = self.irq_disabled;
                let needs_di = !prev_di;
                if needs_di {
                    self.emit(IrInst::CriticalEnter);
                    self.irq_disabled = true;
                    self.scope_unwind_stack.push(ScopeUnwindEntry {
                        kind: ScopeUnwindKind::Critical,
                        loop_depth: self.loop_stack.len(),
                    });
                }
                let res = self.lower_block(body, expected);
                if needs_di {
                    self.scope_unwind_stack.pop();
                    self.irq_disabled = prev_di;
                    if !self.is_terminated() {
                        self.emit(IrInst::CriticalExit);
                    }
                }
                res.or(Some((0, IrType::Unit)))
            }
            ExprKind::Unsafe { body } => {
                self.unsafe_depth += 1;
                let res = self.lower_block(body, expected);
                self.unsafe_depth -= 1;
                res.or(Some((0, IrType::Unit)))
            }
            ExprKind::Goto { state_name, fields } => {
                let context = self.match_ctx.map(|(mid, sid, _, _)|
                    (mid, Some(sid), self.machine_ctx.is_some_and(|(_, _, hook)| hook)))
                    .or(self.machine_ctx);
                let Some((mid, Some(cur_sid), is_hook)) = context else {
                    self.checker.error(
                        "`goto` requires an `on <State>` handler or narrowed machine match arm",
                        expr.span,
                    );
                    return None;
                };
                if is_hook {
                    self.checker.error(
                        "`goto` is not permitted directly inside `on_enter` or `on_exit`",
                        expr.span,
                    );
                    return None;
                }
                let mdef = self.checker.program.machines[mid as usize].clone();
                let target_name = state_name.strip_prefix(&format!("{}::", mdef.name)).unwrap_or(state_name);
                let Some(raw_target) = mdef.states.iter().find(|s| s.name == target_name) else {
                    self.checker.error(
                        format!("unknown target state `{state_name}` in machine `{}`", mdef.name),
                        expr.span,
                    );
                    return None;
                };
                let to_leaf = mdef.resolve_to_leaf(raw_target.id);
                let cur_st = &mdef.states[cur_sid as usize];
                // 100% static transition verification (covering all leaves if `on ParentState`)!
                let mut transition_ok = true;
                let from_name = cur_st.name.clone();
                for sid in cur_st.leaf_range.0..=cur_st.leaf_range.1 {
                    if mdef.states[sid as usize].is_leaf
                        && mdef.is_ancestor(cur_sid, sid)
                        && !mdef.is_transition_allowed(sid, to_leaf)
                    {
                        transition_ok = false;
                        break;
                    }
                }
                if !transition_ok {
                    self.checker.error(
                        format!(
                            "forbidden static state transition `{}: {from_name} -> {state_name}`",
                            mdef.name
                        ),
                        expr.span,
                    );
                    return None;
                }
                let lca = mdef.lca(cur_sid, to_leaf);
                let entered: Vec<u8> = mdef
                    .ancestors(to_leaf)
                    .into_iter()
                    .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                    .collect();
                let field_vals =
                    self.lower_state_payload(&mdef, &entered, state_name, fields, expr.span)?;
                if self.match_ctx.is_some() && self.logical_ret_ty() != IrType::Unit {
                    self.checker.error("static `goto` in match requires a unit-returning function", expr.span);
                    return None;
                }
                let self_var = if let Some((mid, _, slot, mutable)) = self.match_ctx {
                    VarInfo { slot, ty: IrType::Ref { mutable, inner: Box::new(IrType::Machine(mid)) }, mutable: false }
                } else { self.lookup_var("self")? };
                if !matches!(self_var.ty, IrType::Ref { mutable: true, .. }) {
                    self.checker.error(
                        "`goto` requires `&mut self` receiver",
                        expr.span,
                    );
                    return None;
                }
                let self_ptr = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: self_ptr,
                    slot: self_var.slot,
                    ty: self_var.ty,
                });
                let site_id = self.checker.program.intern_site(expr.span);
                self.unwind_bank_scopes(0);
                // Known source state when `cur_sid` is a leaf; `None` if `goto` lives in an `on ParentState` method.
                let known_from = mdef.states[cur_sid as usize].is_leaf.then_some(cur_sid);
                self.emit(IrInst::StateTransition {
                    machine_addr: self_ptr,
                    machine_id: mid,
                    from_state: known_from,
                    to_state: to_leaf,
                    field_vals,
                    site_id,
                });
                // AD-11: `goto` is a diverging expression (`!`) — immediately exit handler!
                self.emit_return(None);
                Some((0, IrType::Never))
            }
            ExprKind::IsState {
                expr: target_expr,
                segments,
            } => {
                let mut resolved_machine: Option<(u32, String, String)> = None;
                for split in (1..segments.len()).rev() {
                    let m_cand = segments[..split].join("::");
                    if let Some(&mid) = self.checker.machine_ids.get(&m_cand) {
                        let s_cand = segments[split..].join("::");
                        resolved_machine = Some((mid, m_cand, s_cand));
                        break;
                    }
                }
                let Some((mid, machine_name, state_name)) = resolved_machine else {
                    self.checker.error(
                        format!("unknown machine `{}` in `is_state!`", segments[0]),
                        expr.span,
                    );
                    return None;
                };
                let Some(st) = self.checker.program.machines[mid as usize]
                    .states
                    .iter()
                    .find(|s| s.name == state_name)
                    .cloned()
                else {
                    self.checker.error(
                        format!("unknown state `{state_name}` in machine `{machine_name}`"),
                        expr.span,
                    );
                    return None;
                };
                let (mut maddr, mut mty, _) = self.lower_lvalue(target_expr)?;
                if let IrType::Ref { mutable, inner } = mty {
                    let loaded = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: loaded,
                        addr: maddr,
                        ty: IrType::Ref {
                            mutable,
                            inner: inner.clone(),
                        },
                        volatile: false,
                    });
                    maddr = loaded;
                    mty = *inner;
                }
                if mty != IrType::Machine(mid) {
                    self.checker.error(
                        format!(
                            "`is_state!` target has type `{mty:?}`, expected machine `{machine_name}`"
                        ),
                        target_expr.span,
                    );
                    return None;
                }
                let tag = self.fresh_val();
                self.emit(IrInst::StateTag {
                    dst: tag,
                    machine_addr: maddr,
                    machine_id: mid,
                });
                let site_id = self.checker.program.intern_site(expr.span);
                let dst = if st.leaf_range.0 == st.leaf_range.1 {
                    let expected_tag = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst: expected_tag,
                        ty: IrType::Int(IntType::U8),
                        val: st.leaf_range.0 as i64,
                    });
                    let d = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: d,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Checked,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: expected_tag,
                        site_id,
                    });
                    d
                } else {
                    let lo_v = self.fresh_val();
                    let hi_v = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst: lo_v,
                        ty: IrType::Int(IntType::U8),
                        val: st.leaf_range.0 as i64,
                    });
                    self.emit(IrInst::ConstInt {
                        dst: hi_v,
                        ty: IrType::Int(IntType::U8),
                        val: st.leaf_range.1 as i64,
                    });
                    let ge_lo = self.fresh_val();
                    let le_hi = self.fresh_val();
                    let d = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: ge_lo,
                        op: IrBinOp::Ge,
                        mode: ArithMode::Checked,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: lo_v,
                        site_id,
                    });
                    self.emit(IrInst::BinOp {
                        dst: le_hi,
                        op: IrBinOp::Le,
                        mode: ArithMode::Checked,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: hi_v,
                        site_id,
                    });
                    self.emit(IrInst::BinOp {
                        dst: d,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Checked,
                        ty: IrType::Bool,
                        lhs: ge_lo,
                        rhs: le_hi,
                        site_id,
                    });
                    d
                };
                Some((dst, IrType::Bool))
            }
            ExprKind::Assert { cond } => {
                let (cval, cty) = self.lower_expr(cond, Some(&IrType::Bool))?;
                if cty != IrType::Bool {
                    self.checker
                        .error("`assert!` condition must be `bool`", cond.span);
                }
                let site_id = self.checker.program.intern_site(expr.span);
                self.emit(IrInst::Assert {
                    cond: cval,
                    site_id,
                    kind: AssertKind::User,
                });
                Some((0, IrType::Unit))
            }
            ExprKind::InlineAsm {
                template,
                inputs,
                outputs,
                clobbers,
            } => {
                let resolved_template = self.resolve_asm_template(template, expr.span);
                let reg_width = |r: &str| -> Option<u16> {
                    match r.to_ascii_lowercase().as_str() {
                        "a" | "b" | "c" | "d" | "e" | "h" | "l" => Some(1),
                        "bc" | "de" | "hl" | "ix" | "iy" => Some(2),
                        "hlde" | "dehl" => Some(4),
                        _ => None,
                    }
                };
                let mut seen_in_regs = std::collections::HashSet::new();
                let mut ir_inputs = Vec::with_capacity(inputs.len());
                for op in inputs {
                    let r_low = op.reg.to_ascii_lowercase();
                    let Some(rw) = reg_width(&r_low) else {
                        self.checker.error(
                            format!("unsupported `asm!` input register `{}`", op.reg),
                            op.span,
                        );
                        continue;
                    };
                    if !seen_in_regs.insert(r_low.clone()) {
                        self.checker.error(
                            format!("duplicate `asm!` input register `{}`", op.reg),
                            op.span,
                        );
                        continue;
                    }
                    if let Some((val, ty)) = self.lower_expr(&op.expr, None) {
                        let tsz = self.checker.program.type_size(&ty);
                        if tsz != rw {
                            self.checker.error(
                                format!(
                                    "`asm!` input register `{}` is {rw} byte(s), but operand has size {tsz} byte(s)",
                                    op.reg
                                ),
                                op.span,
                            );
                        } else {
                            ir_inputs.push((r_low, val, ty));
                        }
                    }
                }
                let mut seen_out_regs = std::collections::HashSet::new();
                let mut ir_outputs = Vec::with_capacity(outputs.len());
                for op in outputs {
                    let r_low = op.reg.to_ascii_lowercase();
                    let Some(rw) = reg_width(&r_low) else {
                        self.checker.error(
                            format!("unsupported `asm!` output register `{}`", op.reg),
                            op.span,
                        );
                        continue;
                    };
                    if !seen_out_regs.insert(r_low.clone()) {
                        self.checker.error(
                            format!("duplicate `asm!` output register `{}`", op.reg),
                            op.span,
                        );
                        continue;
                    }
                    if let Some((addr, ty, is_mut, _is_vol)) = self.lower_lvalue_ext(&op.expr) {
                        if !is_mut {
                            self.checker.error(
                                "`asm!` output operand must be a mutable place",
                                op.span,
                            );
                            continue;
                        }
                        let tsz = self.checker.program.type_size(&ty);
                        if tsz != rw {
                            self.checker.error(
                                format!(
                                    "`asm!` output register `{}` is {rw} byte(s), but destination has size {tsz} byte(s)",
                                    op.reg
                                ),
                                op.span,
                            );
                        } else {
                            ir_outputs.push((r_low, addr, ty));
                        }
                    }
                }
                self.emit(IrInst::InlineAsm {
                    template: resolved_template,
                    inputs: ir_inputs,
                    outputs: ir_outputs,
                    clobbers: clobbers.clone(),
                });
                Some((0, IrType::Unit))
            }
        }
    }

    pub(super) fn emit_repeat_into(
        &mut self,
        dst_addr: ValueId,
        elem_val: ValueId,
        elem_ty: &IrType,
        esize: u16,
        len: u16,
    ) {
        if len == 0 {
            return;
        }
        if esize == 1 && len >= 6 {
            self.emit(IrInst::MemSet {
                dst_addr,
                val: elem_val,
                len,
            });
        } else if elem_ty.is_scalar() && len * esize >= 6 {
            self.emit(IrInst::StorePtr {
                addr: dst_addr,
                val: elem_val,
                ty: elem_ty.clone(),
                volatile: false,
            });
            self.emit(IrInst::MemFill {
                dst_addr,
                elem_size: esize,
                count: len,
            });
        } else if elem_ty.is_scalar() {
            for i in 0..len {
                let off = i * esize;
                let eaddr = if off == 0 {
                    dst_addr
                } else {
                    let a = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: a,
                        base: dst_addr,
                        byte_offset: off,
                    });
                    a
                };
                self.emit(IrInst::StorePtr {
                    addr: eaddr,
                    val: elem_val,
                    ty: elem_ty.clone(),
                    volatile: false,
                });
            }
        } else {
            self.emit_aggregate_copy_to_addr(dst_addr, elem_val, elem_ty);
            if len > 1 {
                if (len - 1) * esize >= 4 {
                    self.emit(IrInst::MemFill {
                        dst_addr,
                        elem_size: esize,
                        count: len,
                    });
                } else {
                    for i in 1..len {
                        let eaddr = self.fresh_val();
                        self.emit(IrInst::FieldAddr {
                            dst: eaddr,
                            base: dst_addr,
                            byte_offset: i * esize,
                        });
                        self.emit_aggregate_copy_to_addr(eaddr, dst_addr, elem_ty);
                    }
                }
            }
        }
    }

    fn expr_mentions_any_ident(expr: &Expr, names: &std::collections::HashSet<&str>) -> bool {
        if names.is_empty() {
            return false;
        }
        match &expr.kind {
            ExprKind::IntLit { .. }
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::ByteStrLit(_) => false,
            ExprKind::Ident(s) => names.contains(s.as_str()),
            ExprKind::Path(segs) => segs.first().is_some_and(|s| names.contains(s.as_str())),
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::Ref { expr: inner, .. }
            | ExprKind::Deref(inner)
            | ExprKind::Field { base: inner, .. }
            | ExprKind::IsState { expr: inner, .. }
            | ExprKind::BcdFrom { bytes: inner, .. } => {
                Self::expr_mentions_any_ident(inner, names)
            }
            ExprKind::Binary { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
                Self::expr_mentions_any_ident(lhs, names)
                    || Self::expr_mentions_any_ident(rhs, names)
            }
            ExprKind::SliceIndex {
                base, start, end, ..
            } => {
                Self::expr_mentions_any_ident(base, names)
                    || start
                        .as_deref()
                        .is_some_and(|s| Self::expr_mentions_any_ident(s, names))
                    || end
                        .as_deref()
                        .is_some_and(|e| Self::expr_mentions_any_ident(e, names))
            }
            ExprKind::Call { args, .. } => args
                .iter()
                .any(|a| Self::expr_mentions_any_ident(a, names)),
            ExprKind::MethodCall { receiver, args, .. } => {
                Self::expr_mentions_any_ident(receiver, names)
                    || args
                        .iter()
                        .any(|a| Self::expr_mentions_any_ident(a, names))
            }
            ExprKind::ArrayLit(elems) => elems
                .iter()
                .any(|e| Self::expr_mentions_any_ident(e, names)),
            ExprKind::ArrayRepeat { val, .. } => Self::expr_mentions_any_ident(val, names),
            ExprKind::StructLit { fields, rest, .. } => {
                fields
                    .iter()
                    .any(|(_, e)| Self::expr_mentions_any_ident(e, names))
                    || matches!(rest, StructLitRest::Base(b) if Self::expr_mentions_any_ident(b, names))
            }
            // Conservatively assume complex block/control-flow expressions may mention `names`.
            _ => true,
        }
    }

    fn struct_dst_needs_pre_eval(
        &self,
        dst_addr: ValueId,
        fields: &[(String, Expr)],
        rest: &StructLitRest,
    ) -> bool {
        if fields.len() <= 1 && matches!(rest, StructLitRest::None) {
            return false;
        }
        // Check whether `dst_addr` is the sole `AddrLocal` of an unescaped local slot.
        let blocks = &self.checker.program.functions[self.fn_idx].blocks;
        let mut target_slot: Option<SlotId> = None;
        let mut addr_local_count = 0usize;
        for b in blocks {
            for inst in &b.insts {
                if let IrInst::AddrLocal { dst, slot } = inst {
                    if *dst == dst_addr {
                        target_slot = Some(*slot);
                    }
                }
            }
        }
        if let Some(slot) = target_slot {
            for b in blocks {
                for inst in &b.insts {
                    if let IrInst::AddrLocal { slot: s, .. } = inst
                        && *s == slot
                    {
                        addr_local_count += 1;
                    }
                }
            }
            if addr_local_count == 1 {
                let mut names: std::collections::HashSet<&str> = std::collections::HashSet::new();
                for scope in &self.scopes {
                    for (k, v) in scope {
                        if v.slot == slot {
                            names.insert(k.as_str());
                        }
                    }
                }
                let mentioned = fields
                    .iter()
                    .any(|(_, e)| Self::expr_mentions_any_ident(e, &names))
                    || matches!(rest, StructLitRest::Base(b) if Self::expr_mentions_any_ident(b, &names));
                if !mentioned {
                    return false;
                }
            }
        }
        true
    }

    fn lower_struct_scalar_field(
        &mut self,
        sid: u32,
        fname: &str,
        fexpr: &Expr,
        fty: &IrType,
    ) -> Option<ValueId> {
        let field_range = self
            .checker
            .struct_field_ranges
            .get(&(sid, fname.to_string()))
            .copied();
        let prev_exp_range = self.expected_range;
        self.expected_range = field_range;
        let res = self.lower_expr(fexpr, Some(fty));
        self.expected_range = prev_exp_range;
        let (raw_v, ft) = res?;
        let v = if ft == IrType::Never {
            raw_v
        } else if let Some((cv, _)) = self.coerce_value(raw_v, ft.clone(), fty, fexpr.span) {
            self.check_range_assign(cv, fty, field_range, fexpr.span);
            cv
        } else {
            self.checker.error(
                format!("field `{fname}` type mismatch: expected `{fty:?}`, found `{ft:?}`"),
                fexpr.span,
            );
            raw_v
        };
        Some(v)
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
            ) => fa == fb && Self::same_pure_place(ba, bb),
            (ExprKind::Deref(ia), ExprKind::Deref(ib)) => Self::same_pure_place(ia, ib),
            (
                ExprKind::Index {
                    base: ba,
                    index: ia,
                },
                ExprKind::Index {
                    base: bb,
                    index: ib,
                },
            ) => {
                Self::same_pure_place(ba, bb)
                    && match (&ia.kind, &ib.kind) {
                        (
                            ExprKind::IntLit { value: va, .. },
                            ExprKind::IntLit { value: vb, .. },
                        ) => va == vb,
                        (ExprKind::Ident(xa), ExprKind::Ident(xb)) => xa == xb,
                        _ => false,
                    }
            }
            _ => false,
        }
    }

    pub(super) fn is_self_field_copy(fname: &str, fexpr: &Expr, target: &Expr) -> bool {
        matches!(
            &fexpr.kind,
            ExprKind::Field { base, field }
                if field == fname && Self::same_pure_place(base, target)
        )
    }

    pub(super) fn can_lower_struct_lit_in_place(
        &self,
        target: &Expr,
        value: &Expr,
        target_ty: &IrType,
    ) -> bool {
        let (ExprKind::StructLit { fields, .. }, IrType::Struct(sid)) = (&value.kind, target_ty)
        else {
            return false;
        };
        let Some(sdef) = self.checker.program.structs.get(*sid as usize) else {
            return false;
        };
        let mut target_root = target;
        let mut target_has_deref = false;
        loop {
            match &target_root.kind {
                ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
                    target_root = base.as_ref();
                }
                ExprKind::Deref(inner) => {
                    target_has_deref = true;
                    target_root = inner.as_ref();
                }
                _ => break,
            }
        }
        let target_ident = match &target_root.kind {
            ExprKind::Ident(name) => {
                if self
                    .lookup_var(name)
                    .is_some_and(|v| matches!(v.ty, IrType::Ref { .. }))
                {
                    target_has_deref = true;
                }
                Some(name.as_str())
            }
            _ => {
                target_has_deref = true;
                None
            }
        };
        for (fname, fexpr) in fields {
            let Some((_, fty, _)) = sdef.fields.iter().find(|(n, _, _)| n == fname) else {
                continue;
            };
            if fty.is_scalar() {
                continue;
            }
            if Self::is_self_field_copy(fname, fexpr, target) {
                continue;
            }
            if target_has_deref {
                return false;
            }
            if let Some(tname) = target_ident {
                let mut names = std::collections::HashSet::new();
                names.insert(tname);
                if Self::expr_mentions_any_ident(fexpr, &names)
                    || super::bcd::expr_has_control_flow(fexpr)
                {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn lower_expr_into(
        &mut self,
        expr: &Expr,
        dst_addr: ValueId,
        expected_ty: &IrType,
    ) -> Option<()> {
        self.lower_expr_into_place(expr, dst_addr, expected_ty, None)
    }

    pub(super) fn lower_expr_into_place(
        &mut self,
        expr: &Expr,
        dst_addr: ValueId,
        expected_ty: &IrType,
        in_place_target: Option<&Expr>,
    ) -> Option<()> {
        match (&expr.kind, expected_ty) {
            (ExprKind::Cast{expr:inner,ty,..},IrType::Bcd{digits})=>{
                let target=self.checker.resolve_type(ty,expr.span,false);if target!=*expected_ty{self.checker.error("BCD initializer cast must match the destination width",expr.span);return None;}
                if let Some(bytes)=self.checker.bcd_constant(expr,*digits){let (value,_)=self.bcd_literal(bytes,*digits);self.emit_aggregate_copy_to_addr(dst_addr,value,expected_ty);return Some(());}
                let (value,source)=self.lower_expr(inner,None)?;
                if let IrType::Int(int)=source{self.emit(IrInst::BcdFromInt{out:dst_addr,val:value,int,digits:*digits});Some(())}
                else{let (value,_)=self.bcd_cast(value,source,target,expr.span)?;self.emit_aggregate_copy_to_addr(dst_addr,value,expected_ty);Some(())}
            }

            (
                ExprKind::Binary {
                    op: op @ (BinOp::Add | BinOp::Sub),
                    mode: mode @ (ArithMode::Wrapping | ArithMode::Saturating),
                    lhs,
                    rhs,
                },
                IrType::Bcd { digits },
            ) => {
                // Both operands are value snapshots before the destination is touched.
                // Checked operations retain their temporary until the overflow guard passes.
                let (l, lty) = self.lower_expr(lhs, Some(expected_ty))?;
                let (r, rty) = self.lower_expr(rhs, Some(expected_ty))?;
                if lty != *expected_ty || rty != *expected_ty {
                    self.checker
                        .error("BCD operands require identical digit widths", expr.span);
                    return None;
                }
                self.bcd_binary_to(l, *digits, r, rty, *op, *mode, expr.span, Some(dst_addr))?;
                Some(())
            }
            (
                ExprKind::Binary {
                    op: BinOp::Shr,
                    mode,
                    lhs,
                    rhs,
                },
                IrType::Bcd { digits },
            ) => {
                let (l, lty) = self.lower_expr(lhs, Some(expected_ty))?;
                let (r, rty) = self.lower_expr(rhs, Some(&IrType::Int(IntType::U8)))?;
                if lty != *expected_ty || rty != IrType::Int(IntType::U8) {
                    self.checker.error(
                        "BCD operands require identical digit widths; decimal shift counts must be u8",
                        expr.span,
                    );
                    return None;
                }
                self.bcd_binary_to(
                    l,
                    *digits,
                    r,
                    rty,
                    BinOp::Shr,
                    *mode,
                    expr.span,
                    Some(dst_addr),
                )?;
                Some(())
            }
            (ExprKind::StructLit { name, fields, rest }, IrType::Struct(sid)) => {
                let sdef = self.checker.program.structs[*sid as usize].clone();
                let resolved = self.checker.resolve_self_name(name);
                if sdef.name != resolved {
                    self.checker.error(
                        format!(
                            "struct type mismatch: expected `{}`, found `{name}`",
                            sdef.name
                        ),
                        expr.span,
                    );
                    return None;
                }
                // Reject duplicate explicit field names.
                {
                    let mut seen = std::collections::HashSet::new();
                    for (fname, fexpr) in fields {
                        if !seen.insert(fname.as_str()) {
                            self.checker.error(
                                format!("duplicate field `{fname}` in struct literal `{name}`"),
                                fexpr.span,
                            );
                        }
                    }
                }
                if let Some(bfields) = self.checker.bit_structs.get(sid).cloned() {
                    let num_bytes = sdef.size as usize;
                    let mut byte_const: Vec<u8> = match rest {
                        StructLitRest::None => vec![0u8; num_bytes],
                        StructLitRest::Default => self
                            .checker
                            .default_bytes_for_type(&IrType::Struct(*sid), None)
                            .unwrap_or_else(|| {
                                self.checker.error(
                                    format!("struct `{name}` has a field without a default value"),
                                    expr.span,
                                );
                                vec![0u8; num_bytes]
                            }),
                        StructLitRest::Base(_) => vec![0u8; num_bytes],
                    };
                    let mut override_mask: Vec<u8> = vec![0u8; num_bytes];
                    let mut byte_dyn: Vec<Option<ValueId>> = vec![None; num_bytes];
                    let site_id = self.checker.program.intern_site(expr.span);
                    for (fname, fexpr) in fields {
                        let Some(bf) = bfields.iter().find(|f| &f.name == fname).cloned() else {
                            self.checker.error(
                                format!("struct `{name}` has no field `{fname}`"),
                                fexpr.span,
                            );
                            continue;
                        };
                        let prev_exp_range = self.expected_range;
                        self.expected_range = bf.declared_range;
                        let res = self.lower_expr(fexpr, Some(&bf.ty));
                        self.expected_range = prev_exp_range;
                        let (raw_v, ft) = res?;
                        let v = if ft == IrType::Never {
                            raw_v
                        } else if let Some((cv, _)) =
                            self.coerce_value(raw_v, ft.clone(), &bf.ty, fexpr.span)
                        {
                            self.check_range_assign(cv, &bf.ty, bf.declared_range, fexpr.span);
                            cv
                        } else {
                            self.checker.error(
                                format!(
                                    "field `{fname}` type mismatch: expected `{:?}`, found `{ft:?}`",
                                    bf.ty
                                ),
                                fexpr.span,
                            );
                            raw_v
                        };
                        let bidx = bf.byte_offset as usize;
                        let mask = ((1u16 << bf.bit_width) - 1) as u8;
                        let shifted_mask = mask << bf.bit_offset;
                        override_mask[bidx] |= shifted_mask;
                        byte_const[bidx] &= !shifted_mask;
                        if let Some(cval) = self.eval_const_bitfield_val(fexpr, &bf.ty) {
                            byte_const[bidx] |= (cval & mask) << bf.bit_offset;
                        } else {
                            let shifted = self.pack_bitfield_value(v, &bf, site_id);
                            byte_dyn[bidx] = Some(match byte_dyn[bidx] {
                                None => shifted,
                                Some(prev) => {
                                    let comb = self.fresh_val();
                                    self.emit(IrInst::BinOp {
                                        dst: comb,
                                        op: IrBinOp::BitOr,
                                        mode: ArithMode::Wrapping,
                                        ty: IrType::Int(IntType::U8),
                                        lhs: prev,
                                        rhs: shifted,
                                        site_id,
                                    });
                                    comb
                                }
                            });
                        }
                    }
                    if let StructLitRest::Base(base_expr) = rest {
                        self.lower_expr_into(base_expr, dst_addr, &IrType::Struct(*sid))?;
                    }
                    for bidx in 0..num_bytes {
                        let baddr = if bidx == 0 {
                            dst_addr
                        } else {
                            let a = self.fresh_val();
                            self.emit(IrInst::FieldAddr {
                                dst: a,
                                base: dst_addr,
                                byte_offset: bidx as u16,
                            });
                            a
                        };
                        if matches!(rest, StructLitRest::Base(_)) {
                            let om = override_mask[bidx];
                            if om == 0 {
                                continue;
                            }
                            let mut new_val = match (byte_const[bidx], byte_dyn[bidx]) {
                                (c, None) => {
                                    let cv = self.fresh_val();
                                    self.emit(IrInst::ConstInt {
                                        dst: cv,
                                        ty: IrType::Int(IntType::U8),
                                        val: i64::from(c),
                                    });
                                    cv
                                }
                                (0, Some(d)) => d,
                                (c, Some(d)) => {
                                    let cv = self.fresh_val();
                                    self.emit(IrInst::ConstInt {
                                        dst: cv,
                                        ty: IrType::Int(IntType::U8),
                                        val: i64::from(c),
                                    });
                                    let comb = self.fresh_val();
                                    self.emit(IrInst::BinOp {
                                        dst: comb,
                                        op: IrBinOp::BitOr,
                                        mode: ArithMode::Wrapping,
                                        ty: IrType::Int(IntType::U8),
                                        lhs: d,
                                        rhs: cv,
                                        site_id,
                                    });
                                    comb
                                }
                            };
                            if om != 0xFF {
                                let cur = self.fresh_val();
                                self.emit(IrInst::LoadPtr {
                                    dst: cur,
                                    addr: baddr,
                                    ty: IrType::Int(IntType::U8),
                                    volatile: false,
                                });
                                let keep_c = self.fresh_val();
                                self.emit(IrInst::ConstInt {
                                    dst: keep_c,
                                    ty: IrType::Int(IntType::U8),
                                    val: i64::from(!om),
                                });
                                let kept = self.fresh_val();
                                self.emit(IrInst::BinOp {
                                    dst: kept,
                                    op: IrBinOp::BitAnd,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Int(IntType::U8),
                                    lhs: cur,
                                    rhs: keep_c,
                                    site_id,
                                });
                                let merged = self.fresh_val();
                                self.emit(IrInst::BinOp {
                                    dst: merged,
                                    op: IrBinOp::BitOr,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Int(IntType::U8),
                                    lhs: kept,
                                    rhs: new_val,
                                    site_id,
                                });
                                new_val = merged;
                            }
                            self.emit(IrInst::StorePtr {
                                addr: baddr,
                                val: new_val,
                                ty: IrType::Int(IntType::U8),
                                volatile: false,
                            });
                            continue;
                        }
                        let bval = match (byte_const[bidx], byte_dyn[bidx]) {
                            (c, None) => {
                                let cv = self.fresh_val();
                                self.emit(IrInst::ConstInt {
                                    dst: cv,
                                    ty: IrType::Int(IntType::U8),
                                    val: i64::from(c),
                                });
                                cv
                            }
                            (0, Some(d)) => d,
                            (c, Some(d)) => {
                                let cv = self.fresh_val();
                                self.emit(IrInst::ConstInt {
                                    dst: cv,
                                    ty: IrType::Int(IntType::U8),
                                    val: i64::from(c),
                                });
                                let comb = self.fresh_val();
                                self.emit(IrInst::BinOp {
                                    dst: comb,
                                    op: IrBinOp::BitOr,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Int(IntType::U8),
                                    lhs: d,
                                    rhs: cv,
                                    site_id,
                                });
                                comb
                            }
                        };
                        self.emit(IrInst::StorePtr {
                            addr: baddr,
                            val: bval,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        });
                    }
                    return Some(());
                }

                // Regular (non-#[bits]) struct literal.
                let explicit_names: std::collections::HashSet<&str> =
                    fields.iter().map(|(n, _)| n.as_str()).collect();
                let kept_self_fields: std::collections::HashSet<&str> = fields
                    .iter()
                    .filter(|(fname, fexpr)| {
                        in_place_target
                            .is_some_and(|t| Self::is_self_field_copy(fname, fexpr, t))
                    })
                    .map(|(fname, _)| fname.as_str())
                    .collect();
                let is_self_base = matches!(
                    rest,
                    StructLitRest::Base(b)
                        if in_place_target.is_some_and(|t| Self::same_pure_place(b, t))
                );
                let default_bytes_opt = if matches!(rest, StructLitRest::Default) {
                    let db = self
                        .checker
                        .default_bytes_for_type(&IrType::Struct(*sid), None);
                    if db.is_none() {
                        self.checker.error(
                            format!("struct `{name}` contains a field without a default value"),
                            expr.span,
                        );
                        return None;
                    }
                    db
                } else {
                    None
                };

                // Only pre-evaluate scalar explicit fields before mutating `dst_addr` when a
                // field expression could observe `dst_addr` (e.g. `s = S { a: s.b, b: s.a, ..s }`
                // or writes through a possibly-aliased destination). Unescaped/fresh locals
                // cannot alias any reference or other variable, so direct field-by-field stores
                // avoid spilling intermediate fields to RAM temporaries (#164).
                let need_pre_eval = self.struct_dst_needs_pre_eval(dst_addr, fields, rest);
                let mut pre_scalars: Vec<Option<(IrType, u16, ValueId, bool)>> =
                    Vec::with_capacity(fields.len());
                let total_sz = sdef.size as usize;
                let mut kept_mask = vec![false; total_sz];
                let mut zero_mask = vec![false; total_sz];
                for (fname, fexpr) in fields {
                    let Some((_, fty, offset)) =
                        sdef.fields.iter().find(|(n, _, _)| n == fname).cloned()
                    else {
                        self.checker.error(
                            format!("struct `{name}` has no field `{fname}`"),
                            fexpr.span,
                        );
                        pre_scalars.push(None);
                        continue;
                    };
                    let off = offset as usize;
                    let fsz = self.checker.program.type_size(&fty) as usize;
                    if kept_self_fields.contains(fname.as_str()) {
                        for b in &mut kept_mask[off..off + fsz] {
                            *b = true;
                        }
                        pre_scalars.push(None);
                        continue;
                    }
                    let is_const_zero = self
                        .checker
                        .eval_const_bytes(fexpr, &fty)
                        .is_some_and(|b| b.iter().all(|&x| x == 0));
                    if is_const_zero {
                        for b in &mut zero_mask[off..off + fsz] {
                            *b = true;
                        }
                    }
                    if need_pre_eval && fty.is_scalar() {
                        let v = self.lower_struct_scalar_field(*sid, fname, fexpr, &fty)?;
                        pre_scalars.push(Some((fty, offset, v, is_const_zero)));
                    } else {
                        pre_scalars.push(None);
                    }
                }

                if let Some(ref db) = default_bytes_opt {
                    for (fname, fty, offset) in &sdef.fields {
                        if !explicit_names.contains(fname.as_str()) {
                            let off = *offset as usize;
                            let fsz = self.checker.program.type_size(fty) as usize;
                            if db[off..off + fsz].iter().all(|&x| x == 0) {
                                for b in &mut zero_mask[off..off + fsz] {
                                    *b = true;
                                }
                            }
                        }
                    }
                }

                // Compact zero-fill (`MemSet(0)` -> Z80 `ldir`) over maximal contiguous
                // non-kept byte ranges so self-copied fields (`counts: R.counts`) are
                // never clobbered (#131, #173).
                let mut covered_by_memset = vec![false; total_sz];
                if !matches!(rest, StructLitRest::Base(_)) {
                    let mut pos = 0usize;
                    let mut zero_v_opt: Option<ValueId> = None;
                    while pos < total_sz {
                        if kept_mask[pos] {
                            pos += 1;
                            continue;
                        }
                        let run_start = pos;
                        while pos < total_sz && !kept_mask[pos] {
                            pos += 1;
                        }
                        let run_len = pos - run_start;
                        let run_zeros = zero_mask[run_start..pos].iter().filter(|&&z| z).count();
                        let use_compact_zero = match rest {
                            StructLitRest::Default => run_len >= 6 && run_zeros >= 4,
                            StructLitRest::None => {
                                run_len >= 8 && run_zeros >= 6 && run_zeros * 2 >= run_len
                            }
                            StructLitRest::Base(_) => false,
                        };
                        if use_compact_zero {
                            let zero_v = match zero_v_opt {
                                Some(v) => v,
                                None => {
                                    let v = self.fresh_val();
                                    self.emit(IrInst::ConstInt {
                                        dst: v,
                                        ty: IrType::Int(IntType::U8),
                                        val: 0,
                                    });
                                    zero_v_opt = Some(v);
                                    v
                                }
                            };
                            let run_addr = if run_start == 0 {
                                dst_addr
                            } else {
                                let a = self.fresh_val();
                                self.emit(IrInst::FieldAddr {
                                    dst: a,
                                    base: dst_addr,
                                    byte_offset: run_start as u16,
                                });
                                a
                            };
                            self.emit(IrInst::MemSet {
                                dst_addr: run_addr,
                                val: zero_v,
                                len: run_len as u16,
                            });
                            for b in &mut covered_by_memset[run_start..pos] {
                                *b = true;
                            }
                        }
                    }
                } else if let StructLitRest::Base(base_expr) = rest
                    && !is_self_base
                {
                    self.lower_expr_into(base_expr, dst_addr, &IrType::Struct(*sid))?;
                }

                // Emit omitted fields for `StructLitRest::Default`.
                if let Some(ref db) = default_bytes_opt {
                    for (fname, fty, offset) in &sdef.fields {
                        if explicit_names.contains(fname.as_str()) {
                            continue;
                        }
                        let off = *offset as usize;
                        let fsz = self.checker.program.type_size(fty) as usize;
                        let slice = &db[off..off + fsz];
                        if slice
                            .iter()
                            .enumerate()
                            .all(|(k, &x)| x == 0 && covered_by_memset[off + k])
                        {
                            continue;
                        }
                        let mut i = 0usize;
                        while i < fsz {
                            if covered_by_memset[off + i] && slice[i] == 0 {
                                i += 1;
                                continue;
                            }
                            let cur_off = *offset + i as u16;
                            let faddr = if cur_off == 0 {
                                dst_addr
                            } else {
                                let a = self.fresh_val();
                                self.emit(IrInst::FieldAddr {
                                    dst: a,
                                    base: dst_addr,
                                    byte_offset: cur_off,
                                });
                                a
                            };
                            if i + 1 < fsz
                                && (!covered_by_memset[off + i + 1] || slice[i + 1] != 0)
                            {
                                let w = u16::from_le_bytes([slice[i], slice[i + 1]]);
                                let cv = self.fresh_val();
                                self.emit(IrInst::ConstInt {
                                    dst: cv,
                                    ty: IrType::Int(IntType::U16),
                                    val: i64::from(w),
                                });
                                self.emit(IrInst::StorePtr {
                                    addr: faddr,
                                    val: cv,
                                    ty: IrType::Int(IntType::U16),
                                    volatile: false,
                                });
                                i += 2;
                            } else {
                                let cv = self.fresh_val();
                                self.emit(IrInst::ConstInt {
                                    dst: cv,
                                    ty: IrType::Int(IntType::U8),
                                    val: i64::from(slice[i]),
                                });
                                self.emit(IrInst::StorePtr {
                                    addr: faddr,
                                    val: cv,
                                    ty: IrType::Int(IntType::U8),
                                    volatile: false,
                                });
                                i += 1;
                            }
                        }
                    }
                }

                // Store explicit fields (skipping self-copied fields and constant-zero fields
                // already covered by `MemSet`).
                for ((fname, fexpr), pre) in fields.iter().zip(pre_scalars.into_iter()) {
                    if kept_self_fields.contains(fname.as_str()) {
                        continue;
                    }
                    if let Some((fty, offset, v, is_const_zero)) = pre {
                        let off = offset as usize;
                        let fsz = self.checker.program.type_size(&fty) as usize;
                        if is_const_zero && covered_by_memset[off..off + fsz].iter().all(|&c| c) {
                            continue;
                        }
                        let faddr = if offset == 0 {
                            dst_addr
                        } else {
                            let a = self.fresh_val();
                            self.emit(IrInst::FieldAddr {
                                dst: a,
                                base: dst_addr,
                                byte_offset: offset,
                            });
                            a
                        };
                        self.emit(IrInst::StorePtr {
                            addr: faddr,
                            val: v,
                            ty: fty,
                            volatile: false,
                        });
                    } else if let Some((_, fty, offset)) =
                        sdef.fields.iter().find(|(n, _, _)| n == fname).cloned()
                    {
                        let off = offset as usize;
                        let fsz = self.checker.program.type_size(&fty) as usize;
                        if covered_by_memset[off..off + fsz].iter().all(|&c| c)
                            && self
                                .checker
                                .eval_const_bytes(fexpr, &fty)
                                .is_some_and(|b| b.iter().all(|&x| x == 0))
                        {
                            continue;
                        }
                        let faddr = if offset == 0 {
                            dst_addr
                        } else {
                            let a = self.fresh_val();
                            self.emit(IrInst::FieldAddr {
                                dst: a,
                                base: dst_addr,
                                byte_offset: offset,
                            });
                            a
                        };
                        if fty.is_scalar() {
                            let v = self.lower_struct_scalar_field(*sid, fname, fexpr, &fty)?;
                            self.emit(IrInst::StorePtr {
                                addr: faddr,
                                val: v,
                                ty: fty,
                                volatile: false,
                            });
                        } else {
                            self.lower_expr_into(fexpr, faddr, &fty)?;
                        }
                    }
                }
                Some(())
            }
            (ExprKind::ArrayLit(elems), IrType::Array { elem, len }) => {
                if elems.len() as u16 != *len {
                    self.checker.error(
                        format!(
                            "array length mismatch: expected `{len}`, found `{}`",
                            elems.len()
                        ),
                        expr.span,
                    );
                    return None;
                }
                let esize = self.checker.program.type_size(elem);
                for (i, e) in elems.iter().enumerate() {
                    let off = (i as u16) * esize;
                    let eaddr = if off == 0 {
                        dst_addr
                    } else {
                        let a = self.fresh_val();
                        self.emit(IrInst::FieldAddr {
                            dst: a,
                            base: dst_addr,
                            byte_offset: off,
                        });
                        a
                    };
                    self.lower_expr_into(e, eaddr, elem)?;
                }
                Some(())
            }
            (ExprKind::ArrayRepeat { val, len }, IrType::Array { elem, len: exp_len }) => {
                if *len != *exp_len {
                    self.checker.error(
                        format!("array length mismatch: expected `{exp_len}`, found `{len}`"),
                        expr.span,
                    );
                    return None;
                }
                if *len == 0 {
                    return Some(());
                }
                let esize = self.checker.program.type_size(elem);
                let (raw_v, vty) = self.lower_expr(val, Some(elem))?;
                let v = if vty == IrType::Never {
                    raw_v
                } else if let Some((cval, _)) =
                    self.coerce_value(raw_v, vty.clone(), elem, val.span)
                {
                    cval
                } else {
                    self.checker.error(
                        format!(
                            "type mismatch in array repeat: expected `{elem:?}`, found `{vty:?}`"
                        ),
                        val.span,
                    );
                    raw_v
                };
                self.emit_repeat_into(dst_addr, v, elem, esize, *len);
                Some(())
            }
            _ => {
                let (raw_v, vty) = self.lower_expr(expr, Some(expected_ty))?;
                if vty == IrType::Never || self.is_terminated() {
                    return Some(());
                }
                let val = if let Some((cval, _)) =
                    self.coerce_value(raw_v, vty.clone(), expected_ty, expr.span)
                {
                    cval
                } else {
                    self.checker.error(
                        format!("type mismatch: expected `{expected_ty:?}`, found `{vty:?}`"),
                        expr.span,
                    );
                    raw_v
                };
                if expected_ty.is_scalar() {
                    self.emit(IrInst::StorePtr {
                        addr: dst_addr,
                        val,
                        ty: expected_ty.clone(),
                        volatile: false,
                    });
                } else {
                    self.emit_aggregate_copy_to_addr(dst_addr, val, expected_ty);
                }
                Some(())
            }
        }
    }

    /// Runs all exit hooks (`machine` active-state chains innermost-out plus `shared_fields`,
    /// `struct` fields in declaration order, and `[M; N]` arrays in index order) for a pooled
    /// value before its slot is released. Returns the pool address and handle reloaded for the
    /// `PoolFree` that follows.
    fn emit_pool_exit_hooks(
        &mut self,
        elem: &IrType,
        pool_addr: ValueId,
        handle: ValueId,
        elem_size: u16,
        capacity: u16,
        site_id: u16,
    ) -> (ValueId, ValueId) {
        let Some(exit_fn) = self.checker.ensure_type_exit_fn(elem) else {
            return (pool_addr, handle);
        };

        let pool_ty = IrType::Ref {
            mutable: true,
            inner: Box::new(IrType::Pool { elem: Box::new(elem.clone()), capacity }),
        };
        let handle_ty = IrType::Handle(Box::new(elem.clone()));
        let pool_slot = self.alloc_local_slot("__free_pool".into(), pool_ty.clone(), false);
        self.emit(IrInst::StoreLocal { slot: pool_slot, val: pool_addr, ty: pool_ty.clone() });
        let handle_slot = self.alloc_local_slot("__free_handle".into(), handle_ty.clone(), false);
        self.emit(IrInst::StoreLocal { slot: handle_slot, val: handle, ty: handle_ty.clone() });

        // Traps on an invalid or already freed handle in debug, before any hook runs.
        let item = self.fresh_val();
        self.emit(IrInst::PoolElemAddr {
            dst: item,
            pool_addr,
            handle,
            elem_size,
            capacity,
            site_id,
        });
        self.emit(IrInst::Call { dst: None, func: exit_fn, args: vec![item] });

        let pool_addr = self.fresh_val();
        self.emit(IrInst::LoadLocal { dst: pool_addr, slot: pool_slot, ty: pool_ty });
        let handle = self.fresh_val();
        self.emit(IrInst::LoadLocal { dst: handle, slot: handle_slot, ty: handle_ty });
        (pool_addr, handle)
    }

    fn eval_simple_int_const(&self, expr: &Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::IntLit { value, .. } => i64::try_from(*value).ok(),
            ExprKind::ByteLit(b) => Some(*b as i64),
            ExprKind::Ident(name) => self
                .checker
                .consts
                .get(name)
                .filter(|(ty, _)| matches!(ty, IrType::Int(_)))
                .map(|(_, v)| *v),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.eval_simple_int_const(inner)?.checked_neg(),
            _ => None,
        }
    }

    /// Extracts `(slot, op, const_val, current_range)` from a simple comparison
    /// `local <op> const` or `const <op> local` for `if` branch range narrowing.
    fn extract_const_cmp_narrowing(&self, cond: &Expr) -> Option<(SlotId, BinOp, i64, IntRange)> {
        let ExprKind::Binary { op, lhs, rhs, .. } = &cond.kind else {
            return None;
        };
        if !matches!(
            op,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
        ) {
            return None;
        }
        if let ExprKind::Ident(name) = &lhs.kind
            && let Some(v) = self.lookup_var(name)
            && let Some(cur) = self.slot_range(v.slot, &v.ty)
            && let Some(c) = self.eval_simple_int_const(rhs)
        {
            return Some((v.slot, *op, c, cur));
        }
        if let ExprKind::Ident(name) = &rhs.kind
            && let Some(v) = self.lookup_var(name)
            && let Some(cur) = self.slot_range(v.slot, &v.ty)
            && let Some(c) = self.eval_simple_int_const(lhs)
        {
            let flipped = match op {
                BinOp::Lt => BinOp::Gt,
                BinOp::Le => BinOp::Ge,
                BinOp::Gt => BinOp::Lt,
                BinOp::Ge => BinOp::Le,
                BinOp::Eq => BinOp::Eq,
                BinOp::Ne => BinOp::Ne,
                _ => return None,
            };
            return Some((v.slot, flipped, c, cur));
        }
        None
    }

    fn emit_cast_if_needed(&mut self, val: ValueId, from: IntType, to: IntType) -> ValueId {
        if from == to {
            return val;
        }
        let dst = self.fresh_val();
        self.emit(IrInst::Cast {
            dst,
            val,
            from_ty: IrType::Int(from),
            to_ty: IrType::Int(to),
        });
        dst
    }

    fn emit_clamp_bound(
        &mut self,
        val: ValueId,
        cmp_it: IntType,
        to_it: IntType,
        op: IrBinOp,
        bound: i64,
        span: Span,
    ) -> ValueId {
        let cmp_ty = IrType::Int(cmp_it);
        let to_ty = IrType::Int(to_it);
        let site_id = self.checker.program.intern_site(span);
        // For unsigned lower bound 1 (`val < 1`), `val == 0` is equivalent and avoids
        // `cp #0x01` on Z80 (`or a; jr z` is 1 byte shorter and faster).
        let (cmp_op, cmp_imm, clamp_in_then) = if op == IrBinOp::Gt {
            // `val > bound ? bound : val` is identical to `val < bound ? val : bound`
            // (at `val == bound` both yield `bound`), avoiding `bound + 1` and matching
            // idiomatic `if x < K { x } else { K }` codegen (#160).
            (IrBinOp::Lt, bound, false)
        } else if !cmp_it.is_signed() && op == IrBinOp::Lt && bound == 1 {
            (IrBinOp::Eq, 0, true)
        } else {
            (op, bound, true)
        };
        let c_cmp = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: c_cmp,
            ty: cmp_ty.clone(),
            val: cmp_imm,
        });
        let cond = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: cond,
            op: cmp_op,
            mode: ArithMode::Wrapping,
            ty: cmp_ty,
            lhs: val,
            rhs: c_cmp,
            site_id,
        });
        let slot = self.alloc_local("__clamp_tmp".into(), to_ty.clone(), true);
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.set_term(Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        });
        self.cur_bb = then_bb;
        let then_val = if clamp_in_then {
            let c_out = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c_out,
                ty: to_ty.clone(),
                val: bound,
            });
            c_out
        } else {
            self.emit_cast_if_needed(val, cmp_it, to_it)
        };
        self.emit(IrInst::StoreLocal {
            slot,
            val: then_val,
            ty: to_ty.clone(),
        });
        self.set_term(Terminator::Goto(join_bb));
        self.cur_bb = else_bb;
        let else_val = if clamp_in_then {
            self.emit_cast_if_needed(val, cmp_it, to_it)
        } else {
            let c_out = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: c_out,
                ty: to_ty.clone(),
                val: bound,
            });
            c_out
        };
        self.emit(IrInst::StoreLocal {
            slot,
            val: else_val,
            ty: to_ty.clone(),
        });
        self.set_term(Terminator::Goto(join_bb));
        self.cur_bb = join_bb;
        let out = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: out,
            slot,
            ty: to_ty,
        });
        out
    }

    fn emit_clamp_both(
        &mut self,
        val: ValueId,
        cmp_it: IntType,
        to_it: IntType,
        lo: i64,
        hi: i64,
        span: Span,
    ) -> ValueId {
        let cmp_ty = IrType::Int(cmp_it);
        let to_ty = IrType::Int(to_it);
        let site_id = self.checker.program.intern_site(span);
        let (lo_cmp_op, lo_cmp_imm) = if !cmp_it.is_signed() && lo == 1 {
            (IrBinOp::Eq, 0)
        } else {
            (IrBinOp::Lt, lo)
        };
        let c_lo_cmp = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: c_lo_cmp,
            ty: cmp_ty.clone(),
            val: lo_cmp_imm,
        });
        let cond_lo = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: cond_lo,
            op: lo_cmp_op,
            mode: ArithMode::Wrapping,
            ty: cmp_ty.clone(),
            lhs: val,
            rhs: c_lo_cmp,
            site_id,
        });
        let slot = self.alloc_local("__clamp_tmp".into(), to_ty.clone(), true);
        let lo_bb = self.new_block();
        let check_hi_bb = self.new_block();
        let hi_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.set_term(Terminator::Branch {
            cond: cond_lo,
            then_bb: lo_bb,
            else_bb: check_hi_bb,
        });
        self.cur_bb = lo_bb;
        let c_lo_out = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: c_lo_out,
            ty: to_ty.clone(),
            val: lo,
        });
        self.emit(IrInst::StoreLocal {
            slot,
            val: c_lo_out,
            ty: to_ty.clone(),
        });
        self.set_term(Terminator::Goto(join_bb));

        self.cur_bb = check_hi_bb;
        let c_hi = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: c_hi,
            ty: cmp_ty.clone(),
            val: hi,
        });
        let cond_hi = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: cond_hi,
            op: IrBinOp::Gt,
            mode: ArithMode::Wrapping,
            ty: cmp_ty,
            lhs: val,
            rhs: c_hi,
            site_id,
        });
        self.set_term(Terminator::Branch {
            cond: cond_hi,
            then_bb: hi_bb,
            else_bb,
        });
        self.cur_bb = hi_bb;
        let c_hi_out = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: c_hi_out,
            ty: to_ty.clone(),
            val: hi,
        });
        self.emit(IrInst::StoreLocal {
            slot,
            val: c_hi_out,
            ty: to_ty.clone(),
        });
        self.set_term(Terminator::Goto(join_bb));

        self.cur_bb = else_bb;
        let narrowed = self.emit_cast_if_needed(val, cmp_it, to_it);
        self.emit(IrInst::StoreLocal {
            slot,
            val: narrowed,
            ty: to_ty.clone(),
        });
        self.set_term(Terminator::Goto(join_bb));

        self.cur_bb = join_bb;
        let out = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: out,
            slot,
            ty: to_ty,
        });
        out
    }

    fn lower_ranged_cast(
        &mut self,
        inner: &Expr,
        to_ty: IrType,
        to_range: Option<IntRange>,
        mode: CastMode,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let IrType::Int(to_it) = to_ty else {
            self.checker.error(
                "`as|`, `as%`, and `as!` conversions require an integer target type",
                span,
            );
            return None;
        };
        let (val, from_ty) = self.lower_expr(inner, None)?;
        let IrType::Int(from_it) = from_ty else {
            self.checker.error(
                "`as|`, `as%`, and `as!` conversions require an integer source expression",
                span,
            );
            return None;
        };
        let from_range = self
            .val_range(val, &from_ty)
            .unwrap_or_else(|| IntRange::full(from_it));
        let tr = to_range.unwrap_or_else(|| IntRange::full(to_it));
        let site_id = self.checker.program.intern_site(span);

        // Pick a comparison width that holds both `from_range` and `tr`.
        let cmp_it = if IntRange::full(from_it).contains(tr) {
            from_it
        } else if IntRange::full(to_it).contains(from_range) {
            to_it
        } else {
            IntType::I32
        };

        let result = match mode {
            CastMode::Plain => unreachable!(),
            CastMode::Saturating => {
                let v = self.emit_cast_if_needed(val, from_it, cmp_it);
                let need_lo = from_range.min < tr.min;
                let need_hi = from_range.max > tr.max;
                if need_lo && need_hi {
                    self.emit_clamp_both(v, cmp_it, to_it, tr.min, tr.max, span)
                } else if need_lo {
                    self.emit_clamp_bound(v, cmp_it, to_it, IrBinOp::Lt, tr.min, span)
                } else if need_hi {
                    self.emit_clamp_bound(v, cmp_it, to_it, IrBinOp::Gt, tr.max, span)
                } else {
                    self.emit_cast_if_needed(v, cmp_it, to_it)
                }
            }
            CastMode::Checked => {
                let v = self.emit_cast_if_needed(val, from_it, cmp_it);
                self.emit_range_assert(v, cmp_it, tr, Some(from_range), span);
                self.emit_cast_if_needed(v, cmp_it, to_it)
            }
            CastMode::Wrapping => {
                let width = tr.width();
                if width == 1 {
                    let c = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst: c,
                        ty: IrType::Int(to_it),
                        val: tr.min,
                    });
                    c
                } else if tr.min == 0 && width.is_power_of_two() {
                    let mask = (width - 1) as i64;
                    let v = self.emit_cast_if_needed(val, from_it, to_it);
                    if width == IntRange::full(to_it).width() {
                        v
                    } else {
                        let m = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: m,
                            ty: IrType::Int(to_it),
                            val: mask,
                        });
                        let dst = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst,
                            op: IrBinOp::BitAnd,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(to_it),
                            lhs: v,
                            rhs: m,
                            site_id,
                        });
                        dst
                    }
                } else {
                    // General Euclidean wrap into `[tr.min, tr.max]` of arbitrary width.
                    let work_it = if !from_it.is_signed()
                        && tr.min >= 0
                        && from_it.byte_size() == 1
                        && to_it.byte_size() == 1
                        && width <= 255
                    {
                        IntType::U8
                    } else if !from_it.is_signed()
                        && tr.min >= 0
                        && from_it.byte_size() <= 2
                        && to_it.byte_size() <= 2
                        && width <= 65535
                    {
                        IntType::U16
                    } else if from_it.is_signed()
                        && from_it.byte_size() == 1
                        && to_it.byte_size() == 1
                        && width <= 127
                    {
                        IntType::I8
                    } else if from_it.byte_size() <= 2
                        && to_it.byte_size() <= 2
                        && width <= 32767
                    {
                        IntType::I16
                    } else if !from_it.is_signed() && tr.min >= 0 && width <= u32::MAX as u128 {
                        IntType::U32
                    } else {
                        IntType::I32
                    };
                    let wty = IrType::Int(work_it);
                    let mut v = self.emit_cast_if_needed(val, from_it, work_it);
                    if tr.min != 0 {
                        let lo = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: lo,
                            ty: wty.clone(),
                            val: tr.min,
                        });
                        let sub = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: sub,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Wrapping,
                            ty: wty.clone(),
                            lhs: v,
                            rhs: lo,
                            site_id,
                        });
                        v = sub;
                    }
                    let w_const = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst: w_const,
                        ty: wty.clone(),
                        val: width as i64,
                    });
                    let rem = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: rem,
                        op: IrBinOp::Rem,
                        mode: ArithMode::Wrapping,
                        ty: wty.clone(),
                        lhs: v,
                        rhs: w_const,
                        site_id,
                    });
                    v = rem;
                    if work_it.is_signed() {
                        // Adjust negative remainder `r < 0` -> `r +% width` for Euclidean wrap.
                        let zero = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: zero,
                            ty: wty.clone(),
                            val: 0,
                        });
                        let is_neg = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: is_neg,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: wty.clone(),
                            lhs: v,
                            rhs: zero,
                            site_id,
                        });
                        let slot = self.alloc_local("__wrap_tmp".into(), wty.clone(), true);
                        let then_bb = self.new_block();
                        let else_bb = self.new_block();
                        let join_bb = self.new_block();
                        self.set_term(Terminator::Branch {
                            cond: is_neg,
                            then_bb,
                            else_bb,
                        });
                        self.cur_bb = then_bb;
                        let fixed = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: fixed,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: wty.clone(),
                            lhs: v,
                            rhs: w_const,
                            site_id,
                        });
                        self.emit(IrInst::StoreLocal {
                            slot,
                            val: fixed,
                            ty: wty.clone(),
                        });
                        self.set_term(Terminator::Goto(join_bb));
                        self.cur_bb = else_bb;
                        self.emit(IrInst::StoreLocal {
                            slot,
                            val: v,
                            ty: wty.clone(),
                        });
                        self.set_term(Terminator::Goto(join_bb));
                        self.cur_bb = join_bb;
                        let loaded = self.fresh_val();
                        self.emit(IrInst::LoadLocal {
                            dst: loaded,
                            slot,
                            ty: wty.clone(),
                        });
                        v = loaded;
                    }
                    if tr.min != 0 {
                        let lo = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: lo,
                            ty: wty.clone(),
                            val: tr.min,
                        });
                        let added = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: added,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: wty,
                            lhs: v,
                            rhs: lo,
                            site_id,
                        });
                        v = added;
                    }
                    self.emit_cast_if_needed(v, work_it, to_it)
                }
            }
        };
        self.val_ranges.insert(result, tr);
        Some((result, to_ty))
    }

    pub(super) fn lower_fn_sig_call(
        &mut self,
        name: &str,
        sig: FnSig,
        mut arg_vals: Vec<ValueId>,
        args: &[Expr],
        param_offset: usize,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if sig.is_unsafe && self.unsafe_depth == 0 {
            self.checker.error(
                format!(
                    "call to unsafe function `{name}` requires an `unsafe {{ ... }}` block or `unsafe fn`"
                ),
                span,
            );
        }
        let expected_arg_count = sig.params.len().saturating_sub(param_offset);
        if args.len() != expected_arg_count {
            self.checker.error(
                format!(
                    "function `{name}` expects {expected_arg_count} argument(s), found {}",
                    args.len()
                ),
                span,
            );
            return None;
        }
        arg_vals.reserve(args.len());
        for (i, (arg, expected_ty)) in args
            .iter()
            .zip(sig.params[param_offset..].iter())
            .enumerate()
        {
            let idx = param_offset + i;
            let param_range = sig.param_ranges.get(idx).copied().flatten();
            let prev_exp_range = self.expected_range;
            self.expected_range = param_range;
            let arg_res = self.lower_expr(arg, Some(expected_ty));
            self.expected_range = prev_exp_range;
            let (aval, aty) = arg_res?;
            let final_val = if let Some((cval, _)) =
                self.coerce_value(aval, aty.clone(), expected_ty, arg.span)
            {
                self.check_range_assign(cval, expected_ty, param_range, arg.span);
                cval
            } else {
                self.checker.error(
                    format!(
                        "argument type mismatch in call to `{name}`: expected `{expected_ty:?}`, found `{aty:?}`"
                    ),
                    arg.span,
                );
                aval
            };
            arg_vals.push(final_val);
        }
        if sig.is_extern {
            let ef = self.checker.program.externs[sig.id as usize].clone();
            for req_bank in &ef.requires_banks {
                self.check_bank_mapped(req_bank, &format!("calling `{name}`"), span);
            }
            if ef.requires_di && !self.irq_disabled {
                self.checker.error(
                    format!(
                        "interrupt safety violation: calling `{name}` requires `di` (use `with bank(...)` or an ISR)"
                    ),
                    span,
                );
            }
            let dst = if sig.ret_ty == IrType::Unit {
                None
            } else {
                Some(self.fresh_val())
            };
            self.emit(IrInst::ExternCall {
                dst,
                extern_fn: sig.id,
                args: arg_vals,
            });
            return Some((dst.unwrap_or(0), sig.ret_ty));
        }
        if self.checker.program.functions[sig.id as usize].requires_di && !self.irq_disabled {
            self.checker.error(
                format!(
                    "interrupt safety violation: calling `{name}` requires `di` (use `critical {{ ... }}`, `with bank(...)`, or an ISR)"
                ),
                span,
            );
        }
        if sig.ret_ty.is_aggregate() {
            let ret_slot =
                self.alloc_local_slot("__sret_tmp".into(), sig.ret_ty.clone(), true);
            let ret_addr = self.fresh_val();
            self.emit(IrInst::AddrLocal {
                dst: ret_addr,
                slot: ret_slot,
            });
            arg_vals.push(ret_addr);
            self.emit(IrInst::Call {
                dst: None,
                func: sig.id,
                args: arg_vals,
            });
            return Some((ret_addr, sig.ret_ty));
        }
        let dst = if sig.ret_ty == IrType::Unit {
            None
        } else {
            Some(self.fresh_val())
        };
        self.emit(IrInst::Call {
            dst,
            func: sig.id,
            args: arg_vals,
        });
        if let (Some(d), Some(rr)) = (dst, sig.ret_range) {
            self.val_ranges.insert(d, rr);
        }
        Some((dst.unwrap_or(0), sig.ret_ty))
    }

    fn reg_clobber_bits(regs: &[String]) -> u16 {
        let mut mask = 0u16;
        for r in regs {
            match r.to_ascii_lowercase().as_str() {
                "a" => mask |= 1 << 0,
                "f" => mask |= 1 << 1,
                "af" => mask |= (1 << 0) | (1 << 1),
                "b" => mask |= 1 << 2,
                "c" => mask |= 1 << 3,
                "bc" => mask |= (1 << 2) | (1 << 3),
                "d" => mask |= 1 << 4,
                "e" => mask |= 1 << 5,
                "de" => mask |= (1 << 4) | (1 << 5),
                "h" => mask |= 1 << 6,
                "l" => mask |= 1 << 7,
                "hl" => mask |= (1 << 6) | (1 << 7),
                "dehl" => mask |= (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7),
                "ix" => mask |= 1 << 8,
                "iy" => mask |= 1 << 9,
                "all" => mask |= 0x03FF,
                _ => {}
            }
        }
        mask
    }

    pub(super) fn lower_fn_as_fn_ptr(
        &mut self,
        name: &str,
        fn_sig: &FnSig,
        sig_id: u32,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let target = self.checker.program.fn_ptr_sigs[sig_id as usize].clone();
        if fn_sig.is_extern {
            let ef = self.checker.program.externs[fn_sig.id as usize].clone();
            if ef.params.len() != target.params.len() {
                self.checker.error(
                    format!(
                        "function `{name}` has {} parameter(s), but function pointer type expects {}",
                        ef.params.len(),
                        target.params.len()
                    ),
                    span,
                );
                return None;
            }
            for (i, ((_, ety, ereg), (tty, treg))) in
                ef.params.iter().zip(target.params.iter()).enumerate()
            {
                if ety != tty || !ereg.eq_ignore_ascii_case(treg) {
                    self.checker.error(
                        format!(
                            "parameter {i} of `{name}` (`{ety:?} in {ereg}`) does not match function pointer type (`{tty:?} in {treg}`)"
                        ),
                        span,
                    );
                    return None;
                }
            }
            let ret_ok = match (&ef.ret, &target.ret) {
                (None, None) => true,
                (Some((et, er)), Some((tt, tr))) => et == tt && er.eq_ignore_ascii_case(tr),
                _ => false,
            };
            if !ret_ok {
                self.checker.error(
                    format!(
                        "return type/register of `{name}` (`{:?}`) does not match function pointer type (`{:?}`)",
                        ef.ret, target.ret
                    ),
                    span,
                );
                return None;
            }
            if ef.requires_di && !target.requires_di {
                self.checker.error(
                    format!(
                        "cannot coerce `requires di` function `{name}` to function pointer type without `requires di`"
                    ),
                    span,
                );
                return None;
            }
            for b in &ef.requires_banks {
                if !target.requires_banks.iter().any(|tb| tb == b) {
                    self.checker.error(
                        format!(
                            "function `{name}` requires bank `{b}`, which is not declared in function pointer type"
                        ),
                        span,
                    );
                    return None;
                }
            }
            if let Some(target_cs) = &target.clobbers {
                match &ef.clobbers {
                    None => {
                        self.checker.error(
                            format!(
                                "function `{name}` has conservative clobbers and cannot be coerced to a function pointer with explicit `clobbers(...)`"
                            ),
                            span,
                        );
                        return None;
                    }
                    Some(ef_cs) => {
                        let tbits = Self::reg_clobber_bits(target_cs);
                        let ebits = Self::reg_clobber_bits(ef_cs);
                        if (ebits & !tbits) != 0 {
                            self.checker.error(
                                format!(
                                    "function `{name}` clobbers registers outside function pointer type's `clobbers(...)`"
                                ),
                                span,
                            );
                            return None;
                        }
                    }
                }
            }
            let dst = self.fresh_val();
            if let Some(fixed) = ef.fixed_addr {
                self.emit(IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(IntType::U16),
                    val: i64::from(fixed),
                });
            } else {
                self.emit(IrInst::AddrFn {
                    dst,
                    target: IrFnTarget::Extern(fn_sig.id),
                });
            }
            return Some((dst, IrType::FnPtr(sig_id)));
        }

        // Regular Aun `fn`: verify it matches the standard Z80 register ABI for the target `FnPtr`.
        let ir_fn = self.checker.program.functions[fn_sig.id as usize].clone();
        if fn_sig.params.len() != target.params.len() {
            self.checker.error(
                format!(
                    "function `{name}` has {} parameter(s), but function pointer type expects {}",
                    fn_sig.params.len(),
                    target.params.len()
                ),
                span,
            );
            return None;
        }
        if fn_sig.params.len() > 2 {
            self.checker.error(
                format!(
                    "Aun function `{name}` with {} parameters cannot be coerced to `extern \"asm\" fn` pointer (max 2 register parameters)",
                    fn_sig.params.len()
                ),
                span,
            );
            return None;
        }
        let expected_regs: Vec<&str> = match fn_sig.params.len() {
            0 => vec![],
            1 => {
                let s0 = self.checker.program.type_size(&fn_sig.params[0]);
                match s0 {
                    1 => vec!["A"],
                    2 => vec!["HL"],
                    _ => {
                        self.checker.error(
                            format!("Aun function `{name}` parameter 0 size {s0}B is not register-passed"),
                            span,
                        );
                        return None;
                    }
                }
            }
            2 => {
                let s0 = self.checker.program.type_size(&fn_sig.params[0]);
                let s1 = self.checker.program.type_size(&fn_sig.params[1]);
                if ir_fn.is_pub && s0 == 2 && s1 == 1 {
                    self.checker.error(
                        format!(
                            "`pub fn {name}` with (2B, 1B) parameters uses SDCC stack passing for param 1 and cannot be coerced to register-passed `extern \"asm\" fn` pointer"
                        ),
                        span,
                    );
                    return None;
                }
                let r0 = match s0 {
                    1 => "A",
                    2 => "HL",
                    _ => {
                        self.checker.error(
                            format!("Aun function `{name}` parameter 0 size {s0}B is not register-passed"),
                            span,
                        );
                        return None;
                    }
                };
                let r1 = match s1 {
                    1 => "E",
                    2 => "DE",
                    _ => {
                        self.checker.error(
                            format!("Aun function `{name}` parameter 1 size {s1}B is not register-passed"),
                            span,
                        );
                        return None;
                    }
                };
                vec![r0, r1]
            }
            _ => unreachable!(),
        };
        for (i, ((fty, exp_reg), (tty, treg))) in fn_sig
            .params
            .iter()
            .zip(expected_regs.iter())
            .zip(target.params.iter())
            .enumerate()
        {
            if fty != tty || !exp_reg.eq_ignore_ascii_case(treg) {
                self.checker.error(
                    format!(
                        "parameter {i} of `{name}` (`{fty:?} in {exp_reg}`) does not match function pointer type (`{tty:?} in {treg}`)"
                    ),
                    span,
                );
                return None;
            }
        }
        let expected_ret: Option<(IrType, &str)> = if fn_sig.ret_ty == IrType::Unit {
            None
        } else {
            let rsz = self.checker.program.type_size(&fn_sig.ret_ty);
            let rreg = match rsz {
                1 => "A",
                2 => "HL",
                4 => "DEHL",
                _ => {
                    self.checker.error(
                        format!("Aun function `{name}` return type `{:?}` is not register-returned", fn_sig.ret_ty),
                        span,
                    );
                    return None;
                }
            };
            Some((fn_sig.ret_ty.clone(), rreg))
        };
        let ret_ok = match (&expected_ret, &target.ret) {
            (None, None) => true,
            (Some((et, er)), Some((tt, tr))) => et == tt && er.eq_ignore_ascii_case(tr),
            _ => false,
        };
        if !ret_ok {
            self.checker.error(
                format!(
                    "return type/register of `{name}` (`{expected_ret:?}`) does not match function pointer type (`{:?}`)",
                    target.ret
                ),
                span,
            );
            return None;
        }
        if ir_fn.requires_di && !target.requires_di {
            self.checker.error(
                format!(
                    "cannot coerce `requires di` function `{name}` to function pointer type without `requires di`"
                ),
                span,
            );
            return None;
        }
        if let Some(target_cs) = &target.clobbers {
            // Aun functions may clobber caller-saved registers AF, BC, DE, HL (IX is preserved
            // for address-taken functions).
            let needed = Self::reg_clobber_bits(&[
                "AF".into(),
                "BC".into(),
                "DE".into(),
                "HL".into(),
            ]);
            let tbits = Self::reg_clobber_bits(target_cs);
            if (needed & !tbits) != 0 {
                self.checker.error(
                    format!(
                        "Aun function `{name}` may clobber `AF, BC, DE, HL`, which must be covered by the function pointer type's `clobbers(...)`"
                    ),
                    span,
                );
                return None;
            }
        }
        let dst = self.fresh_val();
        self.emit(IrInst::AddrFn {
            dst,
            target: IrFnTarget::Fn(fn_sig.id),
        });
        Some((dst, IrType::FnPtr(sig_id)))
    }

    pub(super) fn lower_fn_ptr_call(
        &mut self,
        fp_val: ValueId,
        sig_id: u32,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let sig = self.checker.program.fn_ptr_sigs[sig_id as usize].clone();
        if args.len() != sig.params.len() {
            self.checker.error(
                format!(
                    "function pointer expects {} argument(s), found {}",
                    sig.params.len(),
                    args.len()
                ),
                span,
            );
            return None;
        }
        for req_bank in &sig.requires_banks {
            self.check_bank_mapped(req_bank, "calling function pointer", span);
        }
        if sig.requires_di && !self.irq_disabled {
            self.checker.error(
                "interrupt safety violation: calling `requires di` function pointer requires `di` (use `critical { ... }`, `with bank(...)`, or an ISR)",
                span,
            );
        }
        let mut arg_vals = Vec::with_capacity(args.len());
        for (arg, (expected_ty, _reg)) in args.iter().zip(sig.params.iter()) {
            let (aval, aty) = self.lower_expr(arg, Some(expected_ty))?;
            let final_val = if let Some((cval, _)) =
                self.coerce_value(aval, aty.clone(), expected_ty, arg.span)
            {
                cval
            } else {
                self.checker.error(
                    format!(
                        "argument type mismatch in function pointer call: expected `{expected_ty:?}`, found `{aty:?}`"
                    ),
                    arg.span,
                );
                aval
            };
            arg_vals.push((final_val, expected_ty.clone()));
        }
        let (dst, ret_ty) = match &sig.ret {
            Some((rty, _)) => (Some(self.fresh_val()), rty.clone()),
            None => (None, IrType::Unit),
        };
        self.emit(IrInst::CallIndirect {
            dst,
            addr: fp_val,
            args: arg_vals,
            sig: Some(sig_id),
        });
        Some((dst.unwrap_or(0), ret_ty))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_impl_method_call(
        &mut self,
        type_name: &str,
        method: &str,
        mangled: &str,
        sig: FnSig,
        self_ty: &IrType,
        place: Option<(ValueId, bool, bool)>,
        rval: Option<ValueId>,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let Some(first_param) = sig.params.first() else {
            self.checker.error(
                format!(
                    "`{type_name}::{method}` has no `self` receiver; call it as `{type_name}::{method}(...)`"
                ),
                span,
            );
            return None;
        };
        let recv_arg = match first_param {
            IrType::Ref { mutable, inner } if inner.as_ref() == self_ty => {
                if let Some((addr, rmut, rvol)) = place {
                    if rvol {
                        self.checker.error(
                            format!("cannot call method `{method}` on `volatile` place"),
                            span,
                        );
                        return None;
                    }
                    if *mutable && !rmut {
                        self.checker.error(
                            format!("cannot call mutable method `{method}` on immutable receiver"),
                            span,
                        );
                        return None;
                    }
                    addr
                } else if let Some(val) = rval {
                    if *mutable {
                        self.checker.error(
                            format!("cannot call mutable method `{method}` on temporary value"),
                            span,
                        );
                        return None;
                    }
                    if self_ty.is_aggregate() {
                        val
                    } else {
                        let tmp = self.alloc_local_slot(
                            "__recv_tmp".into(),
                            self_ty.clone(),
                            false,
                        );
                        let addr = self.fresh_val();
                        self.emit(IrInst::AddrLocal {
                            dst: addr,
                            slot: tmp,
                        });
                        self.emit(IrInst::StorePtr {
                            addr,
                            val,
                            ty: self_ty.clone(),
                            volatile: false,
                        });
                        addr
                    }
                } else {
                    unreachable!()
                }
            }
            p if p == self_ty => {
                if let Some((addr, _, rvol)) = place {
                    if self_ty.is_aggregate() {
                        addr
                    } else {
                        let loaded = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst: loaded,
                            addr,
                            ty: self_ty.clone(),
                            volatile: rvol,
                        });
                        loaded
                    }
                } else {
                    rval.unwrap()
                }
            }
            _ => {
                self.checker.error(
                    format!(
                        "`{type_name}::{method}` has no `self` receiver; call it as `{type_name}::{method}(...)`"
                    ),
                    span,
                );
                return None;
            }
        };
        self.lower_fn_sig_call(mangled, sig, vec![recv_arg], args, 1, span)
    }

    fn is_eq_scalar(ty: &IrType) -> bool {
        matches!(
            ty,
            IrType::Bool
                | IrType::Int(_)
                | IrType::Enum { .. }
                | IrType::Fixed { .. }
                | IrType::Handle(_)
        )
    }

    fn is_array_eq_comparable(ty: &IrType) -> bool {
        Self::is_eq_scalar(ty)
            || matches!(ty, IrType::Array { elem, .. } if Self::is_array_eq_comparable(elem))
    }

    fn array_leaf_count(ty: &IrType) -> usize {
        match ty {
            IrType::Array { elem, len } => {
                (*len as usize).saturating_mul(Self::array_leaf_count(elem))
            }
            _ => 1,
        }
    }

    fn is_pure_const_elem_expr(expr: &Expr) -> bool {
        matches!(
            expr.kind,
            ExprKind::IntLit { .. }
                | ExprKind::BoolLit(_)
                | ExprKind::ByteLit(_)
                | ExprKind::FixedLit { .. }
                | ExprKind::Path(_)
        )
    }

    pub(super) fn finish_binary_expr(
        &mut self,
        (lval, lty): (ValueId, IrType),
        (rval, rty): (ValueId, IrType),
        op: BinOp,
        mode: ArithMode,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let is_cmp = matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        if let IrType::Bcd { digits } = lty {
            return self.bcd_binary(lval, digits, rval, rty, op, mode, span);
        }
        if lty != rty {
            self.checker.error(
                format!(
                    "strict type mismatch in binary op: `{lty:?}` vs `{rty:?}` (use explicit `as` cast)"
                ),
                span,
            );
            return None;
        }
        if !lty.is_scalar() || matches!(lty, IrType::Slice { .. } | IrType::ConstSlice(_)) {
            self.checker.error(
                format!("binary operator `{op:?}` is not supported on type `{lty:?}`"),
                span,
            );
            return None;
        }
        if matches!(lty, IrType::Enum { .. }) && !is_cmp {
            self.checker
                .error("enum arithmetic requires an explicit integer cast", span);
            return None;
        }
        if op == BinOp::Mul
            && matches!(mode, ArithMode::Checked | ArithMode::Wrapping)
            && let IrType::Fixed { base, frac_bits } = lty
            && let Some(&ef_id) = self.checker.fixed_mul_hooks.get(&(base, frac_bits))
        {
            let ef = self.checker.program.externs[ef_id as usize].clone();
            for req_bank in &ef.requires_banks {
                self.check_bank_mapped(req_bank, &format!("calling `#[fixed_mul]` `{}`", ef.name), span);
            }
            if ef.requires_di && !self.irq_disabled {
                self.checker.error(
                    format!(
                        "interrupt safety violation: calling `#[fixed_mul]` `{}` requires `di`",
                        ef.name
                    ),
                    span,
                );
            }
            let dst = self.fresh_val();
            self.emit(IrInst::ExternCall {
                dst: Some(dst),
                extern_fn: ef_id,
                args: vec![lval, rval],
            });
            return Some((dst, lty));
        }
        let ir_op = match op {
            BinOp::Add => IrBinOp::Add,
            BinOp::Sub => IrBinOp::Sub,
            BinOp::Mul => {
                if self.fixed_rounding_trunc
                    && matches!(lty, IrType::Fixed { base, .. } if base.is_signed())
                {
                    IrBinOp::MulFixedTrunc
                } else {
                    IrBinOp::Mul
                }
            }
            BinOp::Div => IrBinOp::Div,
            BinOp::Rem => IrBinOp::Rem,
            BinOp::BitAnd => IrBinOp::BitAnd,
            BinOp::BitOr => IrBinOp::BitOr,
            BinOp::BitXor => IrBinOp::BitXor,
            BinOp::Shl => IrBinOp::Shl,
            BinOp::Shr => IrBinOp::Shr,
            BinOp::Eq => IrBinOp::Eq,
            BinOp::Ne => IrBinOp::Ne,
            BinOp::Lt => IrBinOp::Lt,
            BinOp::Le => IrBinOp::Le,
            BinOp::Gt => IrBinOp::Gt,
            BinOp::Ge => IrBinOp::Ge,
            BinOp::And | BinOp::Or => unreachable!(),
        };
        let res_ty = if is_cmp { IrType::Bool } else { lty.clone() };
        let dst = self.fresh_val();
        let site_id = self.checker.program.intern_site(span);
        let out_range = if !is_cmp
            && let IrType::Int(it) = lty
            && let (Some(lr), Some(rr)) =
                (self.val_range(lval, &lty), self.val_range(rval, &rty))
        {
            Some(IntRange::eval_binop(op, mode, it, lr, rr))
        } else {
            None
        };
        self.emit(IrInst::BinOp {
            dst,
            op: ir_op,
            mode,
            ty: lty,
            lhs: lval,
            rhs: rval,
            site_id,
        });
        if let Some(r) = out_range {
            self.val_ranges.insert(dst, r);
        }
        Some((dst, res_ty))
    }

    pub(super) fn lower_array_eq_cond_from_lhs(
        &mut self,
        laddr: ValueId,
        elem: &IrType,
        len: u16,
        rhs: &Expr,
        is_ne: bool,
        then_bb: BlockId,
        else_bb: BlockId,
        span: Span,
    ) {
        let arr_ty = IrType::Array {
            elem: Box::new(elem.clone()),
            len,
        };
        if !Self::is_array_eq_comparable(elem) {
            self.checker.error(
                format!(
                    "cannot compare array of non-comparable element type `{elem:?}` with `==` / `!=`"
                ),
                span,
            );
            return;
        }
        // Fast path: comparing against a small pure array literal avoids materializing
        // a temporary array in RAM (`M == [0x42u8, 0x38u8, 0x38u8, 0x54u8]`).
        if let ExprKind::ArrayLit(elems) = &rhs.kind
            && Self::is_eq_scalar(elem)
            && len <= 8
            && elems.len() == len as usize
            && elems.iter().all(Self::is_pure_const_elem_expr)
        {
            let eq_bb = if is_ne { else_bb } else { then_bb };
            let ne_bb = if is_ne { then_bb } else { else_bb };
            if len == 0 {
                self.set_term(Terminator::Goto(eq_bb));
                return;
            }
            let elem_size = self.checker.program.type_size(elem);
            let site_id = self.checker.program.intern_site(span);
            for (i, e) in elems.iter().enumerate() {
                let la = if i == 0 {
                    laddr
                } else {
                    let a = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: a,
                        base: laddr,
                        byte_offset: (i as u16).wrapping_mul(elem_size),
                    });
                    a
                };
                let lv = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: lv,
                    addr: la,
                    ty: elem.clone(),
                    volatile: false,
                });
                let Some((rv, rty)) = self.lower_expr(e, Some(elem)) else {
                    return;
                };
                if rty != *elem {
                    self.checker.error(
                        format!(
                            "strict type mismatch in array comparison element: `{elem:?}` vs `{rty:?}`"
                        ),
                        e.span,
                    );
                    return;
                }
                let cmp = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: cmp,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: elem.clone(),
                    lhs: lv,
                    rhs: rv,
                    site_id,
                });
                let next_eq_bb = if i + 1 < len as usize {
                    self.new_block()
                } else {
                    eq_bb
                };
                self.set_term(Terminator::Branch {
                    cond: cmp,
                    then_bb: next_eq_bb,
                    else_bb: ne_bb,
                });
                if i + 1 < len as usize {
                    self.cur_bb = next_eq_bb;
                }
            }
            return;
        }
        let Some((raddr, rty)) = self.lower_expr(rhs, Some(&arr_ty)) else {
            return;
        };
        if rty != arr_ty {
            self.checker.error(
                format!(
                    "strict type mismatch in binary op: `{arr_ty:?}` vs `{rty:?}` (use explicit `as` cast)"
                ),
                span,
            );
            return;
        }
        self.emit_array_eq_cond(laddr, raddr, elem, len, is_ne, then_bb, else_bb, span);
    }

    fn emit_array_eq_cond(
        &mut self,
        laddr: ValueId,
        raddr: ValueId,
        elem: &IrType,
        len: u16,
        is_ne: bool,
        then_bb: BlockId,
        else_bb: BlockId,
        span: Span,
    ) {
        let eq_bb = if is_ne { else_bb } else { then_bb };
        let ne_bb = if is_ne { then_bb } else { else_bb };
        if len == 0 {
            self.set_term(Terminator::Goto(eq_bb));
            return;
        }
        let elem_size = self.checker.program.type_size(elem);
        let site_id = self.checker.program.intern_site(span);
        if len <= 8 && Self::array_leaf_count(elem).saturating_mul(len as usize) <= 8 {
            for i in 0..len {
                let la = if i == 0 {
                    laddr
                } else {
                    let a = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: a,
                        base: laddr,
                        byte_offset: i.wrapping_mul(elem_size),
                    });
                    a
                };
                let ra = if i == 0 {
                    raddr
                } else {
                    let a = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: a,
                        base: raddr,
                        byte_offset: i.wrapping_mul(elem_size),
                    });
                    a
                };
                let next_eq_bb = if i + 1 < len {
                    self.new_block()
                } else {
                    eq_bb
                };
                if let IrType::Array {
                    elem: inner,
                    len: inner_len,
                } = elem
                {
                    self.emit_array_eq_cond(
                        la, ra, inner, *inner_len, false, next_eq_bb, ne_bb, span,
                    );
                } else {
                    let lv = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: lv,
                        addr: la,
                        ty: elem.clone(),
                        volatile: false,
                    });
                    let rv = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: rv,
                        addr: ra,
                        ty: elem.clone(),
                        volatile: false,
                    });
                    let cmp = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: cmp,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Wrapping,
                        ty: elem.clone(),
                        lhs: lv,
                        rhs: rv,
                        site_id,
                    });
                    self.set_term(Terminator::Branch {
                        cond: cmp,
                        then_bb: next_eq_bb,
                        else_bb: ne_bb,
                    });
                }
                if i + 1 < len {
                    self.cur_bb = next_eq_bb;
                }
            }
            return;
        }
        // Compact loop for larger arrays (`len > 8`).
        let idx_int = if len <= 255 {
            IntType::U8
        } else {
            IntType::U16
        };
        let idx_ty = IrType::Int(idx_int);
        let idx_slot = self.alloc_local("__arr_eq_i".into(), idx_ty.clone(), true);
        let zero = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: zero,
            ty: idx_ty.clone(),
            val: 0,
        });
        self.emit(IrInst::StoreLocal {
            slot: idx_slot,
            val: zero,
            ty: idx_ty.clone(),
        });
        let hdr_bb = self.new_block();
        let body_bb = self.new_block();
        let latch_bb = self.new_block();
        self.set_term(Terminator::Goto(hdr_bb));

        self.cur_bb = hdr_bb;
        let cur_i = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: cur_i,
            slot: idx_slot,
            ty: idx_ty.clone(),
        });
        let bound = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: bound,
            ty: idx_ty.clone(),
            val: len as i64,
        });
        let in_bounds = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: in_bounds,
            op: IrBinOp::Lt,
            mode: ArithMode::Wrapping,
            ty: idx_ty.clone(),
            lhs: cur_i,
            rhs: bound,
            site_id,
        });
        self.set_term(Terminator::Branch {
            cond: in_bounds,
            then_bb: body_bb,
            else_bb: eq_bb,
        });

        self.cur_bb = body_bb;
        let bi = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: bi,
            slot: idx_slot,
            ty: idx_ty.clone(),
        });
        let la = self.fresh_val();
        self.emit(IrInst::IndexAddr {
            dst: la,
            base: laddr,
            index: bi,
            elem_size,
            len,
            site_id,
        });
        let ra = self.fresh_val();
        self.emit(IrInst::IndexAddr {
            dst: ra,
            base: raddr,
            index: bi,
            elem_size,
            len,
            site_id,
        });
        if let IrType::Array {
            elem: inner,
            len: inner_len,
        } = elem
        {
            self.emit_array_eq_cond(la, ra, inner, *inner_len, false, latch_bb, ne_bb, span);
        } else {
            let lv = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: lv,
                addr: la,
                ty: elem.clone(),
                volatile: false,
            });
            let rv = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: rv,
                addr: ra,
                ty: elem.clone(),
                volatile: false,
            });
            let cmp = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cmp,
                op: IrBinOp::Eq,
                mode: ArithMode::Wrapping,
                ty: elem.clone(),
                lhs: lv,
                rhs: rv,
                site_id,
            });
            self.set_term(Terminator::Branch {
                cond: cmp,
                then_bb: latch_bb,
                else_bb: ne_bb,
            });
        }

        self.cur_bb = latch_bb;
        let li = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: li,
            slot: idx_slot,
            ty: idx_ty.clone(),
        });
        let one = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: one,
            ty: idx_ty.clone(),
            val: 1,
        });
        let next_i = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: next_i,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: idx_ty.clone(),
            lhs: li,
            rhs: one,
            site_id,
        });
        self.emit(IrInst::StoreLocal {
            slot: idx_slot,
            val: next_i,
            ty: idx_ty,
        });
        self.set_term(Terminator::Goto(hdr_bb));
    }

    fn lower_array_eq_value_from_lhs(
        &mut self,
        laddr: ValueId,
        elem: &IrType,
        len: u16,
        rhs: &Expr,
        is_ne: bool,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let res_slot = self.alloc_local("__arr_eq_res".into(), IrType::Bool, true);
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.lower_array_eq_cond_from_lhs(laddr, elem, len, rhs, is_ne, then_bb, else_bb, span);

        self.cur_bb = then_bb;
        let tval = self.fresh_val();
        self.emit(IrInst::ConstBool {
            dst: tval,
            val: true,
        });
        self.emit(IrInst::StoreLocal {
            slot: res_slot,
            val: tval,
            ty: IrType::Bool,
        });
        self.set_term(Terminator::Goto(join_bb));

        self.cur_bb = else_bb;
        let fval = self.fresh_val();
        self.emit(IrInst::ConstBool {
            dst: fval,
            val: false,
        });
        self.emit(IrInst::StoreLocal {
            slot: res_slot,
            val: fval,
            ty: IrType::Bool,
        });
        self.set_term(Terminator::Goto(join_bb));

        self.cur_bb = join_bb;
        let dst = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst,
            slot: res_slot,
            ty: IrType::Bool,
        });
        Some((dst, IrType::Bool))
    }

    fn try_eval_const_subslice_index(&self, expr: &Expr) -> Option<i64> {
        match &expr.kind {
            ExprKind::IntLit { value, .. } => i64::try_from(*value).ok(),
            ExprKind::Ident(name) if self.lookup_var(name).is_none() => {
                self.checker.consts.get(name).map(|(_, v)| *v)
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.try_eval_const_subslice_index(inner)?.checked_neg(),
            ExprKind::Binary { op, lhs, rhs, .. } => {
                let l = self.try_eval_const_subslice_index(lhs)?;
                let r = self.try_eval_const_subslice_index(rhs)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn lower_subslice_index_u16(&mut self, expr: &Expr) -> Option<ValueId> {
        let u16t = IrType::Int(IntType::U16);
        let (val, ty) = self.lower_expr(expr, Some(&u16t))?;
        match ty {
            IrType::Int(IntType::U16) => Some(val),
            IrType::Int(IntType::U8) => {
                let wide = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst: wide,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: u16t,
                });
                Some(wide)
            }
            other => {
                self.checker.error(
                    format!("sub-slice bound must be `u8` or `u16`, found `{other:?}`"),
                    expr.span,
                );
                None
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_subslice(
        &mut self,
        req_mut: bool,
        base: &Expr,
        start: Option<&Expr>,
        end: Option<&Expr>,
        inclusive: bool,
        expected: Option<&IrType>,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let mut root = base;
        while let ExprKind::Field { base: inner, .. } | ExprKind::Index { base: inner, .. } =
            &root.kind
        {
            root = inner.as_ref();
        }
        let mut is_rom_global = false;
        if let ExprKind::Ident(gname) = &root.kind
            && self.lookup_var(gname).is_none()
            && let Some(&(gid, _, _)) = self.checker.global_ids.get(gname)
        {
            let g = &self.checker.program.globals[gid as usize];
            is_rom_global = g.in_rom;
            if let Some(sname) = &g.space
                && matches!(
                    self.checker.resolve_addr_space(sname),
                    Some(IrAddrSpace::Sfr | IrAddrSpace::Bit)
                )
            {
                self.checker.error(
                    format!("cannot take sub-slice of `{sname}` address-space static `{gname}`"),
                    span,
                );
            }
        }

        let (base_ptr, elem_ty, base_const_len, base_len_val, base_mut, is_const_src) =
            if let Some((baddr, bty, bmut, bvol)) = self.lower_lvalue_if_place_ext(base) {
                if bvol {
                    self.checker.error(
                        "cannot take sub-slice `&` / `&mut` of `volatile` place",
                        span,
                    );
                }
                match bty {
                    IrType::Array { elem, len } => {
                        (baddr, *elem, Some(len), None, bmut, !bmut && is_rom_global)
                    }
                    IrType::Ref { mutable, inner } => match *inner {
                        IrType::Array { elem, len } => {
                            let loaded = self.fresh_val();
                            self.emit(IrInst::LoadPtr {
                                dst: loaded,
                                addr: baddr,
                                ty: IrType::Ref {
                                    mutable,
                                    inner: Box::new(IrType::Array {
                                        elem: elem.clone(),
                                        len,
                                    }),
                                },
                                volatile: bvol,
                            });
                            (loaded, *elem, Some(len), None, mutable, false)
                        }
                        other => {
                            self.checker.error(
                                format!(
                                    "cannot sub-slice reference to non-array type `{other:?}`"
                                ),
                                span,
                            );
                            return None;
                        }
                    },
                    ref sty @ (IrType::Slice {
                        mutable: _,
                        ref elem,
                    }
                    | IrType::ConstSlice(ref elem)) => {
                        let slice_mut = matches!(sty, IrType::Slice { mutable: true, .. });
                        let is_cs = matches!(sty, IrType::ConstSlice(_));
                        let elem = elem.clone();
                        let fat = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst: fat,
                            addr: baddr,
                            ty: sty.clone(),
                            volatile: bvol,
                        });
                        let ptr = self.fresh_val();
                        self.emit(IrInst::SlicePtr {
                            dst: ptr,
                            slice: fat,
                            ty: IrType::Ref {
                                mutable: slice_mut,
                                inner: Box::new(IrType::Array {
                                    elem: elem.clone(),
                                    len: 0,
                                }),
                            },
                        });
                        let slen = self.fresh_val();
                        self.emit(IrInst::SliceLen {
                            dst: slen,
                            slice: fat,
                        });
                        (ptr, *elem, None, Some(slen), slice_mut, is_cs)
                    }
                    other => {
                        self.checker.error(
                            format!("cannot sub-slice non-array/slice type `{other:?}`"),
                            span,
                        );
                        return None;
                    }
                }
            } else {
                let (val, ty) = self.lower_expr(base, None)?;
                match ty {
                    IrType::Array { elem, len } => (val, *elem, Some(len), None, false, false),
                    IrType::Ref { mutable, inner } => match *inner {
                        IrType::Array { elem, len } => {
                            (val, *elem, Some(len), None, mutable, false)
                        }
                        other => {
                            self.checker.error(
                                format!(
                                    "cannot sub-slice reference to non-array type `{other:?}`"
                                ),
                                span,
                            );
                            return None;
                        }
                    },
                    ref sty @ (IrType::Slice {
                        mutable: _,
                        ref elem,
                    }
                    | IrType::ConstSlice(ref elem)) => {
                        let slice_mut = matches!(sty, IrType::Slice { mutable: true, .. });
                        let is_cs = matches!(sty, IrType::ConstSlice(_));
                        let elem = elem.clone();
                        let ptr = self.fresh_val();
                        self.emit(IrInst::SlicePtr {
                            dst: ptr,
                            slice: val,
                            ty: IrType::Ref {
                                mutable: slice_mut,
                                inner: Box::new(IrType::Array {
                                    elem: elem.clone(),
                                    len: 0,
                                }),
                            },
                        });
                        let slen = self.fresh_val();
                        self.emit(IrInst::SliceLen {
                            dst: slen,
                            slice: val,
                        });
                        (ptr, *elem, None, Some(slen), slice_mut, is_cs)
                    }
                    other => {
                        self.checker.error(
                            format!("cannot sub-slice non-array/slice type `{other:?}`"),
                            span,
                        );
                        return None;
                    }
                }
            };

        if req_mut && !base_mut {
            self.checker.error(
                "cannot take mutable sub-slice `&mut` of immutable array or slice",
                span,
            );
            return None;
        }

        let result_ty = if req_mut {
            IrType::Slice {
                mutable: true,
                elem: Box::new(elem_ty.clone()),
            }
        } else if is_const_src || matches!(expected, Some(IrType::ConstSlice(_))) {
            IrType::ConstSlice(Box::new(elem_ty.clone()))
        } else {
            IrType::Slice {
                mutable: false,
                elem: Box::new(elem_ty.clone()),
            }
        };

        let u16t = IrType::Int(IntType::U16);
        let site_id = self.checker.program.intern_site(span);

        // Evaluate `start`
        let (const_start, start_val_opt): (Option<u16>, Option<ValueId>) = match start {
            None => (Some(0), None),
            Some(se) => {
                if let Some(c) = self.try_eval_const_subslice_index(se) {
                    if c < 0 || c > u16::MAX as i64 {
                        self.checker
                            .error(format!("sub-slice start index {c} out of range"), se.span);
                        return None;
                    }
                    (Some(c as u16), None)
                } else {
                    let sv = self.lower_subslice_index_u16(se)?;
                    (None, Some(sv))
                }
            }
        };

        // Helper to obtain a `ValueId` for `base_len` when needed at runtime.
        let mut materialized_base_len = base_len_val;
        let get_base_len_val = |this: &mut Self, slot: &mut Option<ValueId>| -> ValueId {
            if let Some(v) = *slot {
                v
            } else {
                let v = this.fresh_val();
                this.emit(IrInst::ConstInt {
                    dst: v,
                    ty: IrType::Int(IntType::U16),
                    val: base_const_len.unwrap() as i64,
                });
                *slot = Some(v);
                v
            }
        };

        // Evaluate `end`
        let mut end_bounds_checked = false;
        let (const_end, end_val_opt): (Option<u16>, Option<ValueId>) = match end {
            None => {
                end_bounds_checked = true;
                (base_const_len, base_len_val)
            }
            Some(ee) => {
                if let Some(c) = self.try_eval_const_subslice_index(ee) {
                    let excl = if inclusive { c.checked_add(1) } else { Some(c) };
                    match excl {
                        Some(e) if c >= 0 && e <= u16::MAX as i64 => (Some(e as u16), None),
                        _ => {
                            self.checker
                                .error(format!("sub-slice end index {c} out of range"), ee.span);
                            return None;
                        }
                    }
                } else {
                    let raw_end = self.lower_subslice_index_u16(ee)?;
                    if inclusive {
                        let blen_v = get_base_len_val(self, &mut materialized_base_len);
                        let lt_ok = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: lt_ok,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: raw_end,
                            rhs: blen_v,
                            site_id,
                        });
                        self.emit(IrInst::Assert {
                            cond: lt_ok,
                            site_id,
                            kind: AssertKind::Bounds,
                        });
                        let one = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: one,
                            ty: u16t.clone(),
                            val: 1,
                        });
                        let excl_v = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: excl_v,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: raw_end,
                            rhs: one,
                            site_id,
                        });
                        end_bounds_checked = true;
                        (None, Some(excl_v))
                    } else {
                        (None, Some(raw_end))
                    }
                }
            }
        };

        // Compile-time bounds checks
        if let (Some(s), Some(e)) = (const_start, const_end)
            && s > e
        {
            self.checker.error(
                format!("sub-slice start ({s}) exceeds end ({e})"),
                span,
            );
            return None;
        }
        if let Some(blen) = base_const_len {
            if let Some(s) = const_start
                && s > blen
            {
                self.checker.error(
                    format!("sub-slice start ({s}) exceeds array length ({blen})"),
                    span,
                );
                return None;
            }
            if let Some(e) = const_end
                && e > blen
            {
                self.checker.error(
                    format!("sub-slice end ({e}) exceeds array length ({blen})"),
                    span,
                );
                return None;
            }
        }

        // Materialize runtime `start_val` / `end_val` only when needed.
        let materialize_opt_u16 = |this: &mut Self, c: Option<u16>, v: Option<ValueId>| -> ValueId {
            if let Some(val) = v {
                val
            } else {
                let d = this.fresh_val();
                this.emit(IrInst::ConstInt {
                    dst: d,
                    ty: IrType::Int(IntType::U16),
                    val: c.unwrap() as i64,
                });
                d
            }
        };

        // Runtime bounds checks (omitted when statically proven in bounds)
        if !(const_start.is_some() && const_end.is_some()) && const_start != Some(0) {
            let sv = materialize_opt_u16(self, const_start, start_val_opt);
            let ev = materialize_opt_u16(self, const_end, end_val_opt);
            let ok = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: ok,
                op: IrBinOp::Le,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: sv,
                rhs: ev,
                site_id,
            });
            self.emit(IrInst::Assert {
                cond: ok,
                site_id,
                kind: AssertKind::Bounds,
            });
        }
        if !end_bounds_checked && !(const_end.is_some() && base_const_len.is_some()) {
            let ev = materialize_opt_u16(self, const_end, end_val_opt);
            let blen_v = get_base_len_val(self, &mut materialized_base_len);
            let ok = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: ok,
                op: IrBinOp::Le,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: ev,
                rhs: blen_v,
                site_id,
            });
            self.emit(IrInst::Assert {
                cond: ok,
                site_id,
                kind: AssertKind::Bounds,
            });
        }

        // Compute sub-slice pointer and length
        let elem_size = self.checker.program.type_size(&elem_ty);
        let sub_ptr = match const_start {
            Some(0) => base_ptr,
            Some(s) => {
                let Some(byte_off) = s.checked_mul(elem_size) else {
                    self.checker.error("sub-slice byte offset overflows u16", span);
                    return None;
                };
                let dst = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst,
                    base: base_ptr,
                    byte_offset: byte_off,
                });
                dst
            }
            None => {
                let sv = start_val_opt.unwrap();
                let dst = self.fresh_val();
                self.emit(IrInst::IndexAddr {
                    dst,
                    base: base_ptr,
                    index: sv,
                    elem_size,
                    len: 0,
                    site_id,
                });
                dst
            }
        };

        let sub_len = match (const_start, const_end) {
            (Some(s), Some(e)) => {
                let d = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: d,
                    ty: u16t,
                    val: (e - s) as i64,
                });
                d
            }
            (Some(0), None) => end_val_opt.unwrap(),
            _ => {
                let sv = materialize_opt_u16(self, const_start, start_val_opt);
                let ev = materialize_opt_u16(self, const_end, end_val_opt);
                let d = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: d,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t,
                    lhs: ev,
                    rhs: sv,
                    site_id,
                });
                d
            }
        };

        let fat = self.fresh_val();
        self.emit(IrInst::MakeSlice {
            dst: fat,
            ptr: sub_ptr,
            len: sub_len,
            ty: result_ty.clone(),
        });
        Some((fat, result_ty))
    }

    pub(super) fn resolve_soa_pool_gid(&self, expr: &Expr) -> Option<u32> {
        let ExprKind::Ident(name) = &expr.kind else {
            return None;
        };
        if self.lookup_var(name).is_some() {
            return None;
        }
        if let Some((mid, Some(sid), _)) = self.machine_ctx
            && let Some(&(gid, _, _)) = self.checker.state_globals.get(&(mid, sid, name.clone()))
            && self.checker.soa_pools.contains_key(&gid)
        {
            return Some(gid);
        }
        if let Some(&(gid, _, _)) = self.checker.global_ids.get(name)
            && self.checker.soa_pools.contains_key(&gid)
        {
            return Some(gid);
        }
        None
    }

    fn emit_soa_scatter_init(
        &mut self,
        soa: &SoaPoolInfo,
        handle_val: ValueId,
        init_addr: ValueId,
        site_id: u16,
    ) {
        for (_, fgid, fty, foff) in &soa.fields {
            let src_faddr = if *foff == 0 {
                init_addr
            } else {
                let a = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: a,
                    base: init_addr,
                    byte_offset: *foff,
                });
                a
            };
            let arr_base = self.fresh_val();
            self.emit(IrInst::AddrGlobal {
                dst: arr_base,
                global: *fgid,
            });
            let fsz = self.checker.program.type_size(fty);
            let dst_faddr = self.fresh_val();
            self.emit(IrInst::IndexAddr {
                dst: dst_faddr,
                base: arr_base,
                index: handle_val,
                elem_size: fsz,
                len: soa.capacity,
                site_id,
            });
            if fty.is_scalar() {
                let fv = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: fv,
                    addr: src_faddr,
                    ty: fty.clone(),
                    volatile: false,
                });
                self.emit(IrInst::StorePtr {
                    addr: dst_faddr,
                    val: fv,
                    ty: fty.clone(),
                    volatile: false,
                });
            } else {
                self.emit_aggregate_copy_to_addr(dst_faddr, src_faddr, fty);
            }
        }
    }

    pub(super) fn try_lower_soa_field_lvalue(
        &mut self,
        base: &Expr,
        field: &str,
        span: Span,
    ) -> Option<Option<(ValueId, IrType, bool, bool)>> {
        // Case 1: `b.field` where `b` is a `for b in &pool` / `&mut pool` SoA element binding.
        if let ExprKind::Ident(vname) = &base.kind
            && let Some(&(pool_gid, handle_slot, is_mut)) = self.soa_elem_vars.get(vname)
        {
            let soa = self.checker.soa_pools[&pool_gid].clone();
            let Some((_, fgid, fty, _)) = soa.fields.iter().find(|(n, _, _, _)| n == field) else {
                let sname = self.checker.program.structs[soa.struct_id as usize].name.clone();
                self.checker
                    .error(format!("struct `{sname}` has no field `{field}`"), span);
                return Some(None);
            };
            let h = self.emit_load_u8(handle_slot);
            let arr_base = self.fresh_val();
            self.emit(IrInst::AddrGlobal {
                dst: arr_base,
                global: *fgid,
            });
            let fsz = self.checker.program.type_size(fty);
            let site_id = self.checker.program.intern_site(span);
            let elem_addr = self.fresh_val();
            self.emit(IrInst::IndexAddr {
                dst: elem_addr,
                base: arr_base,
                index: h,
                elem_size: fsz,
                len: soa.capacity,
                site_id,
            });
            return Some(Some((elem_addr, fty.clone(), is_mut, false)));
        }

        // Case 2: `pool.get(h).field` / `pool.get_mut(h).field` on an SoA pool.
        if let ExprKind::MethodCall {
            receiver,
            method,
            args,
        } = &base.kind
            && matches!(method.as_str(), "get" | "get_mut")
            && let Some(pool_gid) = self.resolve_soa_pool_gid(receiver)
        {
            let want_mut = method == "get_mut";
            let pool_mut = self.checker.program.globals[pool_gid as usize].mutable;
            if want_mut && !pool_mut {
                self.checker
                    .error("cannot call `.get_mut()` on immutable pool", base.span);
                return Some(None);
            }
            if args.len() != 1 {
                self.checker
                    .error("`pool.get(handle)` expects 1 argument", base.span);
                return Some(None);
            }
            let soa = self.checker.soa_pools[&pool_gid].clone();
            let elem_ty = IrType::Struct(soa.struct_id);
            let expected_h = IrType::Handle(Box::new(elem_ty));
            let Some((hval, hty)) = self.lower_expr(&args[0], Some(&expected_h)) else {
                return Some(None);
            };
            if hty != expected_h {
                self.checker.error(
                    format!(
                        "`pool.{method}()` handle type mismatch: expected `{expected_h:?}`, found `{hty:?}`"
                    ),
                    args[0].span,
                );
                return Some(None);
            }
            let Some((_, fgid, fty, _)) = soa.fields.iter().find(|(n, _, _, _)| n == field) else {
                let sname = self.checker.program.structs[soa.struct_id as usize].name.clone();
                self.checker
                    .error(format!("struct `{sname}` has no field `{field}`"), span);
                return Some(None);
            };
            let site_id = self.checker.program.intern_site(span);
            // Retain debug active-slot / bounds check via PoolElemAddr (elem_size = 0).
            let pool_addr = self.fresh_val();
            self.emit(IrInst::AddrGlobal {
                dst: pool_addr,
                global: pool_gid,
            });
            let _chk = self.fresh_val();
            self.emit(IrInst::PoolElemAddr {
                dst: _chk,
                pool_addr,
                handle: hval,
                elem_size: 0,
                capacity: soa.capacity,
                site_id,
            });
            let arr_base = self.fresh_val();
            self.emit(IrInst::AddrGlobal {
                dst: arr_base,
                global: *fgid,
            });
            let fsz = self.checker.program.type_size(fty);
            let elem_addr = self.fresh_val();
            self.emit(IrInst::IndexAddr {
                dst: elem_addr,
                base: arr_base,
                index: hval,
                elem_size: fsz,
                len: soa.capacity,
                site_id,
            });
            return Some(Some((elem_addr, fty.clone(), want_mut, false)));
        }

        None
    }

    pub(super) fn resolve_asm_template(&mut self, template: &str, span: Span) -> String {
        let state_ctx = self
            .machine_ctx
            .and_then(|(m, s, _)| s.map(|id| (m, id)))
            .or_else(|| self.func().owner_state);
        self.checker
            .resolve_asm_template_with_ctx(template, state_ctx, span)
    }
}

impl Checker {
    pub(super) fn resolve_asm_template_with_ctx(
        &mut self,
        template: &str,
        state_ctx: Option<(u32, u8)>,
        span: Span,
    ) -> String {
        if !template.contains('{') && !template.contains('}') {
            return template.to_string();
        }
        let mut out = String::with_capacity(template.len());
        let bytes = template.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                    out.push('{');
                    i += 2;
                    continue;
                }
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end] != b'}' {
                    end += 1;
                }
                if end >= bytes.len() {
                    self.error("unclosed `{` in `asm!` template", span);
                    out.push('{');
                    i += 1;
                    continue;
                }
                let expr_str = template[start..end].trim();
                match self.resolve_asm_interp_expr(expr_str, state_ctx, span) {
                    Some(rep) => out.push_str(&rep),
                    None => {
                        self.error(
                            format!("unresolved `asm!` interpolation `{{{expr_str}}}`"),
                            span,
                        );
                    }
                }
                i = end + 1;
            } else if bytes[i] == b'}' && i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                out.push('}');
                i += 2;
            } else {
                let ch = template[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    }

    fn resolve_asm_type_size(&mut self, ty_name: &str, span: Span) -> Option<u16> {
        let name = ty_name.trim();
        let ty = self.resolve_type(&TypeExpr::Named(name.to_string()), span, false);
        Some(self.program.type_size(&ty))
    }

    fn resolve_asm_field_offset(&self, ty: &IrType, field: &str) -> Option<(IrType, u16)> {
        match ty {
            IrType::Struct(sid) => {
                let sdef = &self.program.structs[*sid as usize];
                sdef.fields
                    .iter()
                    .find(|(n, _, _)| n == field)
                    .map(|(_, fty, off)| (fty.clone(), *off))
            }
            IrType::Machine(mid) => {
                let mdef = &self.program.machines[*mid as usize];
                mdef.shared_fields
                    .iter()
                    .find(|(n, _, _)| n == field)
                    .map(|(_, fty, off)| (fty.clone(), *off))
            }
            _ => None,
        }
    }

    fn resolve_asm_interp_expr(
        &mut self,
        expr_str: &str,
        state_ctx: Option<(u32, u8)>,
        span: Span,
    ) -> Option<String> {
        // 1. `sizeof(Type)`
        if let Some(inner) = expr_str
            .strip_prefix("sizeof(")
            .and_then(|s| s.strip_suffix(')'))
        {
            return self
                .resolve_asm_type_size(inner, span)
                .map(|sz| sz.to_string());
        }
        // 2. `offset_of(Type, field)`
        if let Some(inner) = expr_str
            .strip_prefix("offset_of(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let mut parts = inner.splitn(2, ',');
            let ty_name = parts.next()?.trim();
            let field_path = parts.next()?.trim();
            let mut cur_ty = if let Some(&sid) = self.struct_ids.get(ty_name) {
                IrType::Struct(sid)
            } else if let Some(&mid) = self.machine_ids.get(ty_name) {
                IrType::Machine(mid)
            } else {
                return None;
            };
            let mut total_off = 0u16;
            for fseg in field_path.split('.') {
                let (fty, off) = self.resolve_asm_field_offset(&cur_ty, fseg.trim())?;
                total_off = total_off.checked_add(off)?;
                cur_ty = fty;
            }
            return Some(total_off.to_string());
        }
        // 3. `Enum::Variant`
        if let Some((ename, vname)) = expr_str.split_once("::")
            && let Some((_, vs)) = self.enums.get(ename.trim())
            && let Some(&val) = vs.get(vname.trim())
        {
            return Some(val.to_string());
        }
        // 4. Scalar `const`
        if let Some((_, cval)) = self.consts.get(expr_str) {
            return Some(cval.to_string());
        }
        // 5. Global or `Global.field(.subfield)*`
        let mut dot_parts = expr_str.split('.');
        let root = dot_parts.next()?.trim();
        let rest_fields: Vec<&str> = dot_parts.map(str::trim).collect();
        let found_state_global = state_ctx.and_then(|(mid, sid)| {
            let mdef = &self.program.machines[mid as usize];
            for anc in mdef.ancestors(sid).into_iter().rev() {
                if let Some(found) = self.state_globals.get(&(mid, anc, root.to_string())) {
                    return Some(found.clone());
                }
            }
            None
        });
        let found_global = found_state_global.or_else(|| self.global_ids.get(root).cloned());
        if let Some((gid, mut cur_ty, _)) = found_global {
            let mut total_off = 0u16;
            for fseg in &rest_fields {
                let (fty, off) = self.resolve_asm_field_offset(&cur_ty, fseg)?;
                total_off = total_off.checked_add(off)?;
                cur_ty = fty;
            }
            let gname = self.program.globals[gid as usize].name.clone();
            if total_off == 0 {
                return Some(format!("@aun_sym({gname})"));
            } else {
                return Some(format!("(@aun_sym({gname}) + {total_off})"));
            }
        }
        // 6. Function or extern "asm" symbol (no field access)
        if rest_fields.is_empty() {
            if let Some(sig) = self.fn_sigs.get(root) {
                let sym = if sig.is_extern {
                    self.program.externs[sig.id as usize].name.clone()
                } else {
                    self.program.functions[sig.id as usize].name.clone()
                };
                return Some(format!("@aun_sym({sym})"));
            }
        }
        None
    }
}
