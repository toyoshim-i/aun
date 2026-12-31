mod call;
mod concat;
pub(super) mod control;
mod intrinsics;
mod method_call;
mod struct_init;

use super::*;

impl<'a> FnLowerer<'a> {
    /// If `expr` is a struct or machine field access `base.field` whose declaration
    /// carries a range `T in a..=b`, returns that `IntRange`.
    pub(in crate::check) fn index_elem_range_of_expr(&self, expr: &Expr) -> Option<IntRange> {
        let mut cur = expr;
        let mut depth = 0usize;
        while let ExprKind::Index { base, .. } = &cur.kind {
            cur = base;
            depth += 1;
        }
        if depth == 0 {
            return None;
        }
        match &cur.kind {
            ExprKind::Ident(name) => {
                if let Some(v) = self.lookup_var(name) {
                    return self.local_elem_ranges.get(&v.slot).copied();
                }
                if let Some(&(gid, _, _)) = self.checker.global_ids.get(name) {
                    return self.checker.global_elem_ranges.get(&gid).copied();
                }
                None
            }
            ExprKind::Field { base, field } => {
                if let Some(sid) = self.infer_struct_id(base) {
                    return self
                        .checker
                        .struct_field_elem_ranges
                        .get(&(sid, field.clone()))
                        .copied();
                }
                if let Some(mid) = self.infer_machine_id(base) {
                    if let Some(&r) = self
                        .checker
                        .machine_shared_field_elem_ranges
                        .get(&(mid, field.clone()))
                    {
                        return Some(r);
                    }
                    let state_ctx = self
                        .match_view_for_expr(base)
                        .map(|(m, sid, _, _)| (m, Some(sid), false))
                        .or(self.machine_ctx);
                    if let Some((ctx_mid, Some(sid), _)) = state_ctx
                        && ctx_mid == mid
                        && let Some(mdef) = self.checker.program.machines.get(mid as usize)
                    {
                        for anc_id in mdef.ancestors(sid).into_iter().rev() {
                            if let Some(&r) = self.checker.machine_state_field_elem_ranges.get(&(
                                mid,
                                anc_id,
                                field.clone(),
                            )) {
                                return Some(r);
                            }
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    pub(in crate::check) fn struct_field_range_of_expr(&self, expr: &Expr) -> Option<IntRange> {
        let ExprKind::Field { base, field } = &expr.kind else {
            return None;
        };
        if let Some(sid) = self.infer_struct_id(base) {
            return self
                .checker
                .struct_field_ranges
                .get(&(sid, field.clone()))
                .copied();
        }
        if let Some(mid) = self.infer_machine_id(base) {
            return self.field_range_for_base_ty(base, &IrType::Machine(mid), field);
        }
        None
    }

    pub(in crate::check) fn field_range_for_base_ty(
        &self,
        base: &Expr,
        base_ty: &IrType,
        field: &str,
    ) -> Option<IntRange> {
        let inner = match base_ty {
            IrType::Ref { inner, .. } => inner.as_ref(),
            other => other,
        };
        match inner {
            IrType::Struct(sid) => self
                .checker
                .struct_field_ranges
                .get(&(*sid, field.to_string()))
                .copied(),
            IrType::Machine(mid) => {
                if let Some(&r) = self
                    .checker
                    .machine_shared_field_ranges
                    .get(&(*mid, field.to_string()))
                {
                    return Some(r);
                }
                let state_ctx = self
                    .match_view_for_expr(base)
                    .map(|(m, sid, _, _)| (m, Some(sid), false))
                    .or(self.machine_ctx);
                if let Some((ctx_mid, Some(sid), _)) = state_ctx
                    && ctx_mid == *mid
                    && let Some(mdef) = self.checker.program.machines.get(*mid as usize)
                {
                    for anc_id in mdef.ancestors(sid).into_iter().rev() {
                        if let Some(&r) = self.checker.machine_state_field_ranges.get(&(
                            *mid,
                            anc_id,
                            field.to_string(),
                        )) {
                            return Some(r);
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn infer_machine_id(&self, expr: &Expr) -> Option<u32> {
        let peel = |ty: &IrType| -> Option<u32> {
            match ty {
                IrType::Machine(mid) => Some(*mid),
                IrType::Ref { inner, .. } => match inner.as_ref() {
                    IrType::Machine(mid) => Some(*mid),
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
                        let ty = self.lookup_var(name).map(|v| v.ty).or_else(|| {
                            self.checker.global_ids.get(name).map(|(_, t, _)| t.clone())
                        })?;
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
                        let ty = self.lookup_var(name).map(|v| v.ty).or_else(|| {
                            self.checker.global_ids.get(name).map(|(_, t, _)| t.clone())
                        })?;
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

    pub(in crate::check) fn pack_fat_slice(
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

    pub(in crate::check) fn coerce_value(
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
                Some(self.pack_fat_slice(val, len as u16, expected.clone(), span))
            }
            (IrType::Ref { inner, .. }, IrType::ConstSlice(e_elem)) if matches!(inner.as_ref(), IrType::Array { elem, .. } if elem == e_elem) =>
            {
                let IrType::Array { len, .. } = *inner else {
                    unreachable!();
                };
                Some(self.pack_fat_slice(val, len as u16, expected.clone(), span))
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
        let len32 = u32::from(len);
        if let Some(IrType::Array { elem, len: elen }) = expected
            && **elem == u8_ty
            && *elen == len32
        {
            return Some((
                addr,
                IrType::Array {
                    elem: Box::new(u8_ty),
                    len: len32,
                },
            ));
        }
        let nat_ty = IrType::Ref {
            mutable: false,
            inner: Box::new(IrType::Array {
                elem: Box::new(u8_ty),
                len: len32,
            }),
        };
        if let Some(exp) = expected
            && let Some(coerced) = self.coerce_value(addr, nat_ty.clone(), exp, span)
        {
            return Some(coerced);
        }
        Some((addr, nat_ty))
    }

    pub(in crate::check) fn lower_expr(
        &mut self,
        expr: &Expr,
        expected: Option<&IrType>,
    ) -> Option<(ValueId, IrType)> {
        let (addr, ty) = self.lower_expr_inner(expr, expected)?;
        self.checker
            .semantic
            .record_expr_type(expr.span, &ty, &self.checker.program);
        if let IrType::Bcd { digits } = ty
            && matches!(
                expr.kind,
                ExprKind::Ident(_)
                    | ExprKind::Field { .. }
                    | ExprKind::Index { .. }
                    | ExprKind::Deref(_)
            )
        {
            // Snapshot a value before evaluating a later, potentially mutating operand.
            let copy = self.bcd_snapshot(addr, digits);
            return Some((copy, ty));
        }
        Some((addr, ty))
    }

    fn lower_expr_inner(
        &mut self,
        expr: &Expr,
        expected: Option<&IrType>,
    ) -> Option<(ValueId, IrType)> {
        match &expr.kind {
            ExprKind::BcdFrom { digits, bytes } => self.bcd_from_packed(*digits, bytes, expr.span),
            ExprKind::IntLit { value, suffix } => {
                if suffix.is_none()
                    && let Some(IrType::Bcd { digits }) = expected
                {
                    let bytes = self.checker.bcd_constant(expr, *digits)?;
                    return Some(self.bcd_literal(bytes, *digits));
                }
                let ty = if let Some(suf) = suffix {
                    self.checker
                        .resolve_type(&TypeExpr::Named(suf.clone()), expr.span, false)
                } else if let Some(exp @ (IrType::Int(_) | IrType::U1)) = expected {
                    exp.clone()
                } else {
                    IrType::Int(IntType::U8)
                };
                if matches!(ty, IrType::Enum { .. }) {
                    self.checker.error(
                        "integer literals require an explicit `as Enum` cast",
                        expr.span,
                    );
                    return None;
                }
                if ty == IrType::U1 {
                    if *value > 1 {
                        self.checker.error(
                            format!("integer literal `{value}` out of range for `u1`"),
                            expr.span,
                        );
                    }
                    let dst = self.fresh_val();
                    self.emit(IrInst::ConstBool {
                        dst,
                        val: *value != 0,
                    });
                    return Some((dst, ty));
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
                    self.val_ranges
                        .insert(dst, IntRange::singleton(*value as i64));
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
                self.val_ranges.insert(dst, IntRange::singleton(scaled));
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
            ExprKind::StrLit(s) => {
                let bytes = self.checker.encode_text(s, expr.span)?;
                self.lower_rom_bytes_expr(&bytes, expected, expr.span)
            }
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
                if name == "TARGET_PTR_BITS" || name == "TARGET_PTR_BYTES" {
                    let bytes = i64::from(self.checker.program.data_layout().pointer_bytes);
                    let val = if name == "TARGET_PTR_BITS" {
                        bytes * 8
                    } else {
                        bytes
                    };
                    let dst = self.fresh_val();
                    let ty = IrType::Int(IntType::U8);
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: ty.clone(),
                        val,
                    });
                    self.val_ranges.insert(dst, IntRange::singleton(val));
                    return Some((dst, ty));
                }
                if let Some((cty, cval)) = self.checker.consts.get(name).cloned() {
                    self.record_const_ref(expr.span, name);
                    let dst = self.fresh_val();
                    if cty == IrType::Bool {
                        self.emit(IrInst::ConstBool {
                            dst,
                            val: cval != 0,
                        });
                    } else {
                        self.emit(IrInst::ConstInt {
                            dst,
                            ty: cty.clone(),
                            val: cval,
                        });
                    }
                    if matches!(cty, IrType::Int(_) | IrType::Fixed { .. }) {
                        self.val_ranges.insert(dst, IntRange::singleton(cval));
                    }
                    return Some((dst, cty));
                }
                if let Some(v) = self.lookup_var(name) {
                    self.record_var_ref(expr.span, &v);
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
                if let Some((gid, gty, _)) = self
                    .lookup_state_global(name)
                    .or_else(|| self.checker.global_ids.get(name).cloned())
                {
                    self.record_global_ref(expr.span, gid);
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
                    self.record_sig_ref(expr.span, &fn_sig, crate::semantic::RefSpanKind::Exact);
                    return self.lower_fn_as_fn_ptr(name, &fn_sig, sig_id, expr.span);
                }
                self.checker
                    .error(format!("undefined identifier `{name}`"), expr.span);
                None
            }
            ExprKind::Path(segs) => {
                if segs.as_slice() == ["Handle", "NONE"] {
                    let Some(ty @ IrType::Handle(_)) = expected else {
                        self.checker.error(
                            "`Handle::NONE` requires a `Handle<T>` type context",
                            expr.span,
                        );
                        return None;
                    };
                    let dst = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: ty.clone(),
                        val: 255,
                    });
                    return Some((dst, ty.clone()));
                }
                if segs.len() == 2 {
                    let head = self.checker.resolve_self_name(&segs[0]).to_string();
                    if let Some((repr, variants)) = self.checker.enums.get(&head)
                        && let Some(&val) = variants.get(&segs[1])
                    {
                        let repr = *repr;
                        self.record_enum_path_refs(expr.span, &head, &segs[1]);
                        let ty = IrType::Enum { name: head, repr };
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
            ExprKind::Ref {
                mutable,
                expr: inner,
            } => {
                let exclude_slot = self.direct_ref_var_slot(inner);
                for mut p in self.extract_place_paths(inner) {
                    p.mutable = *mutable;
                    self.check_active_borrow_conflict(&p, expr.span, exclude_slot);
                }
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
                let (base_addr, base_ty, is_mut, is_vol) = self.lower_field_base(base)?;
                let field_range = self
                    .field_range_for_base_ty(base, &base_ty, field)
                    .or_else(|| self.struct_field_range_of_expr(expr));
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
                    self.record_field_ref(base.span, expr.span, &base_ty, field, None);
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
                let field_range = self
                    .struct_field_range_of_expr(expr)
                    .or_else(|| self.index_elem_range_of_expr(expr));
                let (addr, ty, _, is_vol) = self.lower_lvalue_ext(expr)?;
                if ty.is_scalar() {
                    let dst = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst,
                        addr,
                        ty: ty.clone(),
                        volatile: is_vol,
                    });
                    if matches!(ty, IrType::Int(_))
                        && let Some(r) = field_range
                    {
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
                    self.checker.error(
                        "enum arithmetic requires an explicit integer cast",
                        expr.span,
                    );
                    return None;
                }
                if matches!(ty, IrType::Bcd { .. }) {
                    self.checker
                        .error("BCD does not support unary operators", expr.span);
                    return None;
                }
                if ty == IrType::U1 && *op == UnaryOp::Neg {
                    self.checker
                        .error("`u1` does not support unary `-`", expr.span);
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
                        self.checker
                            .error("logical operator requires `bool`", lhs.span);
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
                            self.checker
                                .error("logical operator requires `bool`", rhs.span);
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
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    if let IrType::Array { elem, len } = left.1.clone() {
                        return self.lower_array_eq_value_from_lhs(
                            left.0,
                            &elem,
                            len,
                            rhs,
                            *op == BinOp::Ne,
                            expr.span,
                        );
                    }
                    if let IrType::Struct(sid) = left.1
                        && self.checker.bit_structs.contains_key(&sid)
                    {
                        let lvol = self.expr_is_volatile_place(lhs);
                        return self.lower_bits_eq_value_from_lhs(
                            left.0,
                            lvol,
                            sid,
                            rhs,
                            *op == BinOp::Ne,
                            expr.span,
                        );
                    }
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
                        self.checker
                            .error("`_` target type requires `as|`, `as%`, or `as!`", expr.span);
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
                    self.checker
                        .error("enum casts require integer or enum types", expr.span);
                    return None;
                }
                if from_ty == IrType::U1 || to_ty == IrType::U1 {
                    return self.lower_u1_cast(val, from_ty, to_ty, to_range, expr.span);
                }
                if from_ty.is_aggregate() || to_ty.is_aggregate() {
                    self.checker.error(
                        format!("cannot cast between `{from_ty:?}` and `{to_ty:?}`"),
                        expr.span,
                    );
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
            ExprKind::Concat(elems) => self.lower_concat_expr(elems, expr.span),
            ExprKind::Call { .. } => self.lower_call_expr(expr, expected),
            ExprKind::MethodCall { .. } => self.lower_method_call_expr(expr),
            ExprKind::GenericPath { base, .. } => {
                self.checker.error(
                    format!(
                        "unresolved generic path `{}::<...>` reached type checker",
                        base.join("::")
                    ),
                    expr.span,
                );
                None
            }
            ExprKind::StructLit { .. }
            | ExprKind::ArrayLit(_)
            | ExprKind::ArrayRepeat { .. }
            | ExprKind::Match { .. }
            | ExprKind::If { .. }
            | ExprKind::IfConst { .. }
            | ExprKind::ConstAssert { .. }
            | ExprKind::TypeIntrinsic { .. }
            | ExprKind::Block(_)
            | ExprKind::WithBank { .. }
            | ExprKind::Critical { .. }
            | ExprKind::Unsafe { .. }
            | ExprKind::Transit { .. }
            | ExprKind::IsState { .. }
            | ExprKind::Assert { .. }
            | ExprKind::InlineAsm { .. } => self.lower_control_expr(expr, expected),
        }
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
    /// Extracts one or more simple constant-comparison range narrowings from `cond`.
    /// When `cond` is a conjunction (`a && b`), all constituent comparisons are returned
    /// (valid for the `then` branch; only a single comparison may be negated for `else`).
    fn extract_const_cmp_narrowings(&self, cond: &Expr) -> Vec<(SlotId, BinOp, i64, IntRange)> {
        let mut out = Vec::new();
        self.collect_const_cmp_narrowings(cond, &mut out);
        out
    }

    fn collect_const_cmp_narrowings(
        &self,
        cond: &Expr,
        out: &mut Vec<(SlotId, BinOp, i64, IntRange)>,
    ) {
        let mut inner = cond;
        while let ExprKind::Call { callee, args } = &inner.kind
            && args.len() == 1
            && matches!(&callee.kind, ExprKind::Ident(n) if n == "likely" || n == "unlikely")
        {
            inner = &args[0];
        }
        if let ExprKind::Binary {
            op: BinOp::And,
            lhs,
            rhs,
            ..
        } = &inner.kind
        {
            self.collect_const_cmp_narrowings(lhs, out);
            self.collect_const_cmp_narrowings(rhs, out);
            return;
        }
        if let Some(single) = self.extract_const_cmp_narrowing(inner) {
            out.push(single);
        }
    }

    fn extract_const_cmp_narrowing(&self, cond: &Expr) -> Option<(SlotId, BinOp, i64, IntRange)> {
        let mut inner = cond;
        while let ExprKind::Call { callee, args } = &inner.kind
            && args.len() == 1
            && matches!(&callee.kind, ExprKind::Ident(n) if n == "likely" || n == "unlikely")
        {
            inner = &args[0];
        }
        let ExprKind::Binary { op, lhs, rhs, .. } = &inner.kind else {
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

    pub(super) fn emit_enum_from_int(
        &mut self,
        val: ValueId,
        from_it: IntType,
        enum_name: &str,
        repr: IntType,
        mode: CastMode,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let Some((_, variants)) = self.checker.enums.get(enum_name).cloned() else {
            self.checker
                .error(format!("unknown enum `{enum_name}`"), span);
            return None;
        };
        let to_ty = IrType::Enum {
            name: enum_name.to_string(),
            repr,
        };
        let mut discrs: Vec<i64> = variants.values().copied().collect();
        discrs.sort_unstable();
        discrs.dedup();
        if discrs.is_empty() {
            self.checker.error(
                format!("cannot convert integer to empty enum `{enum_name}`"),
                span,
            );
            return None;
        }
        let min_v = *discrs.first().unwrap();
        let max_v = *discrs.last().unwrap();
        let is_contiguous = (max_v as i128 - min_v as i128 + 1) == (discrs.len() as i128);
        let tr = IntRange::new(min_v, max_v);
        let from_ty = IrType::Int(from_it);
        let from_range = self
            .val_range(val, &from_ty)
            .unwrap_or_else(|| IntRange::full(from_it));
        let cmp_it = if IntRange::full(from_it).contains(tr) {
            from_it
        } else if IntRange::full(repr).contains(from_range) {
            repr
        } else {
            IntType::I32
        };

        let raw_repr = match mode {
            CastMode::Checked | CastMode::Plain => {
                let v = self.emit_cast_if_needed(val, from_it, cmp_it);
                if is_contiguous {
                    self.emit_range_assert(v, cmp_it, tr, Some(from_range), span);
                } else {
                    let site_id = self.checker.program.intern_site(span);
                    let mut any_match: Option<ValueId> = None;
                    for &d in &discrs {
                        let dc = self.fresh_val();
                        self.emit(IrInst::ConstInt {
                            dst: dc,
                            ty: IrType::Int(cmp_it),
                            val: d,
                        });
                        let eq = self.fresh_val();
                        self.emit(IrInst::BinOp {
                            dst: eq,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Int(cmp_it),
                            lhs: v,
                            rhs: dc,
                            site_id,
                        });
                        any_match = Some(match any_match {
                            None => eq,
                            Some(prev) => {
                                let or_v = self.fresh_val();
                                self.emit(IrInst::BinOp {
                                    dst: or_v,
                                    op: IrBinOp::BitOr,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Bool,
                                    lhs: prev,
                                    rhs: eq,
                                    site_id,
                                });
                                or_v
                            }
                        });
                    }
                    if let Some(cond) = any_match {
                        self.emit(IrInst::Assert {
                            cond,
                            kind: AssertKind::Range,
                            site_id,
                        });
                    }
                }
                self.emit_cast_if_needed(v, cmp_it, repr)
            }
            CastMode::Saturating => {
                if !is_contiguous {
                    self.checker.error(
                        format!(
                            "`as|` saturating conversion to `{enum_name}` requires contiguous enum discriminants"
                        ),
                        span,
                    );
                    return None;
                }
                let v = self.emit_cast_if_needed(val, from_it, cmp_it);
                let need_lo = from_range.min < tr.min;
                let need_hi = from_range.max > tr.max;
                if need_lo && need_hi {
                    self.emit_clamp_both(v, cmp_it, repr, tr.min, tr.max, span)
                } else if need_lo {
                    self.emit_clamp_bound(v, cmp_it, repr, IrBinOp::Lt, tr.min, span)
                } else if need_hi {
                    self.emit_clamp_bound(v, cmp_it, repr, IrBinOp::Gt, tr.max, span)
                } else {
                    self.emit_cast_if_needed(v, cmp_it, repr)
                }
            }
            CastMode::Wrapping => {
                self.checker.error(
                    format!(
                        "`as%` wrapping conversion is not supported for enum `{enum_name}` (use `as!`, `as|`, or `{enum_name}::from_u8(...)`)"
                    ),
                    span,
                );
                return None;
            }
        };

        let dst = self.fresh_val();
        self.emit(IrInst::Cast {
            dst,
            val: raw_repr,
            from_ty: IrType::Int(repr),
            to_ty: to_ty.clone(),
        });
        self.val_ranges.insert(dst, tr);
        Some((dst, to_ty))
    }

    fn lower_ranged_cast(
        &mut self,
        inner: &Expr,
        to_ty: IrType,
        to_range: Option<IntRange>,
        mode: CastMode,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        if let IrType::Enum { ref name, repr } = to_ty {
            let (val, from_ty) = self.lower_expr(inner, None)?;
            let IrType::Int(from_it) = from_ty else {
                self.checker.error(
                    "`as|`, `as%`, and `as!` conversions require an integer source expression",
                    span,
                );
                return None;
            };
            return self.emit_enum_from_int(val, from_it, name, repr, mode, span);
        }
        let (val, from_it, to_it, from_ty) = match &to_ty {
            IrType::Int(to_it) => {
                let (val, from_ty) = self.lower_expr(inner, None)?;
                let IrType::Int(from_it) = from_ty else {
                    self.checker.error(
                        "`as|`, `as%`, and `as!` conversions require an integer source expression",
                        span,
                    );
                    return None;
                };
                (val, from_it, *to_it, from_ty)
            }
            IrType::Fixed {
                base: to_it,
                frac_bits: to_frac,
            } => {
                let (val, from_ty) = self.lower_expr(inner, Some(&to_ty))?;
                let IrType::Fixed {
                    base: from_it,
                    frac_bits: from_frac,
                } = from_ty
                else {
                    self.checker.error(
                        "`as|`, `as%`, and `as!` conversions to a fixed-point type require a fixed-point source expression",
                        span,
                    );
                    return None;
                };
                if from_frac != *to_frac {
                    self.checker.error(
                        format!(
                            "`as|`, `as%`, and `as!` on fixed-point types require matching fractional bits (found `fixed<{from_it}, {from_frac}>`, expected `fixed<{to_it}, {to_frac}>`)"
                        ),
                        span,
                    );
                    return None;
                }
                (val, from_it, *to_it, from_ty)
            }
            _ => {
                self.checker.error(
                    "`as|`, `as%`, and `as!` conversions require an integer, fixed-point, or enum target type",
                    span,
                );
                return None;
            }
        };
        let from_range = self
            .val_range(val, &from_ty)
            .unwrap_or_else(|| IntRange::full(from_it));
        let tr = to_range.unwrap_or_else(|| IntRange::full(to_it));
        let site_id = self.checker.program.intern_site(span);

        // Pick the narrowest comparison width that holds `from_range` and every active bound
        // actually compared (`tr.min` if `need_lo`, `tr.max` if `need_hi`). This avoids widening
        // e.g. `i16 as| u16` to 32-bit `i32` when only the `< 0` sign check is needed (#763).
        let need_lo = from_range.min < tr.min;
        let need_hi = from_range.max > tr.max;
        let fits_in = |it: IntType, b: i64| {
            let full = IntRange::full(it);
            full.min <= b && b <= full.max
        };
        let from_holds_active_bounds =
            (!need_lo || fits_in(from_it, tr.min)) && (!need_hi || fits_in(from_it, tr.max));
        let cmp_it = if IntRange::full(from_it).contains(tr) || from_holds_active_bounds {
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
                    } else if from_it.byte_size() <= 2 && to_it.byte_size() <= 2 && width <= 32767 {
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
}
