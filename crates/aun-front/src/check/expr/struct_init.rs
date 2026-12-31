use super::super::*;

impl<'a> FnLowerer<'a> {
    pub(in crate::check) fn emit_repeat_into(
        &mut self,
        dst_addr: ValueId,
        elem_val: ValueId,
        elem_ty: &IrType,
        esize: u16,
        len: u32,
    ) {
        if len == 0 {
            return;
        }
        let total_bytes = u32::from(esize).saturating_mul(len);
        if esize == 1 && len >= 6 {
            let fill_val = if elem_ty.is_scalar() {
                elem_val
            } else {
                let byte_val = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: byte_val,
                    addr: elem_val,
                    ty: IrType::Int(IntType::U8),
                    volatile: false,
                });
                byte_val
            };
            // Chunk >64 KiB repeats into <=32 KiB MemSet steps so `MemSet::len` and
            // `FieldAddr::byte_offset` never truncate or wrap `u16`.
            let mut rem = len;
            let mut cur_addr = dst_addr;
            while rem > 0 {
                let chunk = rem.min(32768) as u16;
                self.emit(IrInst::MemSet {
                    dst_addr: cur_addr,
                    val: fill_val,
                    len: chunk,
                });
                rem -= u32::from(chunk);
                if rem > 0 {
                    let next = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: next,
                        base: cur_addr,
                        byte_offset: chunk,
                    });
                    cur_addr = next;
                }
            }
        } else if elem_ty.is_scalar() && total_bytes >= 6 && len <= u32::from(u16::MAX) {
            self.emit(IrInst::StorePtr {
                addr: dst_addr,
                val: elem_val,
                ty: elem_ty.clone(),
                volatile: false,
            });
            self.emit(IrInst::MemFill {
                dst_addr,
                elem_size: esize,
                count: len as u16,
            });
        } else if elem_ty.is_scalar() && len <= u32::from(u16::MAX) {
            for i in 0..len as u16 {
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
        } else if elem_ty.is_scalar() {
            // Large non-byte scalar array (`len > 65535`): chunk into <=32768-element MemFill steps.
            let mut rem = len;
            let mut cur_addr = dst_addr;
            let max_chunk_elems = (32768u32 / u32::from(esize.max(1))).max(1);
            while rem > 0 {
                let chunk = rem.min(max_chunk_elems) as u16;
                self.emit(IrInst::StorePtr {
                    addr: cur_addr,
                    val: elem_val,
                    ty: elem_ty.clone(),
                    volatile: false,
                });
                if chunk > 1 {
                    self.emit(IrInst::MemFill {
                        dst_addr: cur_addr,
                        elem_size: esize,
                        count: chunk,
                    });
                }
                rem -= u32::from(chunk);
                if rem > 0 {
                    let next = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: next,
                        base: cur_addr,
                        byte_offset: chunk * esize,
                    });
                    cur_addr = next;
                }
            }
        } else {
            self.emit_aggregate_copy_to_addr(dst_addr, elem_val, elem_ty);
            if len > 1 {
                if u32::from(esize).saturating_mul(len - 1) >= 4 && len <= u32::from(u16::MAX) {
                    self.emit(IrInst::MemFill {
                        dst_addr,
                        elem_size: esize,
                        count: len as u16,
                    });
                } else if len <= u32::from(u16::MAX) {
                    for i in 1..len as u16 {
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
            | ExprKind::BcdFrom { bytes: inner, .. } => Self::expr_mentions_any_ident(inner, names),
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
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
            ExprKind::Call { args, .. } => {
                args.iter().any(|a| Self::expr_mentions_any_ident(a, names))
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                Self::expr_mentions_any_ident(receiver, names)
                    || args.iter().any(|a| Self::expr_mentions_any_ident(a, names))
            }
            ExprKind::ArrayLit(elems) | ExprKind::Concat(elems) => elems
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

    fn expr_has_call_or_deref(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::IntLit { .. }
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::ByteStrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::Path(_) => false,
            ExprKind::Unary { expr: inner, .. }
            | ExprKind::Cast { expr: inner, .. }
            | ExprKind::Ref { expr: inner, .. }
            | ExprKind::Field { base: inner, .. }
            | ExprKind::IsState { expr: inner, .. }
            | ExprKind::BcdFrom { bytes: inner, .. } => Self::expr_has_call_or_deref(inner),
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Index {
                base: lhs,
                index: rhs,
            } => Self::expr_has_call_or_deref(lhs) || Self::expr_has_call_or_deref(rhs),
            ExprKind::SliceIndex {
                base, start, end, ..
            } => {
                Self::expr_has_call_or_deref(base)
                    || start.as_deref().is_some_and(Self::expr_has_call_or_deref)
                    || end.as_deref().is_some_and(Self::expr_has_call_or_deref)
            }
            ExprKind::ArrayLit(elems) | ExprKind::Concat(elems) => {
                elems.iter().any(Self::expr_has_call_or_deref)
            }
            ExprKind::ArrayRepeat { val, .. } => Self::expr_has_call_or_deref(val),
            ExprKind::StructLit { fields, rest, .. } => {
                fields.iter().any(|(_, e)| Self::expr_has_call_or_deref(e))
                    || matches!(rest, StructLitRest::Base(b) if Self::expr_has_call_or_deref(b))
            }
            // Calls, method calls, derefs, blocks, control flow, asm, etc. may read or mutate
            // the assignment target indirectly.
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
                if let IrInst::AddrLocal { dst, slot } = inst
                    && *dst == dst_addr
                {
                    target_slot = Some(*slot);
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

    pub(in crate::check) fn same_pure_place(a: &Expr, b: &Expr) -> bool {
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

    pub(in crate::check) fn is_self_field_copy(fname: &str, fexpr: &Expr, target: &Expr) -> bool {
        matches!(
            &fexpr.kind,
            ExprKind::Field { base, field }
                if field == fname && Self::same_pure_place(base, target)
        )
    }

    pub(in crate::check) fn can_lower_struct_lit_in_place(
        &mut self,
        target: &Expr,
        value: &Expr,
        target_ty: &IrType,
    ) -> bool {
        let (ExprKind::StructLit { fields, .. }, IrType::Struct(sid)) = (&value.kind, target_ty)
        else {
            return false;
        };
        let Some(sdef_fields) = self
            .checker
            .program
            .structs
            .get(*sid as usize)
            .map(|s| s.fields.clone())
        else {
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
        let any_field_has_call = fields.iter().any(|(_, e)| Self::expr_has_call_or_deref(e));
        for (fname, fexpr) in fields {
            let Some((_, fty, _)) = sdef_fields.iter().find(|(n, _, _)| n == fname) else {
                continue;
            };
            if fty.is_scalar() {
                continue;
            }
            if Self::is_self_field_copy(fname, fexpr, target) {
                continue;
            }
            // Pure compile-time constant non-scalar fields (e.g. `[1u8, 2u8, ...]`, nested const
            // structs/repeats) read no memory and have no side effects, so they can always be
            // written directly into the destination even through a dereference (#596).
            if self.checker.eval_const_bytes(fexpr, fty).is_some() {
                continue;
            }
            if target_has_deref || any_field_has_call {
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

    pub(in crate::check) fn lower_expr_into(
        &mut self,
        expr: &Expr,
        dst_addr: ValueId,
        expected_ty: &IrType,
    ) -> Option<()> {
        self.lower_expr_into_place(expr, dst_addr, expected_ty, None)
    }

    pub(in crate::check) fn lower_expr_into_place(
        &mut self,
        expr: &Expr,
        dst_addr: ValueId,
        expected_ty: &IrType,
        in_place_target: Option<&Expr>,
    ) -> Option<()> {
        match (&expr.kind, expected_ty) {
            (ExprKind::IntLit { .. }, IrType::Bcd { digits }) => {
                if let Some(bytes) = self.checker.bcd_constant(expr, *digits) {
                    if self.bcd_literal_uses_rom() {
                        let (value, _) = self.bcd_literal(bytes, *digits);
                        self.emit_aggregate_copy_to_addr(dst_addr, value, expected_ty);
                    } else {
                        self.emit_bcd_bytes_to_addr(dst_addr, &bytes);
                    }
                    return Some(());
                }
                self.checker.error(
                    "BCD integer literal is out of range for destination width",
                    expr.span,
                );
                None
            }
            (
                ExprKind::Cast {
                    expr: inner, ty, ..
                },
                IrType::Bcd { digits },
            ) => {
                let target = self.checker.resolve_type(ty, expr.span, false);
                if target != *expected_ty {
                    self.checker.error(
                        "BCD initializer cast must match the destination width",
                        expr.span,
                    );
                    return None;
                }
                if let Some(bytes) = self.checker.bcd_constant(expr, *digits) {
                    if self.bcd_literal_uses_rom() {
                        let (value, _) = self.bcd_literal(bytes, *digits);
                        self.emit_aggregate_copy_to_addr(dst_addr, value, expected_ty);
                    } else {
                        self.emit_bcd_bytes_to_addr(dst_addr, &bytes);
                    }
                    return Some(());
                }
                let (value, source) = self.lower_expr(inner, None)?;
                if let IrType::Int(int) = source {
                    self.emit(IrInst::BcdFromInt {
                        out: dst_addr,
                        val: value,
                        int,
                        digits: *digits,
                    });
                    Some(())
                } else {
                    let (value, _) = self.bcd_cast(value, source, target, expr.span)?;
                    self.emit_aggregate_copy_to_addr(dst_addr, value, expected_ty);
                    Some(())
                }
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
                self.bcd_binary_to(
                    (l, *digits),
                    (r, rty),
                    (*op, *mode),
                    expr.span,
                    Some(dst_addr),
                )?;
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
                    (l, *digits),
                    (r, rty),
                    (BinOp::Shr, *mode),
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
                self.record_struct_lit_refs(*sid, expr.span, fields);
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
                        in_place_target.is_some_and(|t| Self::is_self_field_copy(fname, fexpr, t))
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
                    let fsz = self.checker.program.type_size_u32(&fty) as usize;
                    let end = off.saturating_add(fsz);
                    if kept_self_fields.contains(fname.as_str()) {
                        if end <= total_sz {
                            for b in &mut kept_mask[off..end] {
                                *b = true;
                            }
                        }
                        pre_scalars.push(None);
                        continue;
                    }
                    let is_const_zero = self
                        .checker
                        .eval_const_bytes(fexpr, &fty)
                        .is_some_and(|b| b.iter().all(|&x| x == 0));
                    if is_const_zero && end <= total_sz {
                        for b in &mut zero_mask[off..end] {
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
                            let fsz = self.checker.program.type_size_u32(fty) as usize;
                            let end = off.saturating_add(fsz);
                            if end <= db.len()
                                && end <= total_sz
                                && db[off..end].iter().all(|&x| x == 0)
                            {
                                for b in &mut zero_mask[off..end] {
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
                        let all_zero_run = run_zeros == run_len;
                        let use_compact_zero = match rest {
                            StructLitRest::Default => {
                                (all_zero_run && run_len >= 4) || (run_len >= 6 && run_zeros >= 4)
                            }
                            StructLitRest::None => {
                                (all_zero_run && run_len >= 4)
                                    || (run_len >= 8 && run_zeros >= 6 && run_zeros * 2 >= run_len)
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
                        let fsz = self.checker.program.type_size_u32(fty) as usize;
                        let end = off.saturating_add(fsz);
                        if end > db.len() || end > covered_by_memset.len() {
                            continue;
                        }
                        let slice = &db[off..end];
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
                            if i + 1 < fsz && (!covered_by_memset[off + i + 1] || slice[i + 1] != 0)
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
                        let fsz = self.checker.program.type_size_u32(&fty) as usize;
                        let end = off.saturating_add(fsz);
                        if is_const_zero
                            && end <= covered_by_memset.len()
                            && covered_by_memset[off..end].iter().all(|&c| c)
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
                        let fsz = self.checker.program.type_size_u32(&fty) as usize;
                        let end = off.saturating_add(fsz);
                        if end <= covered_by_memset.len()
                            && covered_by_memset[off..end].iter().all(|&c| c)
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
                if elems.len() as u32 != *len {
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
    pub(super) fn emit_pool_exit_hooks(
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
            inner: Box::new(IrType::Pool {
                elem: Box::new(elem.clone()),
                capacity,
            }),
        };
        let handle_ty = IrType::Handle(Box::new(elem.clone()));
        let pool_slot = self.alloc_local_slot("__free_pool".into(), pool_ty.clone(), false);
        self.emit(IrInst::StoreLocal {
            slot: pool_slot,
            val: pool_addr,
            ty: pool_ty.clone(),
        });
        let handle_slot = self.alloc_local_slot("__free_handle".into(), handle_ty.clone(), false);
        self.emit(IrInst::StoreLocal {
            slot: handle_slot,
            val: handle,
            ty: handle_ty.clone(),
        });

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
        self.emit(IrInst::Call {
            dst: None,
            func: exit_fn,
            args: vec![item],
            site_id: None,
        });

        let pool_addr = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: pool_addr,
            slot: pool_slot,
            ty: pool_ty,
        });
        let handle = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: handle,
            slot: handle_slot,
            ty: handle_ty,
        });
        (pool_addr, handle)
    }

    pub(in crate::check) fn resolve_soa_pool_gid(&self, expr: &Expr) -> Option<u32> {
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

    pub(super) fn emit_soa_scatter_init(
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
                len: u32::from(soa.capacity),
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

    pub(in crate::check) fn resolve_soa_array_gid(&self, expr: &Expr) -> Option<(u32, bool)> {
        let ExprKind::Ident(name) = &expr.kind else {
            return None;
        };
        if self.lookup_var(name).is_some() {
            return None;
        }
        if let Some((gid, _, is_mut)) = self.lookup_state_global(name)
            && self.checker.soa_arrays.contains_key(&gid)
        {
            return Some((gid, is_mut));
        }
        if let Some(&(gid, _, is_mut)) = self.checker.global_ids.get(name)
            && self.checker.soa_arrays.contains_key(&gid)
        {
            return Some((gid, is_mut));
        }
        None
    }

    pub(in crate::check) fn try_lower_soa_field_lvalue(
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
                let sname = self.checker.program.structs[soa.struct_id as usize]
                    .name
                    .clone();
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
                len: u32::from(soa.capacity),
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
                let sname = self.checker.program.structs[soa.struct_id as usize]
                    .name
                    .clone();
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
                len: u32::from(soa.capacity),
                site_id,
            });
            return Some(Some((elem_addr, fty.clone(), want_mut, false)));
        }

        // Case 3: `ARR[idx].field` where `ARR` is a `#[layout(soa)]` `[Struct; N]` global.
        if let ExprKind::Index {
            base: arr_base_expr,
            index: idx_expr,
        } = &base.kind
            && let Some((arr_gid, is_mut)) = self.resolve_soa_array_gid(arr_base_expr)
        {
            if let ExprKind::Ident(name) = &arr_base_expr.kind {
                self.check_global_irq_ownership(arr_gid, name, arr_base_expr.span);
                if let Some(space) = self.checker.program.globals[arr_gid as usize].space.clone() {
                    self.check_bank_mapped(&space, &format!("accessing `{name}`"), span);
                }
            }
            let soa = self.checker.soa_arrays[&arr_gid].clone();
            let Some((_, fgid, fty, _)) = soa.fields.iter().find(|(n, _, _, _)| n == field) else {
                let sname = self.checker.program.structs[soa.struct_id as usize]
                    .name
                    .clone();
                self.checker
                    .error(format!("struct `{sname}` has no field `{field}`"), span);
                return Some(None);
            };
            let Some((idx_val, idx_ty)) = self.lower_expr(idx_expr, None) else {
                return Some(None);
            };
            if !matches!(idx_ty, IrType::Int(_)) {
                self.checker
                    .error("array index must be an integer", idx_expr.span);
                return Some(None);
            }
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
                index: idx_val,
                elem_size: fsz,
                len: u32::from(soa.capacity),
                site_id,
            });
            return Some(Some((elem_addr, fty.clone(), is_mut, false)));
        }

        None
    }

    pub(in crate::check) fn resolve_asm_template(&mut self, template: &str, span: Span) -> String {
        let state_ctx = self
            .machine_ctx
            .and_then(|(m, s, _)| s.map(|id| (m, id)))
            .or_else(|| self.func().owner_state);
        self.checker
            .resolve_asm_template_with_ctx(template, state_ctx, span)
    }
}

impl Checker {
    pub(in crate::check) fn resolve_asm_template_with_ctx(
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
                    AsmInterpResult::Resolved(rep) => out.push_str(&rep),
                    AsmInterpResult::Diagnosed => {}
                    AsmInterpResult::Unresolved => {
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
    ) -> AsmInterpResult {
        // 1. `sizeof(Type)`
        if let Some(inner) = expr_str
            .strip_prefix("sizeof(")
            .and_then(|s| s.strip_suffix(')'))
        {
            return match self.resolve_asm_type_size(inner, span) {
                Some(sz) => AsmInterpResult::Resolved(sz.to_string()),
                None => AsmInterpResult::Unresolved,
            };
        }
        // 2. `offset_of(Type, field)`
        if let Some(inner) = expr_str
            .strip_prefix("offset_of(")
            .and_then(|s| s.strip_suffix(')'))
        {
            let mut parts = inner.splitn(2, ',');
            let Some(ty_name) = parts.next().map(str::trim) else {
                return AsmInterpResult::Unresolved;
            };
            let Some(field_path) = parts.next().map(str::trim) else {
                return AsmInterpResult::Unresolved;
            };
            let mut cur_ty = if let Some(&sid) = self.struct_ids.get(ty_name) {
                IrType::Struct(sid)
            } else if let Some(&mid) = self.machine_ids.get(ty_name) {
                IrType::Machine(mid)
            } else {
                return AsmInterpResult::Unresolved;
            };
            let mut total_off = 0u16;
            for fseg in field_path.split('.') {
                let Some((fty, off)) = self.resolve_asm_field_offset(&cur_ty, fseg.trim()) else {
                    return AsmInterpResult::Unresolved;
                };
                let Some(next_off) = total_off.checked_add(off) else {
                    return AsmInterpResult::Unresolved;
                };
                total_off = next_off;
                cur_ty = fty;
            }
            return AsmInterpResult::Resolved(total_off.to_string());
        }
        // 3. `Enum::Variant`
        if let Some((ename, vname)) = expr_str.split_once("::")
            && let Some((_, vs)) = self.enums.get(ename.trim())
            && let Some(&val) = vs.get(vname.trim())
        {
            return AsmInterpResult::Resolved(val.to_string());
        }
        // 4. Scalar `const`
        if let Some((_, cval)) = self.consts.get(expr_str) {
            return AsmInterpResult::Resolved(cval.to_string());
        }
        // 5. Global or `Global.field(.subfield)*`
        let mut dot_parts = expr_str.split('.');
        let Some(root) = dot_parts.next().map(str::trim) else {
            return AsmInterpResult::Unresolved;
        };
        let rest_fields: Vec<&str> = dot_parts.map(str::trim).collect();
        let lookup_state_global = |mid: u32, sid: u8, var: &str| {
            let mdef = &self.program.machines[mid as usize];
            for anc in mdef.ancestors(sid).into_iter().rev() {
                if let Some(found) = self.state_globals.get(&(mid, anc, var.to_string())) {
                    return Some(found.clone());
                }
            }
            None
        };
        let found_qualified_state_global = root.rsplit_once("::").and_then(|(state_path, var)| {
            let segs: Vec<&str> = state_path.split("::").map(str::trim).collect();
            for split in (1..segs.len()).rev() {
                let m_cand = segs[..split].join("::");
                if let Some(&mid) = self.machine_ids.get(&m_cand) {
                    let s_cand = segs[split..].join("::");
                    if let Some(st) = self.program.machines[mid as usize]
                        .states
                        .iter()
                        .find(|s| s.name == s_cand)
                    {
                        return lookup_state_global(mid, st.id, var.trim());
                    }
                }
            }
            None
        });
        let found_state_global = found_qualified_state_global
            .or_else(|| state_ctx.and_then(|(mid, sid)| lookup_state_global(mid, sid, root)));
        let found_global = found_state_global.or_else(|| self.global_ids.get(root).cloned());
        if let Some((gid, mut cur_ty, _)) = found_global {
            let mut total_off = 0u16;
            for fseg in &rest_fields {
                let Some((fty, off)) = self.resolve_asm_field_offset(&cur_ty, fseg) else {
                    return AsmInterpResult::Unresolved;
                };
                let Some(next_off) = total_off.checked_add(off) else {
                    return AsmInterpResult::Unresolved;
                };
                total_off = next_off;
                cur_ty = fty;
            }
            let gname = self.program.globals[gid as usize].name.clone();
            if total_off == 0 {
                return AsmInterpResult::Resolved(format!("@aun_sym({gname})"));
            } else {
                return AsmInterpResult::Resolved(format!("@aun_sym({gname}) + {total_off}"));
            }
        }
        // 6. Dispatched `#[dispatch(patchable)]` machine method entry `{Machine::method}` (#542).
        if rest_fields.is_empty()
            && let Some((raw_mname, raw_method)) = root.split_once("::")
            && !raw_method.contains("::")
        {
            let mname = self.resolve_self_name(raw_mname.trim()).to_string();
            let method = raw_method.trim();
            if let Some(&mid) = self.machine_ids.get(&mname) {
                let is_naked_dispatch = self
                    .program
                    .naked_dispatch_externs
                    .contains_key(&(mid, method.to_string()));
                let regular_fids: Vec<u32> = {
                    let mut fids = Vec::new();
                    for st in &self.program.machines[mid as usize].states {
                        if let Some(&fid) = st.methods.get(method)
                            && !fids.contains(&fid)
                        {
                            fids.push(fid);
                        }
                    }
                    fids
                };
                if is_naked_dispatch || !regular_fids.is_empty() {
                    let mdef = &self.program.machines[mid as usize];
                    let mdef_name = mdef.name.clone();
                    if !mdef.smc {
                        self.error(
                            format!(
                                "`{{{expr_str}}}` in `asm!` requires `#[dispatch(patchable)]` on `machine {mdef_name}`"
                            ),
                            span,
                        );
                        return AsmInterpResult::Diagnosed;
                    }
                    if is_naked_dispatch {
                        return AsmInterpResult::Resolved(format!(
                            "@aun_sym({mdef_name}_disp_{method})"
                        ));
                    }
                    let all_zero_arg_void = regular_fids.iter().all(|&fid| {
                        let f = &self.program.functions[fid as usize];
                        f.param_count == 0
                            && f.ret_ty == IrType::Unit
                            && !self.fn_sret.contains_key(&fid)
                    });
                    let all_fixed_abi = regular_fids
                        .iter()
                        .all(|&fid| self.program.functions[fid as usize].is_fixed_abi);
                    if all_zero_arg_void || all_fixed_abi {
                        return AsmInterpResult::Resolved(format!(
                            "@aun_sym({mdef_name}_disp_{method})"
                        ));
                    }
                    self.error(
                        format!(
                            "dispatched machine method `{expr_str}` cannot be called directly from `asm!` because its calling convention is compiler-managed; declare an explicit register ABI (`in REG` / `-> T in REG`, without `self`), mark the state method `#[naked]`, or make it a 0-argument void method without `self`"
                        ),
                        span,
                    );
                    return AsmInterpResult::Diagnosed;
                }
            }
        }
        // 7. Function or extern "asm" symbol (no field access)
        if rest_fields.is_empty()
            && let Some(sig) = self.fn_sigs.get(root)
        {
            let sym = if sig.is_extern {
                self.program.externs[sig.id as usize].name.clone()
            } else {
                self.program.functions[sig.id as usize].name.clone()
            };
            return AsmInterpResult::Resolved(format!("@aun_sym({sym})"));
        }
        AsmInterpResult::Unresolved
    }
}

enum AsmInterpResult {
    Resolved(String),
    Unresolved,
    Diagnosed,
}
