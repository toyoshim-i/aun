use super::*;

impl Checker {
    pub(in crate::check) fn check_const_array_elem_range(
        &mut self,
        ty: &IrType,
        bytes: &[u8],
        range: IntRange,
        span: Span,
    ) {
        let mut leaf = ty;
        while let IrType::Array { elem, .. } = leaf {
            leaf = elem;
        }
        let IrType::Int(it) = *leaf else {
            return;
        };
        let sz = it.byte_size() as usize;
        if sz == 0 || !bytes.len().is_multiple_of(sz) {
            return;
        }
        for chunk in bytes.chunks_exact(sz) {
            let val: i64 = match it {
                IntType::U8 => chunk[0] as i64,
                IntType::I8 => (chunk[0] as i8) as i64,
                IntType::U16 => u16::from_le_bytes([chunk[0], chunk[1]]) as i64,
                IntType::I16 => i16::from_le_bytes([chunk[0], chunk[1]]) as i64,
                IntType::U32 => u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
                IntType::I32 => i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as i64,
            };
            if !range.contains(IntRange::singleton(val)) {
                self.error(
                    format!(
                        "array element value `{val}` is outside declared range `{}..={}`",
                        range.min, range.max
                    ),
                    span,
                );
                return;
            }
        }
    }

    pub(in crate::check) fn const_scalar_type(
        &mut self,
        expr: &Expr,
        expected: &IrType,
    ) -> Option<IrType> {
        match &expr.kind {
            ExprKind::Path(path) if path.as_slice() == ["Handle", "NONE"] => {
                matches!(expected, IrType::Handle(_)).then(|| expected.clone())
            }
            ExprKind::Path(path) if path.len() == 2 => self
                .enums
                .get(&path[0])
                .filter(|(_, variants)| variants.contains_key(&path[1]))
                .map(|(repr, _)| IrType::Enum {
                    name: path[0].clone(),
                    repr: *repr,
                }),
            ExprKind::Ident(name) => {
                if name == "TARGET_PTR_BITS" || name == "TARGET_PTR_BYTES" {
                    return Some(IrType::Int(IntType::U8));
                }
                self.consts
                    .get(name)
                    .map(|(ty, _)| ty.clone())
                    .or_else(|| self.const_decl_types.get(name).cloned())
            }
            ExprKind::TypeIntrinsic { name, .. } if name == "sizeof" || name == "enum_count" => {
                Some(IrType::Int(IntType::U16))
            }
            ExprKind::TypeIntrinsic { name, .. } if name == "enum_is_dense_zero" => {
                Some(IrType::Bool)
            }
            ExprKind::Cast { ty, .. } => Some(self.resolve_type(ty, expr.span, false)),
            ExprKind::IntLit { suffix, .. } => Some(if let Some(suffix) = suffix {
                self.resolve_type(&TypeExpr::Named(suffix.clone()), expr.span, false)
            } else if matches!(expected, IrType::Int(_) | IrType::U1) {
                expected.clone()
            } else {
                IrType::Int(IntType::U8)
            }),
            ExprKind::BoolLit(_) => Some(IrType::Bool),
            ExprKind::ByteLit(_) => Some(IrType::Int(IntType::U8)),
            ExprKind::FixedLit { .. } => Some(if matches!(expected, IrType::Fixed { .. }) {
                expected.clone()
            } else {
                IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 8,
                }
            }),
            ExprKind::Unary { expr, .. } => self.const_scalar_type(expr, expected),
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if args.is_empty() && (method == "raw" || method == "int") => {
                if let Some(IrType::Fixed { base, .. }) = self.const_scalar_type(receiver, expected)
                {
                    Some(IrType::Int(base))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(in crate::check) fn eval_const_expr(
        &mut self,
        expr: &Expr,
        expected_ty: &IrType,
    ) -> Option<i64> {
        let actual = self.const_scalar_type(expr, expected_ty);
        if let Some(actual) = &actual
            && (matches!(actual, IrType::Enum { .. } | IrType::Handle(_))
                || matches!(expected_ty, IrType::Enum { .. } | IrType::Handle(_)))
            && actual != expected_ty
        {
            self.error(format!("enum initializer type mismatch: `{actual:?}` vs `{expected_ty:?}` (use explicit `as` cast)"), expr.span);
            return None;
        }
        if let Some(actual) = &actual
            && (*actual == IrType::U1 || *expected_ty == IrType::U1)
            && actual != expected_ty
        {
            self.error(
                format!("`u1` initializer type mismatch: `{actual:?}` vs `{expected_ty:?}` (use explicit `as` cast)"),
                expr.span,
            );
            return None;
        }
        if actual.is_none() && matches!(expected_ty, IrType::Enum { .. }) {
            self.error(
                "enum initializer requires a variant or explicit integer cast",
                expr.span,
            );
            return None;
        }
        match &expr.kind {
            ExprKind::Path(path) if path.as_slice() == ["Handle", "NONE"] => {
                if matches!(expected_ty, IrType::Handle(_)) {
                    Some(255)
                } else {
                    self.error(
                        "`Handle::NONE` requires a `Handle<T>` type context",
                        expr.span,
                    );
                    None
                }
            }
            ExprKind::Path(path) if path.len() == 2 => self
                .enums
                .get(&path[0])
                .and_then(|(_, variants)| variants.get(&path[1]))
                .copied(),
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } if args.is_empty() && (method == "raw" || method == "int") => {
                let rty = self.const_scalar_type(receiver, expected_ty)?;
                if let IrType::Fixed { base, frac_bits } = rty {
                    let raw = self.eval_const_expr(receiver, &rty)?;
                    if method == "raw" {
                        Some(raw)
                    } else {
                        let shifted = if base.is_signed() {
                            raw >> frac_bits
                        } else {
                            ((raw as u64) >> frac_bits) as i64
                        };
                        Some(shifted)
                    }
                } else {
                    None
                }
            }
            ExprKind::Cast {
                expr: inner, ty, ..
            } => {
                let target = self.resolve_type(ty, expr.span, false);
                let source = self.const_scalar_type(inner, &target)?;
                if (matches!(source, IrType::Enum { .. }) || matches!(target, IrType::Enum { .. }))
                    && (!matches!(source, IrType::Int(_) | IrType::Enum { .. })
                        || !matches!(target, IrType::Int(_) | IrType::Enum { .. }))
                {
                    self.error("enum casts require integer or enum types", expr.span);
                    return None;
                }
                let value = if let IrType::Bcd { digits } = source {
                    if !matches!(target, IrType::Int(_)) {
                        return None;
                    }
                    let bytes = self.eval_const_bytes(inner, &source)?;
                    aun_ir::bcd::unpack(&bytes, digits)? as i64
                } else {
                    self.eval_const_expr(inner, &source)?
                };
                match target {
                    IrType::U1 => Some(value & 1),
                    IrType::Int(it) | IrType::Enum { repr: it, .. } => Some(if it.is_signed() {
                        (value << (64 - it.bit_width())) >> (64 - it.bit_width())
                    } else {
                        value & ((1i64 << it.bit_width()) - 1)
                    }),
                    _ => None,
                }
            }

            ExprKind::IntLit { value, .. } => {
                if matches!(expected_ty, IrType::Enum { .. }) {
                    self.error(
                        "integer literals require an explicit `as Enum` cast",
                        expr.span,
                    );
                    None
                } else if *expected_ty == IrType::U1 && *value > 1 {
                    self.error(
                        format!("integer literal `{value}` out of range for `u1`"),
                        expr.span,
                    );
                    None
                } else {
                    Some(*value as i64)
                }
            }
            ExprKind::BoolLit(b) => Some(if *b { 1 } else { 0 }),
            ExprKind::ByteLit(b) => Some(*b as i64),
            ExprKind::FixedLit { text, .. } => {
                if let IrType::Fixed { base, frac_bits } = expected_ty {
                    self.parse_fixed_scaled(text, *base, *frac_bits, expr.span)
                } else {
                    None
                }
            }
            ExprKind::Ident(name) => {
                if name == "TARGET_PTR_BITS" {
                    return Some(i64::from(self.program.data_layout().pointer_bytes) * 8);
                }
                if name == "TARGET_PTR_BYTES" {
                    return Some(i64::from(self.program.data_layout().pointer_bytes));
                }
                self.consts.get(name).map(|(_, v)| *v)
            }
            ExprKind::TypeIntrinsic { name, ty } => match name.as_str() {
                "sizeof" => {
                    let resolved = self.resolve_type(ty, expr.span, false);
                    Some(i64::from(self.program.type_size_u32(&resolved)))
                }
                "enum_count" => {
                    let resolved = self.resolve_type(ty, expr.span, false);
                    match resolved {
                        IrType::Enum { name: ename, .. } => self
                            .enums
                            .get(&ename)
                            .map(|(_, variants)| variants.len() as i64),
                        other => {
                            self.error(
                                format!(
                                    "`enum_count::<E>()` requires an enum type, found `{other:?}`"
                                ),
                                expr.span,
                            );
                            None
                        }
                    }
                }
                "enum_is_dense_zero" => {
                    let resolved = self.resolve_type(ty, expr.span, false);
                    match resolved {
                        IrType::Enum { name: ename, .. } => {
                            Some(i64::from(self.is_enum_dense_zero(&ename)))
                        }
                        other => {
                            self.error(
                                format!(
                                    "`enum_is_dense_zero::<E>()` requires an enum type, found `{other:?}`"
                                ),
                                expr.span,
                            );
                            None
                        }
                    }
                }
                _ => None,
            },
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => self.eval_const_expr(inner, expected_ty).map(|v| -v),
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } => {
                if matches!(expected_ty, IrType::Bool | IrType::U1) {
                    self.eval_const_expr(inner, expected_ty)
                        .map(|v| if v == 0 { 1 } else { 0 })
                } else {
                    self.eval_const_expr(inner, expected_ty).map(|v| !v)
                }
            }
            ExprKind::Binary { op, lhs, rhs, .. } => {
                if matches!(op, BinOp::And | BinOp::Or) {
                    let l = self.eval_const_expr(lhs, &IrType::Bool)? != 0;
                    let r = self.eval_const_expr(rhs, &IrType::Bool)? != 0;
                    return Some(if matches!(op, BinOp::And) {
                        i64::from(l && r)
                    } else {
                        i64::from(l || r)
                    });
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    let bits_sid = match &lhs.kind {
                        ExprKind::StructLit { name, .. } => {
                            let resolved = self.resolve_self_name(name);
                            self.struct_ids
                                .get(resolved)
                                .copied()
                                .filter(|sid| self.bit_structs.contains_key(sid))
                        }
                        ExprKind::Ident(name) => {
                            self.aggregate_consts
                                .get(name)
                                .and_then(|(ty, _)| match ty {
                                    IrType::Struct(sid) if self.bit_structs.contains_key(sid) => {
                                        Some(*sid)
                                    }
                                    _ => None,
                                })
                        }
                        _ => None,
                    };
                    if let Some(sid) = bits_sid {
                        let ty = IrType::Struct(sid);
                        let lb = self.eval_const_bytes(lhs, &ty)?;
                        let rb = self.eval_const_bytes(rhs, &ty)?;
                        let eq = lb == rb;
                        return Some(i64::from(if *op == BinOp::Eq { eq } else { !eq }));
                    }
                }
                let cmp_ty = if matches!(
                    op,
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                ) {
                    IrType::Int(IntType::I32)
                } else {
                    expected_ty.clone()
                };
                let l = self.eval_const_expr(lhs, &cmp_ty)?;
                let r = self.eval_const_expr(rhs, &cmp_ty)?;
                match op {
                    BinOp::Add => l.checked_add(r),
                    BinOp::Sub => l.checked_sub(r),
                    BinOp::Mul => l.checked_mul(r),
                    BinOp::Div => (r != 0).then(|| l / r),
                    BinOp::Rem => (r != 0).then(|| l % r),
                    BinOp::BitAnd => Some(l & r),
                    BinOp::BitOr => Some(l | r),
                    BinOp::BitXor => Some(l ^ r),
                    BinOp::Shl => u32::try_from(r).ok().and_then(|s| l.checked_shl(s)),
                    BinOp::RotL | BinOp::RotR => {
                        let IrType::Int(it) = expected_ty else {
                            return None;
                        };
                        if it.is_signed() {
                            self.error("rotation requires an unsigned integer", expr.span);
                            return None;
                        }
                        Some(rotate_const(l, r, *it, *op == BinOp::RotL))
                    }
                    BinOp::Shr => u32::try_from(r).ok().and_then(|s| l.checked_shr(s)),
                    BinOp::Eq => Some(i64::from(l == r)),
                    BinOp::Ne => Some(i64::from(l != r)),
                    BinOp::Lt => Some(i64::from(l < r)),
                    BinOp::Le => Some(i64::from(l <= r)),
                    BinOp::Gt => Some(i64::from(l > r)),
                    BinOp::Ge => Some(i64::from(l >= r)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn eval_fixed_addr(&mut self, expr: &Expr, what: &str) -> Option<u32> {
        let arch = self
            .program
            .target
            .as_ref()
            .and_then(|t| t.resolved_arch().ok())
            .unwrap_or(TargetArch::Z80);
        let max_addr = super::max_target_addr(arch);
        let addr_ty = IrType::Int(if max_addr > 0xFFFF {
            IntType::U32
        } else {
            IntType::U16
        });
        let Some(v) = self.eval_const_expr(expr, &addr_ty) else {
            self.error(
                format!("expected compile-time constant integer address after `@` for {what}"),
                expr.span,
            );
            return None;
        };
        if let Ok(addr) = u32::try_from(v)
            && addr <= max_addr
        {
            Some(addr)
        } else {
            self.error(
                format!(
                    "fixed {what} address `{v}` out of range for `{}` (0..=0x{max_addr:X})",
                    arch.canonical_name()
                ),
                expr.span,
            );
            None
        }
    }

    pub(in crate::check) fn eval_const_bytes(
        &mut self,
        expr: &Expr,
        expected_ty: &IrType,
    ) -> Option<Vec<u8>> {
        let total_size = self.program.type_size_u32(expected_ty) as usize;
        // A struct / array constant used by name contributes the bytes of its own initializer.
        if matches!(
            expected_ty,
            IrType::Array { .. } | IrType::Struct(_) | IrType::Bcd { .. }
        ) && let ExprKind::Ident(name) = &expr.kind
        {
            let (ty, value) = self.aggregate_consts.get(name)?.clone();
            if ty != *expected_ty || self.aggregate_const_stack.contains(name) {
                return None;
            }
            self.aggregate_const_stack.push(name.clone());
            let bytes = self.eval_const_bytes(&value, &ty);
            self.aggregate_const_stack.pop();
            return bytes;
        }
        match expected_ty {
            IrType::Bcd { digits } => self.bcd_constant(expr, *digits),
            IrType::Int(_)
            | IrType::Enum { .. }
            | IrType::Handle(_)
            | IrType::Fixed { .. }
            | IrType::Bool
            | IrType::U1 => {
                let val = self.eval_const_expr(expr, expected_ty)?;
                let mut out = vec![0u8; total_size];
                let le = val.to_le_bytes();
                for (d, s) in out.iter_mut().zip(le.iter()) {
                    *d = *s;
                }
                Some(out)
            }
            IrType::Array { elem, len } => {
                let elem_sz = self.program.type_size_u32(elem) as usize;
                let mut out = vec![0u8; total_size];
                match &expr.kind {
                    ExprKind::ArrayLit(elems) => {
                        if elems.len() != *len as usize {
                            return None;
                        }
                        for (i, e) in elems.iter().enumerate() {
                            let eb = self.eval_const_bytes(e, elem)?;
                            let off = i * elem_sz;
                            out[off..off + elem_sz].copy_from_slice(&eb[..elem_sz]);
                        }
                        Some(out)
                    }
                    ExprKind::ArrayRepeat { val, len: rlen } => {
                        if *rlen != *len {
                            return None;
                        }
                        let eb = self.eval_const_bytes(val, elem)?;
                        if !eb.iter().all(|&b| b == 0) {
                            for i in 0..(*len as usize) {
                                let off = i * elem_sz;
                                out[off..off + elem_sz].copy_from_slice(&eb[..elem_sz]);
                            }
                        }
                        Some(out)
                    }
                    ExprKind::StrLit(s) if **elem == IrType::Int(IntType::U8) => {
                        let bytes = self.encode_text(s, expr.span)?;
                        (bytes.len() == *len as usize).then_some(bytes)
                    }
                    ExprKind::ByteStrLit(b)
                        if **elem == IrType::Int(IntType::U8) && b.len() == *len as usize =>
                    {
                        Some(b.clone())
                    }
                    _ => None,
                }
            }
            IrType::Struct(sid) => {
                let ExprKind::StructLit { name, fields, rest } = &expr.kind else {
                    return None;
                };
                let resolved = self.resolve_self_name(name);
                if self.struct_ids.get(resolved) != Some(sid) {
                    return None;
                }
                if let Some(bfields) = self.bit_structs.get(sid).cloned() {
                    let mut out = match rest {
                        StructLitRest::None => vec![0u8; total_size],
                        StructLitRest::Default => self.default_bytes_for_type(expected_ty, None)?,
                        StructLitRest::Base(base) => self.eval_const_bytes(base, expected_ty)?,
                    };
                    for (fname, fexpr) in fields {
                        let bf = bfields.iter().find(|f| &f.name == fname)?;
                        let fb = self.eval_const_bytes(fexpr, &bf.ty)?;
                        let mask = ((1u16 << bf.bit_width) - 1) as u8;
                        let clear = !(mask << bf.bit_offset);
                        let val = (fb[0] & mask) << bf.bit_offset;
                        out[bf.byte_offset as usize] = (out[bf.byte_offset as usize] & clear) | val;
                    }
                    return Some(out);
                }
                let sdef = self.program.structs[*sid as usize].clone();
                let mut out = match rest {
                    StructLitRest::None => vec![0u8; total_size],
                    StructLitRest::Default => self.default_bytes_for_type(expected_ty, None)?,
                    StructLitRest::Base(base) => self.eval_const_bytes(base, expected_ty)?,
                };
                for (fname, fexpr) in fields {
                    let fdef = sdef.fields.iter().find(|f| &f.0 == fname)?;
                    let fb = self.eval_const_bytes(fexpr, &fdef.1)?;
                    let off = fdef.2 as usize;
                    let fsz = self.program.type_size_u32(&fdef.1) as usize;
                    if off.saturating_add(fsz) > out.len() || fsz > fb.len() {
                        return None;
                    }
                    out[off..off + fsz].copy_from_slice(&fb[..fsz]);
                }
                Some(out)
            }
            _ => None,
        }
    }

    /// Computes the universal compile-time default byte representation for `ty` (#131):
    /// - integers / fixed-point: `0` (or `range.min` if a declared range excludes `0`)
    /// - `bool`: `false` (`0`)
    /// - `bcd<N>`: all-zero packed bytes (`0`)
    /// - `enum`: first declared variant's discriminant value
    /// - `[T; N]`: element-wise default repeated `N` times
    /// - `struct` / `#[bits]`: declared field default if present, else field type's default
    /// - `Pool` / `Queue`: empty (all-zero) representation
    pub(in crate::check) fn default_bytes_for_type(
        &self,
        ty: &IrType,
        range: Option<IntRange>,
    ) -> Option<Vec<u8>> {
        self.default_bytes_for_type_depth(ty, range, 0)
    }

    fn default_bytes_for_type_depth(
        &self,
        ty: &IrType,
        range: Option<IntRange>,
        depth: usize,
    ) -> Option<Vec<u8>> {
        if depth > 64 {
            return None;
        }
        let total_size = self.program.type_size_u32(ty) as usize;
        match ty {
            IrType::Unit => Some(Vec::new()),
            IrType::Bool | IrType::U1 => Some(vec![0u8]),
            IrType::Int(it) | IrType::Fixed { base: it, .. } => {
                let v = match range {
                    Some(r) if 0 < r.min || 0 > r.max => r.min,
                    _ => 0,
                };
                Some(encode_int_le(v, *it))
            }
            IrType::Bcd { .. } | IrType::Pool { .. } | IrType::Queue { .. } => {
                Some(vec![0u8; total_size])
            }
            IrType::Enum { name, repr } => {
                let first_val = self
                    .program
                    .enums
                    .iter()
                    .find(|e| &e.name == name)
                    .and_then(|e| e.variants.first())
                    .map(|&(_, v)| v)
                    .unwrap_or(0);
                Some(encode_int_le(first_val, *repr))
            }
            IrType::Array { elem, len } => {
                let eb = self.default_bytes_for_type_depth(elem, None, depth + 1)?;
                let mut out = Vec::with_capacity(eb.len() * (*len as usize));
                for _ in 0..*len {
                    out.extend_from_slice(&eb);
                }
                Some(out)
            }
            IrType::Struct(sid) => {
                if let Some(bfields) = self.bit_structs.get(sid) {
                    let mut out = vec![0u8; total_size];
                    for bf in bfields {
                        let fb = if let Some(decl) = self
                            .struct_field_default_bytes
                            .get(&(*sid, bf.name.clone()))
                        {
                            decl.clone()
                        } else {
                            self.default_bytes_for_type_depth(&bf.ty, bf.declared_range, depth + 1)?
                        };
                        let mask = ((1u16 << bf.bit_width) - 1) as u8;
                        let val = (fb.first().copied().unwrap_or(0) & mask) << bf.bit_offset;
                        out[bf.byte_offset as usize] |= val;
                    }
                    return Some(out);
                }
                let sdef = &self.program.structs[*sid as usize];
                let mut out = vec![0u8; total_size];
                for (fname, fty, offset) in &sdef.fields {
                    let fb = if let Some(decl) =
                        self.struct_field_default_bytes.get(&(*sid, fname.clone()))
                    {
                        decl.clone()
                    } else {
                        let frange = self
                            .struct_field_ranges
                            .get(&(*sid, fname.clone()))
                            .copied();
                        self.default_bytes_for_type_depth(fty, frange, depth + 1)?
                    };
                    let off = *offset as usize;
                    let fsz = self.program.type_size_u32(fty) as usize;
                    if off.saturating_add(fsz) > out.len() || fsz > fb.len() {
                        return None;
                    }
                    out[off..off + fsz].copy_from_slice(&fb[..fsz]);
                }
                Some(out)
            }
            IrType::Machine(mid) => {
                let mdef = &self.program.machines[*mid as usize];
                let mut out = vec![0u8; mdef.total_size as usize];
                let tag_off = mdef.tag_offset as usize;
                if tag_off < out.len() {
                    out[tag_off] = mdef.initial_state;
                }
                let shared: Vec<(String, IrType, u16)> = mdef.shared_fields.clone();
                for (fname, fty, offset) in shared {
                    let frange = self
                        .machine_shared_field_ranges
                        .get(&(*mid, fname))
                        .copied();
                    let fb = self.default_bytes_for_type_depth(&fty, frange, depth + 1)?;
                    let off = offset as usize;
                    let fsz = self.program.type_size_u32(&fty) as usize;
                    if off.saturating_add(fsz) > out.len() || fsz > fb.len() {
                        return None;
                    }
                    out[off..off + fsz].copy_from_slice(&fb[..fsz]);
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub(in crate::check) fn parse_fixed_scaled(
        &mut self,
        text: &str,
        base: IntType,
        frac_bits: u8,
        span: Span,
    ) -> Option<i64> {
        let val: f64 = text.parse().ok()?;
        let scaled = (val * ((1u64 << frac_bits) as f64)).round() as i64;
        if scaled < base.min_i64() || scaled > base.max_i64() {
            self.error(
                format!(
                    "fixed-point literal `{text}` out of range for `fixed<{base}, {frac_bits}>`"
                ),
                span,
            );
            return None;
        }
        Some(scaled)
    }

    pub(in crate::check) fn is_enum_dense_zero(&self, ename: &str) -> bool {
        let Some((_, variants)) = self.enums.get(ename) else {
            return false;
        };
        let n = variants.len() as i64;
        if n == 0 {
            return false;
        }
        let mut seen = vec![false; variants.len()];
        for &v in variants.values() {
            if v < 0 || v >= n {
                return false;
            }
            let idx = v as usize;
            if seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        true
    }

    pub(in crate::check) fn type_align(&self, ty: &IrType) -> u16 {
        match ty {
            IrType::Struct(sid) => self.struct_aligns.get(sid).copied().unwrap_or(1),
            IrType::Array { elem, .. } => self.type_align(elem),
            _ => 1,
        }
    }
}

fn encode_int_le(val: i64, it: IntType) -> Vec<u8> {
    match it.byte_size() {
        1 => vec![(val & 0xFF) as u8],
        2 => (val as u16).to_le_bytes().to_vec(),
        4 => (val as u32).to_le_bytes().to_vec(),
        _ => Vec::new(),
    }
}

/// `value` rotated by `count` (taken modulo the width) within the unsigned type `it`.
fn rotate_const(value: i64, count: i64, it: IntType, left: bool) -> i64 {
    let width = i64::from(it.bit_width());
    let count = count.rem_euclid(width);
    let left = if left { count } else { (width - count) % width };
    let mask = (1u64 << width) - 1;
    let value = value as u64 & mask;
    (((value << left) | (value >> (width - left))) & mask) as i64
}
