use super::*;

impl Checker {
    pub(in crate::check) fn resolve_addr_space(&self, name: &str) -> Option<IrAddrSpace> {
        self.program.target.as_ref().and_then(|t| {
            t.spaces
                .iter()
                .find(|s| s.name == name)
                .map(|s| s.kind)
                .or_else(|| {
                    t.bank_groups
                        .iter()
                        .any(|bg| bg.banks.iter().any(|b| b.name == name))
                        .then_some(IrAddrSpace::Flat)
                })
        })
    }

    pub(in crate::check) fn intern_fn_ptr_sig(&mut self, sig: IrFnPtrSig) -> u32 {
        if let Some(pos) = self.program.fn_ptr_sigs.iter().position(|s| s == &sig) {
            return pos as u32;
        }
        let id = self.program.fn_ptr_sigs.len() as u32;
        self.program.fn_ptr_sigs.push(sig);
        id
    }

    pub(in crate::check) fn build_aun_fn_ptr_sig(
        &mut self,
        param_tys: Vec<IrType>,
        ret_ty: Option<IrType>,
        requires_di: bool,
        requires_banks: Vec<String>,
        span: Span,
    ) -> IrFnPtrSig {
        let arch = self
            .program
            .target
            .as_ref()
            .map(|t| t.arch.as_str())
            .unwrap_or("z80");

        match arch {
            "z80" => {
                let mut resolved_params = Vec::with_capacity(param_tys.len());
                if param_tys.len() > 2 {
                    self.error(
                        format!(
                            "target-independent `fn(...)` pointer on `z80` supports at most 2 register parameters, found {}",
                            param_tys.len()
                        ),
                        span,
                    );
                }
                for (idx, pty) in param_tys.into_iter().enumerate() {
                    let sz = self.program.type_size(&pty);
                    let reg = match (idx, sz) {
                        (0, 1) => "A",
                        (0, 2) => "HL",
                        (1, 1) => "E",
                        (1, 2) => "DE",
                        _ => {
                            if idx < 2 {
                                self.error(
                                    format!(
                                        "`fn(...)` parameter {idx} size {sz}B is not register-passed on `z80`"
                                    ),
                                    span,
                                );
                            }
                            ""
                        }
                    };
                    resolved_params.push((pty, reg.to_string()));
                }
                let resolved_ret = ret_ty.map(|rty| {
                    let sz = self.program.type_size(&rty);
                    let reg = match sz {
                        1 => "A",
                        2 => "HL",
                        4 => "DEHL",
                        _ => {
                            self.error(
                                format!(
                                    "`fn(...)` return type `{rty:?}` ({sz}B) is not register-returned on `z80`"
                                ),
                                span,
                            );
                            ""
                        }
                    };
                    (rty, reg.to_string())
                });
                IrFnPtrSig {
                    params: resolved_params,
                    ret: resolved_ret,
                    clobbers: Some(vec![
                        "AF".to_string(),
                        "BC".to_string(),
                        "DE".to_string(),
                        "HL".to_string(),
                    ]),
                    requires_di,
                    requires_banks,
                    wcet_tstates: None,
                    stack_bytes: None,
                }
            }
            "mcs51" => {
                let mut next_r1 = 7u8;
                let mut next_r2 = 2u8;
                let resolved_params = param_tys
                    .into_iter()
                    .enumerate()
                    .map(|(idx, pty)| {
                        let sz = self.program.type_size(&pty);
                        let reg = match (idx, sz) {
                            (0, 1) => "A".to_string(),
                            (0, 2) => "DPTR".to_string(),
                            (0, 4) => "R2R3R4R5".to_string(),
                            (_, 1) => {
                                let r = format!("R{next_r1}");
                                next_r1 = next_r1.saturating_sub(1);
                                r
                            }
                            (_, 2) => {
                                let r = format!("R{}R{}", next_r2, next_r2 + 1);
                                next_r2 = (next_r2 + 2).min(6);
                                r
                            }
                            _ => "R2R3R4R5".to_string(),
                        };
                        (pty, reg)
                    })
                    .collect();
                let resolved_ret = ret_ty.map(|rty| {
                    let sz = self.program.type_size(&rty);
                    let reg = match sz {
                        1 => "A",
                        2 => "DPTR",
                        4 => "R2R3R4R5",
                        _ => {
                            self.error(
                                format!(
                                    "`fn(...)` return type `{rty:?}` ({sz}B) is not register-returned on `mcs51`"
                                ),
                                span,
                            );
                            ""
                        }
                    };
                    (rty, reg.to_string())
                });
                IrFnPtrSig {
                    params: resolved_params,
                    ret: resolved_ret,
                    clobbers: None,
                    requires_di,
                    requires_banks,
                    wcet_tstates: None,
                    stack_bytes: None,
                }
            }
            _ => {
                let resolved_params = param_tys
                    .into_iter()
                    .map(|pty| (pty, String::new()))
                    .collect();
                let resolved_ret = ret_ty.map(|rty| (rty, String::new()));
                IrFnPtrSig {
                    params: resolved_params,
                    ret: resolved_ret,
                    clobbers: None,
                    requires_di,
                    requires_banks,
                    wcet_tstates: None,
                    stack_bytes: None,
                }
            }
        }
    }

    pub(in crate::check) fn resolve_type(
        &mut self,
        ty: &TypeExpr,
        span: Span,
        allow_ref: bool,
    ) -> IrType {
        self.resolve_type_with_range(ty, span, allow_ref).0
    }

    /// Resolves the leaf integer element [`IntRange`] for 1D or nested array/slice types
    /// (including references to arrays and type aliases, #559).
    pub(in crate::check) fn resolve_array_elem_range(
        &mut self,
        ty: &TypeExpr,
        span: Span,
    ) -> Option<IntRange> {
        fn walk(
            checker: &mut Checker,
            ty: &TypeExpr,
            span: Span,
            saw_seq: bool,
        ) -> Option<IntRange> {
            match ty {
                TypeExpr::Array { elem, .. }
                | TypeExpr::Slice { inner: elem, .. }
                | TypeExpr::ConstSlice(elem) => walk(checker, elem, span, true),
                TypeExpr::Ref { inner, .. } => walk(checker, inner, span, saw_seq),
                TypeExpr::Named(name) => {
                    if let Some(&er) = checker.type_alias_elem_ranges.get(name) {
                        Some(er)
                    } else if saw_seq {
                        checker.type_aliases.get(name).and_then(|(_, r)| *r)
                    } else {
                        None
                    }
                }
                TypeExpr::Ranged { .. } if saw_seq => {
                    checker.resolve_type_with_range(ty, span, false).1
                }
                _ => None,
            }
        }
        walk(self, ty, span, false)
    }

    fn resolve_range_bound(
        &mut self,
        bound: &RangeBound,
        base_ty: &IrType,
        span: Span,
    ) -> Option<i64> {
        match (bound, base_ty) {
            (RangeBound::Int(v), IrType::Int(_)) => Some(*v),
            (RangeBound::Fixed { .. }, IrType::Int(_)) => {
                self.error(
                    "fixed-point range bound is not valid on an integer type",
                    span,
                );
                None
            }
            (RangeBound::Int(_), IrType::Fixed { .. }) => {
                self.error(
                    "fixed-point range bounds must be fixed-point literals (e.g. `0.0..=1.0`) or fixed-point constants",
                    span,
                );
                None
            }
            (RangeBound::Fixed { neg, text }, IrType::Fixed { base, frac_bits }) => {
                let signed_text = if *neg {
                    format!("-{text}")
                } else {
                    text.clone()
                };
                self.parse_fixed_scaled(&signed_text, *base, *frac_bits, span)
            }
            (RangeBound::Const { neg, name }, _) => {
                let Some((cty, cval)) = self.consts.get(name).cloned() else {
                    self.error(format!("undefined constant `{name}` in range bound"), span);
                    return None;
                };
                let ty_ok = match (base_ty, &cty) {
                    (IrType::Int(_), IrType::Int(_)) => true,
                    (IrType::Fixed { .. }, IrType::Fixed { .. }) => cty == *base_ty,
                    _ => false,
                };
                if !ty_ok {
                    self.error(
                        format!(
                            "constant `{name}` of type `{cty:?}` cannot be used as a range bound for `{base_ty:?}`"
                        ),
                        span,
                    );
                    return None;
                }
                if *neg {
                    let Some(nv) = cval.checked_neg() else {
                        self.error(format!("negated range bound `-{name}` overflows"), span);
                        return None;
                    };
                    Some(nv)
                } else {
                    Some(cval)
                }
            }
            _ => None,
        }
    }

    pub(in crate::check) fn resolve_type_with_range(
        &mut self,
        ty: &TypeExpr,
        span: Span,
        allow_ref: bool,
    ) -> (IrType, Option<IntRange>) {
        match ty {
            TypeExpr::Infer => {
                self.error(
                    "`_` type inference is only valid in `as| _`, `as% _`, or `as! _` conversions",
                    span,
                );
                (IrType::Unit, None)
            }
            TypeExpr::Ranged {
                base,
                min,
                max,
                inclusive,
            } => {
                let (base_ty, base_range) = self.resolve_type_with_range(base, span, allow_ref);
                let it = match base_ty {
                    IrType::Int(it) | IrType::Fixed { base: it, .. } => it,
                    _ => {
                        self.error(
                            "range annotation `in a..=b` is only valid on integer or fixed-point types",
                            span,
                        );
                        return (base_ty, None);
                    }
                };
                let Some(min_val) = self.resolve_range_bound(min, &base_ty, span) else {
                    return (base_ty, None);
                };
                let Some(raw_max) = self.resolve_range_bound(max, &base_ty, span) else {
                    return (base_ty, None);
                };
                let max_val = if *inclusive {
                    raw_max
                } else {
                    raw_max.saturating_sub(1)
                };
                if min_val > max_val {
                    self.error(
                        format!(
                            "empty range `{min_val}..={max_val}` (lower bound exceeds upper bound)"
                        ),
                        span,
                    );
                    return (base_ty, None);
                }
                let full = IntRange::full(it);
                let req = IntRange::new(min_val, max_val);
                if !full.contains(req) {
                    self.error(
                        format!(
                            "range `{min_val}..={max_val}` does not fit in `{it}` ({}..={})",
                            full.min, full.max
                        ),
                        span,
                    );
                    return (base_ty, None);
                }
                let eff = match base_range {
                    Some(br) => match br.intersect(req) {
                        Some(inter) => inter,
                        None => {
                            self.error(
                                format!(
                                    "range `{min_val}..={max_val}` does not overlap base range `{}..={}`",
                                    br.min, br.max
                                ),
                                span,
                            );
                            req
                        }
                    },
                    None => req,
                };
                (base_ty, Some(eff))
            }
            TypeExpr::Named(name) => {
                if matches!(name.as_str(), "Cursor" | "CursorMut") {
                    if !allow_ref {
                        self.error(
                            "second-class cursor (`Cursor` / `CursorMut`) cannot be stored in structs, statics, or returned (AD-3)",
                            span,
                        );
                    }
                    return (
                        IrType::Slice {
                            mutable: name == "CursorMut",
                            elem: Box::new(IrType::Int(IntType::U8)),
                        },
                        None,
                    );
                }
                if let Some((alias_ty, alias_range)) = self.type_aliases.get(name).cloned() {
                    if !allow_ref && matches!(alias_ty, IrType::Ref { .. }) {
                        self.error(
                            format!(
                                "reference type alias `{name}` is not allowed in this position"
                            ),
                            span,
                        );
                    }
                    return (alias_ty, alias_range);
                }
                (self.resolve_type_inner(ty, span, allow_ref), None)
            }
            _ => (self.resolve_type_inner(ty, span, allow_ref), None),
        }
    }

    fn resolve_type_inner(&mut self, ty: &TypeExpr, span: Span, allow_ref: bool) -> IrType {
        match ty {
            TypeExpr::Infer | TypeExpr::Ranged { .. } => {
                self.resolve_type_with_range(ty, span, allow_ref).0
            }
            TypeExpr::Bcd { digits } => IrType::Bcd { digits: *digits },
            TypeExpr::Unit => IrType::Unit,
            TypeExpr::Never => IrType::Never,
            TypeExpr::Named(name) => match name.as_str() {
                "bool" => IrType::Bool,
                "u1" => IrType::U1,
                "u8" => IrType::Int(IntType::U8),
                "i8" => IrType::Int(IntType::I8),
                "u16" => IrType::Int(IntType::U16),
                "i16" => IrType::Int(IntType::I16),
                "u32" => IrType::Int(IntType::U32),
                "i32" => IrType::Int(IntType::I32),
                "q8_8" => IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 8,
                },
                "q10_6" => IrType::Fixed {
                    base: IntType::I16,
                    frac_bits: 6,
                },
                "Self" => {
                    if let Some((_, ref ty)) = self.current_self_type {
                        ty.clone()
                    } else if let Some(mid) = self.current_self_machine {
                        IrType::Machine(mid)
                    } else {
                        self.error(
                            "`Self` is only valid inside a `machine` or `impl` block",
                            span,
                        );
                        IrType::Unit
                    }
                }
                other => {
                    if let Some(&id) = self.struct_ids.get(other) {
                        IrType::Struct(id)
                    } else if let Some(&id) = self.machine_ids.get(other) {
                        IrType::Machine(id)
                    } else if let Some(&(repr, _)) = self.enums.get(other) {
                        IrType::Enum {
                            name: other.to_string(),
                            repr,
                        }
                    } else {
                        self.error(format!("unknown type `{other}`"), span);
                        IrType::Unit
                    }
                }
            },
            TypeExpr::Fixed { base, frac_bits } => {
                let base_ty = self.resolve_type(base, span, false);
                match base_ty {
                    IrType::Int(it) => {
                        let max_frac = if it.is_signed() {
                            it.bit_width() - 1
                        } else {
                            it.bit_width()
                        };
                        if *frac_bits == 0 || *frac_bits > max_frac {
                            self.error(
                                format!(
                                    "invalid fractional bits `{frac_bits}` for `{it}` (must be 1..={max_frac})"
                                ),
                                span,
                            );
                        }
                        IrType::Fixed {
                            base: it,
                            frac_bits: *frac_bits,
                        }
                    }
                    _ => {
                        self.error("`fixed<Base, Frac>` requires an integer Base type", span);
                        IrType::Unit
                    }
                }
            }
            TypeExpr::Ref { mutable, inner } => {
                if !allow_ref {
                    self.error(
                        "second-class references (`&T` / `&mut T`) cannot be stored in structs, statics, or returned from functions (AD-3)",
                        span,
                    );
                }
                let inner_ty = self.resolve_type(inner, span, false);
                IrType::Ref {
                    mutable: *mutable,
                    inner: Box::new(inner_ty),
                }
            }
            TypeExpr::VolatileRef { mutable, inner } => {
                let inner_ty = self.resolve_type(inner, span, false);
                if !matches!(
                    inner_ty,
                    IrType::Bool
                        | IrType::U1
                        | IrType::Int(_)
                        | IrType::Enum { .. }
                        | IrType::Fixed { .. }
                        | IrType::Handle(_)
                ) {
                    self.error(
                        format!(
                            "`&volatile` target must be a scalar type (bool, int, enum, fixed, or Handle), found `{inner_ty:?}`"
                        ),
                        span,
                    );
                }
                IrType::VolatileRef {
                    mutable: *mutable,
                    inner: Box::new(inner_ty),
                }
            }
            TypeExpr::FnPtr {
                is_extern_asm,
                params,
                ret,
                requires_di,
                requires_banks,
                clobbers,
            } => {
                if *is_extern_asm {
                    let resolved_params: Vec<(IrType, String)> = params
                        .iter()
                        .map(|(pty, reg)| (self.resolve_type(pty, span, true), reg.clone()))
                        .collect();
                    let resolved_ret = ret
                        .as_ref()
                        .map(|(rty, reg)| (self.resolve_type(rty, span, false), reg.clone()));
                    let sig = IrFnPtrSig {
                        params: resolved_params,
                        ret: resolved_ret,
                        clobbers: clobbers.clone(),
                        requires_di: *requires_di,
                        requires_banks: requires_banks.clone(),
                        wcet_tstates: None,
                        stack_bytes: None,
                    };
                    IrType::FnPtr(self.intern_fn_ptr_sig(sig))
                } else {
                    let param_tys: Vec<IrType> = params
                        .iter()
                        .map(|(pty, _)| self.resolve_type(pty, span, true))
                        .collect();
                    let ret_ty = ret.as_ref().and_then(|(rty, _)| {
                        let resolved = self.resolve_type(rty, span, false);
                        (resolved != IrType::Unit).then_some(resolved)
                    });
                    let sig = self.build_aun_fn_ptr_sig(
                        param_tys,
                        ret_ty,
                        *requires_di,
                        requires_banks.clone(),
                        span,
                    );
                    IrType::FnPtr(self.intern_fn_ptr_sig(sig))
                }
            }
            TypeExpr::ConstSlice(inner) => {
                let inner_ty = self.resolve_type(inner, span, false);
                IrType::ConstSlice(Box::new(inner_ty))
            }
            TypeExpr::Slice { mutable, inner } => {
                if !allow_ref {
                    self.error(
                        "second-class slices (`&[T]` / `&mut [T]`) cannot be stored in structs, statics, or returned (AD-3)",
                        span,
                    );
                }
                let inner_ty = self.resolve_type(inner, span, false);
                IrType::Slice {
                    mutable: *mutable,
                    elem: Box::new(inner_ty),
                }
            }
            TypeExpr::Array { elem, len } => {
                let elem_ty = self.resolve_type(elem, span, false);
                let elem_sz = u64::from(self.program.type_size_u32(&elem_ty));
                let total_bytes = elem_sz.saturating_mul(u64::from(*len));
                let ptr_bytes = self.program.data_layout().pointer_bytes;
                if ptr_bytes <= 2 && total_bytes > u64::from(u16::MAX) {
                    self.error(
                        format!(
                            "array size {total_bytes} bytes exceeds 65535-byte limit on 16-bit target"
                        ),
                        span,
                    );
                } else if total_bytes > u64::from(u32::MAX) {
                    self.error(
                        format!("array size {total_bytes} bytes exceeds 4 GiB limit"),
                        span,
                    );
                }
                IrType::Array {
                    elem: Box::new(elem_ty),
                    len: *len,
                }
            }
            TypeExpr::ArrayConst { .. } => {
                self.error(
                    "unresolved const-expression array length reached type checker",
                    span,
                );
                IrType::Unit
            }
            TypeExpr::Generic { name, .. } => {
                self.error(
                    format!("unresolved generic type `{name}<...>` reached type checker"),
                    span,
                );
                IrType::Unit
            }
            TypeExpr::Pool { elem, capacity } => {
                // 2-byte handles for `N >= 256` are not implemented (see the language reference).
                if *capacity == 0 || *capacity > 255 {
                    self.error(
                        format!(
                            "`Pool<T, {capacity}>` capacity must be in 1..=255 for 1-byte Handle<T>"
                        ),
                        span,
                    );
                }
                let elem_ty = self.resolve_type(elem, span, false);
                if let IrType::Machine(mid) = elem_ty
                    && self.program.machines[mid as usize].smc
                {
                    self.error(
                        format!(
                            "`#[dispatch(patchable)]` machine `{}` cannot be stored in `Pool` (patchable dispatch requires a singleton instance)",
                            self.program.machines[mid as usize].name
                        ),
                        span,
                    );
                }
                IrType::Pool {
                    elem: Box::new(elem_ty),
                    capacity: *capacity,
                }
            }
            TypeExpr::Queue { elem, capacity } => {
                if !capacity.is_power_of_two() || !(2..=128).contains(capacity) {
                    self.error(
                        format!(
                            "`Queue<T, {capacity}>` capacity must be a power of two in 2..=128"
                        ),
                        span,
                    );
                }
                let elem_ty = self.resolve_type(elem, span, false);
                if let IrType::Machine(mid) = elem_ty
                    && self.program.machines[mid as usize].smc
                {
                    self.error(
                        format!(
                            "`#[dispatch(patchable)]` machine `{}` cannot be stored in `Queue` (patchable dispatch requires a singleton instance)",
                            self.program.machines[mid as usize].name
                        ),
                        span,
                    );
                }
                IrType::Queue {
                    elem: Box::new(elem_ty),
                    capacity: *capacity,
                }
            }
            TypeExpr::Handle(elem) => {
                let elem_ty = self.resolve_type(elem, span, false);
                IrType::Handle(Box::new(elem_ty))
            }
        }
    }
}
