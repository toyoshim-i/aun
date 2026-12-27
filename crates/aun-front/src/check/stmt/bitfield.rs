use super::*;

impl<'a> FnLowerer<'a> {
    pub(in crate::check) fn extract_receiver_global_id(&self, expr: &Expr) -> Option<u32> {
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

    pub(in crate::check) fn lookup_state_global(&self, name: &str) -> Option<(u32, IrType, bool)> {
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

    pub(in crate::check) fn lower_state_payload(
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

    pub(in crate::check) fn lower_field_base(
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
    pub(in crate::check) fn resolve_field_lvalue(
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
                    self.record_field_ref(base.span, span, &IrType::Struct(sid), field, None);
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
                    self.record_field_ref(base.span, span, &IrType::Machine(mid), field, None);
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
                            found = Some((anc_id, fty, rel_off));
                            break;
                        }
                    }
                    if let Some((anc_id, fty, rel_off)) = found {
                        self.record_field_ref(
                            base.span,
                            span,
                            &IrType::Machine(mid),
                            field,
                            Some(anc_id),
                        );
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
                self.checker
                    .error(format!("field access on non-struct type `{other:?}`"), span);
                None
            }
        }
    }

    pub(in crate::check) fn eval_const_bitfield_val(&self, expr: &Expr, ty: &IrType) -> Option<u8> {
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

    pub(in crate::check) fn pack_bitfield_value(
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

    pub(in crate::check) fn emit_bitfield_read(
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
    pub(in crate::check) fn lower_bitfield_assign(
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

    pub(in crate::check) fn expr_is_volatile_place(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if self.lookup_var(name).is_some() {
                    return false;
                }
                if let Some((gid, _, _)) = self
                    .lookup_state_global(name)
                    .or_else(|| self.checker.global_ids.get(name).cloned())
                {
                    return self.checker.program.globals[gid as usize].volatile;
                }
                false
            }
            ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
                if let ExprKind::Ident(name) = &base.kind
                    && let Some(v) = self.lookup_var(name)
                {
                    return matches!(v.ty, IrType::VolatileRef { .. });
                }
                self.expr_is_volatile_place(base)
            }
            ExprKind::Deref(inner) => {
                if let ExprKind::Ident(name) = &inner.kind
                    && let Some(v) = self.lookup_var(name)
                {
                    return matches!(v.ty, IrType::VolatileRef { .. });
                }
                false
            }
            _ => false,
        }
    }

    /// Lowers `lhs == rhs` / `lhs != rhs` on a `#[bits]` struct into a branch condition.
    ///
    /// Safe Aun maintains a zero-padding validity invariant on `#[bits]` backing bytes,
    /// so equality compares the packed backing bytes directly without runtime masking.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::check) fn lower_bits_eq_cond_from_lhs(
        &mut self,
        laddr: ValueId,
        lvol: bool,
        sid: u32,
        rhs: &Expr,
        is_ne: bool,
        (then_bb, else_bb): (BlockId, BlockId),
        hint: Option<BranchHint>,
        span: Span,
    ) {
        let expected_ty = IrType::Struct(sid);
        let Some((raddr, rty)) = self.lower_expr(rhs, Some(&expected_ty)) else {
            return;
        };
        if rty != expected_ty {
            self.checker.error(
                format!(
                    "strict type mismatch in binary op: `{expected_ty:?}` vs `{rty:?}` (use explicit `as` cast)"
                ),
                span,
            );
            return;
        }
        let rvol = self.expr_is_volatile_place(rhs);
        let num_bytes = self.checker.program.structs[sid as usize].size;
        if num_bytes == 1 {
            let u8_ty = IrType::Int(IntType::U8);
            let site_id = self.checker.program.intern_site(span);
            let lv = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: lv,
                addr: laddr,
                ty: u8_ty.clone(),
                volatile: lvol,
            });
            let rv = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: rv,
                addr: raddr,
                ty: u8_ty.clone(),
                volatile: rvol,
            });
            let cmp = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cmp,
                op: if is_ne { IrBinOp::Ne } else { IrBinOp::Eq },
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: lv,
                rhs: rv,
                site_id,
            });
            if let Some(h) = hint {
                let cur = self.cur_bb;
                self.func_mut().branch_hints.insert(cur, h);
            }
            self.set_term(Terminator::Branch {
                cond: cmp,
                then_bb,
                else_bb,
            });
            return;
        }
        self.emit_bits_bytes_eq_cond(
            (laddr, raddr),
            (lvol, rvol),
            num_bytes,
            is_ne,
            (then_bb, else_bb),
            span,
        );
    }

    pub(in crate::check) fn emit_bits_bytes_eq_cond(
        &mut self,
        (laddr, raddr): (ValueId, ValueId),
        (lvol, rvol): (bool, bool),
        num_bytes: u16,
        is_ne: bool,
        (then_bb, else_bb): (BlockId, BlockId),
        span: Span,
    ) {
        let eq_bb = if is_ne { else_bb } else { then_bb };
        let ne_bb = if is_ne { then_bb } else { else_bb };
        if num_bytes == 0 {
            self.set_term(Terminator::Goto(eq_bb));
            return;
        }
        let u8_ty = IrType::Int(IntType::U8);
        let site_id = self.checker.program.intern_site(span);
        if num_bytes <= 8 {
            for i in 0..num_bytes {
                let la = if i == 0 {
                    laddr
                } else {
                    let a = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: a,
                        base: laddr,
                        byte_offset: i,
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
                        byte_offset: i,
                    });
                    a
                };
                let lv = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: lv,
                    addr: la,
                    ty: u8_ty.clone(),
                    volatile: lvol,
                });
                let rv = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: rv,
                    addr: ra,
                    ty: u8_ty.clone(),
                    volatile: rvol,
                });
                let cmp = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: cmp,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: lv,
                    rhs: rv,
                    site_id,
                });
                let next_eq_bb = if i + 1 < num_bytes {
                    self.new_block()
                } else {
                    eq_bb
                };
                self.set_term(Terminator::Branch {
                    cond: cmp,
                    then_bb: next_eq_bb,
                    else_bb: ne_bb,
                });
                if i + 1 < num_bytes {
                    self.cur_bb = next_eq_bb;
                }
            }
            return;
        }
        let len = u32::from(num_bytes);
        let idx_int = if num_bytes <= 255 {
            IntType::U8
        } else {
            IntType::U16
        };
        let idx_ty = IrType::Int(idx_int);
        let idx_slot = self.alloc_local("__bits_eq_i".into(), idx_ty.clone(), true);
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
            val: i64::from(num_bytes),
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
            elem_size: 1,
            len,
            site_id,
        });
        let ra = self.fresh_val();
        self.emit(IrInst::IndexAddr {
            dst: ra,
            base: raddr,
            index: bi,
            elem_size: 1,
            len,
            site_id,
        });
        let lv = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: lv,
            addr: la,
            ty: u8_ty.clone(),
            volatile: lvol,
        });
        let rv = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: rv,
            addr: ra,
            ty: u8_ty.clone(),
            volatile: rvol,
        });
        let cmp = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: cmp,
            op: IrBinOp::Eq,
            mode: ArithMode::Wrapping,
            ty: u8_ty,
            lhs: lv,
            rhs: rv,
            site_id,
        });
        self.set_term(Terminator::Branch {
            cond: cmp,
            then_bb: latch_bb,
            else_bb: ne_bb,
        });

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

    pub(in crate::check) fn lower_bits_eq_value_from_lhs(
        &mut self,
        laddr: ValueId,
        lvol: bool,
        sid: u32,
        rhs: &Expr,
        is_ne: bool,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let expected_ty = IrType::Struct(sid);
        let (raddr, rty) = self.lower_expr(rhs, Some(&expected_ty))?;
        if rty != expected_ty {
            self.checker.error(
                format!(
                    "strict type mismatch in binary op: `{expected_ty:?}` vs `{rty:?}` (use explicit `as` cast)"
                ),
                span,
            );
            return None;
        }
        let rvol = self.expr_is_volatile_place(rhs);
        let num_bytes = self.checker.program.structs[sid as usize].size;
        if num_bytes == 1 {
            let u8_ty = IrType::Int(IntType::U8);
            let site_id = self.checker.program.intern_site(span);
            let lv = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: lv,
                addr: laddr,
                ty: u8_ty.clone(),
                volatile: lvol,
            });
            let rv = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: rv,
                addr: raddr,
                ty: u8_ty.clone(),
                volatile: rvol,
            });
            let cmp = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: cmp,
                op: if is_ne { IrBinOp::Ne } else { IrBinOp::Eq },
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: lv,
                rhs: rv,
                site_id,
            });
            return Some((cmp, IrType::Bool));
        }

        let res_slot = self.alloc_local("__bits_eq_res".into(), IrType::Bool, true);
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.emit_bits_bytes_eq_cond(
            (laddr, raddr),
            (lvol, rvol),
            num_bytes,
            is_ne,
            (then_bb, else_bb),
            span,
        );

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
}
