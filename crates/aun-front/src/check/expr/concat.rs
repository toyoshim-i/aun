//! `u1`, bit concatenation `{high, .., low}` and the rotate operators `<|<` / `>|>`.
//!
//! A concatenation whose elements total 8, 16 or 32 bits is an ordinary unsigned integer. One
//! that totals 9, 17 or 33 bits has a `u1` at one end and never exists as a single value: it is
//! carried as a [`Wide`] pair and lives only inside one concatenation assignment.

use super::*;
use crate::check::stmt::helpers::expr_has_fn_call;

/// How the elements of a concatenation divide into an integer and an optional extra bit.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// 8, 16 or 32 bits in total.
    Plain(IntType),
    /// One extra `u1` above (`bit_on_top`) or below an 8-, 16- or 32-bit body.
    WithBit { body: IntType, bit_on_top: bool },
}

impl Shape {
    fn bits(self) -> i64 {
        match self {
            Shape::Plain(it) => i64::from(it.bit_width()),
            Shape::WithBit { body, .. } => i64::from(body.bit_width()) + 1,
        }
    }
}

/// Value of a [`Shape::WithBit`] concatenation: the integer body and the extra bit (`Bool`).
#[derive(Clone, Copy)]
struct Wide {
    body: ValueId,
    bit: ValueId,
}

#[derive(Clone, Copy)]
enum WideOp {
    Shl,
    Shr,
    RotL,
}

fn unsigned_of_bits(bits: i64) -> Option<IntType> {
    match bits {
        8 => Some(IntType::U8),
        16 => Some(IntType::U16),
        32 => Some(IntType::U32),
        _ => None,
    }
}

fn elem_bits(ty: &IrType) -> Option<i64> {
    match ty {
        IrType::U1 => Some(1),
        IrType::Int(it) if !it.is_signed() => Some(i64::from(it.bit_width())),
        _ => None,
    }
}

/// `true` when two assignment targets are certainly the same place.
fn same_place(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::Ident(x), ExprKind::Ident(y)) => x == y,
        (ExprKind::Path(x), ExprKind::Path(y)) => x == y,
        (ExprKind::Field { base: x, field: f }, ExprKind::Field { base: y, field: g }) => {
            f == g && same_place(x, y)
        }
        (ExprKind::Index { base: x, index: i }, ExprKind::Index { base: y, index: j }) => {
            same_place(x, y)
                && match (&i.kind, &j.kind) {
                    (ExprKind::IntLit { value: m, .. }, ExprKind::IntLit { value: n, .. }) => {
                        m == n
                    }
                    _ => same_place(i, j),
                }
        }
        (ExprKind::Deref(x), ExprKind::Deref(y)) => same_place(x, y),
        _ => false,
    }
}

/// `true` when an index expression inside the place `target` reads `name`.
fn index_reads(target: &Expr, name: &str) -> bool {
    match &target.kind {
        ExprKind::Index { base, index } => {
            crate::check::borrow::expr_mentions_ident(index, name) || index_reads(base, name)
        }
        ExprKind::Field { base, .. } | ExprKind::Deref(base) => index_reads(base, name),
        _ => false,
    }
}

impl<'a> FnLowerer<'a> {
    fn const_int(&mut self, it: IntType, val: i64) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(it),
            val,
        });
        dst
    }

    fn const_bit(&mut self, val: bool) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::ConstBool { dst, val });
        dst
    }

    fn wrapping(&mut self, op: IrBinOp, it: IntType, lhs: ValueId, rhs: ValueId) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst,
            op,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(it),
            lhs,
            rhs,
            site_id: 0,
        });
        dst
    }

    fn cast_val(&mut self, val: ValueId, from_ty: IrType, to_ty: IrType) -> ValueId {
        if from_ty == to_ty {
            return val;
        }
        let dst = self.fresh_val();
        self.emit(IrInst::Cast {
            dst,
            val,
            from_ty,
            to_ty,
        });
        dst
    }

    /// `val` shifted by a known amount, or `None` when every bit is shifted out.
    fn shift_const(&mut self, op: IrBinOp, it: IntType, val: ValueId, n: i64) -> Option<ValueId> {
        if n >= i64::from(it.bit_width()) {
            return None;
        }
        if n == 0 {
            return Some(val);
        }
        let amount = self.const_int(it, n);
        Some(self.wrapping(op, it, val, amount))
    }

    fn or_all(&mut self, it: IntType, parts: impl IntoIterator<Item = Option<ValueId>>) -> ValueId {
        let mut acc = None;
        for part in parts.into_iter().flatten() {
            acc = Some(match acc {
                Some(a) => self.wrapping(IrBinOp::BitOr, it, a, part),
                None => part,
            });
        }
        acc.unwrap_or_else(|| self.const_int(it, 0))
    }

    /// Bit `n` of `val` as a `Bool`.
    fn test_bit(&mut self, it: IntType, val: ValueId, n: i64) -> ValueId {
        let mask = self.const_int(it, 1 << n);
        let masked = self.wrapping(IrBinOp::BitAnd, it, val, mask);
        let zero = self.const_int(it, 0);
        self.wrapping(IrBinOp::Ne, it, masked, zero)
    }

    fn add_carry(
        &mut self,
        it: IntType,
        (lhs, rhs, carry): (ValueId, ValueId, ValueId),
        subtract: bool,
    ) -> Wide {
        let [body, bit] = [CarryPart::Sum, CarryPart::Carry].map(|part| {
            let dst = self.fresh_val();
            self.emit(IrInst::AddCarry {
                dst,
                part,
                ty: it,
                lhs,
                rhs,
                carry,
                subtract,
            });
            dst
        });
        Wide { body, bit }
    }

    /// Known value of an integer, from a literal, constant or proven single-value range.
    fn known_int(&self, val: ValueId) -> Option<i64> {
        self.val_ranges
            .get(&val)
            .filter(|r| r.min == r.max)
            .map(|r| r.min)
    }

    /// Rotates the unsigned `val` by `count` modulo its width.
    pub(super) fn emit_rotate(
        &mut self,
        val: ValueId,
        count: ValueId,
        it: IntType,
        left: bool,
    ) -> ValueId {
        let width = i64::from(it.bit_width());
        let (fwd, back) = if left {
            (IrBinOp::Shl, IrBinOp::Shr)
        } else {
            (IrBinOp::Shr, IrBinOp::Shl)
        };
        if let Some(n) = self.known_int(count) {
            let n = n.rem_euclid(width);
            if n == 0 {
                return val;
            }
            let a = self.shift_const(fwd, it, val, n);
            let b = self.shift_const(back, it, val, width - n);
            return self.or_all(it, [a, b]);
        }
        // Masking both amounts keeps them below the width, including for a count of zero.
        let mask = self.const_int(it, width - 1);
        let zero = self.const_int(it, 0);
        let n = self.wrapping(IrBinOp::BitAnd, it, count, mask);
        let neg = self.wrapping(IrBinOp::Sub, it, zero, count);
        let m = self.wrapping(IrBinOp::BitAnd, it, neg, mask);
        let a = self.wrapping(fwd, it, val, n);
        let b = self.wrapping(back, it, val, m);
        self.wrapping(IrBinOp::BitOr, it, a, b)
    }

    pub(super) fn lower_u1_cast(
        &mut self,
        val: ValueId,
        from_ty: IrType,
        to_ty: IrType,
        to_range: Option<IntRange>,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let out = match (&from_ty, &to_ty) {
            (IrType::U1 | IrType::Bool, IrType::U1 | IrType::Bool) => val,
            (IrType::U1, IrType::Int(_)) => {
                let out = self.cast_val(val, IrType::Bool, to_ty.clone());
                self.val_ranges.insert(out, IntRange::new(0, 1));
                self.check_range_assign(out, &to_ty, to_range, span);
                out
            }
            (IrType::Int(it), IrType::U1) => self.test_bit(*it, val, 0),
            _ => {
                self.checker.error(
                    format!("cannot cast between `{from_ty:?}` and `{to_ty:?}`"),
                    span,
                );
                return None;
            }
        };
        Some((out, to_ty))
    }

    pub(super) fn lower_u1_binary(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        op: BinOp,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let (ir_op, res_ty) = match op {
            BinOp::Eq => (IrBinOp::Eq, IrType::Bool),
            BinOp::Ne => (IrBinOp::Ne, IrType::Bool),
            BinOp::BitAnd => (IrBinOp::BitAnd, IrType::U1),
            BinOp::BitOr => (IrBinOp::BitOr, IrType::U1),
            BinOp::BitXor => (IrBinOp::BitXor, IrType::U1),
            _ => {
                self.checker.error(
                    "`u1` supports only `==`, `!=`, `&`, `|`, `^` and `!`; to add or shift it, assign to a concatenation such as `{c, a} = a + b + c;`",
                    span,
                );
                return None;
            }
        };
        let dst = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst,
            op: ir_op,
            mode: ArithMode::Wrapping,
            ty: IrType::Bool,
            lhs,
            rhs,
            site_id: 0,
        });
        Some((dst, res_ty))
    }

    /// Emits the operation of a scalar compound assignment `place op= rhs`.
    pub(in crate::check) fn emit_compound_op(
        &mut self,
        op: AssignOp,
        cur: ValueId,
        rhs: ValueId,
        ty: &IrType,
        span: Span,
    ) -> Option<ValueId> {
        let bin = compound_bin_op(op);
        if *ty == IrType::U1 || matches!(bin, BinOp::RotL | BinOp::RotR) {
            let operands = ((cur, ty.clone()), (rhs, ty.clone()));
            return self
                .finish_binary_expr(operands.0, operands.1, bin, ArithMode::Checked, span)
                .map(|(val, _)| val);
        }
        let ir_op = match op {
            AssignOp::AddAssign => IrBinOp::Add,
            AssignOp::SubAssign => IrBinOp::Sub,
            AssignOp::MulAssign => IrBinOp::Mul,
            AssignOp::DivAssign => IrBinOp::Div,
            AssignOp::BitAndAssign => IrBinOp::BitAnd,
            AssignOp::BitOrAssign => IrBinOp::BitOr,
            AssignOp::BitXorAssign => IrBinOp::BitXor,
            AssignOp::ShlAssign => IrBinOp::Shl,
            AssignOp::ShrAssign => IrBinOp::Shr,
            AssignOp::Assign | AssignOp::RotLAssign | AssignOp::RotRAssign => unreachable!(),
        };
        let dst = self.fresh_val();
        let site_id = self.checker.program.intern_site(span);
        self.emit(IrInst::BinOp {
            dst,
            op: ir_op,
            mode: ArithMode::Checked,
            ty: ty.clone(),
            lhs: cur,
            rhs,
            site_id,
        });
        Some(dst)
    }

    fn concat_shape(&mut self, tys: &[IrType], span: Span) -> Option<Shape> {
        let mut total = 0;
        for ty in tys {
            let Some(bits) = elem_bits(ty) else {
                self.checker.error(
                    format!(
                        "concatenation elements must be `u1`, `u8`, `u16` or `u32`, found `{}` (use an explicit `as` cast)",
                        super::control::fmt_ir_type(ty)
                    ),
                    span,
                );
                return None;
            };
            total += bits;
        }
        if tys.len() < 2 {
            self.checker
                .error("a concatenation needs at least two elements", span);
            return None;
        }
        if let Some(it) = unsigned_of_bits(total) {
            return Some(Shape::Plain(it));
        }
        if let Some(body) = unsigned_of_bits(total - 1) {
            if tys.first() == Some(&IrType::U1) {
                return Some(Shape::WithBit {
                    body,
                    bit_on_top: true,
                });
            }
            if tys.last() == Some(&IrType::U1) {
                return Some(Shape::WithBit {
                    body,
                    bit_on_top: false,
                });
            }
            self.checker.error(
                format!("the extra `u1` of a {total}-bit concatenation must be its first or last element"),
                span,
            );
            return None;
        }
        self.checker.error(
            format!(
                "a concatenation must total 8, 16 or 32 bits, or 9, 17 or 33 with one extra `u1`; this one has {total}"
            ),
            span,
        );
        None
    }

    fn lower_concat_elems(&mut self, elems: &[Expr], span: Span) -> Option<(Shape, Wide)> {
        let mut vals = Vec::with_capacity(elems.len());
        let mut tys = Vec::with_capacity(elems.len());
        for elem in elems {
            if matches!(elem.kind, ExprKind::IntLit { suffix: None, .. }) {
                self.checker.error(
                    "a literal in a concatenation needs a type suffix, such as `0u1` or `0u8`",
                    elem.span,
                );
                return None;
            }
            let (val, ty) = self.lower_expr(elem, None)?;
            vals.push(val);
            tys.push(ty);
        }
        let shape = self.concat_shape(&tys, span)?;
        let (it, bit, range) = match shape {
            Shape::Plain(it) => (it, None, 0..elems.len()),
            Shape::WithBit {
                body,
                bit_on_top: true,
            } => (body, Some(vals[0]), 1..elems.len()),
            Shape::WithBit { body, .. } => (body, vals.last().copied(), 0..elems.len() - 1),
        };
        let mut offset = i64::from(it.bit_width());
        let mut parts = Vec::new();
        for i in range {
            offset -= elem_bits(&tys[i])?;
            let from = match &tys[i] {
                IrType::U1 => IrType::Bool,
                ty => ty.clone(),
            };
            let wide = self.cast_val(vals[i], from, IrType::Int(it));
            parts.push(self.shift_const(IrBinOp::Shl, it, wide, offset));
        }
        let body = self.or_all(it, parts);
        // A plain concatenation has no extra bit; its `bit` is never read.
        Some((
            shape,
            Wide {
                body,
                bit: bit.unwrap_or(body),
            },
        ))
    }

    /// A concatenation used as an ordinary value.
    pub(super) fn lower_concat_expr(
        &mut self,
        elems: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let (shape, val) = self.lower_concat_elems(elems, span)?;
        match shape {
            Shape::Plain(it) => Some((val.body, IrType::Int(it))),
            Shape::WithBit { .. } => {
                self.checker.error(
                    format!(
                        "a {}-bit concatenation can only be assigned to, shifted into or rotated into another {0}-bit concatenation",
                        shape.bits()
                    ),
                    span,
                );
                None
            }
        }
    }

    pub(in crate::check) fn lower_concat_assign(
        &mut self,
        targets: &[Expr],
        op: AssignOp,
        value: &Expr,
        target_span: Span,
        span: Span,
    ) {
        let mut tys = Vec::with_capacity(targets.len());
        for target in targets {
            let Some(ty) = self.peek_expr_ty(target) else {
                self.checker.error(
                    "a concatenation can only be assigned to variables, fields and array elements",
                    target.span,
                );
                return;
            };
            tys.push(ty);
        }
        for (i, target) in targets.iter().enumerate() {
            if targets[..i].iter().any(|t| same_place(t, target)) {
                self.checker.error(
                    "the same place appears twice in a concatenation assignment",
                    target.span,
                );
                return;
            }
            // Elements are written in order, so an earlier one must not move a later one.
            if targets[..i]
                .iter()
                .any(|t| matches!(&t.kind, ExprKind::Ident(n) if index_reads(target, n)))
            {
                self.checker.error(
                    "this element's index is assigned by the same concatenation; copy the index to another variable first",
                    target.span,
                );
                return;
            }
            if op != AssignOp::Assign && expr_has_fn_call(target) {
                self.checker.error(
                    "a compound concatenation assignment cannot call functions in its target; assign the index to a variable first",
                    target.span,
                );
                return;
            }
        }
        let Some(shape) = self.concat_shape(&tys, target_span) else {
            return;
        };
        let result = if op == AssignOp::Assign {
            self.lower_wide_value(value, shape, span)
        } else {
            self.lower_concat_compound(targets, compound_bin_op(op), value, target_span, span)
        };
        let Some(result) = result else {
            return;
        };
        self.store_concat(targets, &tys, shape, result, span);
    }

    fn lower_concat_compound(
        &mut self,
        targets: &[Expr],
        op: BinOp,
        value: &Expr,
        target_span: Span,
        span: Span,
    ) -> Option<Wide> {
        let (shape, cur) = self.lower_concat_elems(targets, target_span)?;
        match shape {
            Shape::Plain(it) => {
                let ty = IrType::Int(it);
                let rhs = self.lower_expr(value, Some(&ty))?;
                let (body, _) =
                    self.finish_binary_expr((cur.body, ty), rhs, op, ArithMode::Checked, span)?;
                Some(Wide { body, bit: body })
            }
            Shape::WithBit { .. } => self.lower_wide_shift(cur, shape, op, value, span),
        }
    }

    /// Lowers the right-hand side of an assignment to a concatenation of the given shape.
    fn lower_wide_value(&mut self, value: &Expr, shape: Shape, span: Span) -> Option<Wide> {
        let Shape::WithBit {
            body: it,
            bit_on_top,
        } = shape
        else {
            let Shape::Plain(it) = shape else {
                unreachable!()
            };
            let ty = IrType::Int(it);
            let (body, found) = self.lower_expr(value, Some(&ty))?;
            if found != ty {
                self.checker.error(
                    format!("type mismatch in assignment: expected `{ty:?}`, found `{found:?}`"),
                    span,
                );
                return None;
            }
            return Some(Wide { body, bit: body });
        };
        match &value.kind {
            ExprKind::Concat(elems) => {
                let (found, val) = self.lower_concat_elems(elems, value.span)?;
                let Shape::WithBit {
                    bit_on_top: found_top,
                    ..
                } = found
                else {
                    self.wide_mismatch(shape, found.bits(), value.span);
                    return None;
                };
                if found.bits() != shape.bits() {
                    self.wide_mismatch(shape, found.bits(), value.span);
                    return None;
                }
                Some(match (found_top, bit_on_top) {
                    (true, false) => {
                        let bit = self.test_bit(it, val.body, 0);
                        let high = self.bit_at(it, val.bit, i64::from(it.bit_width()) - 1);
                        let low = self.shift_const(IrBinOp::Shr, it, val.body, 1);
                        let body = self.or_all(it, [Some(high), low]);
                        Wide { body, bit }
                    }
                    (false, true) => self.add_carry(it, (val.body, val.body, val.bit), false),
                    _ => val,
                })
            }
            ExprKind::Binary { op, lhs, rhs, .. }
                if matches!(op, BinOp::Shl | BinOp::Shr | BinOp::RotL | BinOp::RotR)
                    && matches!(lhs.kind, ExprKind::Concat(_) | ExprKind::Binary { .. }) =>
            {
                let val = self.lower_wide_value(lhs, shape, span)?;
                self.lower_wide_shift(val, shape, *op, rhs, value.span)
            }
            ExprKind::Binary {
                op: BinOp::Add | BinOp::Sub,
                ..
            } => {
                if !bit_on_top {
                    self.checker.error(
                        "the `u1` that receives a carry must be the first element, as in `{c, a} = a + b;`",
                        span,
                    );
                    return None;
                }
                self.lower_carry_sum(value, it)
            }
            _ => {
                let (_, found) = self.lower_expr(value, None)?;
                let bits = elem_bits(&found).unwrap_or(0);
                self.wide_mismatch(shape, bits, value.span);
                None
            }
        }
    }

    fn wide_mismatch(&mut self, shape: Shape, found_bits: i64, span: Span) {
        let want = shape.bits();
        let found = if found_bits > 0 {
            format!("a {found_bits}-bit value")
        } else {
            "another type".to_string()
        };
        self.checker.error(
            format!(
                "a {want}-bit concatenation needs a sum, a difference or another {want}-bit concatenation, found {found}"
            ),
            span,
        );
    }

    /// `x + y`, `x + c`, `x + y + c` and the same with `-`, keeping the carry or borrow.
    fn lower_carry_sum(&mut self, value: &Expr, it: IntType) -> Option<Wide> {
        const FORMS: &str = "a carry sum has the form `x + y`, `x + c` or `x + y + c` (or the same with `-`), with one `u1` at most, at the end";
        let mut operands = Vec::new();
        let mut op = None;
        let mut cur = value;
        while let ExprKind::Binary {
            op: cur_op @ (BinOp::Add | BinOp::Sub),
            mode,
            lhs,
            rhs,
        } = &cur.kind
        {
            if *mode != ArithMode::Checked {
                self.checker.error(
                    "use plain `+` or `-` here: the `u1` receives the carry, so the sum never overflows",
                    cur.span,
                );
                return None;
            }
            if op.is_some_and(|o| o != *cur_op) || operands.len() == 2 {
                self.checker.error(FORMS, value.span);
                return None;
            }
            op = Some(*cur_op);
            operands.push(rhs.as_ref());
            cur = lhs;
        }
        operands.push(cur);
        operands.reverse();
        let ty = IrType::Int(it);
        let mut vals = Vec::with_capacity(3);
        for operand in &operands {
            let (val, found) = self.lower_expr(operand, Some(&ty))?;
            if found != ty && found != IrType::U1 {
                self.checker.error(
                    format!(
                        "operands of this sum must be `{it}` like the elements below the `u1`, found `{}`",
                        super::control::fmt_ir_type(&found)
                    ),
                    operand.span,
                );
                return None;
            }
            vals.push((val, found == IrType::U1));
        }
        let (rhs, carry) = match vals[1..] {
            [(y, false)] => (y, self.const_bit(false)),
            [(c, true)] => (self.const_int(it, 0), c),
            [(y, false), (c, true)] => (y, c),
            _ => {
                self.checker.error(FORMS, value.span);
                return None;
            }
        };
        if vals[0].1 {
            self.checker.error(FORMS, value.span);
            return None;
        }
        Some(self.add_carry(it, (vals[0].0, rhs, carry), op == Some(BinOp::Sub)))
    }

    /// `bit` placed at position `n` of an otherwise zero integer.
    fn bit_at(&mut self, it: IntType, bit: ValueId, n: i64) -> ValueId {
        let wide = self.cast_val(bit, IrType::Bool, IrType::Int(it));
        self.shift_const(IrBinOp::Shl, it, wide, n).unwrap_or(wide)
    }

    fn lower_wide_shift(
        &mut self,
        val: Wide,
        shape: Shape,
        op: BinOp,
        count: &Expr,
        span: Span,
    ) -> Option<Wide> {
        let Shape::WithBit {
            body: it,
            bit_on_top,
        } = shape
        else {
            unreachable!()
        };
        let total = shape.bits();
        if !matches!(op, BinOp::Shl | BinOp::Shr | BinOp::RotL | BinOp::RotR) {
            self.checker.error(
                format!("a {total}-bit concatenation supports only shifts and rotations"),
                span,
            );
            return None;
        }
        let u8_ty = IrType::Int(IntType::U8);
        let (count_val, count_ty) = self.lower_expr(count, Some(&u8_ty))?;
        if count_ty != u8_ty {
            self.checker.error(
                format!("the shift count of a {total}-bit concatenation must be `u8`"),
                count.span,
            );
            return None;
        }
        let rotate = matches!(op, BinOp::RotL | BinOp::RotR);
        if let Some(n) = self.known_int(count_val) {
            let n = if rotate { n % total } else { n };
            if n >= total {
                self.checker.error(
                    format!("shift count {n} is not below the {total} bits of the concatenation"),
                    count.span,
                );
                return None;
            }
            if n == 0 {
                return Some(val);
            }
            let (op, n) = match op {
                BinOp::Shl => (WideOp::Shl, n),
                BinOp::Shr => (WideOp::Shr, n),
                BinOp::RotL => (WideOp::RotL, n),
                _ => (WideOp::RotL, total - n),
            };
            return Some(self.wide_shift_const(val, it, bit_on_top, op, n));
        }
        // A zero count leaves the value alone; the shift amounts below need `1..total`.
        let total_val = self.const_int(IntType::U8, total);
        let n = if rotate {
            self.wrapping(IrBinOp::Rem, IntType::U8, count_val, total_val)
        } else {
            let site_id = self.checker.program.intern_site(span);
            let cond = self.wrapping(IrBinOp::Lt, IntType::U8, count_val, total_val);
            let site = self.const_int(IntType::U16, i64::from(site_id));
            self.emit(IrInst::Check {
                cond,
                site,
                code: PanicCode::Overflow,
                kind: Some(CheckKind::Overflow),
            });
            count_val
        };
        let body_ty = IrType::Int(it);
        let body_slot = self.alloc_local_slot("__concat_body".into(), body_ty.clone(), true);
        let bit_slot = self.alloc_local_slot("__concat_bit".into(), IrType::Bool, true);
        self.store_slot(body_slot, val.body, body_ty.clone());
        self.store_slot(bit_slot, val.bit, IrType::Bool);
        let zero = self.const_int(IntType::U8, 0);
        let cond = self.wrapping(IrBinOp::Ne, IntType::U8, n, zero);
        let shift_bb = self.new_block();
        let join_bb = self.new_block();
        self.set_term(Terminator::Branch {
            cond,
            then_bb: shift_bb,
            else_bb: join_bb,
        });
        self.cur_bb = shift_bb;
        let (op, n) = match op {
            BinOp::Shl => (WideOp::Shl, n),
            BinOp::Shr => (WideOp::Shr, n),
            BinOp::RotL => (WideOp::RotL, n),
            _ => (
                WideOp::RotL,
                self.wrapping(IrBinOp::Sub, IntType::U8, total_val, n),
            ),
        };
        let out = self.wide_shift_var(val, it, bit_on_top, op, n);
        self.store_slot(body_slot, out.body, body_ty.clone());
        self.store_slot(bit_slot, out.bit, IrType::Bool);
        self.set_term(Terminator::Goto(join_bb));
        self.cur_bb = join_bb;
        Some(Wide {
            body: self.load_slot(body_slot, body_ty),
            bit: self.load_slot(bit_slot, IrType::Bool),
        })
    }

    fn store_slot(&mut self, slot: SlotId, val: ValueId, ty: IrType) {
        self.emit(IrInst::StoreLocal { slot, val, ty });
    }

    fn load_slot(&mut self, slot: SlotId, ty: IrType) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::LoadLocal { dst, slot, ty });
        dst
    }

    /// Shifts or rotates by `n` in `1..=width`. A rotation treats the body and the bit as one
    /// ring, so it does not depend on which end the bit is at.
    fn wide_shift_const(
        &mut self,
        val: Wide,
        it: IntType,
        bit_on_top: bool,
        op: WideOp,
        n: i64,
    ) -> Wide {
        use IrBinOp::{Shl, Shr};
        let width = i64::from(it.bit_width());
        if n == 1 && !matches!(op, WideOp::Shr) {
            // Doubling with a carry is a one-bit left shift.
            let carry_in = match op {
                WideOp::Shl if bit_on_top => self.const_bit(false),
                _ => val.bit,
            };
            let out = self.add_carry(it, (val.body, val.body, carry_in), false);
            return match op {
                WideOp::Shl if !bit_on_top => Wide {
                    body: out.body,
                    bit: self.const_bit(false),
                },
                _ => out,
            };
        }
        match (op, bit_on_top) {
            (WideOp::Shl, true) => {
                let high = self.shift_const(Shl, it, val.body, n);
                Wide {
                    body: self.or_all(it, [high]),
                    bit: self.test_bit(it, val.body, width - n),
                }
            }
            (WideOp::Shl, false) => {
                let high = self.shift_const(Shl, it, val.body, n);
                let bit = self.bit_at(it, val.bit, n - 1);
                Wide {
                    body: self.or_all(it, [high, Some(bit)]),
                    bit: self.const_bit(false),
                }
            }
            (WideOp::Shr, true) => {
                let low = self.shift_const(Shr, it, val.body, n);
                let bit = self.bit_at(it, val.bit, width - n);
                Wide {
                    body: self.or_all(it, [low, Some(bit)]),
                    bit: self.const_bit(false),
                }
            }
            (WideOp::Shr, false) => {
                let low = self.shift_const(Shr, it, val.body, n);
                Wide {
                    body: self.or_all(it, [low]),
                    bit: self.test_bit(it, val.body, n - 1),
                }
            }
            (WideOp::RotL, _) => {
                let high = self.shift_const(Shl, it, val.body, n);
                let bit = self.bit_at(it, val.bit, n - 1);
                let low = self.shift_const(Shr, it, val.body, width + 1 - n);
                Wide {
                    body: self.or_all(it, [high, Some(bit), low]),
                    bit: self.test_bit(it, val.body, width - n),
                }
            }
        }
    }

    /// [`Self::wide_shift_const`] for a run-time `n` in `1..=width`. Shifts by up to the full
    /// width are split in two so that each amount stays below the width.
    fn wide_shift_var(
        &mut self,
        val: Wide,
        it: IntType,
        bit_on_top: bool,
        op: WideOp,
        n: ValueId,
    ) -> Wide {
        use IrBinOp::{BitOr, Shl, Shr, Sub};
        let one8 = self.const_int(IntType::U8, 1);
        let width8 = self.const_int(IntType::U8, i64::from(it.bit_width()));
        let less_one = self.wrapping(Sub, IntType::U8, n, one8);
        let less_one = self.cast_val(less_one, IrType::Int(IntType::U8), IrType::Int(it));
        let rest = self.wrapping(Sub, IntType::U8, width8, n);
        let rest = self.cast_val(rest, IrType::Int(IntType::U8), IrType::Int(it));
        let one = self.const_int(it, 1);
        let bit_in = self.cast_val(val.bit, IrType::Bool, IrType::Int(it));
        match op {
            WideOp::Shl | WideOp::RotL => {
                let high = self.wrapping(Shl, it, val.body, less_one);
                let mut body = self.wrapping(Shl, it, high, one);
                if matches!(op, WideOp::RotL) || !bit_on_top {
                    let bit = self.wrapping(Shl, it, bit_in, less_one);
                    body = self.wrapping(BitOr, it, body, bit);
                }
                if matches!(op, WideOp::Shl) && !bit_on_top {
                    return Wide {
                        body,
                        bit: self.const_bit(false),
                    };
                }
                let low = self.wrapping(Shr, it, val.body, rest);
                let bit = self.test_bit(it, low, 0);
                if matches!(op, WideOp::RotL) {
                    let low = self.wrapping(Shr, it, low, one);
                    body = self.wrapping(BitOr, it, body, low);
                }
                Wide { body, bit }
            }
            WideOp::Shr => {
                let low = self.wrapping(Shr, it, val.body, less_one);
                let body = self.wrapping(Shr, it, low, one);
                if bit_on_top {
                    let bit = self.wrapping(Shl, it, bit_in, rest);
                    Wide {
                        body: self.wrapping(BitOr, it, body, bit),
                        bit: self.const_bit(false),
                    }
                } else {
                    Wide {
                        body,
                        bit: self.test_bit(it, low, 0),
                    }
                }
            }
        }
    }

    /// Splits `val` and assigns every part, after the whole value has been computed.
    pub(in crate::check) fn lower_concat_binding(
        &mut self,
        bindings: &[ConcatBinding],
        init: &Expr,
        span: Span,
    ) {
        let (tys, ranges): (Vec<_>, Vec<_>) = bindings
            .iter()
            .map(|b| self.checker.resolve_type_with_range(&b.ty, b.span, false))
            .unzip();
        let Some(shape) = self.concat_shape(&tys, span) else {
            return;
        };
        // Evaluate before introducing any of the names, including shadowing bindings.
        let Some(value) = self.lower_wide_value(init, shape, span) else {
            return;
        };
        let parts = self.split_concat(&tys, shape, value);
        for (((b, ty), part), range) in bindings.iter().zip(tys).zip(parts).zip(ranges) {
            self.check_range_assign(part, &ty, range, b.span);
            let slot =
                self.alloc_local_semantic(b.name.clone(), ty.clone(), b.mutable, b.span, false);
            if let Some(r) = range.or_else(|| {
                (!b.mutable)
                    .then(|| self.val_ranges.get(&part).copied())
                    .flatten()
            }) {
                self.local_ranges.insert(slot, r);
                if let Some(loc) = self.func_mut().local_slot_mut(slot) {
                    loc.range = Some((r.min, r.max));
                }
            }
            self.store_slot(slot, part, ty);
        }
    }

    fn split_concat(&mut self, tys: &[IrType], shape: Shape, val: Wide) -> Vec<ValueId> {
        let (it, bit_index) = match shape {
            Shape::Plain(it) => (it, None),
            Shape::WithBit {
                body,
                bit_on_top: true,
            } => (body, Some(0)),
            Shape::WithBit { body, .. } => (body, Some(tys.len() - 1)),
        };
        let width = i64::from(it.bit_width());
        let mut offset = width;
        let mut parts = Vec::with_capacity(tys.len());
        for (i, ty) in tys.iter().enumerate() {
            if bit_index == Some(i) {
                parts.push(val.bit);
                continue;
            }
            let bits = elem_bits(ty).unwrap_or(0);
            offset -= bits;
            parts.push(if *ty == IrType::U1 {
                self.test_bit(it, val.body, offset)
            } else if bits == width {
                val.body
            } else {
                let low = self.shift_const(IrBinOp::Shr, it, val.body, offset);
                let low = self.or_all(it, [low]);
                self.cast_val(low, IrType::Int(it), ty.clone())
            });
        }
        parts
    }
    fn store_concat(
        &mut self,
        targets: &[Expr],
        tys: &[IrType],
        shape: Shape,
        val: Wide,
        span: Span,
    ) {
        let parts = self.split_concat(tys, shape, val);
        // Each part goes through an ordinary assignment, which handles fields, bit fields,
        // volatile places, borrow checks and mutability.
        self.scopes.push(HashMap::new());
        for ((i, part), ty) in parts.into_iter().enumerate().zip(tys) {
            let slot = self.alloc_local(format!("__concat_{i}"), ty.clone(), false);
            self.store_slot(slot, part, ty.clone());
        }
        for (i, target) in targets.iter().enumerate() {
            self.lower_stmt(&Stmt::Assign {
                target: target.clone(),
                op: AssignOp::Assign,
                value: Expr {
                    kind: ExprKind::Ident(format!("__concat_{i}")),
                    span: target.span,
                },
                span,
            });
        }
        self.scopes.pop();
    }
}

fn compound_bin_op(op: AssignOp) -> BinOp {
    match op {
        AssignOp::AddAssign => BinOp::Add,
        AssignOp::SubAssign => BinOp::Sub,
        AssignOp::MulAssign => BinOp::Mul,
        AssignOp::DivAssign => BinOp::Div,
        AssignOp::BitAndAssign => BinOp::BitAnd,
        AssignOp::BitOrAssign => BinOp::BitOr,
        AssignOp::BitXorAssign => BinOp::BitXor,
        AssignOp::ShlAssign => BinOp::Shl,
        AssignOp::ShrAssign => BinOp::Shr,
        AssignOp::RotLAssign => BinOp::RotL,
        AssignOp::RotRAssign => BinOp::RotR,
        AssignOp::Assign => unreachable!("plain assignment has no operator"),
    }
}
