//! Packed-decimal lowering. Whole-value algorithms are ordinary IR helper
//! functions; only decimal byte arithmetic and nibble rotations are primitive.
use super::*;
use crate::Parser;
use std::fmt::Write;

fn mode_name(m: ArithMode) -> &'static str {
    match m {
        ArithMode::Checked => "checked",
        ArithMode::Wrapping => "wrap",
        ArithMode::Saturating => "sat",
    }
}
fn int_name(i: IntType) -> String {
    i.to_string()
}
fn unsigned(i: IntType) -> IntType {
    match i.byte_size() {
        1 => IntType::U8,
        2 => IntType::U16,
        _ => IntType::U32,
    }
}
fn read_bytes(body: &mut String, prefix: &str, ptr: &str, digits: u8) {
    for i in 0..digits.div_ceil(2) {
        writeln!(body, "let {prefix}{i}:u8=mem_read_u8({ptr}+%{i}u16);").unwrap();
        let valid = if digits % 2 == 1 && i == digits / 2 {
            format!("{prefix}{i} <= 9u8")
        } else {
            format!("({prefix}{i}&15u8)<=9u8 && ({prefix}{i}>>4u8)<=9u8")
        };
        writeln!(body, "__aun_bcd_valid({valid},site);").unwrap();
    }
}
fn put(body: &mut String, ptr: &str, i: u8, value: &str) {
    writeln!(body, "mem_write_u8({ptr}+%{i}u16,{value});").unwrap();
}
fn mask_top(body: &mut String, digits: u8) {
    if digits % 2 == 1 {
        let i = digits / 2;
        put(body, "out", i, &format!("mem_read_u8(out+%{i}u16)&15u8"));
    }
}

impl Checker {
    pub(super) fn bcd_constant(&mut self, expr: &Expr, digits: u8) -> Option<Vec<u8>> {
        let inner = if let ExprKind::Cast { expr: inner, ty } = &expr.kind {
            if self.resolve_type(ty, expr.span, false) != (IrType::Bcd { digits }) {
                return None;
            }
            inner.as_ref()
        } else {
            expr
        };
        fn integer(c: &mut Checker, e: &Expr) -> Option<i128> {
            match &e.kind {
                ExprKind::IntLit { value, suffix } => {
                    if let Some(suffix) = suffix {
                        let IrType::Int(t) =
                            c.resolve_type(&TypeExpr::Named(suffix.clone()), e.span, false)
                        else {
                            return None;
                        };
                        if i128::from(*value) > i128::from(t.max_i64()) {
                            c.error("integer literal out of range in BCD conversion", e.span);
                            return None;
                        }
                    }
                    Some(i128::from(*value))
                }
                ExprKind::Unary {
                    op: UnaryOp::Neg,
                    expr,
                } => integer(c, expr).map(|v| -v),
                ExprKind::Ident(name) => {
                    if let Some((IrType::Int(_), v)) = c.consts.get(name) {
                        return Some(i128::from(*v));
                    }
                    let (ty, _) = c.aggregate_consts.get(name)?.clone();
                    let IrType::Bcd { digits } = ty else {
                        return None;
                    };
                    let bytes = c.eval_const_bytes(e, &ty)?;
                    Some(i128::from(aun_ir::bcd::unpack(&bytes, digits)?))
                }
                ExprKind::Cast { expr, ty } => {
                    let target = c.resolve_type(ty, e.span, false);
                    if let IrType::Bcd { digits } = target {
                        return integer(c, expr)
                            .map(|v| v.rem_euclid(i128::from(aun_ir::bcd::modulus(digits))));
                    }
                    let IrType::Int(t) = target else {
                        return None;
                    };
                    let v = integer(c, expr)?;
                    let modulus = 1i128 << t.bit_width();
                    let v = v.rem_euclid(modulus);
                    Some(if t.is_signed() && v >= modulus / 2 {
                        v - modulus
                    } else {
                        v
                    })
                }
                _ => None,
            }
        }
        let raw = integer(self, inner)?;
        let modulus = i128::from(aun_ir::bcd::modulus(digits));
        if !matches!(expr.kind, ExprKind::Cast { .. }) && !(0..modulus).contains(&raw) {
            self.error(
                "BCD literal out of range (use an explicit cast for modular conversion)",
                expr.span,
            );
            return None;
        }
        let value = raw.rem_euclid(modulus) as i64;
        Some(aun_ir::bcd::pack(value, digits))
    }
    fn bcd_helper(
        &mut self,
        key: &str,
        params: &str,
        ret: &str,
        body: &str,
        span: Span,
    ) -> Option<u32> {
        let name = format!("__aun_bcd_{key}");
        if let Some(sig) = self.fn_sigs.get(&name) {
            return Some(sig.id);
        }
        let text = format!("#[inline(never)] fn {name}({params})->{ret}{{ {body} }}");
        let file = match Parser::parse_str(u16::MAX, &text) {
            Ok(f) => f,
            Err(e) => {
                self.error(
                    format!("internal BCD helper parse error: {e:?}\n{text}"),
                    span,
                );
                return None;
            }
        };
        let Item::Fn(f) = &file.items[0] else {
            return None;
        };
        let id = self.register_fn_decl(&name, f);
        let mut lowerer = FnLowerer::new(self, id as usize, None);
        lowerer.lower_fn(f);
        Some(id)
    }
}

impl FnLowerer<'_> {
    pub(super) fn bcd_literal(&mut self, bytes: Vec<u8>, digits: u8) -> (ValueId, IrType) {
        let ty = IrType::Bcd { digits };
        let slot = self.alloc_local_slot("__bcd_literal".into(), ty.clone(), true);
        let addr = self.fresh_val();
        self.emit(IrInst::AddrLocal { dst: addr, slot });
        for (i, byte) in bytes.into_iter().enumerate() {
            let p = if i == 0 {
                addr
            } else {
                let p = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: p,
                    base: addr,
                    byte_offset: i as u16,
                });
                p
            };
            let val = self.fresh_val();
            self.emit(IrInst::ConstInt {
                dst: val,
                ty: IrType::Int(IntType::U8),
                val: i64::from(byte),
            });
            self.emit(IrInst::StorePtr {
                addr: p,
                val,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
        }
        (addr, ty)
    }
    pub(super) fn bcd_snapshot(&mut self, addr: ValueId, digits: u8) -> ValueId {
        let out = self.bcd_out(digits);
        self.emit_aggregate_copy_to_addr(out, addr, &IrType::Bcd { digits });
        out
    }
    fn bcd_pointer(&mut self, addr: ValueId, ty: IrType) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::Cast {
            dst,
            val: addr,
            from_ty: IrType::Ref {
                mutable: false,
                inner: Box::new(ty),
            },
            to_ty: IrType::Int(IntType::U16),
        });
        dst
    }
    fn bcd_site(&mut self, span: Span) -> ValueId {
        let dst = self.fresh_val();
        let site = self.checker.program.intern_site(span);
        self.emit(IrInst::ConstInt {
            dst,
            ty: IrType::Int(IntType::U16),
            val: i64::from(site),
        });
        dst
    }
    fn bcd_out(&mut self, digits: u8) -> ValueId {
        let slot = self.alloc_local_slot("__bcd_result".into(), IrType::Bcd { digits }, true);
        let dst = self.fresh_val();
        self.emit(IrInst::AddrLocal { dst, slot });
        dst
    }
    fn bcd_invoke(&mut self, id: u32, args: Vec<ValueId>, ret: IrType) -> ValueId {
        let dst = if ret == IrType::Unit {
            None
        } else {
            Some(self.fresh_val())
        };
        self.emit(IrInst::Call {
            dst,
            func: id,
            args,
        });
        dst.unwrap_or(0)
    }

    pub(super) fn bcd_binary(
        &mut self,
        lhs: ValueId,
        digits: u8,
        rhs: ValueId,
        rty: IrType,
        op: BinOp,
        mode: ArithMode,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let shift = matches!(op, BinOp::Shl | BinOp::Shr);
        if rty
            != if shift {
                IrType::Int(IntType::U8)
            } else {
                IrType::Bcd { digits }
            }
        {
            self.checker.error(
                "BCD operands require identical digit widths; decimal shift counts must be u8",
                span,
            );
            return None;
        }
        let cmp = matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        if !cmp && !shift && !matches!(op, BinOp::Add | BinOp::Sub) {
            self.checker.error("BCD supports +, -, decimal shifts and comparisons; bitwise, multiplication and division are not supported",span);
            return None;
        }
        let mut body = String::new();
        read_bytes(&mut body, "l", "lhs", digits);
        if !shift {
            read_bytes(&mut body, "r", "rhs", digits);
        }
        let n = digits.div_ceil(2);
        let opname = match op {
            BinOp::Add => "add",
            BinOp::Sub => "sub",
            BinOp::Shl => "shl",
            BinOp::Shr => "shr",
            BinOp::Eq => "eq",
            BinOp::Ne => "ne",
            BinOp::Lt => "lt",
            BinOp::Le => "le",
            BinOp::Gt => "gt",
            _ => "ge",
        };
        if cmp {
            for i in (0..n).rev() {
                let expr = match op {
                    BinOp::Eq => "false".into(),
                    BinOp::Ne => "true".into(),
                    BinOp::Lt | BinOp::Le => format!("l{i}<r{i}"),
                    _ => format!("l{i}>r{i}"),
                };
                writeln!(body, "if l{i}!=r{i}{{ return {expr}; }}").unwrap();
            }
            body.push_str(if matches!(op, BinOp::Eq | BinOp::Le | BinOp::Ge) {
                "true"
            } else {
                "false"
            });
            let id = self.checker.bcd_helper(
                &format!("{opname}_{digits}"),
                "lhs:u16,rhs:u16,site:u16",
                "bool",
                &body,
                span,
            )?;
            let l = self.bcd_pointer(lhs, IrType::Bcd { digits });
            let r = self.bcd_pointer(rhs, rty);
            let site = self.bcd_site(span);
            return Some((
                self.bcd_invoke(id, vec![l, r, site], IrType::Bool),
                IrType::Bool,
            ));
        }
        let out = self.bcd_out(digits);
        let o = self.bcd_pointer(out, IrType::Bcd { digits });
        let l = self.bcd_pointer(lhs, IrType::Bcd { digits });
        let site = self.bcd_site(span);
        if shift {
            let constant = self
                .func()
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find_map(|i| match i {
                    IrInst::ConstInt { dst, val, .. } if *dst == rhs => {
                        Some((*val as u8).min(digits))
                    }
                    _ => None,
                });
            if let Some(count) = constant {
                if op == BinOp::Shl && count > 0 {
                    let mut lost = Vec::new();
                    for d in digits - count..digits {
                        let i = d / 2;
                        lost.push(if d % 2 == 0 {
                            format!("(l{i}&15u8)!=0u8")
                        } else {
                            format!("(l{i}>>4u8)!=0u8")
                        });
                    }
                    writeln!(body, "__aun_bcd_overflow(!({}),site);", lost.join(" || ")).unwrap();
                }
                let offset = count / 2;
                if count % 2 == 1 {
                    body.push_str("let mut carry:u8=0u8;");
                }
                // Inputs are already snapshotted. Write and rotate each output byte
                // together so addresses do not stay live across the whole value.
                let indices: Vec<u8> = if op == BinOp::Shl {
                    (0..n).collect()
                } else {
                    (0..n).rev().collect()
                };
                for i in indices {
                    let source = if op == BinOp::Shl {
                        i.checked_sub(offset)
                    } else {
                        i.checked_add(offset).filter(|v| *v < n)
                    };
                    put(
                        &mut body,
                        "out",
                        i,
                        &source
                            .map(|j| format!("l{j}"))
                            .unwrap_or_else(|| "0u8".into()),
                    );
                    if count % 2 == 1 {
                        writeln!(
                            body,
                            "carry=__aun_bcd_shift_{}(out+%{i}u16,carry);",
                            if op == BinOp::Shl { "left" } else { "right" }
                        )
                        .unwrap();
                    }
                }
                if op == BinOp::Shl {
                    mask_top(&mut body, digits);
                }
            } else {
                for i in 0..n {
                    put(&mut body, "out", i, &format!("l{i}"));
                }
                writeln!(body,"let mut count:u8=if amount>{digits}u8{{{digits}u8}}else{{amount}}; #[max_iters({digits})] while count>0u8{{ let mut carry:u8=0u8;").unwrap();
                let indices: Vec<u8> = if op == BinOp::Shl {
                    (0..n).collect()
                } else {
                    (0..n).rev().collect()
                };
                for i in indices {
                    writeln!(
                        body,
                        "carry=__aun_bcd_shift_{}(out+%{i}u16,carry);",
                        if op == BinOp::Shl { "left" } else { "right" }
                    )
                    .unwrap();
                }
                if op == BinOp::Shl {
                    let lost = if digits % 2 == 1 {
                        format!("carry!=0u8 || (mem_read_u8(out+%{}u16)&240u8)!=0u8", n - 1)
                    } else {
                        "carry!=0u8".into()
                    };
                    writeln!(body, "__aun_bcd_overflow(!({lost}),site);").unwrap();
                    mask_top(&mut body, digits);
                }
                body.push_str("count=count-%1u8; }");
            }
            let suffix = constant
                .map(|n| n.to_string())
                .unwrap_or_else(|| "dynamic".into());
            let id = self.checker.bcd_helper(
                &format!("{opname}_{digits}_{suffix}"),
                "out:u16,lhs:u16,amount:u8,site:u16",
                "()",
                &body,
                span,
            )?;
            self.bcd_invoke(id, vec![o, l, rhs, site], IrType::Unit);
        } else {
            body.push_str("let mut carry:u8=0u8;");
            for i in 0..n {
                writeln!(
                    body,
                    "let w{i}:u16=__aun_bcd_byte_{opname}(l{i},r{i},carry);"
                )
                .unwrap();
                put(&mut body, "out", i, &format!("w{i} as u8"));
                writeln!(body, "carry=(w{i}>>8u16) as u8;").unwrap();
            }
            let lost = if digits % 2 == 1 {
                format!("carry!=0u8 || (mem_read_u8(out+%{}u16)&240u8)!=0u8", n - 1)
            } else {
                "carry!=0u8".into()
            };
            match mode {
                ArithMode::Checked => {
                    writeln!(body, "__aun_bcd_overflow(!({lost}),site);").unwrap();
                }
                ArithMode::Saturating => {
                    writeln!(body, "if {lost}{{").unwrap();
                    for i in 0..n {
                        let v = if op == BinOp::Sub {
                            0
                        } else if digits % 2 == 1 && i == n - 1 {
                            9
                        } else {
                            153
                        };
                        put(&mut body, "out", i, &format!("{v}u8"));
                    }
                    body.push_str("}");
                }
                _ => {}
            }
            mask_top(&mut body, digits);
            let id = self.checker.bcd_helper(
                &format!("{opname}_{digits}_{}", mode_name(mode)),
                "out:u16,lhs:u16,rhs:u16,site:u16",
                "()",
                &body,
                span,
            )?;
            let r = self.bcd_pointer(rhs, rty);
            self.bcd_invoke(id, vec![o, l, r, site], IrType::Unit);
        }
        Some((out, IrType::Bcd { digits }))
    }
    pub(super) fn bcd_cast(
        &mut self,
        val: ValueId,
        from: IrType,
        to: IrType,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let mut body = String::new();
        match (&from, &to) {
            (IrType::Int(int), IrType::Bcd { digits }) => {
                let u = unsigned(*int);
                let bits = int.byte_size() * 8;
                let n = digits.div_ceil(2);
                let signed = int.is_signed();
                writeln!(
                    body,
                    "let negative:bool={}; let mut bits:{u}=value as {u};",
                    if signed { "value<0" } else { "false" }
                )
                .unwrap();
                if signed {
                    writeln!(body, "if negative{{bits=0{u}-%bits;}}").unwrap();
                }
                for i in 0..n {
                    put(&mut body, "out", i, "0u8");
                }
                writeln!(body,"let mut count:u8={bits}u8; #[max_iters({bits})] while count>0u8{{let mut carry:u8=if (bits & {}{u})!=0{u}{{1u8}}else{{0u8}};",1u64<<(bits-1)).unwrap();
                for i in 0..n {
                    writeln!(body,"let v{i}:u8=mem_read_u8(out+%{i}u16);let w{i}:u16=__aun_bcd_byte_add(v{i},v{i},carry);").unwrap();
                    put(&mut body, "out", i, &format!("w{i} as u8"));
                    writeln!(body, "carry=(w{i}>>8u16) as u8;").unwrap();
                }
                mask_top(&mut body, *digits);
                writeln!(body, "bits=bits<<1{u};count=count-%1u8;}}").unwrap();
                body.push_str("if negative{let mut carry:u8=0u8;");
                for i in 0..n {
                    writeln!(
                        body,
                        "let w{i}:u16=__aun_bcd_byte_sub(0u8,mem_read_u8(out+%{i}u16),carry);"
                    )
                    .unwrap();
                    put(&mut body, "out", i, &format!("w{i} as u8"));
                    writeln!(body, "carry=(w{i}>>8u16) as u8;").unwrap();
                }
                mask_top(&mut body, *digits);
                body.push('}');
                let id = self.checker.bcd_helper(
                    &format!("from_{}_{}", int_name(*int), digits),
                    &format!("out:u16,value:{int}"),
                    "()",
                    &body,
                    span,
                )?;
                let out = self.bcd_out(*digits);
                let ptr = self.bcd_pointer(out, to.clone());
                self.bcd_invoke(id, vec![ptr, val], IrType::Unit);
                Some((out, to))
            }
            (IrType::Bcd { digits }, IrType::Int(int)) => {
                read_bytes(&mut body, "l", "lhs", *digits);
                let u = unsigned(*int);
                writeln!(body, "let mut result:{u}=0{u};").unwrap();
                for d in (0..*digits).rev() {
                    let i = d / 2;
                    let digit = if d % 2 == 0 {
                        format!("l{i}&15u8")
                    } else {
                        format!("l{i}>>4u8")
                    };
                    writeln!(body, "result=result*%10{u}+%(({digit}) as {u});").unwrap();
                }
                writeln!(body, "result as {int}").unwrap();
                let id = self.checker.bcd_helper(
                    &format!("to_{digits}_{int}"),
                    "lhs:u16,site:u16",
                    &int_name(*int),
                    &body,
                    span,
                )?;
                let ptr = self.bcd_pointer(val, from);
                let site = self.bcd_site(span);
                Some((self.bcd_invoke(id, vec![ptr, site], to.clone()), to))
            }
            (IrType::Bcd { digits }, IrType::Bcd { digits: dest }) => {
                read_bytes(&mut body, "l", "lhs", *digits);
                for i in 0..dest.div_ceil(2) {
                    put(
                        &mut body,
                        "out",
                        i,
                        &if i < digits.div_ceil(2) {
                            format!("l{i}")
                        } else {
                            "0u8".into()
                        },
                    );
                }
                mask_top(&mut body, *dest);
                let id = self.checker.bcd_helper(
                    &format!("resize_{digits}_{dest}"),
                    "out:u16,lhs:u16,site:u16",
                    "()",
                    &body,
                    span,
                )?;
                let out = self.bcd_out(*dest);
                let o = self.bcd_pointer(out, to.clone());
                let l = self.bcd_pointer(val, from);
                let site = self.bcd_site(span);
                self.bcd_invoke(id, vec![o, l, site], IrType::Unit);
                Some((out, to))
            }
            _ => {
                self.checker
                    .error("BCD casts require integer or BCD types", span);
                None
            }
        }
    }
    pub(super) fn bcd_intrinsic(
        &mut self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let byte = matches!(name, "__aun_bcd_byte_add" | "__aun_bcd_byte_sub");
        let shift = matches!(name, "__aun_bcd_shift_left" | "__aun_bcd_shift_right");
        if args.len() != if byte { 3 } else { 2 } {
            self.checker
                .error("invalid internal BCD intrinsic arguments", span);
            return None;
        }
        let types = if byte {
            vec![IrType::Int(IntType::U8); 3]
        } else if shift {
            vec![IrType::Int(IntType::U16), IrType::Int(IntType::U8)]
        } else {
            vec![IrType::Bool, IrType::Int(IntType::U16)]
        };
        let mut vals = Vec::new();
        for (arg, ty) in args.iter().zip(types) {
            let (v, t) = self.lower_expr(arg, Some(&ty))?;
            if t != ty {
                self.checker
                    .error("invalid internal BCD intrinsic type", span);
                return None;
            }
            vals.push(v);
        }
        if byte {
            let dst = self.fresh_val();
            self.emit(IrInst::BcdByte {
                dst,
                lhs: vals[0],
                rhs: vals[1],
                carry: vals[2],
                subtract: name.ends_with("sub"),
            });
            Some((dst, IrType::Int(IntType::U16)))
        } else if shift {
            let dst = self.fresh_val();
            self.emit(IrInst::BcdShiftByte {
                dst,
                addr: vals[0],
                carry: vals[1],
                left: name.ends_with("left"),
            });
            Some((dst, IrType::Int(IntType::U8)))
        } else {
            self.emit(IrInst::Check {
                cond: vals[0],
                site: vals[1],
                code: if name == "__aun_bcd_valid" {
                    PanicCode::InvalidBcd
                } else {
                    PanicCode::Overflow
                },
                kind: if name == "__aun_bcd_valid" {
                    None
                } else {
                    Some(CheckKind::Overflow)
                },
            });
            Some((0, IrType::Unit))
        }
    }
    pub(super) fn bcd_method(
        &mut self,
        addr: ValueId,
        digits: u8,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let addr = self.bcd_snapshot(addr, digits);
        if args.len() != 1 {
            self.checker.error("BCD method expects one argument", span);
            return None;
        }
        let mut body = String::new();
        read_bytes(&mut body, "l", "lhs", digits);
        let (arg, params, ret) = match method {
            "digit" => {
                for d in 0..digits {
                    let i = d / 2;
                    let v = if d % 2 == 0 {
                        format!("l{i}&15u8")
                    } else {
                        format!("l{i}>>4u8")
                    };
                    writeln!(body, "if index=={d}u8{{return {v};}}").unwrap();
                }
                body.push_str("0u8");
                let (v, t) = self.lower_expr(&args[0], Some(&IrType::Int(IntType::U8)))?;
                if t != IrType::Int(IntType::U8) {
                    self.checker.error("digit index must be u8", span);
                    return None;
                }
                (
                    v,
                    "lhs:u16,index:u8,site:u16".to_string(),
                    IrType::Int(IntType::U8),
                )
            }
            "to_ascii" => {
                let ty = IrType::Ref {
                    mutable: true,
                    inner: Box::new(IrType::Array {
                        elem: Box::new(IrType::Int(IntType::U8)),
                        len: u16::from(digits),
                    }),
                };
                let (v, t) = self.lower_expr(&args[0], Some(&ty))?;
                if t != ty {
                    self.checker
                        .error("to_ascii requires &mut [u8; digits]", span);
                    return None;
                }
                for d in 0..digits {
                    let p = digits - 1 - d;
                    let i = p / 2;
                    let value = if p % 2 == 0 {
                        format!("l{i}&15u8")
                    } else {
                        format!("l{i}>>4u8")
                    };
                    put(&mut body, "out", d, &format!("({value})+%48u8"));
                }
                let ptr = self.fresh_val();
                self.emit(IrInst::Cast {
                    dst: ptr,
                    val: v,
                    from_ty: ty,
                    to_ty: IrType::Int(IntType::U16),
                });
                (ptr, "lhs:u16,out:u16,site:u16".to_string(), IrType::Unit)
            }
            _ => {
                self.checker
                    .error("unknown BCD method (expected digit or to_ascii)", span);
                return None;
            }
        };
        let retname = if ret == IrType::Unit { "()" } else { "u8" };
        let id = self.checker.bcd_helper(
            &format!("{method}_{digits}"),
            &params,
            retname,
            &body,
            span,
        )?;
        let l = self.bcd_pointer(addr, IrType::Bcd { digits });
        let site = self.bcd_site(span);
        Some((self.bcd_invoke(id, vec![l, arg, site], ret.clone()), ret))
    }
}
