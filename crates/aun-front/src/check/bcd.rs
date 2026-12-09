//! Packed-decimal lowering. Validation and policy use ordinary IR helpers;
//! decimal carry chains, byte arithmetic and nibble rotations retain domain semantics.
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
        let inner = if let ExprKind::Cast {
            expr: inner, ty, ..
        } = &expr.kind
        {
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
                ExprKind::Cast { expr, ty, .. } => {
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
        let ptr_bytes = self.program.data_layout().pointer_bytes;
        let (eff_params, eff_body) = if ptr_bytes == 8 {
            let p = params
                .replace("out:u16", "out:&mut [u8; 8]")
                .replace("lhs:u16", "lhs:&[u8; 8]")
                .replace("rhs:u16", "rhs:&[u8; 8]");
            let mut b = body.to_string();
            for ptr in ["out", "lhs", "rhs"] {
                for i in 0..=16u8 {
                    b = b.replace(
                        &format!("mem_read_u8({ptr}+%{i}u16)"),
                        &format!("{ptr}[{i}u8]"),
                    );
                    b = b.replace(
                        &format!("mem_read_u8({ptr} +% {i}u16)"),
                        &format!("{ptr}[{i}u8]"),
                    );
                }
            }
            let mut rewritten = String::with_capacity(b.len());
            for line in b.lines() {
                let t = line.trim();
                let mut handled = false;
                if let Some(rest) = t.strip_prefix("mem_write_u8(")
                    && let Some(inner) = rest.strip_suffix(");")
                    && let Some((lhs_part, val_part)) = inner.split_once(',')
                    && let Some((ptr_part, idx_part)) = lhs_part.split_once("+%")
                    && let Some(idx_str) = idx_part.trim().strip_suffix("u16")
                {
                    let ptr_name = ptr_part.trim();
                    rewritten.push_str(&format!("{ptr_name}[{idx_str}u8]={val_part};\n"));
                    handled = true;
                }
                if !handled {
                    rewritten.push_str(line);
                    rewritten.push('\n');
                }
            }
            (p, rewritten)
        } else if ptr_bytes == 4 {
            let p = params
                .replace("out:u16", "out:u32")
                .replace("lhs:u16", "lhs:u32")
                .replace("rhs:u16", "rhs:u32");
            let mut b = body.to_string();
            for i in 0..=16u8 {
                b = b.replace(&format!("+%{i}u16"), &format!("+%{i}u32"));
            }
            (p, b)
        } else {
            (params.to_string(), body.to_string())
        };
        let text =
            format!("#[inline(never)] fn {name}({eff_params})->{ret}{{ unsafe {{ {eff_body} }} }}");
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
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        if ptr_bytes == 8 {
            // 64-bit targets pass BCD pointers directly as 8-byte `Ref` values without integer truncation.
            return addr;
        }
        let ptr_int = if ptr_bytes == 4 {
            IntType::U32
        } else {
            IntType::U16
        };
        let dst = self.fresh_val();
        self.emit(IrInst::Cast {
            dst,
            val: addr,
            from_ty: IrType::Ref {
                mutable: false,
                inner: Box::new(ty),
            },
            to_ty: IrType::Int(ptr_int),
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
        (lhs, digits): (ValueId, u8),
        (rhs, rty): (ValueId, IrType),
        (op, mode): (BinOp, ArithMode),
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        self.bcd_binary_to((lhs, digits), (rhs, rty), (op, mode), span, None)
    }

    pub(super) fn bcd_binary_to(
        &mut self,
        (lhs, digits): (ValueId, u8),
        (rhs, rty): (ValueId, IrType),
        (op, mode): (BinOp, ArithMode),
        span: Span,
        destination: Option<ValueId>,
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
            let l = self.bcd_pointer(lhs, IrType::Bcd { digits });
            let r = self.bcd_pointer(rhs, rty);
            let dst = self.fresh_val();
            let op = match op {
                BinOp::Eq => IrBinOp::Eq,
                BinOp::Ne => IrBinOp::Ne,
                BinOp::Lt => IrBinOp::Lt,
                BinOp::Le => IrBinOp::Le,
                BinOp::Gt => IrBinOp::Gt,
                _ => IrBinOp::Ge,
            };
            self.emit(IrInst::BcdCompare {
                dst,
                lhs: l,
                rhs: r,
                digits,
                op,
            });
            return Some((dst, IrType::Bool));
        }
        let out = destination.unwrap_or_else(|| self.bcd_out(digits));
        let o = self.bcd_pointer(out, IrType::Bcd { digits });
        let l = self.bcd_pointer(lhs, IrType::Bcd { digits });
        let site = self.bcd_site(span);
        if shift {
            if op == BinOp::Shr
                && let Some(amount) =
                    self.func()
                        .blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .find_map(|i| match i {
                            IrInst::ConstInt { dst, val, .. } if *dst == rhs => Some(*val as u8),
                            _ => None,
                        })
            {
                self.emit(IrInst::BcdRight {
                    out: o,
                    val: l,
                    digits,
                    amount,
                });
                return Some((out, IrType::Bcd { digits }));
            }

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
            writeln!(
                body,
                "let carry:u8=__aun_bcd_chain_{opname}(out,lhs,rhs,{digits}u8);"
            )
            .unwrap();
            let lost = "carry!=0u8";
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
                    body.push('}');
                }
                _ => {}
            }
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
                let out = self.bcd_out(*digits);
                self.emit(IrInst::BcdFromInt {
                    out,
                    val,
                    int: *int,
                    digits: *digits,
                });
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
                    writeln!(
                        body,
                        "result=(result<<3{u})+%(result<<1{u})+%(({digit}) as {u});"
                    )
                    .unwrap();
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
                if dest >= digits && dest.div_ceil(2) == digits.div_ceil(2) {
                    let dst = self.fresh_val();
                    self.emit(IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Ref {
                            mutable: false,
                            inner: Box::new(from.clone()),
                        },
                        to_ty: IrType::Ref {
                            mutable: false,
                            inner: Box::new(to.clone()),
                        },
                    });
                    return Some((dst, to));
                }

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
        let ptr_bytes = self.checker.program.data_layout().pointer_bytes;
        let ptr_ty = IrType::Int(if ptr_bytes == 4 {
            IntType::U32
        } else {
            IntType::U16
        });
        if matches!(name, "__aun_bcd_chain_add" | "__aun_bcd_chain_sub") {
            if args.len() != 4 {
                self.checker.error("invalid BCD chain arguments", span);
                return None;
            }
            let mut values = Vec::new();
            for arg in &args[..3] {
                let expected = if ptr_bytes == 8 { None } else { Some(&ptr_ty) };
                let (v, t) = self.lower_expr(arg, expected)?;
                let ok = if ptr_bytes == 8 {
                    matches!(t, IrType::Ref { .. })
                } else {
                    t == ptr_ty
                };
                if !ok {
                    self.checker.error("BCD chain expects byte pointers", span);
                    return None;
                }
                values.push(v);
            }
            let ExprKind::IntLit { value: digits, .. } = args[3].kind else {
                self.checker
                    .error("BCD chain digit count must be constant", span);
                return None;
            };
            if !(1..=16).contains(&digits) {
                self.checker.error("invalid BCD chain digit count", span);
                return None;
            }
            let dst = self.fresh_val();
            self.emit(IrInst::BcdChain {
                dst,
                out: values[0],
                lhs: values[1],
                rhs: values[2],
                digits: digits as u8,
                subtract: name.ends_with("sub"),
            });
            return Some((dst, IrType::Int(IntType::U8)));
        }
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
            vec![ptr_ty, IrType::Int(IntType::U8)]
        } else {
            vec![IrType::Bool, IrType::Int(IntType::U16)]
        };
        let mut vals = Vec::new();
        for (idx, (arg, ty)) in args.iter().zip(types).enumerate() {
            let is_ref_arg = shift && idx == 0 && ptr_bytes == 8;
            let expected = if is_ref_arg { None } else { Some(&ty) };
            let (v, t) = self.lower_expr(arg, expected)?;
            let ok = if is_ref_arg {
                matches!(t, IrType::Ref { .. })
            } else {
                t == ty
            };
            if !ok {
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
        if args.len() != 1 {
            self.checker.error("BCD method expects one argument", span);
            return None;
        }
        // #147: `m.digit(k)` with a compile-time constant `k` reads the nibble in place
        // (no snapshot, no `__aun_bcd_digit_N` call, and VRP knows the result is in 0..=9).
        let const_digit_k = if method == "digit" {
            match &args[0].kind {
                ExprKind::IntLit { value, .. } => Some(*value as i64),
                ExprKind::Ident(name) => self
                    .checker
                    .consts
                    .get(name)
                    .filter(|(ty, _)| *ty == IrType::Int(IntType::U8))
                    .map(|(_, v)| *v),
                _ => None,
            }
        } else {
            None
        };
        if let Some(k) = const_digit_k {
            let u8_ty = IrType::Int(IntType::U8);
            if k < 0 || k >= i64::from(digits) {
                let z = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: z,
                    ty: u8_ty.clone(),
                    val: 0,
                });
                self.val_ranges.insert(z, IntRange::new(0, 0));
                return Some((z, u8_ty));
            }
            let site_id = self.checker.program.intern_site(span);
            let byte_off = (k as u16) / 2;
            let baddr = if byte_off == 0 {
                addr
            } else {
                let a = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: a,
                    base: addr,
                    byte_offset: byte_off,
                });
                a
            };
            let raw = self.fresh_val();
            self.emit(IrInst::LoadPtr {
                dst: raw,
                addr: baddr,
                ty: u8_ty.clone(),
                volatile: false,
            });
            let dst = self.fresh_val();
            if k % 2 == 0 {
                let mask = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: mask,
                    ty: u8_ty.clone(),
                    val: 0x0F,
                });
                self.emit(IrInst::BinOp {
                    dst,
                    op: IrBinOp::BitAnd,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: raw,
                    rhs: mask,
                    site_id,
                });
            } else {
                let sh = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: sh,
                    ty: u8_ty.clone(),
                    val: 4,
                });
                self.emit(IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shr,
                    mode: ArithMode::Wrapping,
                    ty: u8_ty.clone(),
                    lhs: raw,
                    rhs: sh,
                    site_id,
                });
            }
            self.val_ranges.insert(dst, IntRange::new(0, 9));
            return Some((dst, u8_ty));
        }
        let addr = self.bcd_snapshot(addr, digits);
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
                        len: u32::from(digits),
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
                    let value = if p.is_multiple_of(2) {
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

impl FnLowerer<'_> {
    fn bcd_store(&mut self, slot: SlotId, val: ValueId, ty: IrType) {
        self.emit(IrInst::StoreLocal { slot, val, ty });
    }
    fn bcd_load(&mut self, slot: SlotId, ty: IrType) -> ValueId {
        let dst = self.fresh_val();
        self.emit(IrInst::LoadLocal { dst, slot, ty });
        dst
    }
    pub(super) fn lower_for_bcd(
        &mut self,
        var: &str,
        value: &Expr,
        (msd, padded): (bool, bool),
        body: &Block,
        max_iters: Option<u32>,
        span: Span,
    ) {
        // When traversing a read-only BCD place (`G_SCORE`, local `bcd<N>`, or `&bcd<N>`) whose
        // body performs no calls, inline asm, or mutations to it, read directly in place instead
        // of emitting a redundant `MemCopy` (`ldir`) snapshot (#355).
        let (mut addr, mut ty) = if let ExprKind::Ident(name) = &value.kind
            && !block_may_mutate_bcd(body, Some(name.as_str()))
            && let Some((lv_addr, lv_ty, _is_mut, is_vol)) = self.lower_lvalue_ext(value)
            && !is_vol
        {
            match lv_ty {
                IrType::Bcd { .. } => (lv_addr, lv_ty),
                IrType::Ref {
                    mutable: false,
                    inner,
                } if matches!(inner.as_ref(), IrType::Bcd { .. })
                    && !block_may_mutate_bcd(body, None) =>
                {
                    let ptr = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: ptr,
                        addr: lv_addr,
                        ty: IrType::Ref {
                            mutable: false,
                            inner: inner.clone(),
                        },
                        volatile: false,
                    });
                    (ptr, *inner)
                }
                _ => {
                    let Some(pair) = self.lower_expr(value, None) else {
                        return;
                    };
                    pair
                }
            }
        } else {
            let Some(pair) = self.lower_expr(value, None) else {
                return;
            };
            pair
        };
        if let IrType::Ref { mutable, inner } = ty {
            ty = *inner;
            if let IrType::Bcd { digits } = ty
                && (mutable || block_may_mutate_bcd(body, None))
            {
                addr = self.bcd_snapshot(addr, digits);
            }
        }
        let IrType::Bcd { digits } = ty else {
            self.checker
                .error("digit traversal requires a BCD value or reference", span);
            return;
        };
        if padded && should_unroll_for_bcd(digits, body) {
            let site_id = self.checker.program.intern_site(span);
            let u8ty = IrType::Int(IntType::U8);
            let n_bytes = usize::from(digits.div_ceil(2));
            let mut loaded_bytes = Vec::with_capacity(n_bytes);
            for byte_idx in 0..n_bytes {
                let byte_addr = if byte_idx == 0 {
                    addr
                } else {
                    let fa = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: fa,
                        base: addr,
                        byte_offset: byte_idx as u16,
                    });
                    fa
                };
                let b = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst: b,
                    addr: byte_addr,
                    ty: u8ty.clone(),
                    volatile: false,
                });
                loaded_bytes.push(b);
            }
            self.scopes.push(HashMap::new());
            let digit = self.alloc_local(var.to_string(), u8ty.clone(), false);
            let exit_bb = self.new_block();
            let order: Vec<u8> = if msd {
                (0..digits).rev().collect()
            } else {
                (0..digits).collect()
            };
            for (step_idx, d_idx) in order.into_iter().enumerate() {
                let b = loaded_bytes[usize::from(d_idx / 2)];
                let d_val = if d_idx % 2 == 1 {
                    let four = self.emit_u8_const(4);
                    self.emit_u8_op(IrBinOp::Shr, b, four, site_id)
                } else {
                    let mask = self.emit_u8_const(15);
                    self.emit_u8_op(IrBinOp::BitAnd, b, mask, site_id)
                };
                self.bcd_store(digit, d_val, u8ty.clone());
                let next_bb = if step_idx + 1 == usize::from(digits) {
                    exit_bb
                } else {
                    self.new_block()
                };
                self.loop_stack.push((next_bb, exit_bb));
                self.lower_block(body, None);
                self.loop_stack.pop();
                if !self.is_terminated() {
                    self.set_term(Terminator::Goto(next_bb));
                }
                self.cur_bb = next_bb;
            }
            self.scopes.pop();
            return;
        }
        let ptr = self.bcd_pointer(addr, ty);
        let length = if padded {
            self.emit_u8_const(i64::from(digits))
        } else {
            let mut body = String::new();
            read_bytes(&mut body, "l", "lhs", digits);
            for i in (0..digits.div_ceil(2)).rev() {
                if i * 2 + 1 < digits {
                    writeln!(body, "if l{i}>=16u8{{return {}u8;}}", i * 2 + 2).unwrap();
                }
                if i > 0 {
                    writeln!(body, "if l{i}!=0u8{{return {}u8;}}", i * 2 + 1).unwrap();
                }
            }
            body.push_str("1u8");
            let Some(fid) = self.checker.bcd_helper(
                &format!("digit_count_{digits}"),
                "lhs:u16",
                "u8",
                &body,
                span,
            ) else {
                return;
            };
            self.bcd_invoke(fid, vec![ptr], IrType::Int(IntType::U8))
        };
        let site_id = self.checker.program.intern_site(span);
        let u8ty = IrType::Int(IntType::U8);
        let u16ty = IrType::Int(IntType::U16);
        self.scopes.push(HashMap::new());
        let cursor = self.alloc_local_slot("__bcd_cursor".into(), u16ty.clone(), true);
        let packed = self.alloc_local_slot("__bcd_packed".into(), u8ty.clone(), true);
        let high = self.alloc_local_slot("__bcd_high".into(), u8ty.clone(), true);
        let remaining = self.alloc_local_slot("__bcd_remaining".into(), u8ty.clone(), true);
        let digit = self.alloc_local(var.to_string(), u8ty.clone(), false);
        let one = self.emit_u8_const(1);
        let last = self.emit_u8_op(IrBinOp::Sub, length, one, site_id);
        let first = if msd {
            let one = self.emit_u8_const(1);
            let offset = self.emit_u8_op(IrBinOp::Shr, last, one, site_id);
            let off = self.fresh_val();
            self.emit(IrInst::Cast {
                dst: off,
                val: offset,
                from_ty: u8ty.clone(),
                to_ty: u16ty.clone(),
            });
            let p = self.fresh_val();
            self.emit(IrInst::BinOp {
                dst: p,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u16ty.clone(),
                lhs: ptr,
                rhs: off,
                site_id,
            });
            p
        } else {
            ptr
        };
        self.bcd_store(cursor, first, u16ty.clone());
        let byte = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: byte,
            addr: first,
            ty: u8ty.clone(),
            volatile: false,
        });
        self.bcd_store(packed, byte, u8ty.clone());
        let initial_high = if msd {
            let one = self.emit_u8_const(1);
            self.emit_u8_op(IrBinOp::BitAnd, last, one, site_id)
        } else {
            self.emit_u8_const(0)
        };
        self.bcd_store(high, initial_high, u8ty.clone());
        self.bcd_store(remaining, length, u8ty.clone());
        let cond_bb = self.new_block();
        let high_bb = self.new_block();
        let low_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let phase_bb = self.new_block();
        let advance_bb = self.new_block();
        let flip_bb = self.new_block();
        let exit_bb = self.new_block();
        self.func_mut()
            .loop_bounds
            .insert(cond_bb, max_iters.unwrap_or(u32::from(digits)));
        self.set_term(Terminator::Goto(cond_bb));
        self.cur_bb = cond_bb;
        let h = self.emit_load_u8(high);
        let zero = self.emit_u8_const(0);
        let is_high = self.emit_u8_op(IrBinOp::Ne, h, zero, site_id);
        self.set_term(Terminator::Branch {
            cond: is_high,
            then_bb: high_bb,
            else_bb: low_bb,
        });
        for (bb, op, k) in [(high_bb, IrBinOp::Shr, 4), (low_bb, IrBinOp::BitAnd, 15)] {
            self.cur_bb = bb;
            let p = self.emit_load_u8(packed);
            let k = self.emit_u8_const(k);
            let d = self.emit_u8_op(op, p, k, site_id);
            self.bcd_store(digit, d, u8ty.clone());
            self.set_term(Terminator::Goto(body_bb));
        }
        self.cur_bb = body_bb;
        self.loop_stack.push((step_bb, exit_bb));
        self.lower_block(body, None);
        self.loop_stack.pop();
        if !self.is_terminated() {
            self.set_term(Terminator::Goto(step_bb));
        }
        self.cur_bb = step_bb;
        let r = self.emit_load_u8(remaining);
        let one = self.emit_u8_const(1);
        let next = self.emit_u8_op(IrBinOp::Sub, r, one, site_id);
        self.bcd_store(remaining, next, u8ty.clone());
        let zero = self.emit_u8_const(0);
        let more = self.emit_u8_op(IrBinOp::Ne, next, zero, site_id);
        self.set_term(Terminator::Branch {
            cond: more,
            then_bb: phase_bb,
            else_bb: exit_bb,
        });
        self.cur_bb = phase_bb;
        let h = self.emit_load_u8(high);
        let trigger = self.emit_u8_const(i64::from(!msd));
        let advance = self.emit_u8_op(IrBinOp::Eq, h, trigger, site_id);
        self.set_term(Terminator::Branch {
            cond: advance,
            then_bb: advance_bb,
            else_bb: flip_bb,
        });
        self.cur_bb = flip_bb;
        let h = self.emit_u8_const(i64::from(!msd));
        self.bcd_store(high, h, u8ty.clone());
        self.set_term(Terminator::Goto(cond_bb));
        self.cur_bb = advance_bb;
        let p = self.bcd_load(cursor, u16ty.clone());
        let one = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: one,
            ty: u16ty.clone(),
            val: 1,
        });
        let next = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: next,
            op: if msd { IrBinOp::Sub } else { IrBinOp::Add },
            mode: ArithMode::Wrapping,
            ty: u16ty.clone(),
            lhs: p,
            rhs: one,
            site_id,
        });
        self.bcd_store(cursor, next, u16ty);
        let byte = self.fresh_val();
        self.emit(IrInst::LoadPtr {
            dst: byte,
            addr: next,
            ty: u8ty.clone(),
            volatile: false,
        });
        self.bcd_store(packed, byte, u8ty.clone());
        let h = self.emit_u8_const(i64::from(msd));
        self.bcd_store(high, h, u8ty);
        self.set_term(Terminator::Goto(cond_bb));
        self.scopes.pop();
        self.cur_bb = exit_bb;
    }
}

impl FnLowerer<'_> {
    pub(super) fn bcd_from_packed(
        &mut self,
        digits: u8,
        bytes: &Expr,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let raw_ty = IrType::Array {
            elem: Box::new(IrType::Int(IntType::U8)),
            len: u32::from(digits).div_ceil(2),
        };
        let expected = IrType::Ref {
            mutable: false,
            inner: Box::new(raw_ty.clone()),
        };
        let (src, ty) = self.lower_expr(bytes, Some(&expected))?;
        if !matches!(ty,IrType::Ref{ref inner,..} if **inner==raw_ty) {
            self.checker.error(
                "BCD from expects a reference to exactly ceil(N/2) packed bytes",
                span,
            );
            return None;
        }
        let slot = self.alloc_local_slot("__bcd_packed_input".into(), raw_ty.clone(), true);
        let snapshot = self.fresh_val();
        self.emit(IrInst::AddrLocal {
            dst: snapshot,
            slot,
        });
        self.emit_aggregate_copy_to_addr(snapshot, src, &raw_ty);
        let ptr = self.bcd_pointer(snapshot, raw_ty.clone());
        let site = self.bcd_site(span);
        let mut body = String::new();
        read_bytes(&mut body, "l", "lhs", digits);
        for i in 0..digits.div_ceil(2) {
            let valid = if digits % 2 == 1 && i == digits / 2 {
                format!("l{i}<=9u8")
            } else {
                format!("(l{i}&15u8)<=9u8 && (l{i}>>4u8)<=9u8")
            };
            writeln!(body, "__aun_bcd_valid({valid},site);").unwrap();
        }
        let fid = self.checker.bcd_helper(
            &format!("from_packed_{digits}"),
            "lhs:u16,site:u16",
            "()",
            &body,
            span,
        )?;
        self.bcd_invoke(fid, vec![ptr, site], IrType::Unit);
        let out = self.bcd_out(digits);
        self.emit_aggregate_copy_to_addr(out, snapshot, &raw_ty);
        Some((out, IrType::Bcd { digits }))
    }
}

pub(super) fn expr_has_control_flow(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::If { .. } | ExprKind::Match { .. } | ExprKind::Block(_) => true,
        ExprKind::Binary { lhs, rhs, .. } => {
            expr_has_control_flow(lhs) || expr_has_control_flow(rhs)
        }
        ExprKind::Unary { expr: e, .. }
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::Field { base: e, .. }
        | ExprKind::Deref(e)
        | ExprKind::Ref { expr: e, .. } => expr_has_control_flow(e),
        ExprKind::Index { base, index } => {
            expr_has_control_flow(base) || expr_has_control_flow(index)
        }
        ExprKind::SliceIndex {
            base, start, end, ..
        } => {
            expr_has_control_flow(base)
                || start.as_deref().is_some_and(expr_has_control_flow)
                || end.as_deref().is_some_and(expr_has_control_flow)
        }
        ExprKind::Call { callee, args } => {
            expr_has_control_flow(callee) || args.iter().any(expr_has_control_flow)
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            expr_has_control_flow(receiver) || args.iter().any(expr_has_control_flow)
        }
        _ => false,
    }
}

fn should_unroll_for_bcd(digits: u8, body: &Block) -> bool {
    if digits == 1 {
        return true;
    }
    if digits > 4 {
        return false;
    }
    let mut cost = 0usize;
    for stmt in &body.stmts {
        match stmt {
            Stmt::Let { init, .. } => {
                if expr_has_control_flow(init) {
                    return false;
                }
                cost += 1;
            }
            Stmt::Assign { target, value, .. } => {
                if expr_has_control_flow(target) || expr_has_control_flow(value) {
                    return false;
                }
                cost += 1;
            }
            Stmt::Expr(e) => {
                if expr_has_control_flow(e) {
                    return false;
                }
                cost += 1;
            }
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None, _) => {
                cost += 1;
            }
            Stmt::Return(Some(e), _) => {
                if expr_has_control_flow(e) {
                    return false;
                }
                cost += 1;
            }
            Stmt::While { .. }
            | Stmt::Loop { .. }
            | Stmt::For { .. }
            | Stmt::ForBcd { .. }
            | Stmt::ForPool { .. } => return false,
        }
    }
    if let Some(tail) = &body.tail {
        if expr_has_control_flow(tail) {
            return false;
        }
        cost += 1;
    }
    if digits == 2 { cost <= 4 } else { cost <= 2 }
}

/// Conservative check for whether `block` may mutate `target_name` (or any aliased BCD
/// storage when `target_name` is `None`). Used to elide redundant `bcd_snapshot` copies (#355).
fn block_may_mutate_bcd(block: &Block, target_name: Option<&str>) -> bool {
    fn expr_may_mutate(e: &Expr, target: Option<&str>) -> bool {
        match &e.kind {
            ExprKind::Ref {
                mutable: true,
                expr,
            } => {
                target.is_none()
                    || matches!(&expr.kind, ExprKind::Ident(n) if Some(n.as_str()) == target)
                    || expr_may_mutate(expr, target)
            }
            ExprKind::Ref {
                mutable: false,
                expr,
            }
            | ExprKind::Deref(expr)
            | ExprKind::Unary { expr, .. }
            | ExprKind::Cast { expr, .. }
            | ExprKind::Field { base: expr, .. } => expr_may_mutate(expr, target),
            ExprKind::Binary { lhs, rhs, .. } => {
                expr_may_mutate(lhs, target) || expr_may_mutate(rhs, target)
            }
            ExprKind::Index { base, index } => {
                expr_may_mutate(base, target) || expr_may_mutate(index, target)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                expr_may_mutate(cond, target)
                    || block_may_mutate_bcd(then_block, target)
                    || else_branch
                        .as_ref()
                        .is_some_and(|eb| expr_may_mutate(eb, target))
            }
            ExprKind::Block(b) => block_may_mutate_bcd(b, target),
            ExprKind::ArrayLit(elems) => elems.iter().any(|x| expr_may_mutate(x, target)),
            ExprKind::ArrayRepeat { val, .. } => expr_may_mutate(val, target),
            ExprKind::StructLit { fields, .. } => {
                fields.iter().any(|(_, v)| expr_may_mutate(v, target))
            }
            ExprKind::Match { scrutinee, arms } => {
                expr_may_mutate(scrutinee, target)
                    || arms.iter().any(|(_, body)| expr_may_mutate(body, target))
            }
            ExprKind::IntLit { .. }
            | ExprKind::FixedLit { .. }
            | ExprKind::BoolLit(_)
            | ExprKind::StrLit(_)
            | ExprKind::Ident(_)
            | ExprKind::Path(_) => false,
            _ => true,
        }
    }

    fn assign_hits(lhs: &Expr, target: Option<&str>) -> bool {
        match &lhs.kind {
            ExprKind::Ident(n) => target.is_none() || Some(n.as_str()) == target,
            ExprKind::Deref(_) => true,
            ExprKind::Field { base, .. } | ExprKind::Index { base, .. } => {
                assign_hits(base, target)
            }
            _ => true,
        }
    }

    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { init, .. } => {
                if expr_may_mutate(init, target_name) {
                    return true;
                }
            }
            Stmt::Assign { target, value, .. } => {
                if assign_hits(target, target_name)
                    || expr_may_mutate(target, target_name)
                    || expr_may_mutate(value, target_name)
                {
                    return true;
                }
            }
            Stmt::Expr(e) | Stmt::Return(Some(e), _) => {
                if expr_may_mutate(e, target_name) {
                    return true;
                }
            }
            Stmt::While { cond, body, .. } => {
                if expr_may_mutate(cond, target_name) || block_may_mutate_bcd(body, target_name) {
                    return true;
                }
            }
            Stmt::Loop { body, .. } | Stmt::For { body, .. } | Stmt::ForPool { body, .. } => {
                if block_may_mutate_bcd(body, target_name) {
                    return true;
                }
            }
            Stmt::ForBcd { value, body, .. } => {
                if expr_may_mutate(value, target_name) || block_may_mutate_bcd(body, target_name) {
                    return true;
                }
            }
            Stmt::Break(_) | Stmt::Continue(_) | Stmt::Return(None, _) => {}
        }
    }
    block
        .tail
        .as_ref()
        .is_some_and(|e| expr_may_mutate(e, target_name))
}
