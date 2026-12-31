use super::super::*;

impl<'a> FnLowerer<'a> {
    pub(super) fn lower_call_expr(
        &mut self,
        expr: &Expr,
        expected: Option<&IrType>,
    ) -> Option<(ValueId, IrType)> {
        match &expr.kind {
            ExprKind::Call { callee, args } => {
                // Check second-class borrow aliasing across call arguments (AD-3),
                // resolving local reference aliases (`let r = &mut a; f(r, &mut a)`).
                let arg_borrows: Vec<(Vec<BorrowPlace>, Span)> = args
                    .iter()
                    .filter_map(|a| {
                        let ps = self.extract_borrow_places(a);
                        (!ps.is_empty()).then_some((ps, a.span))
                    })
                    .collect();
                for i in 0..arg_borrows.len() {
                    for j in (i + 1)..arg_borrows.len() {
                        if let Some(conflict) = arg_borrows[i]
                            .0
                            .iter()
                            .find(|pi| arg_borrows[j].0.iter().any(|pj| pi.conflicts_with(pj)))
                        {
                            self.checker.error(
                                format!(
                                    "aliasing violation: conflicting borrow of `{}` in function call (AD-3)",
                                    conflict.root
                                ),
                                arg_borrows[j].1,
                            );
                        }
                    }
                }

                // Built-in port I/O intrinsics: io_out(port, val) / io_in(port)
                if let ExprKind::Ident(name) = &callee.kind {
                    if matches!(
                        name.as_str(),
                        "__aun_bcd_byte_add"
                            | "__aun_bcd_byte_sub"
                            | "__aun_bcd_chain_add"
                            | "__aun_bcd_chain_sub"
                            | "__aun_bcd_shift_left"
                            | "__aun_bcd_shift_right"
                            | "__aun_bcd_valid"
                            | "__aun_bcd_overflow"
                    ) {
                        return self.bcd_intrinsic(name, args, expr.span);
                    }
                    if name == "reset_value" || name == "exit_value" {
                        if name == "exit_value" && self.unsafe_depth == 0 {
                            self.checker.error(
                                "`exit_value` is unsafe and requires an `unsafe { ... }` block or `unsafe fn` (E009)",
                                expr.span,
                            );
                        }
                        if args.len() != 1 {
                            self.checker.error(
                                format!("`{name}()` expects exactly 1 `&mut T` argument"),
                                expr.span,
                            );
                            return None;
                        }
                        let (ptr, pty) = self.lower_expr(&args[0], None)?;
                        let inner_ty = match pty {
                            IrType::Ref {
                                mutable: true,
                                inner,
                            } => *inner,
                            other => {
                                self.checker.error(
                                    format!(
                                        "`{name}()` requires a `&mut T` argument, found `{other:?}`"
                                    ),
                                    args[0].span,
                                );
                                return None;
                            }
                        };
                        if let Some(exit_fid) = self.checker.ensure_type_exit_fn(&inner_ty) {
                            self.emit(IrInst::Call {
                                dst: None,
                                func: exit_fid,
                                args: vec![ptr],
                                site_id: None,
                            });
                        }
                        if name == "reset_value" {
                            self.emit_default_bytes_to_addr(ptr, &inner_ty, expr.span);
                        }
                        return Some((0, IrType::Unit));
                    }
                    if matches!(name.as_str(), "ctz" | "clz" | "popcnt") {
                        return self.lower_bit_intrinsic(name, args, expr.span);
                    }
                    if name == "hash_u32" {
                        return self.lower_hash_u32_intrinsic(args, expr.span);
                    }
                    if name == "likely" || name == "unlikely" {
                        if args.len() != 1 {
                            self.checker.error(
                                format!("`{name}()` expects exactly 1 `bool` argument"),
                                expr.span,
                            );
                            return None;
                        }
                        let (val, ty) = self.lower_expr(&args[0], Some(&IrType::Bool))?;
                        if ty != IrType::Bool {
                            self.checker
                                .error(format!("`{name}()` argument must be `bool`"), args[0].span);
                            return None;
                        }
                        return Some((val, IrType::Bool));
                    }
                    if name == "recursion_budget_ok" {
                        if !args.is_empty() {
                            self.checker
                                .error("`recursion_budget_ok()` takes no arguments", expr.span);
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
                        let arch = self
                            .checker
                            .program
                            .target
                            .as_ref()
                            .and_then(|t| t.resolved_arch().ok());
                        if let Some(a) = arch
                            && !matches!(a, TargetArch::Z80 | TargetArch::Mcs51 | TargetArch::I8086)
                        {
                            self.checker.error(
                                "`io_out` is only supported on `z80`, `mcs51`, and `i8086` targets",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 2 {
                            self.checker
                                .error("`io_out` expects 2 arguments (port, val: u8)", expr.span);
                            return None;
                        }
                        let u8t = IrType::Int(IntType::U8);
                        let port_ty = if arch == Some(TargetArch::I8086) {
                            IrType::Int(IntType::U16)
                        } else {
                            u8t.clone()
                        };
                        if arch == Some(TargetArch::Mcs51) {
                            match self.checker.eval_const_expr(&args[0], &u8t) {
                                Some(v) if (0x80..=0xFF).contains(&v) => {}
                                Some(v) => {
                                    self.checker.error(
                                        format!(
                                            "on `mcs51`, `io_out` SFR address must be in `0x80..=0xFF`, got `0x{v:02X}`"
                                        ),
                                        args[0].span,
                                    );
                                    return None;
                                }
                                None => {
                                    self.checker.error(
                                        "on `mcs51`, `io_out` SFR address must be a compile-time constant in `0x80..=0xFF`",
                                        args[0].span,
                                    );
                                    return None;
                                }
                            }
                        }
                        let (p, _) = self.lower_expr(&args[0], Some(&port_ty))?;
                        let (v, _) = self.lower_expr(&args[1], Some(&u8t))?;
                        self.emit(IrInst::PortOut { port: p, val: v });
                        return Some((0, IrType::Unit));
                    }
                    if name == "io_in" {
                        let arch = self
                            .checker
                            .program
                            .target
                            .as_ref()
                            .and_then(|t| t.resolved_arch().ok());
                        if let Some(a) = arch
                            && !matches!(a, TargetArch::Z80 | TargetArch::Mcs51 | TargetArch::I8086)
                        {
                            self.checker.error(
                                "`io_in` is only supported on `z80`, `mcs51`, and `i8086` targets",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 1 {
                            self.checker
                                .error("`io_in` expects 1 argument (port)", expr.span);
                            return None;
                        }
                        let u8t = IrType::Int(IntType::U8);
                        let port_ty = if arch == Some(TargetArch::I8086) {
                            IrType::Int(IntType::U16)
                        } else {
                            u8t.clone()
                        };
                        if arch == Some(TargetArch::Mcs51) {
                            match self.checker.eval_const_expr(&args[0], &u8t) {
                                Some(v) if (0x80..=0xFF).contains(&v) => {}
                                Some(v) => {
                                    self.checker.error(
                                        format!(
                                            "on `mcs51`, `io_in` SFR address must be in `0x80..=0xFF`, got `0x{v:02X}`"
                                        ),
                                        args[0].span,
                                    );
                                    return None;
                                }
                                None => {
                                    self.checker.error(
                                        "on `mcs51`, `io_in` SFR address must be a compile-time constant in `0x80..=0xFF`",
                                        args[0].span,
                                    );
                                    return None;
                                }
                            }
                        }
                        let (p, _) = self.lower_expr(&args[0], Some(&port_ty))?;
                        let dst = self.fresh_val();
                        self.emit(IrInst::PortIn { dst, port: p });
                        return Some((dst, u8t));
                    }
                    if name == "io_bit_out" {
                        let arch = self
                            .checker
                            .program
                            .target
                            .as_ref()
                            .and_then(|t| t.resolved_arch().ok());
                        if let Some(a) = arch
                            && a != TargetArch::Mcs51
                        {
                            self.checker.error(
                                "`io_bit_out` is only supported on bit-addressable I/O targets such as `mcs51`",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 3 {
                            self.checker.error(
                                "`io_bit_out` expects 3 arguments (addr: u8, bit: u8, val: bool)",
                                expr.span,
                            );
                            return None;
                        }
                        let u8t = IrType::Int(IntType::U8);
                        if arch == Some(TargetArch::Mcs51) {
                            match self.checker.eval_const_expr(&args[0], &u8t) {
                                Some(v) if (0x80..=0xFF).contains(&v) && v % 8 == 0 => {}
                                Some(v) => {
                                    self.checker.error(
                                        format!(
                                            "on `mcs51`, `io_bit_out` SFR address must be bit-addressable (0x80..=0xFF and divisible by 8), got `0x{v:02X}`"
                                        ),
                                        args[0].span,
                                    );
                                    return None;
                                }
                                None => {
                                    self.checker.error(
                                        "on `mcs51`, `io_bit_out` SFR address must be a compile-time constant",
                                        args[0].span,
                                    );
                                    return None;
                                }
                            }
                            match self.checker.eval_const_expr(&args[1], &u8t) {
                                Some(b) if (0..=7).contains(&b) => {}
                                Some(b) => {
                                    self.checker.error(
                                        format!(
                                            "`io_bit_out` bit index must be in `0..=7`, got `{b}`"
                                        ),
                                        args[1].span,
                                    );
                                    return None;
                                }
                                None => {
                                    self.checker.error(
                                        "on `mcs51`, `io_bit_out` bit index must be a compile-time constant in `0..=7`",
                                        args[1].span,
                                    );
                                    return None;
                                }
                            }
                        }
                        let (p, _) = self.lower_expr(&args[0], Some(&u8t))?;
                        let (b, _) = self.lower_expr(&args[1], Some(&u8t))?;
                        let (v, vty) = self.lower_expr(&args[2], Some(&IrType::Bool))?;
                        if vty != IrType::Bool {
                            self.checker.error(
                                format!("`io_bit_out` value must be `bool`, found `{vty:?}`"),
                                args[2].span,
                            );
                            return None;
                        }
                        self.emit(IrInst::PortBitOut {
                            port: p,
                            bit: b,
                            val: v,
                        });
                        return Some((0, IrType::Unit));
                    }
                    if name == "io_bit_in" {
                        let arch = self
                            .checker
                            .program
                            .target
                            .as_ref()
                            .and_then(|t| t.resolved_arch().ok());
                        if let Some(a) = arch
                            && a != TargetArch::Mcs51
                        {
                            self.checker.error(
                                "`io_bit_in` is only supported on bit-addressable I/O targets such as `mcs51`",
                                expr.span,
                            );
                            return None;
                        }
                        if args.len() != 2 {
                            self.checker.error(
                                "`io_bit_in` expects 2 arguments (addr: u8, bit: u8)",
                                expr.span,
                            );
                            return None;
                        }
                        let u8t = IrType::Int(IntType::U8);
                        if arch == Some(TargetArch::Mcs51) {
                            match self.checker.eval_const_expr(&args[0], &u8t) {
                                Some(v) if (0x80..=0xFF).contains(&v) && v % 8 == 0 => {}
                                Some(v) => {
                                    self.checker.error(
                                        format!(
                                            "on `mcs51`, `io_bit_in` SFR address must be bit-addressable (0x80..=0xFF and divisible by 8), got `0x{v:02X}`"
                                        ),
                                        args[0].span,
                                    );
                                    return None;
                                }
                                None => {
                                    self.checker.error(
                                        "on `mcs51`, `io_bit_in` SFR address must be a compile-time constant",
                                        args[0].span,
                                    );
                                    return None;
                                }
                            }
                            match self.checker.eval_const_expr(&args[1], &u8t) {
                                Some(b) if (0..=7).contains(&b) => {}
                                Some(b) => {
                                    self.checker.error(
                                        format!(
                                            "`io_bit_in` bit index must be in `0..=7`, got `{b}`"
                                        ),
                                        args[1].span,
                                    );
                                    return None;
                                }
                                None => {
                                    self.checker.error(
                                        "on `mcs51`, `io_bit_in` bit index must be a compile-time constant in `0..=7`",
                                        args[1].span,
                                    );
                                    return None;
                                }
                            }
                        }
                        let (p, _) = self.lower_expr(&args[0], Some(&u8t))?;
                        let (b, _) = self.lower_expr(&args[1], Some(&u8t))?;
                        let dst = self.fresh_val();
                        self.emit(IrInst::PortBitIn {
                            dst,
                            port: p,
                            bit: b,
                        });
                        return Some((dst, IrType::Bool));
                    }
                    if name == "delay_cycles" {
                        if args.len() != 1 {
                            self.checker.error(
                                "`delay_cycles` expects 1 compile-time constant argument (cycles)",
                                expr.span,
                            );
                            return None;
                        }
                        match self
                            .checker
                            .eval_const_expr(&args[0], &IrType::Int(IntType::U32))
                        {
                            Some(n) if (0..=65535).contains(&n) => {
                                self.emit(IrInst::DelayCycles { cycles: n as u32 });
                                return Some((0, IrType::Unit));
                            }
                            Some(n) => {
                                self.checker.error(
                                    format!(
                                        "`delay_cycles({n})` cycle count must be in `0..=65535`"
                                    ),
                                    args[0].span,
                                );
                                return None;
                            }
                            None => {
                                self.checker.error(
                                    "`delay_cycles` requires a compile-time constant integer argument",
                                    args[0].span,
                                );
                                return None;
                            }
                        }
                    }
                    if matches!(
                        name.as_str(),
                        "mem_read_u8"
                            | "mem_read_u8_volatile"
                            | "mem_read_u16"
                            | "mem_read_u16_volatile"
                            | "mem_read_u32"
                            | "mem_read_u32_volatile"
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
                        let read_ty = if name.starts_with("mem_read_u32") {
                            IrType::Int(IntType::U32)
                        } else if name.starts_with("mem_read_u16") {
                            IrType::Int(IntType::U16)
                        } else {
                            IrType::Int(IntType::U8)
                        };
                        let ptr_int = if self.checker.program.data_layout().pointer_bytes == 4 {
                            IntType::U32
                        } else {
                            IntType::U16
                        };
                        if args.len() != 1 {
                            let ptr_name = if ptr_int == IntType::U32 {
                                "u32"
                            } else {
                                "u16"
                            };
                            self.checker.error(
                                format!("`{name}` expects 1 argument (addr: {ptr_name})"),
                                expr.span,
                            );
                            return None;
                        }
                        let ptr_ty = IrType::Int(ptr_int);
                        let (a, _) = self.lower_expr(&args[0], Some(&ptr_ty))?;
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
                            | "mem_write_u32"
                            | "mem_write_u32_volatile"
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
                        let val_ty = if name.starts_with("mem_write_u32") {
                            IrType::Int(IntType::U32)
                        } else if name.starts_with("mem_write_u16") {
                            IrType::Int(IntType::U16)
                        } else {
                            IrType::Int(IntType::U8)
                        };
                        let ptr_int = if self.checker.program.data_layout().pointer_bytes == 4 {
                            IntType::U32
                        } else {
                            IntType::U16
                        };
                        if args.len() != 2 {
                            let ptr_name = if ptr_int == IntType::U32 {
                                "u32"
                            } else {
                                "u16"
                            };
                            self.checker.error(
                                format!("`{name}` expects 2 arguments (addr: {ptr_name}, val)"),
                                expr.span,
                            );
                            return None;
                        }
                        let ptr_ty = IrType::Int(ptr_int);
                        let (a, _) = self.lower_expr(&args[0], Some(&ptr_ty))?;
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
                            self.checker.error(
                                "`addr_of` expects 1 lvalue or function argument",
                                expr.span,
                            );
                            return None;
                        }
                        let ptr_int = if self.checker.program.data_layout().pointer_bytes == 4 {
                            IntType::U32
                        } else {
                            IntType::U16
                        };
                        let ptr_ty = IrType::Int(ptr_int);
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
                                        ty: ptr_ty.clone(),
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
                            return Some((dst, ptr_ty));
                        }
                        let (addr, _, _) = self.lower_lvalue(&args[0])?;
                        return Some((addr, ptr_ty));
                    }

                    if self
                        .lookup_var(name)
                        .is_some_and(|v| matches!(v.ty, IrType::FnPtr(_)))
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

                    let state_sig = self
                        .machine_ctx
                        .and_then(|(m, s, _)| s.map(|id| (m, id)))
                        .or_else(|| self.func().owner_state)
                        .and_then(|(mid, sid)| {
                            let mdef = &self.checker.program.machines[mid as usize];
                            for anc in mdef.ancestors(sid).into_iter().rev() {
                                if let Some(mangled) =
                                    self.checker.state_fns.get(&(mid, anc, name.clone()))
                                    && let Some(sig) = self.checker.fn_sigs.get(mangled)
                                {
                                    return Some(sig.clone());
                                }
                            }
                            None
                        });
                    let Some(sig) = state_sig.or_else(|| self.checker.fn_sigs.get(name).cloned())
                    else {
                        if matches!(name.as_str(), "udiv_u64_u32" | "sdiv_i64_i32") {
                            let is_signed = name == "sdiv_i64_i32";
                            if args.len() != 3 {
                                self.checker.error(
                                    format!("`{name}()` expects exactly 3 arguments (hi, lo, d)"),
                                    expr.span,
                                );
                                return None;
                            }
                            let u32t = IrType::Int(IntType::U32);
                            let i32t = IrType::Int(IntType::I32);
                            let expected_tys = if is_signed {
                                [i32t.clone(), u32t.clone(), i32t.clone()]
                            } else {
                                [u32t.clone(), u32t.clone(), u32t.clone()]
                            };
                            let mut lowered_args = Vec::with_capacity(3);
                            for (arg, exp_ty) in args.iter().zip(&expected_tys) {
                                let (v, ty) = self.lower_expr(arg, Some(exp_ty))?;
                                if &ty != exp_ty {
                                    self.checker.error(
                                        format!(
                                            "`{name}()` argument type mismatch: expected `{exp_ty:?}`, got `{ty:?}`"
                                        ),
                                        arg.span,
                                    );
                                    return None;
                                }
                                lowered_args.push(v);
                            }
                            let fid = if is_signed {
                                self.checker.ensure_sdiv_i64_i32_fn()
                            } else {
                                self.checker.ensure_udiv_u64_u32_fn()
                            };
                            let ret_ty = if is_signed { i32t } else { u32t };
                            let dst = self.fresh_val();
                            self.emit(IrInst::Call {
                                dst: Some(dst),
                                func: fid,
                                args: lowered_args,
                                site_id: None,
                            });
                            return Some((dst, ret_ty));
                        }
                        if self.checker.state_fns.keys().any(|(_, _, n)| n == name) {
                            self.checker.error(
                                format!(
                                    "state-scoped private function `{name}` is not accessible from this state/context"
                                ),
                                expr.span,
                            );
                        } else {
                            self.checker
                                .error(format!("undefined function `{name}`"), expr.span);
                        }
                        return None;
                    };
                    self.record_sig_ref(callee.span, &sig, crate::semantic::RefSpanKind::Exact);
                    return self.lower_fn_sig_call(name, sig, Vec::new(), args, 0, expr.span);
                }

                // Fixed-point / FnPtr / VolatileRef constructor path: q8_8::from_raw(x) / SfxFn::from_raw(x) / Machine::new()
                if let ExprKind::Path(segs) = &callee.kind
                    && segs.len() == 2
                {
                    if segs[1] == "from_raw"
                        && let Some((alias_ty, _)) =
                            self.checker.type_aliases.get(&segs[0]).cloned()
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
                        let ptr_int = if self.checker.program.data_layout().pointer_bytes == 4 {
                            IntType::U32
                        } else {
                            IntType::U16
                        };
                        let ptr_name = if ptr_int == IntType::U32 {
                            "u32"
                        } else {
                            "u16"
                        };
                        if args.len() != 1 {
                            self.checker.error(
                                format!(
                                    "`{}::from_raw` expects 1 `{ptr_name}` address argument",
                                    segs[0]
                                ),
                                expr.span,
                            );
                            return None;
                        }
                        let ptr_ty = IrType::Int(ptr_int);
                        let (av, at) = self.lower_expr(&args[0], Some(&ptr_ty))?;
                        if at != ptr_ty {
                            self.checker.error(
                                format!(
                                    "`{}::from_raw` expects `{ptr_name}`, found `{at:?}`",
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
                        self.record_sig_ref(
                            callee.span,
                            &sig,
                            crate::semantic::RefSpanKind::PathTail,
                        );
                        return self.lower_fn_sig_call(
                            &mangled,
                            sig,
                            Vec::new(),
                            args,
                            0,
                            expr.span,
                        );
                    }
                    if segs[1] == "from_u8"
                        && let Some(&(repr, _)) = self.checker.enums.get(&head)
                    {
                        if args.len() != 1 {
                            self.checker.error(
                                format!("`{head}::from_u8` expects 1 `u8` argument"),
                                expr.span,
                            );
                            return None;
                        }
                        let u8t = IrType::Int(IntType::U8);
                        let (val, ty) = self.lower_expr(&args[0], Some(&u8t))?;
                        if ty != u8t {
                            self.checker.error(
                                format!("`{head}::from_u8` expects `u8`, found `{ty:?}`"),
                                args[0].span,
                            );
                            return None;
                        }
                        return self.emit_enum_from_int(
                            val,
                            IntType::U8,
                            &head,
                            repr,
                            CastMode::Checked,
                            expr.span,
                        );
                    }
                    if segs[1] == "from_raw" {
                        let target_ty = self.checker.resolve_type(
                            &TypeExpr::Named(segs[0].clone()),
                            expr.span,
                            false,
                        );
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
                            // The state ID is the first byte of the tag on every target.
                            let tag_addr = self.fresh_val();
                            self.emit(IrInst::FieldAddr {
                                dst: tag_addr,
                                base: base_addr,
                                byte_offset: mdef.tag_offset,
                            });
                            let init_tag = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst: init_tag,
                                ty: IrType::Int(IntType::U8),
                                val: mdef.initial_state as i64,
                            });
                            self.emit(IrInst::StorePtr {
                                addr: tag_addr,
                                val: init_tag,
                                ty: IrType::Int(IntType::U8),
                                volatile: false,
                            });
                        }
                        // Call initial state's ancestor chain `on_enter` hooks top-down.
                        for anc_id in mdef.ancestors(mdef.initial_state) {
                            if let Some(enter_fn) =
                                mdef.states.get(anc_id as usize).and_then(|s| s.on_enter)
                            {
                                self.emit(IrInst::Call {
                                    dst: None,
                                    func: enter_fn,
                                    args: vec![base_addr],
                                    site_id: None,
                                });
                            }
                        }
                        return Some((base_addr, IrType::Machine(mid)));
                    }
                }

                if let Some((fp_val, IrType::FnPtr(sig_id))) = self.lower_expr(callee, None) {
                    return self.lower_fn_ptr_call(fp_val, sig_id, args, expr.span);
                }

                self.checker.error("unsupported call target", expr.span);
                None
            }
            _ => unreachable!("unexpected expr kind in lower_call_expr"),
        }
    }
}

impl<'a> FnLowerer<'a> {
    pub(in crate::check) fn lower_fn_sig_call(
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
        let req_banks = self.checker.program.functions[sig.id as usize]
            .requires_banks
            .clone();
        for req_bank in &req_banks {
            self.check_bank_mapped(req_bank, &format!("calling `{name}`"), span);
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
            let ret_slot = self.alloc_local_slot("__sret_tmp".into(), sig.ret_ty.clone(), true);
            let ret_addr = self.fresh_val();
            self.emit(IrInst::AddrLocal {
                dst: ret_addr,
                slot: ret_slot,
            });
            arg_vals.push(ret_addr);
            self.emit_call(
                IrInst::Call {
                    dst: None,
                    func: sig.id,
                    args: arg_vals,
                    site_id: None,
                },
                sig.id,
                span,
            );
            return Some((ret_addr, sig.ret_ty));
        }
        let dst = if sig.ret_ty == IrType::Unit {
            None
        } else {
            Some(self.fresh_val())
        };
        self.emit_call(
            IrInst::Call {
                dst,
                func: sig.id,
                args: arg_vals,
                site_id: None,
            },
            sig.id,
            span,
        );
        if let (Some(d), Some(rr)) = (dst, sig.ret_range) {
            self.val_ranges.insert(d, rr);
        }
        Some((dst.unwrap_or(0), sig.ret_ty))
    }

    fn reg_clobber_bits(regs: &[String]) -> u32 {
        let mut mask = 0u32;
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
                "a'" => mask |= 1 << 10,
                "f'" => mask |= 1 << 11,
                "af'" => mask |= (1 << 10) | (1 << 11),
                "b'" => mask |= 1 << 12,
                "c'" => mask |= 1 << 13,
                "bc'" => mask |= (1 << 12) | (1 << 13),
                "d'" => mask |= 1 << 14,
                "e'" => mask |= 1 << 15,
                "de'" => mask |= (1 << 14) | (1 << 15),
                "h'" => mask |= 1 << 16,
                "l'" => mask |= 1 << 17,
                "hl'" => mask |= (1 << 16) | (1 << 17),
                "all" => mask |= 0x0003_FFFF,
                _ => {}
            }
        }
        mask
    }

    pub(in crate::check) fn lower_fn_as_fn_ptr(
        &mut self,
        name: &str,
        fn_sig: &FnSig,
        sig_id: u32,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        self.checker.record_stack_check(fn_sig.clone(), sig_id);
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

        // Regular Aun `fn`: verify it matches the target's indirect ABI for `FnPtr`.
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
        let target_arch = self
            .checker
            .program
            .target
            .as_ref()
            .map(|t| t.arch.as_str())
            .unwrap_or("z80");
        if target_arch == "z80" {
            if fn_sig.params.len() > 2 {
                self.checker.error(
                    format!(
                        "Aun function `{name}` with {} parameters cannot be coerced to function pointer on `z80` (max 2 register parameters)",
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
                                "`pub fn {name}` with (2B, 1B) parameters uses SDCC stack passing for param 1 and cannot be coerced to register-passed function pointer"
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
                            format!(
                                "Aun function `{name}` return type `{:?}` is not register-returned",
                                fn_sig.ret_ty
                            ),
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
        } else {
            for (i, (fty, (tty, _))) in fn_sig.params.iter().zip(target.params.iter()).enumerate() {
                if fty != tty {
                    self.checker.error(
                        format!(
                            "parameter {i} of `{name}` (`{fty:?}`) does not match function pointer type (`{tty:?}`)"
                        ),
                        span,
                    );
                    return None;
                }
            }
            let expected_ret = (fn_sig.ret_ty != IrType::Unit).then_some(&fn_sig.ret_ty);
            let target_ret = target.ret.as_ref().map(|(tt, _)| tt);
            if expected_ret != target_ret {
                self.checker.error(
                    format!(
                        "return type of `{name}` (`{expected_ret:?}`) does not match function pointer type (`{target_ret:?}`)"
                    ),
                    span,
                );
                return None;
            }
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
        for b in &ir_fn.requires_banks {
            if !target.requires_banks.iter().any(|tb| tb == b) {
                self.checker.error(
                    format!(
                        "cannot coerce `requires bank({b})` function `{name}` to function pointer type without `requires bank({b})`"
                    ),
                    span,
                );
                return None;
            }
        }
        if target_arch == "z80"
            && let Some(target_cs) = &target.clobbers
        {
            // Aun functions may clobber caller-saved registers AF, BC, DE, HL (IX is preserved
            // for address-taken functions), plus any Z80 shadow registers explicitly opted in via
            // target `allow_regs(...)` or per-function `#[allow_regs(...)]`.
            let mut needed_regs: Vec<String> =
                vec!["AF".into(), "BC".into(), "DE".into(), "HL".into()];
            if let Some(td) = &self.checker.program.target {
                for r in &td.allow_regs {
                    if aun_ir::backend::is_z80_shadow_reg(r) {
                        needed_regs.push(r.clone());
                    }
                }
            }
            if let Some(f) = self.checker.program.functions.get(fn_sig.id as usize) {
                for r in &f.allow_regs {
                    if aun_ir::backend::is_z80_shadow_reg(r)
                        && !needed_regs.iter().any(|x| x.eq_ignore_ascii_case(r))
                    {
                        needed_regs.push(r.clone());
                    }
                }
            }
            let needed = Self::reg_clobber_bits(&needed_regs);
            let tbits = Self::reg_clobber_bits(target_cs);
            if (needed & !tbits) != 0 {
                self.checker.error(
                    format!(
                        "Aun function `{name}` may clobber `{}`, which must be covered by the function pointer type's `clobbers(...)`",
                        needed_regs.join(", ")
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

    pub(in crate::check) fn lower_fn_ptr_call(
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
        let mut arg_vals = Vec::with_capacity(args.len() + 1);
        for (arg, (expected_ty, reg)) in args.iter().zip(sig.params.iter()) {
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
            let mir_ty = if reg.is_empty() && expected_ty.is_aggregate() {
                IrType::Ref {
                    mutable: false,
                    inner: Box::new(expected_ty.clone()),
                }
            } else {
                expected_ty.clone()
            };
            arg_vals.push((final_val, mir_ty));
        }
        if let Some((rty, rreg)) = &sig.ret
            && rreg.is_empty()
            && rty.is_aggregate()
        {
            let ret_slot = self.alloc_local_slot("__sret_tmp".into(), rty.clone(), true);
            let ret_addr = self.fresh_val();
            self.emit(IrInst::AddrLocal {
                dst: ret_addr,
                slot: ret_slot,
            });
            arg_vals.push((
                ret_addr,
                IrType::Ref {
                    mutable: true,
                    inner: Box::new(rty.clone()),
                },
            ));
            self.emit(IrInst::CallIndirect {
                dst: None,
                addr: fp_val,
                args: arg_vals,
                sig: Some(sig_id),
            });
            return Some((ret_addr, rty.clone()));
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
    pub(super) fn lower_impl_method_call(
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
                        let tmp =
                            self.alloc_local_slot("__recv_tmp".into(), self_ty.clone(), false);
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
                | IrType::U1
                | IrType::Int(_)
                | IrType::Enum { .. }
                | IrType::Fixed { .. }
                | IrType::Handle(_)
        )
    }

    fn is_array_eq_comparable(&self, ty: &IrType) -> bool {
        Self::is_eq_scalar(ty)
            || matches!(ty, IrType::Struct(sid) if self.checker.bit_structs.contains_key(sid))
            || matches!(ty, IrType::Array { elem, .. } if self.is_array_eq_comparable(elem))
    }

    fn array_leaf_count(&self, ty: &IrType) -> usize {
        match ty {
            IrType::Array { elem, len } => {
                (*len as usize).saturating_mul(self.array_leaf_count(elem))
            }
            IrType::Struct(sid) if self.checker.bit_structs.contains_key(sid) => {
                self.checker.program.structs[*sid as usize].size as usize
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

    pub(in crate::check) fn finish_binary_expr(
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
            return self.bcd_binary((lval, digits), (rval, rty), (op, mode), span);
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
        if lty == IrType::U1 {
            return self.lower_u1_binary(lval, rval, op, span);
        }
        if matches!(op, BinOp::RotL | BinOp::RotR) {
            let IrType::Int(it) = lty else {
                self.checker
                    .error("rotation requires an unsigned integer", span);
                return None;
            };
            if it.is_signed() {
                self.checker.error(
                    format!("rotation requires an unsigned integer, found `{it}`"),
                    span,
                );
                return None;
            }
            let val = self.emit_rotate(lval, rval, it, op == BinOp::RotL);
            return Some((val, lty));
        }
        if op == BinOp::Mul
            && matches!(mode, ArithMode::Checked | ArithMode::Wrapping)
            && let IrType::Fixed { base, frac_bits } = lty
            && let Some(&ef_id) = self.checker.fixed_mul_hooks.get(&(base, frac_bits))
        {
            let ef = self.checker.program.externs[ef_id as usize].clone();
            for req_bank in &ef.requires_banks {
                self.check_bank_mapped(
                    req_bank,
                    &format!("calling `#[fixed_mul]` `{}`", ef.name),
                    span,
                );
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
            BinOp::And | BinOp::Or | BinOp::RotL | BinOp::RotR => unreachable!(),
        };
        let res_ty = if is_cmp { IrType::Bool } else { lty.clone() };
        let dst = self.fresh_val();
        let site_id = self.checker.program.intern_site(span);
        let out_range = if !is_cmp
            && let IrType::Int(it) = lty
            && let (Some(lr), Some(rr)) = (self.val_range(lval, &lty), self.val_range(rval, &rty))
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

    pub(in crate::check) fn lower_array_eq_cond_from_lhs(
        &mut self,
        laddr: ValueId,
        (elem, len): (&IrType, u32),
        rhs: &Expr,
        is_ne: bool,
        (then_bb, else_bb): (BlockId, BlockId),
        span: Span,
    ) {
        let arr_ty = IrType::Array {
            elem: Box::new(elem.clone()),
            len,
        };
        if !self.is_array_eq_comparable(elem) {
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
        self.emit_array_eq_cond((laddr, raddr), (elem, len), is_ne, (then_bb, else_bb), span);
    }

    fn emit_array_eq_cond(
        &mut self,
        (laddr, raddr): (ValueId, ValueId),
        (elem, len): (&IrType, u32),
        is_ne: bool,
        (then_bb, else_bb): (BlockId, BlockId),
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
        if len <= 8 && self.array_leaf_count(elem).saturating_mul(len as usize) <= 8 {
            for i in 0..len {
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
                let ra = if i == 0 {
                    raddr
                } else {
                    let a = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: a,
                        base: raddr,
                        byte_offset: (i as u16).wrapping_mul(elem_size),
                    });
                    a
                };
                let next_eq_bb = if i + 1 < len { self.new_block() } else { eq_bb };
                if let IrType::Array {
                    elem: inner,
                    len: inner_len,
                } = elem
                {
                    self.emit_array_eq_cond(
                        (la, ra),
                        (inner, *inner_len),
                        false,
                        (next_eq_bb, ne_bb),
                        span,
                    );
                } else if let IrType::Struct(sid) = elem
                    && self.checker.bit_structs.contains_key(sid)
                {
                    let num_bytes = self.checker.program.structs[*sid as usize].size;
                    self.emit_bits_bytes_eq_cond(
                        (la, ra),
                        (false, false),
                        num_bytes,
                        false,
                        (next_eq_bb, ne_bb),
                        span,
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
            self.emit_array_eq_cond(
                (la, ra),
                (inner, *inner_len),
                false,
                (latch_bb, ne_bb),
                span,
            );
        } else if let IrType::Struct(sid) = elem
            && self.checker.bit_structs.contains_key(sid)
        {
            let num_bytes = self.checker.program.structs[*sid as usize].size;
            self.emit_bits_bytes_eq_cond(
                (la, ra),
                (false, false),
                num_bytes,
                false,
                (latch_bb, ne_bb),
                span,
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

    pub(super) fn lower_array_eq_value_from_lhs(
        &mut self,
        laddr: ValueId,
        elem: &IrType,
        len: u32,
        rhs: &Expr,
        is_ne: bool,
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let res_slot = self.alloc_local("__arr_eq_res".into(), IrType::Bool, true);
        let then_bb = self.new_block();
        let else_bb = self.new_block();
        let join_bb = self.new_block();
        self.lower_array_eq_cond_from_lhs(laddr, (elem, len), rhs, is_ne, (then_bb, else_bb), span);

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
