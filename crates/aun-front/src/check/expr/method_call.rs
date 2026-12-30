use super::super::*;

impl<'a> FnLowerer<'a> {
    pub(super) fn lower_method_call_expr(&mut self, expr: &Expr) -> Option<(ValueId, IrType)> {
        match &expr.kind {
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                // Built-in sequential byte-stream cursor methods (#189).
                if let ExprKind::Ident(var_name) = &receiver.kind
                    && let Some(var) = self.lookup_var(var_name)
                    && let Some(&(rem_slot, is_cursor_mut)) = self.cursor_locals.get(&var.slot)
                {
                    return self.lower_cursor_method(
                        var_name,
                        var.slot,
                        rem_slot,
                        var.mutable,
                        is_cursor_mut,
                        method,
                        args,
                        expr.span,
                    );
                }
                if method == "transit" && self.match_view_for_expr(receiver).is_some() {
                    return self.lower_match_transit(receiver, args, expr.span);
                }
                // Check receiver type (handle machine & pool methods by address!)
                // A reference-valued receiver such as `pool.get_mut(h)` already is the address
                // of its target. Other values are kept so they are evaluated only once.
                let is_const_ident = matches!(
                    &receiver.kind,
                    ExprKind::Ident(name)
                        if self.lookup_var(name).is_none()
                            && self.checker.consts.contains_key(name)
                );
                let mut value = None;
                let place = if !is_const_ident
                    && matches!(
                        receiver.kind,
                        ExprKind::Ident(_)
                            | ExprKind::Field { .. }
                            | ExprKind::Index { .. }
                            | ExprKind::Deref(_)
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
                        IrType::Bcd { digits } => {
                            return self.bcd_method(raddr, digits, method, args, expr.span);
                        }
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
                            // Dynamic transition: `ball.transit(StateB { ... })` or `ball.transit(StateB)`
                            if method == "transit" {
                                if !rmut {
                                    self.checker.error(
                                        "cannot call `.transit()` on immutable machine",
                                        expr.span,
                                    );
                                    return None;
                                }
                                if mdef.strict_transitions {
                                    self.checker.error(
                                        format!("dynamic `.transit()` is forbidden on `#[strict_transitions]` machine `{}`", mdef.name),
                                        expr.span,
                                    );
                                    return None;
                                }
                                if args.len() != 1 {
                                    self.checker.error(
                                        "`.transit()` expects 1 target state argument",
                                        expr.span,
                                    );
                                    return None;
                                }
                                let (tname, tfields) = match &args[0].kind {
                                    ExprKind::Ident(n) => (n.clone(), &[][..]),
                                    ExprKind::Path(segs) => (segs.join("::"), &[][..]),
                                    ExprKind::StructLit { name, fields, .. } => {
                                        (name.clone(), fields.as_slice())
                                    }
                                    _ => {
                                        self.checker.error(
                                            "expected state initializer in `.transit(...)`",
                                            args[0].span,
                                        );
                                        return None;
                                    }
                                };
                                let Some(raw_target) = mdef.states.iter().find(|s| s.name == tname)
                                else {
                                    self.checker.error(
                                        format!(
                                            "unknown state `{tname}` for machine `{}`",
                                            mdef.name
                                        ),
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
                                // `self.transit(...)` in a handler of a state that is left.
                                let ends_handler = matches!(&receiver.kind, ExprKind::Ident(n) if n == "self")
                                    && self.machine_ctx.is_some_and(|(_, sid, _)| {
                                        sid.is_some_and(|s| {
                                            s == to_leaf || !mdef.is_ancestor(s, to_leaf)
                                        })
                                    });
                                if ends_handler {
                                    self.unwind_bank_scopes(0);
                                }
                                self.emit(IrInst::StateTransition {
                                    machine_addr: raddr,
                                    machine_id: mid,
                                    from_state: None,
                                    to_state: to_leaf,
                                    field_vals,
                                    site_id,
                                });
                                if ends_handler {
                                    self.emit_transit_return(expr.span);
                                    return Some((0, IrType::Never));
                                }
                                return Some((0, IrType::Unit));
                            }
                            // Shared machine method `Machine::method`
                            let shared_name = format!("{}::{method}", mdef.name);
                            if let Some(sig) = self.checker.fn_sigs.get(&shared_name).cloned() {
                                let mtail =
                                    Span::new(expr.span.file_id, receiver.span.end, expr.span.end);
                                self.record_sig_ref(
                                    mtail,
                                    &sig,
                                    crate::semantic::RefSpanKind::MemberTail,
                                );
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
                                    self.emit_call(
                                        IrInst::Call {
                                            dst: None,
                                            func: sig.id,
                                            args: call_args,
                                            site_id: None,
                                        },
                                        sig.id,
                                        expr.span,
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
                                        args: call_args,
                                        site_id: None,
                                    },
                                    sig.id,
                                    expr.span,
                                );
                                return Some((dst.unwrap_or(0), sig.ret_ty));
                            }
                            // #820: If `receiver` is a narrowed `match` view (e.g. `match G { B(s) => s.only_b() }`)
                            // and every leaf state in that state's subtree resolves `method` to the same
                            // concrete implementation `fid`, emit a direct `IrInst::Call` instead of
                            // `IrInst::StateDispatch` so single-state methods avoid dispatch stubs & SMC tables.
                            let narrowed_fid: Option<u32> = if let Some((vmid, sid, _, _)) =
                                self.match_view_for_expr(receiver)
                                && vmid == mid
                            {
                                let leaf_ids: Vec<u8> = if mdef.states[sid as usize].is_leaf {
                                    vec![sid]
                                } else {
                                    mdef.states
                                        .iter()
                                        .filter(|st| st.is_leaf && mdef.is_ancestor(sid, st.id))
                                        .map(|st| st.id)
                                        .collect()
                                };
                                let mut resolved: Option<u32> = None;
                                let mut all_same = !leaf_ids.is_empty();
                                for lid in leaf_ids {
                                    let fid_opt =
                                        mdef.ancestors(lid).into_iter().rev().find_map(|a| {
                                            mdef.states[a as usize].methods.get(method).copied()
                                        });
                                    match (resolved, fid_opt) {
                                        (_, None) => {
                                            all_same = false;
                                            break;
                                        }
                                        (None, Some(f)) => resolved = Some(f),
                                        (Some(prev), Some(f)) if prev != f => {
                                            all_same = false;
                                            break;
                                        }
                                        _ => {}
                                    }
                                }
                                if all_same { resolved } else { None }
                            } else {
                                None
                            };
                            if let Some(fid) = narrowed_fid {
                                let req_banks = self.checker.program.functions[fid as usize]
                                    .requires_banks
                                    .clone();
                                for req_bank in &req_banks {
                                    self.check_bank_mapped(
                                        req_bank,
                                        &format!("calling `{method}`"),
                                        expr.span,
                                    );
                                }
                                if self.checker.program.functions[fid as usize].requires_di
                                    && !self.irq_disabled
                                {
                                    self.checker.error(
                                        format!(
                                            "interrupt safety violation: calling `{method}` requires `di` (use `critical {{ ... }}`, `with bank(...)`, or an ISR)"
                                        ),
                                        expr.span,
                                    );
                                }
                                let (ret_ty, is_sret) = if let Some((_, agg_ty)) =
                                    self.checker.fn_sret.get(&fid)
                                {
                                    (agg_ty.clone(), true)
                                } else {
                                    (
                                        self.checker.program.functions[fid as usize].ret_ty.clone(),
                                        false,
                                    )
                                };
                                let mut call_args =
                                    Vec::with_capacity(1 + args.len() + usize::from(is_sret));
                                call_args.push(raddr);
                                for arg in args {
                                    let (av, _) = self.lower_expr(arg, None)?;
                                    call_args.push(av);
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
                                    call_args.push(ret_addr);
                                    self.emit_call(
                                        IrInst::Call {
                                            dst: None,
                                            func: fid,
                                            args: call_args,
                                            site_id: None,
                                        },
                                        fid,
                                        expr.span,
                                    );
                                    return Some((ret_addr, ret_ty));
                                }
                                let dst = if ret_ty == IrType::Unit {
                                    None
                                } else {
                                    Some(self.fresh_val())
                                };
                                self.emit_call(
                                    IrInst::Call {
                                        dst,
                                        func: fid,
                                        args: call_args,
                                        site_id: None,
                                    },
                                    fid,
                                    expr.span,
                                );
                                return Some((dst.unwrap_or(0), ret_ty));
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
                            let mut disp_args =
                                Vec::with_capacity(args.len() + usize::from(is_sret));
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
                                        self.checker.error(
                                            "cannot call `.alloc()` on immutable pool",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error(
                                            "`pool.alloc(init)` expects 1 argument",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let (init_val, init_ty) =
                                        self.lower_expr(&args[0], Some(&elem))?;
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
                                        let tmp = self.alloc_local(
                                            "__pool_init".into(),
                                            init_ty.clone(),
                                            true,
                                        );
                                        self.emit(IrInst::StoreLocal {
                                            slot: tmp,
                                            val: init_val,
                                            ty: init_ty,
                                        });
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
                                    let alloc_elem_size =
                                        if soa_info.is_some() { 0 } else { elem_size };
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
                                        self.emit(IrInst::ConstInt {
                                            dst: none,
                                            ty: handle_ty.clone(),
                                            val: 255,
                                        });
                                        let valid = self.fresh_val();
                                        let site_id = self.checker.program.intern_site(expr.span);
                                        self.emit(IrInst::BinOp {
                                            dst: valid,
                                            op: IrBinOp::Ne,
                                            mode: ArithMode::Wrapping,
                                            ty: handle_ty.clone(),
                                            lhs: dst,
                                            rhs: none,
                                            site_id,
                                        });
                                        let ok = self.new_block();
                                        let fail = self.new_block();
                                        self.set_term(Terminator::Branch {
                                            cond: valid,
                                            then_bb: ok,
                                            else_bb: fail,
                                        });
                                        self.cur_bb = fail;
                                        self.emit(IrInst::Panic {
                                            code: PanicCode::InvalidHandle,
                                            site_id,
                                        });
                                        self.set_term(Terminator::Unreachable);
                                        self.cur_bb = ok;
                                        if let Some(soa) = soa_info {
                                            self.emit_soa_scatter_init(
                                                &soa, dst, init_addr, site_id,
                                            );
                                        }
                                    } else if let Some(soa) = soa_info {
                                        let site_id = self.checker.program.intern_site(expr.span);
                                        let none = self.fresh_val();
                                        self.emit(IrInst::ConstInt {
                                            dst: none,
                                            ty: handle_ty.clone(),
                                            val: 255,
                                        });
                                        let valid = self.fresh_val();
                                        self.emit(IrInst::BinOp {
                                            dst: valid,
                                            op: IrBinOp::Ne,
                                            mode: ArithMode::Wrapping,
                                            ty: handle_ty.clone(),
                                            lhs: dst,
                                            rhs: none,
                                            site_id,
                                        });
                                        let scatter_bb = self.new_block();
                                        let done_bb = self.new_block();
                                        self.set_term(Terminator::Branch {
                                            cond: valid,
                                            then_bb: scatter_bb,
                                            else_bb: done_bb,
                                        });
                                        self.cur_bb = scatter_bb;
                                        self.emit_soa_scatter_init(&soa, dst, init_addr, site_id);
                                        self.set_term(Terminator::Goto(done_bb));
                                        self.cur_bb = done_bb;
                                    }
                                    return Some((dst, handle_ty));
                                }
                                "free" => {
                                    if !rmut {
                                        self.checker.error(
                                            "cannot call `.free()` on immutable pool",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error(
                                            "`pool.free(handle)` expects 1 argument",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let expected_h = IrType::Handle(elem.clone());
                                    let (hval, hty) =
                                        self.lower_expr(&args[0], Some(&expected_h))?;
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
                                        self.checker.error(
                                            "cannot call `.get_mut()` on immutable pool",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    if args.len() != 1 {
                                        self.checker.error(
                                            "`pool.get(handle)` expects 1 argument",
                                            expr.span,
                                        );
                                        return None;
                                    }
                                    let expected_h = IrType::Handle(elem.clone());
                                    let (hval, hty) =
                                        self.lower_expr(&args[0], Some(&expected_h))?;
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
                                        self.checker
                                            .error("`queue.len()` expects 0 arguments", expr.span);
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
                            let mangled = format!("{name}::{method}", name = sdef.name);
                            if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                                let mtail =
                                    Span::new(expr.span.file_id, receiver.span.end, expr.span.end);
                                self.record_sig_ref(
                                    mtail,
                                    &sig,
                                    crate::semantic::RefSpanKind::MemberTail,
                                );
                                if let Some(IrType::Ref {
                                    mutable: self_mut, ..
                                }) = sig.params.first()
                                {
                                    let exclude_slot = self.direct_ref_var_slot(receiver);
                                    let mut recv_places = self.extract_place_paths(receiver);
                                    for p in &mut recv_places {
                                        p.mutable = *self_mut;
                                        self.check_active_borrow_conflict(
                                            p,
                                            expr.span,
                                            exclude_slot,
                                        );
                                    }
                                    // Check pairwise AD-3 aliasing between receiver and call args.
                                    let mut all_borrows: Vec<(Vec<BorrowPlace>, Span)> = Vec::new();
                                    if !recv_places.is_empty() {
                                        all_borrows.push((recv_places, receiver.span));
                                    }
                                    for a in args {
                                        let ps = self.extract_borrow_places(a);
                                        if !ps.is_empty() {
                                            all_borrows.push((ps, a.span));
                                        }
                                    }
                                    for i in 0..all_borrows.len() {
                                        for j in (i + 1)..all_borrows.len() {
                                            if all_borrows[i].0.iter().any(|pi| {
                                                all_borrows[j]
                                                    .0
                                                    .iter()
                                                    .any(|pj| pi.conflicts_with(pj))
                                            }) {
                                                let root = &all_borrows[i].0[0].root;
                                                self.checker.error(
                                                    format!(
                                                        "aliasing violation: conflicting borrow of `{root}` in method call (AD-3)"
                                                    ),
                                                    all_borrows[j].1,
                                                );
                                            }
                                        }
                                    }
                                }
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
                                return self.lower_fn_ptr_call(fp_val, *sig_id, args, expr.span);
                            }
                        }
                        IrType::Enum { ref name, repr } => {
                            let tname = name.clone();
                            let mangled = format!("{tname}::{method}");
                            if let Some(sig) = self.checker.fn_sigs.get(&mangled).cloned() {
                                let mtail =
                                    Span::new(expr.span.file_id, receiver.span.end, expr.span.end);
                                self.record_sig_ref(
                                    mtail,
                                    &sig,
                                    crate::semantic::RefSpanKind::MemberTail,
                                );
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
                            let mtail =
                                Span::new(expr.span.file_id, receiver.span.end, expr.span.end);
                            self.record_sig_ref(
                                mtail,
                                &sig,
                                crate::semantic::RefSpanKind::MemberTail,
                            );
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
                            let mtail =
                                Span::new(expr.span.file_id, receiver.span.end, expr.span.end);
                            self.record_sig_ref(
                                mtail,
                                &sig,
                                crate::semantic::RefSpanKind::MemberTail,
                            );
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
                            let len_ty = if *len > u32::from(u16::MAX) {
                                IrType::Int(IntType::U32)
                            } else {
                                IrType::Int(IntType::U16)
                            };
                            let dst = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst,
                                ty: len_ty.clone(),
                                val: *len as i64,
                            });
                            return Some((dst, len_ty));
                        }
                        IrType::Ref { inner, .. }
                            if matches!(inner.as_ref(), IrType::Array { .. }) =>
                        {
                            let IrType::Array { len, .. } = inner.as_ref() else {
                                unreachable!();
                            };
                            let len_ty = if *len > u32::from(u16::MAX) {
                                IrType::Int(IntType::U32)
                            } else {
                                IrType::Int(IntType::U16)
                            };
                            let dst = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst,
                                ty: len_ty.clone(),
                                val: *len as i64,
                            });
                            return Some((dst, len_ty));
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
                        let ptr_int = if self.checker.program.data_layout().pointer_bytes == 4 {
                            IntType::U32
                        } else {
                            IntType::U16
                        };
                        return Some((rval, IrType::Int(ptr_int)));
                    }
                }
                if matches!(rty, IrType::FnPtr(_)) && method == "addr" && args.is_empty() {
                    let ptr_int = if self.checker.program.data_layout().pointer_bytes == 4 {
                        IntType::U32
                    } else {
                        IntType::U16
                    };
                    return Some((rval, IrType::Int(ptr_int)));
                }
                self.checker.error(
                    format!("unknown method `{method}` on type `{rty:?}`"),
                    expr.span,
                );
                None
            }
            _ => unreachable!("unexpected expr kind in lower_method_call_expr"),
        }
    }
}

impl<'a> FnLowerer<'a> {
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
    pub(super) fn lower_subslice(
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
                                format!("cannot sub-slice reference to non-array type `{other:?}`"),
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
                                format!("cannot sub-slice reference to non-array type `{other:?}`"),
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
                (base_const_len.map(|n| n as u16), base_len_val)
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
            self.checker
                .error(format!("sub-slice start ({s}) exceeds end ({e})"), span);
            return None;
        }
        if let Some(blen) = base_const_len {
            if let Some(s) = const_start
                && u32::from(s) > blen
            {
                self.checker.error(
                    format!("sub-slice start ({s}) exceeds array length ({blen})"),
                    span,
                );
                return None;
            }
            if let Some(e) = const_end
                && u32::from(e) > blen
            {
                self.checker.error(
                    format!("sub-slice end ({e}) exceeds array length ({blen})"),
                    span,
                );
                return None;
            }
        }

        // Materialize runtime `start_val` / `end_val` only when needed.
        let materialize_opt_u16 =
            |this: &mut Self, c: Option<u16>, v: Option<ValueId>| -> ValueId {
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
        if !(end_bounds_checked || const_end.is_some() && base_const_len.is_some()) {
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
                    self.checker
                        .error("sub-slice byte offset overflows u16", span);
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
                // When both bounds fit in `u8` (e.g. `&mut buf[pos..]` on a <=255-byte
                // array with `pos: u8`), `sv <= ev <= 255` is already checked above, so
                // computing `ev - sv` in `u8` and zero-extending avoids a 16-bit subtract
                // and lets downstream passes narrow `Cursor`/`CursorMut` `rem` to `u8` (#246).
                let u8_of = |func: &IrFunction,
                             c: Option<u16>,
                             v: Option<ValueId>|
                 -> Option<Result<u8, ValueId>> {
                    if let Some(cv) = c {
                        return u8::try_from(cv).ok().map(Ok);
                    }
                    let val = v?;
                    for bb in &func.blocks {
                        for inst in &bb.insts {
                            if let IrInst::Cast {
                                dst,
                                val: src,
                                from_ty: IrType::Int(IntType::U8),
                                to_ty: IrType::Int(IntType::U16),
                            } = inst
                                && *dst == val
                            {
                                return Some(Err(*src));
                            }
                        }
                    }
                    None
                };
                if let (Some(s8), Some(e8)) = (
                    u8_of(self.func(), const_start, start_val_opt),
                    u8_of(self.func(), const_end, end_val_opt),
                ) {
                    let u8t = IrType::Int(IntType::U8);
                    let sv8 = match s8 {
                        Ok(c) => {
                            let d = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst: d,
                                ty: u8t.clone(),
                                val: c as i64,
                            });
                            d
                        }
                        Err(v) => v,
                    };
                    let ev8 = match e8 {
                        Ok(c) => {
                            let d = self.fresh_val();
                            self.emit(IrInst::ConstInt {
                                dst: d,
                                ty: u8t.clone(),
                                val: c as i64,
                            });
                            d
                        }
                        Err(v) => v,
                    };
                    let d8 = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: d8,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: ev8,
                        rhs: sv8,
                        site_id,
                    });
                    let d = self.fresh_val();
                    self.emit(IrInst::Cast {
                        dst: d,
                        val: d8,
                        from_ty: u8t,
                        to_ty: u16t,
                    });
                    d
                } else {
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

    #[allow(clippy::too_many_arguments)]
    fn lower_cursor_method(
        &mut self,
        var_name: &str,
        ptr_slot: SlotId,
        rem_slot: SlotId,
        var_mut: bool,
        is_cursor_mut: bool,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<(ValueId, IrType)> {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let ptr_ty = IrType::Ref {
            mutable: is_cursor_mut,
            inner: Box::new(u8t.clone()),
        };
        let site_id = self.checker.program.intern_site(span);

        let emit_bounds_gt_zero = |this: &mut Self| -> ValueId {
            let rem = this.fresh_val();
            this.emit(IrInst::LoadLocal {
                dst: rem,
                slot: rem_slot,
                ty: u16t.clone(),
            });
            let zero = this.fresh_val();
            this.emit(IrInst::ConstInt {
                dst: zero,
                ty: u16t.clone(),
                val: 0,
            });
            let ok = this.fresh_val();
            this.emit(IrInst::BinOp {
                dst: ok,
                op: IrBinOp::Gt,
                mode: ArithMode::Wrapping,
                ty: u16t.clone(),
                lhs: rem,
                rhs: zero,
                site_id,
            });
            this.emit(IrInst::Assert {
                cond: ok,
                kind: AssertKind::Bounds,
                site_id,
            });
            rem
        };

        match method {
            "peek_u8" => {
                if !args.is_empty() {
                    self.checker.error("`.peek_u8()` takes no arguments", span);
                    return None;
                }
                let _rem = emit_bounds_gt_zero(self);
                let ptr = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: ptr,
                    slot: ptr_slot,
                    ty: ptr_ty,
                });
                let dst = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst,
                    addr: ptr,
                    ty: u8t.clone(),
                    volatile: false,
                });
                Some((dst, u8t))
            }
            "next_u8" => {
                if !args.is_empty() {
                    self.checker.error("`.next_u8()` takes no arguments", span);
                    return None;
                }
                if !var_mut {
                    self.checker.error(
                        format!(
                            "cannot call `.next_u8()` on immutable cursor `{var_name}` (declare with `let mut`)"
                        ),
                        span,
                    );
                }
                let rem = emit_bounds_gt_zero(self);
                let ptr = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: ptr,
                    slot: ptr_slot,
                    ty: ptr_ty.clone(),
                });
                let dst = self.fresh_val();
                self.emit(IrInst::LoadPtr {
                    dst,
                    addr: ptr,
                    ty: u8t.clone(),
                    volatile: false,
                });
                let next_ptr = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: next_ptr,
                    base: ptr,
                    byte_offset: 1,
                });
                self.emit(IrInst::StoreLocal {
                    slot: ptr_slot,
                    val: next_ptr,
                    ty: ptr_ty,
                });
                let one = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one,
                    ty: u16t.clone(),
                    val: 1,
                });
                let next_rem = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_rem,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: rem,
                    rhs: one,
                    site_id,
                });
                self.emit(IrInst::StoreLocal {
                    slot: rem_slot,
                    val: next_rem,
                    ty: u16t,
                });
                Some((dst, u8t))
            }
            "write_u8" => {
                if !is_cursor_mut {
                    self.checker.error(
                        "cannot call `.write_u8()` on read-only `Cursor` (use `CursorMut`)",
                        span,
                    );
                }
                if !var_mut {
                    self.checker.error(
                        format!(
                            "cannot call `.write_u8()` on immutable cursor `{var_name}` (declare with `let mut`)"
                        ),
                        span,
                    );
                }
                if args.len() != 1 {
                    self.checker.error(
                        format!(
                            "`.write_u8()` expects 1 `u8` argument, found {}",
                            args.len()
                        ),
                        span,
                    );
                    return None;
                }
                let (v, vt) = self.lower_expr(&args[0], Some(&u8t))?;
                let final_v =
                    if let Some((cv, _)) = self.coerce_value(v, vt.clone(), &u8t, args[0].span) {
                        cv
                    } else {
                        self.checker.error(
                            format!("`.write_u8()` expects `u8`, found `{vt:?}`"),
                            args[0].span,
                        );
                        v
                    };
                let rem = emit_bounds_gt_zero(self);
                let ptr = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: ptr,
                    slot: ptr_slot,
                    ty: ptr_ty.clone(),
                });
                self.emit(IrInst::StorePtr {
                    addr: ptr,
                    val: final_v,
                    ty: u8t,
                    volatile: false,
                });
                let next_ptr = self.fresh_val();
                self.emit(IrInst::FieldAddr {
                    dst: next_ptr,
                    base: ptr,
                    byte_offset: 1,
                });
                self.emit(IrInst::StoreLocal {
                    slot: ptr_slot,
                    val: next_ptr,
                    ty: ptr_ty,
                });
                let one = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: one,
                    ty: u16t.clone(),
                    val: 1,
                });
                let next_rem = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_rem,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: rem,
                    rhs: one,
                    site_id,
                });
                self.emit(IrInst::StoreLocal {
                    slot: rem_slot,
                    val: next_rem,
                    ty: u16t,
                });
                Some((0, IrType::Unit))
            }
            "skip" => {
                if !var_mut {
                    self.checker.error(
                        format!(
                            "cannot call `.skip()` on immutable cursor `{var_name}` (declare with `let mut`)"
                        ),
                        span,
                    );
                }
                if args.len() != 1 {
                    self.checker.error(
                        format!("`.skip()` expects 1 integer argument, found {}", args.len()),
                        span,
                    );
                    return None;
                }
                let (n_val, n_ty) = self.lower_expr(&args[0], Some(&u16t))?;
                let n_u16 = match n_ty {
                    IrType::Int(IntType::U16) => n_val,
                    IrType::Int(IntType::U8) => {
                        let c = self.fresh_val();
                        self.emit(IrInst::Cast {
                            dst: c,
                            val: n_val,
                            from_ty: u8t,
                            to_ty: u16t.clone(),
                        });
                        c
                    }
                    _ => {
                        self.checker.error(
                            format!("`.skip()` expects `u8` or `u16`, found `{n_ty:?}`"),
                            args[0].span,
                        );
                        return None;
                    }
                };
                let rem = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: rem,
                    slot: rem_slot,
                    ty: u16t.clone(),
                });
                let ok = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: ok,
                    op: IrBinOp::Le,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: n_u16,
                    rhs: rem,
                    site_id,
                });
                self.emit(IrInst::Assert {
                    cond: ok,
                    kind: AssertKind::Bounds,
                    site_id,
                });
                let ptr = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: ptr,
                    slot: ptr_slot,
                    ty: ptr_ty.clone(),
                });
                let next_ptr = self.fresh_val();
                self.emit(IrInst::IndexAddr {
                    dst: next_ptr,
                    base: ptr,
                    index: n_u16,
                    elem_size: 1,
                    len: 0,
                    site_id,
                });
                self.emit(IrInst::StoreLocal {
                    slot: ptr_slot,
                    val: next_ptr,
                    ty: ptr_ty,
                });
                let next_rem = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst: next_rem,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: rem,
                    rhs: n_u16,
                    site_id,
                });
                self.emit(IrInst::StoreLocal {
                    slot: rem_slot,
                    val: next_rem,
                    ty: u16t,
                });
                Some((0, IrType::Unit))
            }
            "remaining" => {
                if !args.is_empty() {
                    self.checker
                        .error("`.remaining()` takes no arguments", span);
                    return None;
                }
                let rem = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: rem,
                    slot: rem_slot,
                    ty: u16t.clone(),
                });
                Some((rem, u16t))
            }
            "is_empty" => {
                if !args.is_empty() {
                    self.checker.error("`.is_empty()` takes no arguments", span);
                    return None;
                }
                let rem = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: rem,
                    slot: rem_slot,
                    ty: u16t.clone(),
                });
                let zero = self.fresh_val();
                self.emit(IrInst::ConstInt {
                    dst: zero,
                    ty: u16t.clone(),
                    val: 0,
                });
                let dst = self.fresh_val();
                self.emit(IrInst::BinOp {
                    dst,
                    op: IrBinOp::Eq,
                    mode: ArithMode::Wrapping,
                    ty: u16t,
                    lhs: rem,
                    rhs: zero,
                    site_id,
                });
                Some((dst, IrType::Bool))
            }
            _ => {
                let kind = if is_cursor_mut { "CursorMut" } else { "Cursor" };
                self.checker
                    .error(format!("unknown method `{method}` on `{kind}`"), span);
                None
            }
        }
    }
}
