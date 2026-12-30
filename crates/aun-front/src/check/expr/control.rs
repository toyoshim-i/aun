use super::super::*;

impl<'a> FnLowerer<'a> {
    pub(super) fn lower_control_expr(
        &mut self,
        expr: &Expr,
        expected: Option<&IrType>,
    ) -> Option<(ValueId, IrType)> {
        match &expr.kind {
            ExprKind::StructLit { name, .. } => {
                let resolved = self.checker.resolve_self_name(name).to_string();
                let Some(&sid) = self.checker.struct_ids.get(&resolved) else {
                    self.checker
                        .error(format!("unknown struct `{name}`"), expr.span);
                    return None;
                };
                let sty = IrType::Struct(sid);
                let tmp_slot =
                    self.alloc_local_slot(format!("__struct_tmp_{sid}"), sty.clone(), true);
                let base_addr = self.fresh_val();
                self.emit(IrInst::AddrLocal {
                    dst: base_addr,
                    slot: tmp_slot,
                });
                self.lower_expr_into(expr, base_addr, &sty)?;
                Some((base_addr, sty))
            }
            ExprKind::ArrayLit(elems) => {
                let expected_elem = match expected {
                    Some(IrType::Array { elem, .. }) => Some(elem.as_ref().clone()),
                    _ => None,
                };
                let len = elems.len() as u16;
                let mut lowered = Vec::with_capacity(elems.len());
                let mut elem_ty = expected_elem.clone().unwrap_or(IrType::Int(IntType::U8));
                for (i, e) in elems.iter().enumerate() {
                    let (v, t) = self.lower_expr(
                        e,
                        if i == 0 {
                            expected_elem.as_ref()
                        } else {
                            Some(&elem_ty)
                        },
                    )?;
                    if i == 0 {
                        elem_ty = t;
                    } else if t != elem_ty {
                        self.checker.error(
                            format!("array element type mismatch: `{elem_ty:?}` vs `{t:?}`"),
                            e.span,
                        );
                        return None;
                    }
                    lowered.push(v);
                }
                let arr_ty = IrType::Array {
                    elem: Box::new(elem_ty.clone()),
                    len: u32::from(len),
                };
                let tmp_slot = self.alloc_local_slot("__arr_tmp".into(), arr_ty.clone(), true);
                let base_addr = self.fresh_val();
                self.emit(IrInst::AddrLocal {
                    dst: base_addr,
                    slot: tmp_slot,
                });
                let esize = self.checker.program.type_size(&elem_ty);
                for (i, v) in lowered.into_iter().enumerate() {
                    let eaddr = self.fresh_val();
                    self.emit(IrInst::FieldAddr {
                        dst: eaddr,
                        base: base_addr,
                        byte_offset: (i as u16) * esize,
                    });
                    if elem_ty.is_scalar() {
                        self.emit(IrInst::StorePtr {
                            addr: eaddr,
                            val: v,
                            ty: elem_ty.clone(),
                            volatile: false,
                        });
                    } else {
                        self.emit_aggregate_copy_to_addr(eaddr, v, &elem_ty);
                    }
                }
                Some((base_addr, arr_ty))
            }
            ExprKind::ArrayRepeat { val, len } => {
                let expected_elem = match expected {
                    Some(IrType::Array { elem, .. }) => Some(elem.as_ref().clone()),
                    _ => None,
                };
                let (v, elem_ty) = self.lower_expr(val, expected_elem.as_ref())?;
                let arr_ty = IrType::Array {
                    elem: Box::new(elem_ty.clone()),
                    len: *len,
                };
                let tmp_slot = self.alloc_local_slot("__arr_rep".into(), arr_ty.clone(), true);
                let base_addr = self.fresh_val();
                self.emit(IrInst::AddrLocal {
                    dst: base_addr,
                    slot: tmp_slot,
                });
                let esize = self.checker.program.type_size(&elem_ty);
                self.emit_repeat_into(base_addr, v, &elem_ty, esize, *len);
                Some((base_addr, arr_ty))
            }
            ExprKind::Match { scrutinee, arms } => {
                self.lower_match(scrutinee, arms, expected, expr.span)
            }
            ExprKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                let narrow_cmps = self.extract_const_cmp_narrowings(cond);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                self.lower_cond(
                    cond,
                    then_bb,
                    else_bb,
                    "`if` condition must be `bool`",
                    cond.span,
                );

                let saved_narrow = self.narrowed_locals.clone();
                for &(slot, op, c, cur) in &narrow_cmps {
                    let base = self.narrowed_locals.get(&slot).copied().unwrap_or(cur);
                    if let Some(refined) = IntRange::refine_cmp(base, op, c, true) {
                        self.narrowed_locals.insert(slot, refined);
                    }
                }
                self.cur_bb = then_bb;
                let mut then_val = self.lower_block(then_block, expected);
                let then_end_bb = self.cur_bb;
                let then_falls_through = !self.is_terminated();
                if then_falls_through
                    && let Some(exp) = expected
                    && let Some((v, t)) = then_val.clone()
                    && let Some(coerced) = self.coerce_value(v, t, exp, then_block.span)
                {
                    then_val = Some(coerced);
                }
                let then_range = then_val.as_ref().and_then(|(v, t)| self.val_range(*v, t));
                self.narrowed_locals = saved_narrow.clone();

                let res_ty = if then_falls_through {
                    then_val
                        .as_ref()
                        .map(|(_, t)| t.clone())
                        .unwrap_or(IrType::Unit)
                } else {
                    expected.cloned().unwrap_or(IrType::Unit)
                };
                let res_slot = if res_ty != IrType::Unit && else_branch.is_some() {
                    Some(self.alloc_local("__if_tmp".into(), res_ty.clone(), true))
                } else {
                    None
                };

                if then_falls_through {
                    self.cur_bb = then_end_bb;
                    if let (Some(slot), Some((v, _))) = (res_slot, then_val) {
                        if res_ty.is_scalar() {
                            self.emit(IrInst::StoreLocal {
                                slot,
                                val: v,
                                ty: res_ty.clone(),
                            });
                        } else {
                            self.emit_aggregate_copy_to_local(slot, v, &res_ty);
                        }
                    }
                    self.set_term(Terminator::Goto(join_bb));
                }

                if narrow_cmps.len() == 1
                    && let Some(&(slot, op, c, cur)) = narrow_cmps.first()
                    && let Some(refined) = IntRange::refine_cmp(cur, op, c, false)
                {
                    self.narrowed_locals.insert(slot, refined);
                }
                self.cur_bb = else_bb;
                let mut else_val = else_branch
                    .as_ref()
                    .and_then(|eb| self.lower_expr(eb, Some(&res_ty)));
                if !self.is_terminated()
                    && let Some((v, t)) = else_val.clone()
                    && let Some(coerced) = self.coerce_value(
                        v,
                        t,
                        &res_ty,
                        else_branch.as_ref().map_or(expr.span, |e| e.span),
                    )
                {
                    else_val = Some(coerced);
                }
                let else_range = else_val.as_ref().and_then(|(v, t)| self.val_range(*v, t));
                self.narrowed_locals = saved_narrow;
                if let Some((_, ty)) = &else_val
                    && then_falls_through
                    && *ty != res_ty
                    && *ty != IrType::Never
                {
                    self.checker.error(
                        format!(
                            "if branches have incompatible types: `{}` vs `{}`",
                            fmt_ir_type(&res_ty),
                            fmt_ir_type(ty)
                        ),
                        expr.span,
                    );
                }
                if !self.is_terminated() {
                    if let (Some(slot), Some((v, _))) = (res_slot, else_val) {
                        if res_ty.is_scalar() {
                            self.emit(IrInst::StoreLocal {
                                slot,
                                val: v,
                                ty: res_ty.clone(),
                            });
                        } else {
                            self.emit_aggregate_copy_to_local(slot, v, &res_ty);
                        }
                    }
                    self.set_term(Terminator::Goto(join_bb));
                }

                self.cur_bb = join_bb;
                if let Some(slot) = res_slot {
                    let dst = self.fresh_val();
                    if res_ty.is_scalar() {
                        self.emit(IrInst::LoadLocal {
                            dst,
                            slot,
                            ty: res_ty.clone(),
                        });
                        match (then_range, else_range) {
                            (Some(tr), Some(er)) => {
                                self.val_ranges.insert(dst, tr.union(er));
                            }
                            (Some(r), None) | (None, Some(r)) => {
                                self.val_ranges.insert(dst, r);
                            }
                            (None, None) => {}
                        }
                    } else {
                        self.emit(IrInst::AddrLocal { dst, slot });
                    }
                    Some((dst, res_ty))
                } else {
                    Some((0, IrType::Unit))
                }
            }
            ExprKind::Block(block) => self.lower_block(block, expected),
            ExprKind::WithBank { banks, body } => {
                // #826: Dynamic bank variable from `for plane in [VramB, VramR, VramG]`.
                if banks.len() == 1
                    && let Some((group_name, alts, idx_slot, req_di)) =
                        self.dynamic_bank_vars.get(&banks[0]).cloned()
                {
                    let prev_banks = self
                        .active_banks
                        .get(&group_name)
                        .cloned()
                        .unwrap_or_default();
                    let mut prev_dyn = self.active_dynamic_banks.get(&group_name).cloned();
                    // If nested inside a polymorphic `#[requires(bank(A | B))]` function whose
                    // active bank lives in `__aun_dyn_bank_<group>`, save it before overwriting.
                    if let Some((ref pd_alts, None)) = prev_dyn
                        && let Some(&(gid, _)) = self.checker.dyn_bank_globals.get(&group_name)
                    {
                        let saved_slot = self.alloc_local_slot(
                            format!("__saved_dyn_bank_{group_name}"),
                            IrType::Int(IntType::U8),
                            true,
                        );
                        let g_addr = self.fresh_val();
                        self.emit(IrInst::AddrGlobal {
                            dst: g_addr,
                            global: gid,
                        });
                        let cur_id = self.fresh_val();
                        self.emit(IrInst::LoadPtr {
                            dst: cur_id,
                            addr: g_addr,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        });
                        self.emit(IrInst::StoreLocal {
                            slot: saved_slot,
                            val: cur_id,
                            ty: IrType::Int(IntType::U8),
                        });
                        prev_dyn = Some((pd_alts.clone(), Some((saved_slot, true))));
                    }
                    let prev_di = self.irq_disabled;
                    let needs_di = req_di && !prev_di;
                    if needs_di {
                        self.emit(IrInst::CriticalEnter);
                    }
                    let idx_val = self.fresh_val();
                    self.emit(IrInst::LoadLocal {
                        dst: idx_val,
                        slot: idx_slot,
                        ty: IrType::Int(IntType::U8),
                    });
                    self.emit_dynamic_bank_dispatch(&group_name, &alts, idx_val, false, false);
                    self.active_banks
                        .insert(group_name.clone(), vec![alts.join("|")]);
                    self.active_dynamic_banks
                        .insert(group_name.clone(), (alts, Some((idx_slot, false))));
                    if req_di {
                        self.irq_disabled = true;
                    }
                    self.scope_unwind_stack.push(ScopeUnwindEntry {
                        kind: ScopeUnwindKind::Bank {
                            group: group_name.clone(),
                            prev_banks: prev_banks.clone(),
                            prev_dyn: prev_dyn.clone(),
                            restore_ei: needs_di,
                        },
                        loop_depth: self.loop_stack.len(),
                    });

                    let res = self.lower_block(body, expected);

                    self.scope_unwind_stack.pop();
                    self.active_banks
                        .insert(group_name.clone(), prev_banks.clone());
                    if let Some(pd) = prev_dyn.clone() {
                        self.active_dynamic_banks.insert(group_name.clone(), pd);
                    } else {
                        self.active_dynamic_banks.remove(&group_name);
                    }
                    self.irq_disabled = prev_di;
                    if !self.is_terminated() {
                        if let Some((dyn_alts, dyn_slot)) = prev_dyn {
                            self.emit_restore_dynamic_bank(
                                &group_name,
                                &dyn_alts,
                                dyn_slot,
                                needs_di,
                            );
                        } else {
                            self.emit(IrInst::BankExit {
                                group: group_name.clone(),
                                restore_banks: prev_banks.clone(),
                                restore_ei: needs_di,
                            });
                            if let Some(first) = prev_banks.first() {
                                self.emit_store_dyn_bank_global(&group_name, first);
                            }
                        }
                    }
                    return res.or(Some((0, IrType::Unit)));
                }

                let target = self.checker.program.target.clone();
                let mut found_group: Option<(String, bool)> = None;
                if let Some(t) = target {
                    for bg in &t.bank_groups {
                        if banks.iter().all(|b| bg.banks.iter().any(|d| &d.name == b)) {
                            // Check duplicate or overlapping banks in combination (e.g. HighMainRam + VramAlu)
                            let mut resolved_defs: Vec<&BankDef> = Vec::with_capacity(banks.len());
                            let mut seen_b = std::collections::HashSet::new();
                            for b in banks {
                                if !seen_b.insert(b.as_str()) {
                                    self.checker.error(
                                        format!("duplicate bank `{b}` in `with bank(...)`"),
                                        expr.span,
                                    );
                                }
                                if let Some(def) = bg.banks.iter().find(|d| &d.name == b) {
                                    resolved_defs.push(def);
                                }
                            }
                            for i in 0..resolved_defs.len() {
                                for j in (i + 1)..resolved_defs.len() {
                                    if resolved_defs[i].overlaps(resolved_defs[j]) {
                                        self.checker.error(
                                            format!(
                                                "overlapping banks `{}` and `{}` cannot be mapped simultaneously in `{}`",
                                                resolved_defs[i].name, resolved_defs[j].name, bg.name
                                            ),
                                            expr.span,
                                        );
                                    }
                                }
                            }
                            let mut sorted_req = banks.clone();
                            sorted_req.sort();
                            let has_switch = bg.switches.iter().any(|(combo, _)| {
                                let mut s = combo.clone();
                                s.sort();
                                s == sorted_req
                            });
                            if !has_switch {
                                self.checker.error(
                                    format!(
                                        "bank combination `{}` has no matching `switch` arm in `{}`",
                                        banks.join(" + "),
                                        bg.name
                                    ),
                                    expr.span,
                                );
                            }
                            let req_di = resolved_defs.iter().any(|d| d.requires_di);
                            found_group = Some((bg.name.clone(), req_di));
                            break;
                        }
                    }
                }
                let Some((group_name, req_di)) = found_group else {
                    self.checker.error(
                        format!(
                            "unknown bank combination `{}` in `with bank(...)`",
                            banks.join(" + ")
                        ),
                        expr.span,
                    );
                    return self.lower_block(body, expected);
                };

                let prev_banks = self
                    .active_banks
                    .get(&group_name)
                    .cloned()
                    .unwrap_or_default();
                let mut prev_dyn = self.active_dynamic_banks.remove(&group_name);
                // If temporarily switching away from a polymorphic `#[requires(bank(A | B))]`
                // bank (whose active bank ID is in `__aun_dyn_bank_<group>`), save it in a local
                // slot before writing the new bank ID into the global.
                if let Some((ref pd_alts, None)) = prev_dyn
                    && let Some(&(gid, _)) = self.checker.dyn_bank_globals.get(&group_name)
                {
                    let saved_slot = self.alloc_local_slot(
                        format!("__saved_dyn_bank_{group_name}"),
                        IrType::Int(IntType::U8),
                        true,
                    );
                    let g_addr = self.fresh_val();
                    self.emit(IrInst::AddrGlobal {
                        dst: g_addr,
                        global: gid,
                    });
                    let cur_id = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: cur_id,
                        addr: g_addr,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    });
                    self.emit(IrInst::StoreLocal {
                        slot: saved_slot,
                        val: cur_id,
                        ty: IrType::Int(IntType::U8),
                    });
                    prev_dyn = Some((pd_alts.clone(), Some((saved_slot, true))));
                }
                let prev_di = self.irq_disabled;
                let needs_di = req_di && !prev_di;

                self.emit(IrInst::BankEnter {
                    group: group_name.clone(),
                    banks: banks.clone(),
                    needs_di,
                });
                if banks.len() == 1 {
                    self.emit_store_dyn_bank_global(&group_name, &banks[0]);
                }
                self.active_banks.insert(group_name.clone(), banks.clone());
                if req_di {
                    self.irq_disabled = true;
                }
                self.scope_unwind_stack.push(ScopeUnwindEntry {
                    kind: ScopeUnwindKind::Bank {
                        group: group_name.clone(),
                        prev_banks: prev_banks.clone(),
                        prev_dyn: prev_dyn.clone(),
                        restore_ei: needs_di,
                    },
                    loop_depth: self.loop_stack.len(),
                });

                let res = self.lower_block(body, expected);

                self.scope_unwind_stack.pop();
                self.active_banks
                    .insert(group_name.clone(), prev_banks.clone());
                if let Some(pd) = prev_dyn.clone() {
                    self.active_dynamic_banks.insert(group_name.clone(), pd);
                }
                self.irq_disabled = prev_di;
                if !self.is_terminated() {
                    if let Some((dyn_alts, dyn_slot)) = prev_dyn {
                        self.emit_restore_dynamic_bank(&group_name, &dyn_alts, dyn_slot, needs_di);
                    } else {
                        self.emit(IrInst::BankExit {
                            group: group_name.clone(),
                            restore_banks: prev_banks.clone(),
                            restore_ei: needs_di,
                        });
                        if let Some(first) = prev_banks.first() {
                            self.emit_store_dyn_bank_global(&group_name, first);
                        }
                    }
                }
                res.or(Some((0, IrType::Unit)))
            }
            ExprKind::Critical { body } => {
                let prev_di = self.irq_disabled;
                let needs_di = !prev_di;
                if needs_di {
                    self.emit(IrInst::CriticalEnter);
                    self.irq_disabled = true;
                    self.scope_unwind_stack.push(ScopeUnwindEntry {
                        kind: ScopeUnwindKind::Critical,
                        loop_depth: self.loop_stack.len(),
                    });
                }
                let res = self.lower_block(body, expected);
                if needs_di {
                    self.scope_unwind_stack.pop();
                    self.irq_disabled = prev_di;
                    if !self.is_terminated() {
                        self.emit(IrInst::CriticalExit);
                    }
                }
                res.or(Some((0, IrType::Unit)))
            }
            ExprKind::Unsafe { body } => {
                self.unsafe_depth += 1;
                let res = self.lower_block(body, expected);
                self.unsafe_depth -= 1;
                res.or(Some((0, IrType::Unit)))
            }
            ExprKind::Transit { state_name, fields } => {
                let context = self
                    .match_ctx
                    .map(|(mid, sid, _, _)| {
                        (
                            mid,
                            Some(sid),
                            self.machine_ctx.is_some_and(|(_, _, hook)| hook),
                        )
                    })
                    .or(self.machine_ctx);
                let Some((mid, Some(cur_sid), is_hook)) = context else {
                    self.checker.error(
                        "`transit` requires an `on <State>` handler or narrowed machine match arm",
                        expr.span,
                    );
                    return None;
                };
                if is_hook {
                    self.checker.error(
                        "`transit` is not permitted directly inside `on_enter` or `on_exit`",
                        expr.span,
                    );
                    return None;
                }
                let mdef = self.checker.program.machines[mid as usize].clone();
                let target_name = state_name
                    .strip_prefix(&format!("{}::", mdef.name))
                    .unwrap_or(state_name);
                let Some(raw_target) = mdef.states.iter().find(|s| s.name == target_name) else {
                    self.checker.error(
                        format!(
                            "unknown target state `{state_name}` in machine `{}`",
                            mdef.name
                        ),
                        expr.span,
                    );
                    return None;
                };
                let to_leaf = mdef.resolve_to_leaf(raw_target.id);
                let cur_st = &mdef.states[cur_sid as usize];
                // 100% static transition verification (covering all leaves if `on ParentState`)!
                let mut transition_ok = true;
                let from_name = cur_st.name.clone();
                for sid in cur_st.leaf_range.0..=cur_st.leaf_range.1 {
                    if mdef.states[sid as usize].is_leaf
                        && mdef.is_ancestor(cur_sid, sid)
                        && !mdef.is_transition_allowed(sid, to_leaf)
                    {
                        transition_ok = false;
                        break;
                    }
                }
                if !transition_ok {
                    self.checker.error(
                        format!(
                            "forbidden static state transition `{}: {from_name} -> {state_name}`",
                            mdef.name
                        ),
                        expr.span,
                    );
                    return None;
                }
                let lca = mdef.lca(cur_sid, to_leaf);
                let entered: Vec<u8> = mdef
                    .ancestors(to_leaf)
                    .into_iter()
                    .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                    .collect();
                let field_vals =
                    self.lower_state_payload(&mdef, &entered, state_name, fields, expr.span)?;
                if self.match_ctx.is_some() && self.logical_ret_ty() != IrType::Unit {
                    self.checker.error(
                        "static `transit` in match requires a unit-returning function",
                        expr.span,
                    );
                    return None;
                }
                let self_var = if let Some((mid, _, slot, mutable)) = self.match_ctx {
                    VarInfo {
                        slot,
                        ty: IrType::Ref {
                            mutable,
                            inner: Box::new(IrType::Machine(mid)),
                        },
                        mutable: false,
                        def_id: None,
                    }
                } else {
                    self.lookup_var("self")?
                };
                if !matches!(self_var.ty, IrType::Ref { mutable: true, .. }) {
                    self.checker
                        .error("`transit` requires `&mut self` receiver", expr.span);
                    return None;
                }
                let self_ptr = self.fresh_val();
                self.emit(IrInst::LoadLocal {
                    dst: self_ptr,
                    slot: self_var.slot,
                    ty: self_var.ty,
                });
                let site_id = self.checker.program.intern_site(expr.span);
                // A handler of an ancestor of the target stays active and continues.
                let ends_handler = self.match_ctx.is_some()
                    || cur_sid == to_leaf
                    || !mdef.is_ancestor(cur_sid, to_leaf);
                if ends_handler {
                    self.unwind_bank_scopes(0);
                }
                // Known source state when `cur_sid` is a leaf; `None` if `transit` lives in an `on ParentState` method.
                let known_from = mdef.states[cur_sid as usize].is_leaf.then_some(cur_sid);
                self.emit(IrInst::StateTransition {
                    machine_addr: self_ptr,
                    machine_id: mid,
                    from_state: known_from,
                    to_state: to_leaf,
                    field_vals,
                    site_id,
                });
                // AD-11: `transit` is a diverging expression (`!`) — immediately exit handler!
                if !ends_handler {
                    return Some((0, IrType::Unit));
                }
                self.emit_transit_return(expr.span);
                Some((0, IrType::Never))
            }
            ExprKind::IsState {
                expr: target_expr,
                segments,
            } => {
                let mut resolved_machine: Option<(u32, String, String)> = None;
                for split in (1..segments.len()).rev() {
                    let m_cand = segments[..split].join("::");
                    if let Some(&mid) = self.checker.machine_ids.get(&m_cand) {
                        let s_cand = segments[split..].join("::");
                        resolved_machine = Some((mid, m_cand, s_cand));
                        break;
                    }
                }
                let Some((mid, machine_name, state_name)) = resolved_machine else {
                    self.checker.error(
                        format!("unknown machine `{}` in `is_state!`", segments[0]),
                        expr.span,
                    );
                    return None;
                };
                let Some(st) = self.checker.program.machines[mid as usize]
                    .states
                    .iter()
                    .find(|s| s.name == state_name)
                    .cloned()
                else {
                    self.checker.error(
                        format!("unknown state `{state_name}` in machine `{machine_name}`"),
                        expr.span,
                    );
                    return None;
                };
                let (mut maddr, mut mty, _) = self.lower_lvalue(target_expr)?;
                if let IrType::Ref { mutable, inner } = mty {
                    let loaded = self.fresh_val();
                    self.emit(IrInst::LoadPtr {
                        dst: loaded,
                        addr: maddr,
                        ty: IrType::Ref {
                            mutable,
                            inner: inner.clone(),
                        },
                        volatile: false,
                    });
                    maddr = loaded;
                    mty = *inner;
                }
                if mty != IrType::Machine(mid) {
                    self.checker.error(
                        format!(
                            "`is_state!` target has type `{mty:?}`, expected machine `{machine_name}`"
                        ),
                        target_expr.span,
                    );
                    return None;
                }
                let tag = self.fresh_val();
                self.emit(IrInst::StateTag {
                    dst: tag,
                    machine_addr: maddr,
                    machine_id: mid,
                });
                let site_id = self.checker.program.intern_site(expr.span);
                let dst = if st.leaf_range.0 == st.leaf_range.1 {
                    let expected_tag = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst: expected_tag,
                        ty: IrType::Int(IntType::U8),
                        val: st.leaf_range.0 as i64,
                    });
                    let d = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: d,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Checked,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: expected_tag,
                        site_id,
                    });
                    d
                } else {
                    let lo_v = self.fresh_val();
                    let hi_v = self.fresh_val();
                    self.emit(IrInst::ConstInt {
                        dst: lo_v,
                        ty: IrType::Int(IntType::U8),
                        val: st.leaf_range.0 as i64,
                    });
                    self.emit(IrInst::ConstInt {
                        dst: hi_v,
                        ty: IrType::Int(IntType::U8),
                        val: st.leaf_range.1 as i64,
                    });
                    let ge_lo = self.fresh_val();
                    let le_hi = self.fresh_val();
                    let d = self.fresh_val();
                    self.emit(IrInst::BinOp {
                        dst: ge_lo,
                        op: IrBinOp::Ge,
                        mode: ArithMode::Checked,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: lo_v,
                        site_id,
                    });
                    self.emit(IrInst::BinOp {
                        dst: le_hi,
                        op: IrBinOp::Le,
                        mode: ArithMode::Checked,
                        ty: IrType::Int(IntType::U8),
                        lhs: tag,
                        rhs: hi_v,
                        site_id,
                    });
                    self.emit(IrInst::BinOp {
                        dst: d,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Checked,
                        ty: IrType::Bool,
                        lhs: ge_lo,
                        rhs: le_hi,
                        site_id,
                    });
                    d
                };
                Some((dst, IrType::Bool))
            }
            ExprKind::Assert { cond } => {
                let (cval, cty) = self.lower_expr(cond, Some(&IrType::Bool))?;
                if cty != IrType::Bool {
                    self.checker
                        .error("`assert!` condition must be `bool`", cond.span);
                }
                let site_id = self.checker.program.intern_site(expr.span);
                self.emit(IrInst::Assert {
                    cond: cval,
                    site_id,
                    kind: AssertKind::User,
                });
                Some((0, IrType::Unit))
            }
            ExprKind::ConstAssert { cond, message } => {
                match self.checker.eval_const_expr(cond, &IrType::Bool) {
                    Some(v) if v != 0 => {}
                    Some(_) => {
                        let msg = message
                            .clone()
                            .unwrap_or_else(|| "compile-time assertion failed".to_string());
                        self.checker
                            .error(format!("const_assert! failed: {msg}"), expr.span);
                    }
                    None => {
                        self.checker.error(
                            "`const_assert!` condition must be a compile-time constant expression",
                            cond.span,
                        );
                    }
                }
                Some((0, IrType::Unit))
            }
            ExprKind::IfConst {
                cond,
                then_block,
                else_branch,
            } => {
                let Some(val) = self.checker.eval_const_expr(cond, &IrType::Bool) else {
                    self.checker.error(
                        "`if const` condition must be a compile-time constant expression",
                        cond.span,
                    );
                    return None;
                };
                if val != 0 {
                    self.lower_block(then_block, expected)
                        .or(Some((0, IrType::Unit)))
                } else if let Some(eb) = else_branch {
                    self.lower_expr(eb, expected).or(Some((0, IrType::Unit)))
                } else {
                    Some((0, IrType::Unit))
                }
            }
            ExprKind::TypeIntrinsic { name, ty } => match name.as_str() {
                "sizeof" => {
                    let resolved = self.checker.resolve_type(ty, expr.span, false);
                    let sz = i64::from(self.checker.program.type_size_u32(&resolved));
                    let dst = self.fresh_val();
                    let rty = IrType::Int(IntType::U16);
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: rty.clone(),
                        val: sz,
                    });
                    self.val_ranges.insert(dst, IntRange::singleton(sz));
                    Some((dst, rty))
                }
                "enum_count" => {
                    let resolved = self.checker.resolve_type(ty, expr.span, false);
                    let count = match resolved {
                        IrType::Enum { name: ename, .. } => self
                            .checker
                            .enums
                            .get(&ename)
                            .map(|(_, variants)| variants.len() as i64)
                            .unwrap_or(0),
                        other => {
                            self.checker.error(
                                format!(
                                    "`enum_count::<E>()` requires an enum type, found `{other:?}`"
                                ),
                                expr.span,
                            );
                            return None;
                        }
                    };
                    let dst = self.fresh_val();
                    let rty = IrType::Int(IntType::U16);
                    self.emit(IrInst::ConstInt {
                        dst,
                        ty: rty.clone(),
                        val: count,
                    });
                    self.val_ranges.insert(dst, IntRange::singleton(count));
                    Some((dst, rty))
                }
                "enum_is_dense_zero" => {
                    let resolved = self.checker.resolve_type(ty, expr.span, false);
                    let dense = match resolved {
                        IrType::Enum { name: ename, .. } => self.checker.is_enum_dense_zero(&ename),
                        other => {
                            self.checker.error(
                                format!(
                                    "`enum_is_dense_zero::<E>()` requires an enum type, found `{other:?}`"
                                ),
                                expr.span,
                            );
                            return None;
                        }
                    };
                    let dst = self.fresh_val();
                    self.emit(IrInst::ConstBool { dst, val: dense });
                    Some((dst, IrType::Bool))
                }
                "default" => {
                    let resolved = self.checker.resolve_type(ty, expr.span, false);
                    self.emit_default_value(&resolved, expr.span)
                }
                other => {
                    self.checker
                        .error(format!("unknown type intrinsic `{other}`"), expr.span);
                    None
                }
            },
            ExprKind::InlineAsm {
                template,
                inputs,
                outputs,
                clobbers,
            } => {
                // #508: `{N}` names the N-th `in`/`out` operand (source order). A pinned
                // operand is replaced by its register name; a register-class operand
                // (`in(reg)`) becomes `{%N}` for the backend to fill in.
                let template = {
                    let ops: Vec<&AsmOperand> = inputs.iter().chain(outputs.iter()).collect();
                    let mut out = String::with_capacity(template.len());
                    let mut rest = template.as_str();
                    while let Some(i) = rest.find('{') {
                        out.push_str(&rest[..i]);
                        let after = &rest[i + 1..];
                        if let Some(tail) = after.strip_prefix('{') {
                            out.push_str("{{");
                            rest = tail;
                            continue;
                        }
                        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
                        if digits > 0 && after[digits..].starts_with('}') {
                            let n: usize = after[..digits].parse().unwrap_or(usize::MAX);
                            match ops.iter().find(|o| o.pos == n) {
                                Some(o) if o.reg.eq_ignore_ascii_case("reg") => {
                                    out.push_str(&format!("{{{{%{n}}}}}"));
                                }
                                Some(o) => out.push_str(&o.reg.to_ascii_lowercase()),
                                // Without operands `{N}` keeps its old meaning (a constant
                                // interpolation).
                                None if ops.is_empty() => out.push_str(&format!("{{{n}}}")),
                                None => self.checker.error(
                                    format!("`asm!` template refers to operand {{{n}}}, but there is no operand {n}"),
                                    expr.span,
                                ),
                            }
                            rest = &after[digits + 1..];
                            continue;
                        }
                        out.push('{');
                        rest = after;
                    }
                    out.push_str(rest);
                    out
                };
                let resolved_template = self.resolve_asm_template(&template, expr.span);
                let target_arch = self
                    .checker
                    .program
                    .target
                    .as_ref()
                    .and_then(|t| t.resolved_arch().ok())
                    .unwrap_or(aun_ir::TargetArch::Z80);
                // Returns allowed operand byte sizes for `r` on the current target ISA.
                let reg_allowed = |r: &str, tsz: u16| -> Result<(), String> {
                    if r == "reg" {
                        return match target_arch {
                            aun_ir::TargetArch::Pi32v2 if matches!(tsz, 1 | 2 | 4) => Ok(()),
                            aun_ir::TargetArch::Pi32v2 => Err(format!(
                                "`asm!` pi32v2 register-class operand expects a 1-, 2-, or 4-byte scalar operand, got {tsz} byte(s)"
                            )),
                            _ => Err(
                                "register-class `asm!` operands (`in(reg)` / `out(reg)`) are only supported on pi32v2; name a register instead"
                                    .to_string(),
                            ),
                        };
                    }
                    match target_arch {
                        aun_ir::TargetArch::Arm => match r {
                            "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" | "r8"
                            | "r10" | "r11" | "r12" => {
                                if matches!(tsz, 1 | 2 | 4) {
                                    Ok(())
                                } else {
                                    Err(format!(
                                        "`asm!` ARM register `{r}` expects a 1-, 2-, or 4-byte scalar operand, got {tsz} byte(s)"
                                    ))
                                }
                            }
                            _ => Err(format!(
                                "unsupported ARM `asm!` register `{r}` (use `r0`..`r8`, `r10`..`r12`; `r9` is reserved for Uchiguri state base)"
                            )),
                        },
                        aun_ir::TargetArch::Aarch64 => {
                            let is_w = r.strip_prefix('w').and_then(|n| n.parse::<u8>().ok());
                            let is_x = r.strip_prefix('x').and_then(|n| n.parse::<u8>().ok());
                            if let Some(n) = is_w
                                && (n <= 15 || n == 17 || n == 18)
                            {
                                if matches!(tsz, 1 | 2 | 4) {
                                    Ok(())
                                } else {
                                    Err(format!(
                                        "`asm!` AArch64 32-bit register `{r}` expects a 1-, 2-, or 4-byte operand, got {tsz} byte(s)"
                                    ))
                                }
                            } else if let Some(n) = is_x
                                && (n <= 15 || n == 17 || n == 18)
                            {
                                if matches!(tsz, 1 | 2 | 4 | 8) {
                                    Ok(())
                                } else {
                                    Err(format!(
                                        "`asm!` AArch64 64-bit register `{r}` expects a 1-, 2-, 4-, or 8-byte operand, got {tsz} byte(s)"
                                    ))
                                }
                            } else {
                                Err(format!(
                                    "unsupported AArch64 `asm!` register `{r}` (use caller-saved `w0`..`w15`/`w17`..`w18` or `x0`..`x15`/`x17`..`x18`)"
                                ))
                            }
                        }
                        aun_ir::TargetArch::Pi32v2 => match r {
                            "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" | "r8" | "r9"
                            | "r10" | "r11" | "r12" | "r13" | "r14" => {
                                if matches!(tsz, 1 | 2 | 4) {
                                    Ok(())
                                } else {
                                    Err(format!(
                                        "`asm!` pi32v2 register `{r}` expects a 1-, 2-, or 4-byte scalar operand, got {tsz} byte(s)"
                                    ))
                                }
                            }
                            _ => Err(format!(
                                "unsupported pi32v2 `asm!` register `{r}` (use `r0`..`r14`; `r15` is reserved for Uchiguri state base)"
                            )),
                        },
                        aun_ir::TargetArch::Wasm32 => Err(
                            "WebAssembly (`wasm32`) does not support register-bound `asm!` operands"
                                .to_string(),
                        ),
                        aun_ir::TargetArch::Z80 => {
                            let rw = match r {
                                "a" | "b" | "c" | "d" | "e" | "h" | "l" => Some(1),
                                "bc" | "de" | "hl" | "ix" | "iy" => Some(2),
                                "hlde" | "dehl" => Some(4),
                                _ => None,
                            };
                            match rw {
                                None => Err(format!("unsupported `asm!` register `{r}`")),
                                Some(w) if w != tsz => Err(format!(
                                    "`asm!` register `{r}` is {w} byte(s), but operand has size {tsz} byte(s)"
                                )),
                                Some(_) => Ok(()),
                            }
                        }
                        aun_ir::TargetArch::Mcs51 => {
                            let rw = match r {
                                "a" | "acc" | "b" | "r0" | "r1" | "r2" | "r3" | "r4" | "r5"
                                | "r6" | "r7" => Some(1),
                                "dptr" => Some(2),
                                _ => None,
                            };
                            match rw {
                                None => Err(format!(
                                    "unsupported MCS-51 `asm!` register `{r}` (use `a`/`acc`, `b`, `r0`..`r7`, or `dptr`)"
                                )),
                                Some(w) if w != tsz => Err(format!(
                                    "`asm!` MCS-51 register `{r}` is {w} byte(s), but operand has size {tsz} byte(s)"
                                )),
                                Some(_) => Ok(()),
                            }
                        }
                        aun_ir::TargetArch::M68k => match r {
                            "d0" | "d1" | "d2" | "d3" | "d4" | "d5" | "d6" | "d7" => {
                                if matches!(tsz, 1 | 2 | 4) {
                                    Ok(())
                                } else {
                                    Err(format!(
                                        "`asm!` M68k data register `{r}` expects a 1-, 2-, or 4-byte scalar operand, got {tsz} byte(s)"
                                    ))
                                }
                            }
                            "a0" | "a1" | "a2" | "a3" | "a4" | "a5" | "a6" => {
                                if matches!(tsz, 2 | 4) {
                                    Ok(())
                                } else {
                                    Err(format!(
                                        "`asm!` M68k address register `{r}` expects a 2- or 4-byte operand, got {tsz} byte(s)"
                                    ))
                                }
                            }
                            _ => Err(format!(
                                "unsupported M68k `asm!` register `{r}` (use `d0`..`d7` or `a0`..`a6`)"
                            )),
                        },
                        aun_ir::TargetArch::Mos6502
                        | aun_ir::TargetArch::Wdc65816
                        | aun_ir::TargetArch::Spc700
                        | aun_ir::TargetArch::I8086 => Err(format!(
                            "register-bound `asm!` operands are not yet supported on `{}`",
                            target_arch.canonical_name()
                        )),
                    }
                };
                let mut seen_in_regs = std::collections::HashSet::new();
                let mut ir_inputs = Vec::with_capacity(inputs.len());
                // A register-class operand is named `%N` in the IR (#508).
                let ir_reg = |op: &AsmOperand| -> String {
                    let r = op.reg.to_ascii_lowercase();
                    if r == "reg" {
                        format!("%{}", op.pos)
                    } else {
                        r
                    }
                };
                for op in inputs {
                    let r_low = op.reg.to_ascii_lowercase();
                    if r_low != "reg" && !seen_in_regs.insert(r_low.clone()) {
                        self.checker.error(
                            format!("duplicate `asm!` input register `{}`", op.reg),
                            op.span,
                        );
                        continue;
                    }
                    if let Some((val, ty)) = self.lower_expr(&op.expr, None) {
                        let tsz = self.checker.program.type_size(&ty);
                        if let Err(msg) = reg_allowed(&r_low, tsz) {
                            self.checker.error(msg, op.span);
                        } else {
                            ir_inputs.push((ir_reg(op), val, ty));
                        }
                    }
                }
                // Phase 2 (#269): When there is a single output targeting a plain mutable local
                // variable (`out("reg") local`), lower directly to `InlineAsm.dst` + `StoreLocal`
                // so the local is not marked address-taken and mem2reg/DSE eliminate RAM round-trips.
                if outputs.len() == 1
                    && let ExprKind::Ident(var_name) = &outputs[0].expr.kind
                    && let Some(local_v) = self.lookup_var(var_name)
                {
                    let op = &outputs[0];
                    if !local_v.mutable {
                        self.checker
                            .error("`asm!` output operand must be a mutable place", op.span);
                    } else {
                        let r_low = op.reg.to_ascii_lowercase();
                        let tsz = self.checker.program.type_size(&local_v.ty);
                        if let Err(msg) = reg_allowed(&r_low, tsz) {
                            self.checker.error(msg, op.span);
                        } else {
                            let out_v = self.fresh_val();
                            self.emit(IrInst::InlineAsm(Box::new(InlineAsmInst {
                                template: resolved_template,
                                inputs: ir_inputs,
                                outputs: Vec::new(),
                                dst: Some((ir_reg(op), out_v, local_v.ty.clone())),
                                clobbers: clobbers.clone(),
                            })));
                            self.emit(IrInst::StoreLocal {
                                slot: local_v.slot,
                                val: out_v,
                                ty: local_v.ty.clone(),
                            });
                            self.narrowed_locals.remove(&local_v.slot);
                            return Some((0, IrType::Unit));
                        }
                    }
                    return Some((0, IrType::Unit));
                }

                let mut seen_out_regs = std::collections::HashSet::new();
                let mut ir_outputs = Vec::with_capacity(outputs.len());
                for op in outputs {
                    let r_low = op.reg.to_ascii_lowercase();
                    if r_low != "reg" && !seen_out_regs.insert(r_low.clone()) {
                        self.checker.error(
                            format!("duplicate `asm!` output register `{}`", op.reg),
                            op.span,
                        );
                        continue;
                    }
                    if let Some((addr, ty, is_mut, _is_vol)) = self.lower_lvalue_ext(&op.expr) {
                        if !is_mut {
                            self.checker
                                .error("`asm!` output operand must be a mutable place", op.span);
                            continue;
                        }
                        let tsz = self.checker.program.type_size(&ty);
                        if let Err(msg) = reg_allowed(&r_low, tsz) {
                            self.checker.error(msg, op.span);
                        } else {
                            ir_outputs.push((ir_reg(op), addr, ty));
                        }
                    }
                }
                self.emit(IrInst::InlineAsm(Box::new(InlineAsmInst {
                    template: resolved_template,
                    inputs: ir_inputs,
                    outputs: ir_outputs,
                    dst: None,
                    clobbers: clobbers.clone(),
                })));
                Some((0, IrType::Unit))
            }
            _ => unreachable!("unexpected expr kind in lower_control_expr"),
        }
    }
}

pub(in crate::check) fn fmt_ir_type(ty: &IrType) -> String {
    match ty {
        IrType::Int(it) => format!("{it:?}").to_ascii_lowercase(),
        IrType::Bool => "bool".to_string(),
        IrType::Unit => "()".to_string(),
        IrType::Never => "!".to_string(),
        IrType::Array { elem, len } => format!("[{}; {len}]", fmt_ir_type(elem)),
        IrType::Ref {
            mutable: true,
            inner,
        } => format!("&mut {}", fmt_ir_type(inner)),
        IrType::Ref {
            mutable: false,
            inner,
        } => format!("&{}", fmt_ir_type(inner)),
        IrType::VolatileRef {
            mutable: true,
            inner,
        } => {
            format!("&volatile mut {}", fmt_ir_type(inner))
        }
        IrType::VolatileRef {
            mutable: false,
            inner,
        } => {
            format!("&volatile {}", fmt_ir_type(inner))
        }
        IrType::Slice {
            mutable: true,
            elem,
        } => format!("&mut [{}]", fmt_ir_type(elem)),
        IrType::Slice {
            mutable: false,
            elem,
        } => format!("&[{}]", fmt_ir_type(elem)),
        IrType::ConstSlice(elem) => format!("&const [{}]", fmt_ir_type(elem)),
        other => format!("{other:?}"),
    }
}
