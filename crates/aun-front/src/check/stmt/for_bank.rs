use super::super::*;

impl<'a> FnLowerer<'a> {
    /// Lowers `for plane in [VramB, VramR, VramG] { ... }` to a counted `u8` loop (`0..banks.len()`)
    /// binding `plane` as a dynamic bank variable usable in `with bank(plane) { ... }` (#826).
    pub(super) fn lower_for_bank(&mut self, var: &str, banks: &[String], body: &Block, span: Span) {
        if banks.is_empty() || banks.len() > 255 {
            self.checker.error(
                "`for ... in [...]` bank list must contain 1..=255 banks",
                span,
            );
            return;
        }
        let target = self.checker.program.target.clone();
        let mut found_group: Option<(String, bool)> = None;
        if let Some(t) = target {
            for bg in &t.bank_groups {
                if banks.iter().all(|b| bg.banks.iter().any(|d| &d.name == b)) {
                    let mut req_di = false;
                    for b in banks {
                        if let Some(def) = bg.banks.iter().find(|d| &d.name == b) {
                            req_di |= def.requires_di;
                        }
                        let has_switch = bg
                            .switches
                            .iter()
                            .any(|(combo, _)| combo.len() == 1 && combo[0] == *b);
                        if !has_switch {
                            self.checker.error(
                                format!(
                                    "bank `{b}` in `for {var} in [...]` has no single-bank `switch` arm in `{}`",
                                    bg.name
                                ),
                                span,
                            );
                        }
                    }
                    found_group = Some((bg.name.clone(), req_di));
                    break;
                }
            }
        }
        let Some((group_name, req_di)) = found_group else {
            self.checker.error(
                format!(
                    "banks `[{}]` in `for {var} in [...]` must all belong to the same `bank_group`",
                    banks.join(", ")
                ),
                span,
            );
            return;
        };

        // #833: When the loop body is directly `with bank(var) { inner }`, hoist `di` before
        // the loop and restore the enclosing bank + `ei` once after the loop so each iteration
        // only performs the target bank switch (no 3x redundant HighMainRam exit + ei/di).
        let direct_with_bank: Option<&Block> = if body.stmts.len() == 1 && body.tail.is_none() {
            if let Stmt::Expr(Expr {
                kind:
                    ExprKind::WithBank {
                        banks: wb,
                        body: inner,
                    },
                ..
            }) = &body.stmts[0]
                && wb.len() == 1
                && wb[0] == var
            {
                Some(inner)
            } else {
                None
            }
        } else if body.stmts.is_empty() {
            if let Some(Expr {
                kind:
                    ExprKind::WithBank {
                        banks: wb,
                        body: inner,
                    },
                ..
            }) = body.tail.as_deref()
                && wb.len() == 1
                && wb[0] == var
            {
                Some(inner)
            } else {
                None
            }
        } else {
            None
        };

        let idx_slot =
            self.alloc_local_slot(format!("__bank_idx_{var}"), IrType::Int(IntType::U8), true);
        let init_v = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: init_v,
            ty: IrType::Int(IntType::U8),
            val: 0,
        });
        self.emit(IrInst::StoreLocal {
            slot: idx_slot,
            val: init_v,
            ty: IrType::Int(IntType::U8),
        });

        let hoisted_state = if direct_with_bank.is_some() {
            let prev_banks = self
                .active_banks
                .get(&group_name)
                .cloned()
                .unwrap_or_default();
            let mut prev_dyn = self.active_dynamic_banks.get(&group_name).cloned();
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
            self.active_banks
                .insert(group_name.clone(), vec![banks.join("|")]);
            self.active_dynamic_banks.insert(
                group_name.clone(),
                (banks.to_vec(), Some((idx_slot, false))),
            );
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
            Some((prev_banks, prev_dyn, prev_di, needs_di))
        } else {
            None
        };

        let header_bb = self.new_block();
        let body_bb = self.new_block();
        let step_bb = self.new_block();
        let exit_bb = self.new_block();

        self.set_term(Terminator::Goto(header_bb));
        self.cur_bb = header_bb;
        self.func_mut()
            .loop_bounds
            .insert(header_bb, banks.len() as u32);
        let cur_idx = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: cur_idx,
            slot: idx_slot,
            ty: IrType::Int(IntType::U8),
        });
        let lim_v = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: lim_v,
            ty: IrType::Int(IntType::U8),
            val: banks.len() as i64,
        });
        let cond = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: cond,
            op: IrBinOp::Lt,
            mode: ArithMode::Checked,
            ty: IrType::Int(IntType::U8),
            lhs: cur_idx,
            rhs: lim_v,
            site_id: 0,
        });
        self.set_term(Terminator::Branch {
            cond,
            then_bb: body_bb,
            else_bb: exit_bb,
        });

        let prev_binding = self.dynamic_bank_vars.insert(
            var.to_string(),
            (group_name.clone(), banks.to_vec(), idx_slot, req_di),
        );
        self.loop_stack.push((step_bb, exit_bb));
        self.cur_bb = body_bb;
        if let Some(inner_body) = direct_with_bank {
            let iter_idx = self.fresh_val();
            self.emit(IrInst::LoadLocal {
                dst: iter_idx,
                slot: idx_slot,
                ty: IrType::Int(IntType::U8),
            });
            self.emit_dynamic_bank_dispatch(&group_name, banks, iter_idx, false, false);
            self.lower_block(inner_body, None);
        } else {
            self.lower_block(body, None);
        }
        if !self.is_terminated() {
            self.set_term(Terminator::Goto(step_bb));
        }
        self.loop_stack.pop();
        if let Some(prev) = prev_binding {
            self.dynamic_bank_vars.insert(var.to_string(), prev);
        } else {
            self.dynamic_bank_vars.remove(var);
        }

        self.cur_bb = step_bb;
        let idx_now = self.fresh_val();
        self.emit(IrInst::LoadLocal {
            dst: idx_now,
            slot: idx_slot,
            ty: IrType::Int(IntType::U8),
        });
        let one = self.fresh_val();
        self.emit(IrInst::ConstInt {
            dst: one,
            ty: IrType::Int(IntType::U8),
            val: 1,
        });
        let next_idx = self.fresh_val();
        self.emit(IrInst::BinOp {
            dst: next_idx,
            op: IrBinOp::Add,
            mode: ArithMode::Wrapping,
            ty: IrType::Int(IntType::U8),
            lhs: idx_now,
            rhs: one,
            site_id: 0,
        });
        self.emit(IrInst::StoreLocal {
            slot: idx_slot,
            val: next_idx,
            ty: IrType::Int(IntType::U8),
        });
        self.set_term(Terminator::Goto(header_bb));
        self.cur_bb = exit_bb;

        if let Some((prev_banks, prev_dyn, prev_di, needs_di)) = hoisted_state {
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
        }
    }
}
