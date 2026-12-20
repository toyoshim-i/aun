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
            (group_name, banks.to_vec(), idx_slot, req_di),
        );
        self.loop_stack.push((step_bb, exit_bb));
        self.cur_bb = body_bb;
        self.lower_block(body, None);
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
    }
}
