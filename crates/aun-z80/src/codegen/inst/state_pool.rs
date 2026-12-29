use super::super::EmitCtx;
use super::super::runtime::{emit_bank_switch, emit_mul_hl_const};
use crate::analysis::z80_sym;
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;

impl<'a> EmitCtx<'a> {
    pub(super) fn emit_inst_state_pool(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        inst: &IrInst,
    ) -> Result<(), String> {
        match inst {
            IrInst::StateTag {
                dst,
                machine_addr,
                machine_id,
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                if self.ix_addrs.get(machine_addr) == Some(&0) && mdef.tag_offset <= 127 {
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::index_arg(crate::lir::IndexReg::IX, b::arg(&mdef.tag_offset), false,)
                    )
                    .unwrap();
                    self.emit_store_dst_a(*dst);
                } else {
                    self.emit_load_hl_from(*machine_addr);
                    if mdef.tag_offset > 0 {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset))
                            .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    self.emit_store_dst_a(*dst);
                }
            }
            IrInst::StateDispatch {
                dst,
                machine_addr,
                machine_id,
                method,
                args,
            } => {
                let mdef = &self.program.machines[*machine_id as usize];
                let self_dropped = self
                    .analysis
                    .smc_self_dropped
                    .contains(&(*machine_id, method.clone()));
                let impl_fids: Vec<u32> = mdef
                    .states
                    .iter()
                    .filter_map(|st| st.methods.get(method).copied())
                    .collect();
                let reg_p1 = self_dropped
                    && args.len() >= 2
                    && !impl_fids.is_empty()
                    && impl_fids.iter().all(|&fid| {
                        self.analysis
                            .fns
                            .get(fid as usize)
                            .is_some_and(|fa| fa.uses_reg_param1)
                    });
                let ram_start = if self_dropped {
                    if reg_p1 { 2 } else { 1 }
                } else {
                    0
                };
                // Copy RAM-passed arguments into every implementing state's Uchiguri parameter
                // slots (deduped when sibling states share overlapping Uchiguri slots).
                let mut written_slots: std::collections::HashSet<(u16, ValueId)> =
                    std::collections::HashSet::new();
                for &fid in &impl_fids {
                    let callee = &self.program.functions[fid as usize];
                    for (idx, &arg_val) in args.iter().enumerate().skip(ram_start) {
                        let slot_idx = if self_dropped { idx } else { idx + 1 };
                        if let Some(param_slot) = callee.locals.get(slot_idx)
                            && let Some(&pa) =
                                self.layout.slot_addrs.get(&(callee.id, param_slot.id))
                        {
                            if !written_slots.insert((pa, arg_val)) {
                                continue;
                            }
                            let pa_mem = self.fmt_ram_mem(pa);
                            if self.ix_addrs.get(&arg_val) == Some(&0) {
                                emit_inst!(self.asm, Ld, b::arg(&pa_mem), b::r16(Reg16::IX))
                                    .unwrap();
                                continue;
                            }
                            match self.program.type_size(&param_slot.ty) {
                                1 => {
                                    self.emit_load_a_from(arg_val);
                                    emit_inst!(self.asm, Ld, b::arg(&pa_mem), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                2 => {
                                    self.emit_load_hl_from(arg_val);
                                    emit_inst!(self.asm, Ld, b::arg(&pa_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                }
                                4 => {
                                    if let Some(&c) = self.const_vals.get(&arg_val) {
                                        self.emit_const32_to(pa, true, c);
                                    } else if let Some(&(ptr, len)) =
                                        self.const_slices.get(&arg_val)
                                    {
                                        let pa_lo = self.fmt_ram_mem(pa);
                                        let pa_hi = self.fmt_ram_mem(pa.wrapping_add(2));
                                        self.emit_load_hl_from(ptr);
                                        emit_inst!(self.asm, Ld, b::arg(&pa_lo), b::r16(Reg16::HL))
                                            .unwrap();
                                        self.emit_load_hl_from(len);
                                        emit_inst!(self.asm, Ld, b::arg(&pa_hi), b::r16(Reg16::HL))
                                            .unwrap();
                                    } else {
                                        self.emit_copy32_from_val(arg_val, pa, true);
                                    }
                                }
                                psz => {
                                    debug_assert!(false, "unexpected StateDispatch arg size {psz}");
                                }
                            }
                        }
                    }
                }
                if self_dropped {
                    // Self is unused/specialized away on #[dispatch(patchable)]: pass remaining args in standard
                    // Z80 registers (arg 0 in A/HL/DE:HL, arg 1 in E/DE when `reg_p1`) (#183).
                    let first_callee = impl_fids
                        .first()
                        .map(|&fid| &self.program.functions[fid as usize]);
                    let p0_sz = first_callee
                        .and_then(|c| c.locals.first())
                        .map(|p| self.program.type_size(&p.ty));
                    let p1_sz = first_callee
                        .and_then(|c| c.locals.get(1))
                        .map(|p| self.program.type_size(&p.ty));
                    let a0_in_de = reg_p1
                        && args.first().is_some_and(|a0| {
                            matches!(
                                self.val_in_reg.get(a0),
                                Some(RegLoc::D | RegLoc::E | RegLoc::DE)
                            )
                        });
                    if a0_in_de
                        && let Some(&a0) = args.first()
                        && let Some(sz) = p0_sz
                    {
                        match sz {
                            1 => {
                                self.emit_load_a_from(a0);
                                emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                            }
                            2 => {
                                self.emit_load_hl_from(a0);
                                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            }
                            _ => {}
                        }
                    }
                    if reg_p1
                        && let Some(&a1) = args.get(1)
                        && let Some(sz) = p1_sz
                    {
                        if self.ix_addrs.get(&a1) == Some(&0) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        } else {
                            match sz {
                                1 => {
                                    if let Some(&c) = self.const_vals.get(&a1) {
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::r8(Reg8::E),
                                            b::arg(&((c & 0xFF) as u8))
                                        )
                                        .unwrap();
                                    } else if let Some(&reg) = self.val_in_reg.get(&a1) {
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::r8(Reg8::E),
                                            b::arg(&reg.reg8_name())
                                        )
                                        .unwrap();
                                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&a1) {
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::r8(Reg8::E),
                                            b::index_arg(
                                                crate::lir::IndexReg::IX,
                                                b::arg(&disp),
                                                false,
                                            )
                                        )
                                        .unwrap();
                                    } else {
                                        let aa_mem = self.fmt_val_mem(a1);
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&aa_mem))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A))
                                            .unwrap();
                                    }
                                }
                                2 => self.emit_load_de_from(a1),
                                _ => {}
                            }
                        }
                    }
                    if a0_in_de && let Some(sz) = p0_sz {
                        match sz {
                            1 => emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap(),
                            2 => emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap(),
                            _ => {}
                        }
                    } else if let Some(&a0) = args.first()
                        && let Some(sz) = p0_sz
                    {
                        if self.ix_addrs.get(&a0) == Some(&0) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        } else {
                            match sz {
                                1 => self.emit_load_a_from(a0),
                                2 => self.emit_load_hl_from(a0),
                                4 => self.emit_load_hlde_from(a0),
                                _ => {}
                            }
                        }
                    }
                } else if self.ix_addrs.get(machine_addr) == Some(&0) {
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                } else {
                    self.emit_load_hl_from(*machine_addr);
                }
                emit_inst!(
                    self.asm,
                    Call,
                    b::symbol(format!("{}_disp_{}", mdef.name, method))
                )
                .unwrap();
                if let Some(d) = dst {
                    let ret_sz = mdef
                        .states
                        .iter()
                        .find_map(|st| st.methods.get(method))
                        .map(|&fid| {
                            self.program
                                .type_size(&self.program.functions[fid as usize].ret_ty)
                        })
                        .unwrap_or(2);
                    let da = self.val_addr(*d);
                    let da_mem = self.fmt_ram_mem(da);
                    match ret_sz {
                        1 => {
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                        }
                        2 => {
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        }
                        4 => {
                            let da2 = self.fmt_ram_mem(da.wrapping_add(2));
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da2), b::r16(Reg16::HL)).unwrap();
                        }
                        _ => {
                            debug_assert!(false, "unexpected non-unit return size {ret_sz}");
                        }
                    }
                }
            }
            IrInst::StateTransition {
                machine_addr,
                machine_id,
                from_state,
                to_state,
                field_vals,
                site_id,
            } => {
                if self.plan.machine_has_boundaries[*machine_id as usize] {
                    // Stage payload fields into dedicated Uchiguri staging area before Resident trampoline swaps overlays
                    let mut copy_start = u16::MAX;
                    let mut copy_end = 0u16;
                    if !field_vals.is_empty() {
                        let stage_base = self.layout.machine_stage_addr.ok_or_else(|| {
                            "missing machine_stage_addr for boundary machine transition".to_string()
                        })?;
                        for (rel_off, vid, fty) in field_vals {
                            let fsz = self.program.type_size(fty);
                            if fsz == 0 {
                                continue;
                            }
                            copy_start = copy_start.min(*rel_off);
                            copy_end = copy_end.max(rel_off.saturating_add(fsz));
                            let dst_addr = stage_base.wrapping_add(*rel_off);
                            let dst_mem = self.fmt_ram_mem(dst_addr);
                            let dst_imm = self.fmt_ram_imm(dst_addr);
                            if !fty.is_scalar() {
                                if let Some(&disp) = self.ix_addrs.get(vid) {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                    if disp != 0 {
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::r16(Reg16::DE),
                                            b::arg(&(disp as i16 as u16))
                                        )
                                        .unwrap();
                                        emit_inst!(
                                            self.asm,
                                            Add,
                                            b::r16(Reg16::HL),
                                            b::r16(Reg16::DE)
                                        )
                                        .unwrap();
                                    }
                                } else {
                                    self.emit_load_hl_from(*vid);
                                }
                                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&dst_imm))
                                    .unwrap();
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&fsz)).unwrap();
                                emit_inst!(self.asm, Ldir).unwrap();
                                continue;
                            }
                            match fsz {
                                1 => {
                                    self.emit_load_a_from(*vid);
                                    emit_inst!(self.asm, Ld, b::arg(&dst_mem), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                2 => {
                                    if self.ix_addrs.get(vid) == Some(&0) {
                                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                    } else {
                                        self.emit_load_hl_from(*vid);
                                    }
                                    emit_inst!(self.asm, Ld, b::arg(&dst_mem), b::r16(Reg16::HL))
                                        .unwrap();
                                }
                                4 => {
                                    if let Some(&c) = self.const_vals.get(vid) {
                                        self.emit_const32_to(dst_addr, true, c);
                                    } else if let Some(&(ptr, len)) = self.const_slices.get(vid) {
                                        let d0 = self.fmt_ram_mem(dst_addr);
                                        let d2 = self.fmt_ram_mem(dst_addr.wrapping_add(2));
                                        self.emit_load_hl_from(ptr);
                                        emit_inst!(self.asm, Ld, b::arg(&d0), b::r16(Reg16::HL))
                                            .unwrap();
                                        self.emit_load_hl_from(len);
                                        emit_inst!(self.asm, Ld, b::arg(&d2), b::r16(Reg16::HL))
                                            .unwrap();
                                    } else {
                                        self.emit_copy32_from_val(*vid, dst_addr, true);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    if copy_end <= copy_start {
                        copy_start = 0;
                        copy_end = 0;
                    }
                    let key = crate::codegen::TrampolineKey {
                        machine_id: *machine_id,
                        from_state: *from_state,
                        to_state: *to_state,
                        copy_start,
                        copy_end,
                    };
                    let tr_label = key.label();
                    self.runtime_needs.trampolines.insert(key);

                    if self.ix_addrs.get(machine_addr) == Some(&0) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    } else {
                        self.emit_load_hl_from(*machine_addr);
                    }
                    if from_state.is_none() && self.opts.check_transitions {
                        self.runtime_needs.panic_stub = true;
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&site_id)).unwrap();
                    }
                    if self.cur_bb_is_tail_return_none && inst_idx + 1 == self.cur_bb_inst_len {
                        if self.fa.uses_iy() {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                        }
                        if self.body_save_ix {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                        emit_inst!(self.asm, Jp, b::arg(&tr_label)).unwrap();
                        self.tail_jumped_trampoline = true;
                    } else {
                        emit_inst!(self.asm, Call, b::arg(&tr_label)).unwrap();
                    }
                    return Ok(());
                }

                let ok_lbl = if from_state.is_none() && self.opts.check_transitions {
                    self.runtime_needs.panic_stub = true;
                    Some(self.fresh_label("tr_ok"))
                } else {
                    None
                };
                let mdef = &self.program.machines[*machine_id as usize];
                let load_ma_hl = |this: &mut Self| {
                    if this.ix_addrs.get(machine_addr) == Some(&0) {
                        emit_inst!(this.asm, Push, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(this.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    } else {
                        let ma_mem = this.fmt_val_mem(*machine_addr);
                        emit_inst!(this.asm, Ld, b::r16(Reg16::HL), b::arg(&ma_mem)).unwrap();
                    }
                };

                // 1. Dynamic transition verification when `from_state` is unknown (eliminated in Release!)
                if let Some(ok_lbl) = ok_lbl {
                    if self.ix_addrs.get(machine_addr) == Some(&0) && mdef.tag_offset <= 127 {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&mdef.tag_offset), false,)
                        )
                        .unwrap();
                    } else {
                        load_ma_hl(self);
                        if mdef.tag_offset > 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset))
                                .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                    }
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r16(Reg16::HL),
                        b::symbol(format!("{}_tmask", mdef.name))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    let bit = *to_state;
                    if bit < 8 {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                        emit_inst!(self.asm, Bit, b::arg(&bit), b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                        emit_inst!(self.asm, Bit, b::arg(&(bit - 8)), b::r8(Reg8::A)).unwrap();
                    }
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_lbl)).unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&(PanicCode::InvalidTransition as u8))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                        .unwrap();
                }

                // 2. Call current state's on_exit chain bottom-up strictly below LCA
                if let Some(from) = from_state {
                    let lca = mdef.lca(*from, *to_state);
                    for anc in mdef.ancestors(*from).into_iter().rev() {
                        let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                        if below_lca && let Some(exit_fn) = mdef.states[anc as usize].on_exit {
                            let ename = crate::codegen::resolve_fn_target(
                                self.program,
                                self.plan,
                                self.resolved_overlay_syms,
                                self.pass1_placeholders,
                                exit_fn,
                            );
                            load_ma_hl(self);
                            emit_inst!(self.asm, Call, b::arg(&ename)).unwrap();
                        }
                    }
                } else if mdef.states.iter().any(|s| s.on_exit.is_some()) {
                    if mdef.states.iter().all(|s| s.parent.is_none()) {
                        load_ma_hl(self);
                        emit_inst!(
                            self.asm,
                            Call,
                            b::symbol(format!("{}_disp_on_exit", mdef.name))
                        )
                        .unwrap();
                    } else {
                        if self.ix_addrs.get(machine_addr) == Some(&0) && mdef.tag_offset <= 127 {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(
                                    crate::lir::IndexReg::IX,
                                    b::arg(&mdef.tag_offset),
                                    false,
                                )
                            )
                            .unwrap();
                        } else {
                            load_ma_hl(self);
                            if mdef.tag_offset > 0 {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r16(Reg16::DE),
                                    b::arg(&mdef.tag_offset)
                                )
                                .unwrap();
                                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                    .unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                        }
                        let exit_done = self.fresh_label("exit_done");
                        for st in mdef.states.iter().filter(|s| s.is_leaf) {
                            let lca = mdef.lca(st.id, *to_state);
                            let fns: Vec<u32> = mdef
                                .ancestors(st.id)
                                .into_iter()
                                .rev()
                                .filter(|&a| lca.is_none_or(|l| a != l && mdef.is_ancestor(l, a)))
                                .filter_map(|a| mdef.states[a as usize].on_exit)
                                .collect();
                            if !fns.is_empty() {
                                let next_lbl = self.fresh_label("exit_nx");
                                emit_inst!(self.asm, Cp, b::arg(&st.id)).unwrap();
                                emit_inst!(
                                    self.asm,
                                    Jr,
                                    b::symbol("nz".to_string()),
                                    b::arg(&next_lbl)
                                )
                                .unwrap();
                                for fid in fns {
                                    let ename = z80_sym(&self.program.functions[fid as usize].name);
                                    load_ma_hl(self);
                                    emit_inst!(self.asm, Call, b::arg(&ename)).unwrap();
                                }
                                emit_inst!(self.asm, Jp, b::arg(&exit_done)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(next_lbl.to_string()))
                                    .unwrap();
                            }
                        }
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(exit_done.to_string()))
                            .unwrap();
                    }
                }

                let need_old_state_for_enter = from_state.is_none()
                    && mdef.states.iter().any(|s| {
                        s.parent.is_some()
                            && (s.on_enter.is_some()
                                || crate::codegen::runtime::has_zero_state_buffers(
                                    self.program,
                                    *machine_id,
                                    s.id,
                                ))
                    });
                if need_old_state_for_enter {
                    if self.ix_addrs.get(machine_addr) == Some(&0) && mdef.tag_offset <= 127 {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&mdef.tag_offset), false,)
                        )
                        .unwrap();
                    } else {
                        load_ma_hl(self);
                        if mdef.tag_offset > 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset))
                                .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                    }
                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                }

                // 3. Write pre-evaluated payload fields into overlaid RAM region
                for (rel_off, vid, fty) in field_vals {
                    let fsz = self.program.type_size(fty);
                    if fsz == 0 {
                        continue;
                    }
                    let total_off = mdef.payload_offset + *rel_off;
                    if self.ix_addrs.get(machine_addr) == Some(&0)
                        && fty.is_scalar()
                        && total_off + fsz <= 128
                    {
                        match fsz {
                            1 => {
                                if let Some(&c) = self.const_vals.get(vid) {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&total_off),
                                            false,
                                        ),
                                        b::arg(&((c & 0xFF) as u8))
                                    )
                                    .unwrap();
                                } else {
                                    self.emit_load_a_from(*vid);
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&total_off),
                                            false,
                                        ),
                                        b::r8(Reg8::A)
                                    )
                                    .unwrap();
                                }
                            }
                            2 => {
                                if let Some(&c) = self.const_vals.get(vid) {
                                    let w = c as u16;
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&total_off),
                                            false,
                                        ),
                                        b::arg(&((w & 0xFF) as u8))
                                    )
                                    .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&(total_off + 1)),
                                            false,
                                        ),
                                        b::arg(&((w >> 8) as u8))
                                    )
                                    .unwrap();
                                } else {
                                    self.emit_load_hl_from(*vid);
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&total_off),
                                            false,
                                        ),
                                        b::r8(Reg8::L)
                                    )
                                    .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&(total_off + 1)),
                                            false,
                                        ),
                                        b::r8(Reg8::H)
                                    )
                                    .unwrap();
                                }
                            }
                            4 => {
                                if let Some(&c) = self.const_vals.get(vid) {
                                    for (idx, b) in (c as u32).to_le_bytes().into_iter().enumerate()
                                    {
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::index_arg(
                                                crate::lir::IndexReg::IX,
                                                b::arg(&(total_off + idx as u16)),
                                                false,
                                            ),
                                            b::arg(&b)
                                        )
                                        .unwrap();
                                    }
                                } else {
                                    self.emit_load_hlde_from(*vid);
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&total_off),
                                            false,
                                        ),
                                        b::r8(Reg8::E)
                                    )
                                    .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&(total_off + 1)),
                                            false,
                                        ),
                                        b::r8(Reg8::D)
                                    )
                                    .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&(total_off + 2)),
                                            false,
                                        ),
                                        b::r8(Reg8::L)
                                    )
                                    .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::index_arg(
                                            crate::lir::IndexReg::IX,
                                            b::arg(&(total_off + 3)),
                                            false,
                                        ),
                                        b::r8(Reg8::H)
                                    )
                                    .unwrap();
                                }
                            }
                            _ => {}
                        }
                        continue;
                    }
                    load_ma_hl(self);
                    if total_off > 0 {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&total_off)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    if !fty.is_scalar() {
                        // Aggregate payload (`[T; N]`, `struct`, child `machine`): `vid` holds source address.
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        if let Some(&disp) = self.ix_addrs.get(vid) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            if disp != 0 {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r16(Reg16::DE),
                                    b::arg(&(disp as i16 as u16))
                                )
                                .unwrap();
                                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                    .unwrap();
                            }
                        } else {
                            self.emit_load_hl_from(*vid);
                        }
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&fsz)).unwrap();
                        emit_inst!(self.asm, Ldir).unwrap();
                        continue;
                    }
                    match fsz {
                        1 => {
                            self.emit_load_a_from(*vid);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                .unwrap();
                        }
                        2 => {
                            self.emit_load_de_from(*vid);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                .unwrap();
                        }
                        4 => {
                            if let Some(&c) = self.const_vals.get(vid) {
                                let bytes = (c as u32).to_le_bytes();
                                for (idx, b) in bytes.into_iter().enumerate() {
                                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&b))
                                        .unwrap();
                                    if idx < 3 {
                                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                    }
                                }
                            } else {
                                let m0 = self.fmt_val_addr_mem(*vid, 0);
                                let m2 = self.fmt_val_addr_mem(*vid, 2);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&m0)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&m2)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                    .unwrap();
                            }
                        }
                        _ => {}
                    }
                }

                // 4. Write new state tag
                if self.ix_addrs.get(machine_addr) == Some(&0) && mdef.tag_offset <= 126 {
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::index_arg(crate::lir::IndexReg::IX, b::arg(&mdef.tag_offset), false,),
                        b::arg(to_state)
                    )
                    .unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::index_arg(
                            crate::lir::IndexReg::IX,
                            b::arg(&(mdef.tag_offset + 1)),
                            false,
                        ),
                        b::imm(0)
                    )
                    .unwrap();
                } else {
                    load_ma_hl(self);
                    if mdef.tag_offset > 0 {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&mdef.tag_offset))
                            .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(to_state)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();
                }

                // 5. If #[dispatch(patchable)], patch direct JP target in RAM for each dispatched method
                if mdef.smc {
                    let methods = crate::codegen::runtime::smc_methods(self.program, mdef);
                    if crate::codegen::runtime::smc_uses_table_binder(mdef, methods.len(), false) {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::HL),
                            b::arg(&(crate::codegen::runtime::smc_table_label(mdef, *to_state)))
                        )
                        .unwrap();
                        emit_inst!(
                            self.asm,
                            Call,
                            b::arg(&(crate::codegen::runtime::smc_bind_label(mdef)))
                        )
                        .unwrap();
                        self.clear_hl_tracking();
                        self.val_in_reg.clear();
                    } else {
                        let st = &mdef.states[*to_state as usize];
                        for method in methods {
                            let target = crate::codegen::resolve_state_method_target(
                                self.program,
                                self.plan,
                                self.resolved_overlay_syms,
                                self.pass1_placeholders,
                                mdef,
                                st,
                                &method,
                            );
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&target)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::mem(b::symbol(format!("{}_disp_{}+1", mdef.name, method))),
                                b::r16(Reg16::HL)
                            )
                            .unwrap();
                        }
                    }
                }

                // 6. Zero `#[zero_on_enter]` state buffers and call target state's on_enter chain top-down strictly below LCA
                if let Some(from) = from_state {
                    let lca = mdef.lca(*from, *to_state);
                    let enter_states: Vec<u8> = mdef
                        .ancestors(*to_state)
                        .into_iter()
                        .filter(|&anc| lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc)))
                        .collect();
                    if crate::codegen::runtime::emit_zero_state_buffers(
                        self.asm,
                        self.program,
                        self.layout,
                        *machine_id,
                        &enter_states,
                        self.use_memzero_helper,
                        Some(self.runtime_needs),
                    ) {
                        self.clear_hl_tracking();
                        self.val_in_reg.clear();
                    }
                    for anc in enter_states {
                        if let Some(enter_fn) = mdef.states[anc as usize].on_enter {
                            let ename = z80_sym(&self.program.functions[enter_fn as usize].name);
                            load_ma_hl(self);
                            emit_inst!(self.asm, Call, b::arg(&ename)).unwrap();
                        }
                    }
                } else if need_old_state_for_enter {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                    let enter_done = self.fresh_label("enter_done");
                    let ancs = mdef.ancestors(*to_state);
                    for anc in ancs.iter().rev() {
                        let st_anc = &mdef.states[*anc as usize];
                        let next_lbl = self.fresh_label("ent_nx");
                        let (lo, hi) = st_anc.leaf_range;
                        if lo > 0 {
                            emit_inst!(self.asm, Cp, b::arg(&lo)).unwrap();
                            emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&next_lbl)).unwrap();
                        }
                        if hi < 255 {
                            emit_inst!(self.asm, Cp, b::arg(&(hi + 1))).unwrap();
                            emit_inst!(
                                self.asm,
                                Jr,
                                b::symbol("nc".to_string()),
                                b::arg(&next_lbl)
                            )
                            .unwrap();
                        }
                        let enter_states: Vec<u8> = ancs
                            .iter()
                            .copied()
                            .filter(|&a2| a2 != *anc && mdef.is_ancestor(*anc, a2))
                            .collect();
                        if crate::codegen::runtime::emit_zero_state_buffers(
                            self.asm,
                            self.program,
                            self.layout,
                            *machine_id,
                            &enter_states,
                            self.use_memzero_helper,
                            Some(self.runtime_needs),
                        ) {
                            self.clear_hl_tracking();
                            self.val_in_reg.clear();
                        }
                        for a2 in enter_states {
                            if let Some(enter_fn) = mdef.states[a2 as usize].on_enter {
                                let ename =
                                    z80_sym(&self.program.functions[enter_fn as usize].name);
                                load_ma_hl(self);
                                emit_inst!(self.asm, Call, b::arg(&ename)).unwrap();
                            }
                        }
                        emit_inst!(self.asm, Jp, b::arg(&enter_done)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(next_lbl.to_string()))
                            .unwrap();
                    }
                    // Fallback: outside all ancestors of `to_state`
                    if crate::codegen::runtime::emit_zero_state_buffers(
                        self.asm,
                        self.program,
                        self.layout,
                        *machine_id,
                        &ancs,
                        self.use_memzero_helper,
                        Some(self.runtime_needs),
                    ) {
                        self.clear_hl_tracking();
                        self.val_in_reg.clear();
                    }
                    for &a2 in &ancs {
                        if let Some(enter_fn) = mdef.states[a2 as usize].on_enter {
                            let ename = z80_sym(&self.program.functions[enter_fn as usize].name);
                            load_ma_hl(self);
                            emit_inst!(self.asm, Call, b::arg(&ename)).unwrap();
                        }
                    }
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(enter_done.to_string()))
                        .unwrap();
                } else {
                    if crate::codegen::runtime::emit_zero_state_buffers(
                        self.asm,
                        self.program,
                        self.layout,
                        *machine_id,
                        &[*to_state],
                        self.use_memzero_helper,
                        Some(self.runtime_needs),
                    ) {
                        self.clear_hl_tracking();
                        self.val_in_reg.clear();
                    }
                    if let Some(enter_fn) = mdef.states[*to_state as usize].on_enter {
                        let ename = z80_sym(&self.program.functions[enter_fn as usize].name);
                        load_ma_hl(self);
                        emit_inst!(self.asm, Call, b::arg(&ename)).unwrap();
                    }
                }
            }
            IrInst::PoolAlloc {
                dst,
                pool_addr,
                init_addr,
                elem_size,
                capacity,
            } => {
                let bm_off = elem_size * capacity;
                if *capacity > 0 && *capacity <= 8 {
                    let scan_lbl = self.fresh_label(&format!("palloc_scan_max{capacity}"));
                    let found_lbl = self.fresh_label("palloc_found");
                    let done_lbl = self.fresh_label("palloc_done");
                    if let Some(&(paddr, is_u)) = self.const_addrs.get(pool_addr) {
                        let bm_imm = self.fmt_addr_imm(paddr.wrapping_add(bm_off), is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&bm_imm)).unwrap();
                    } else {
                        self.emit_load_hl_from(*pool_addr);
                        if bm_off > 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bm_off)).unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::imm(0x0100)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(scan_lbl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, And, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&found_lbl))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Inc, b::r8(Reg8::C)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    emit_inst!(self.asm, Cp, b::arg(&(*capacity as u8))).unwrap();
                    emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&scan_lbl)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(found_lbl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                    if *elem_size > 0 {
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        emit_mul_hl_const(*elem_size, self.asm);
                        self.emit_load_de_from(*pool_addr);
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        if self.ix_addrs.get(init_addr) == Some(&0) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        } else {
                            self.emit_load_hl_from(*init_addr);
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&elem_size)).unwrap();
                        emit_inst!(self.asm, Ldir).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                        .unwrap();
                    self.emit_store_dst_a(*dst);
                    return Ok(());
                }
                let pa_mem = self.fmt_val_mem(*pool_addr);
                let ia_mem = self.fmt_val_mem(*init_addr);
                let da_mem = self.fmt_dst_mem(*dst);
                let scan_lbl = self.fresh_label(&format!("palloc_scan_max{capacity}"));
                let bit_lbl = self.fresh_label("palloc_bit");
                let found_lbl = self.fresh_label("palloc_found");
                let done_lbl = self.fresh_label("palloc_done");
                let shift_done = self.fresh_label("palloc_sd");
                let shift_loop = self.fresh_label("palloc_sl");

                // Scan slots 0..capacity-1 for first free bit in alive bitmap
                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::imm(0)).unwrap(); // C = candidate index
                self.asm
                    .emit_item(crate::lir::LirItem::Label(scan_lbl.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                emit_inst!(self.asm, Cp, b::arg(&(*capacity as u8))).unwrap();
                emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&bit_lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(bit_lbl.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&pa_mem)).unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bm_off)).unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                // Build bitmask for (C & 7) in B
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                emit_inst!(self.asm, And, b::imm(7)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(1)).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                emit_inst!(
                    self.asm,
                    Jr,
                    b::symbol("z".to_string()),
                    b::arg(&shift_done)
                )
                .unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(shift_loop.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                emit_inst!(
                    self.asm,
                    Jr,
                    b::symbol("nz".to_string()),
                    b::arg(&shift_loop)
                )
                .unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(shift_done.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(self.asm, And, b::r8(Reg8::B)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&found_lbl)).unwrap();
                emit_inst!(self.asm, Inc, b::r8(Reg8::C)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&scan_lbl)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(found_lbl.to_string()))
                    .unwrap();
                // Mark alive bit
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(self.asm, Or, b::r8(Reg8::B)).unwrap();
                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                // Copy elem_size bytes from init_addr to pool_addr + C * elem_size using LDIR
                if *elem_size > 0 {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    emit_mul_hl_const(*elem_size, self.asm);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&pa_mem)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap(); // DE = dst
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&ia_mem)).unwrap(); // HL = src
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&elem_size)).unwrap();
                    emit_inst!(self.asm, Ldir).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                }
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
            }
            IrInst::PoolFree {
                pool_addr,
                handle,
                elem_size,
                capacity,
                site_id,
            } => {
                let pa_mem = self.fmt_val_mem(*pool_addr);
                let bm_off = elem_size * capacity;
                let sd = self.fresh_label("pfree_sd");
                let sl = self.fresh_label("pfree_sl");
                let ok_rng = if self.opts.check_bounds {
                    self.runtime_needs.panic_stub = true;
                    Some((
                        self.fresh_label("pfree_rng"),
                        self.fresh_label("pfree_live"),
                    ))
                } else {
                    None
                };
                self.emit_load_a_from(*handle);
                if let Some((ref ok_r, _)) = ok_rng {
                    emit_inst!(self.asm, Cp, b::arg(&(*capacity as u8))).unwrap();
                    emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&ok_r)).unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&(PanicCode::InvalidHandle as u8))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_r.to_string()))
                        .unwrap();
                }
                if *capacity > 0 && *capacity <= 8 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&sd)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&sl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sd.to_string()))
                        .unwrap();
                    if let Some(&(paddr, is_u)) = self.const_addrs.get(pool_addr) {
                        let bm_imm = self.fmt_addr_imm(paddr.wrapping_add(bm_off), is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&bm_imm)).unwrap();
                    } else {
                        self.emit_load_hl_from(*pool_addr);
                        if bm_off > 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bm_off)).unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                    }
                } else {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                    if let Some(&(paddr, is_u)) = self.const_addrs.get(pool_addr) {
                        let bm_imm = self.fmt_addr_imm(paddr.wrapping_add(bm_off), is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&bm_imm)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    } else {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&pa_mem)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bm_off)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    emit_inst!(self.asm, And, b::imm(7)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&sd)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&sl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sd.to_string()))
                        .unwrap();
                }
                if let Some((_, ref ok_live)) = ok_rng {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, And, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_live))
                        .unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&(PanicCode::InvalidHandle as u8))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_live.to_string()))
                        .unwrap();
                }
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                emit_inst!(self.asm, Cpl).unwrap();
                emit_inst!(self.asm, And, b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
            }
            IrInst::PoolElemAddr {
                dst,
                pool_addr,
                handle,
                elem_size,
                capacity,
                site_id,
            } => {
                let dst_used =
                    self.try_val_addr(*dst).is_some() || self.val_aliases.contains_key(dst);
                if !dst_used && !self.opts.check_bounds {
                    return Ok(());
                }
                let ha_mem = self.fmt_val_mem(*handle);
                let bm_off = elem_size * capacity;
                let dbg_labels = if self.opts.check_bounds {
                    self.runtime_needs.panic_stub = true;
                    Some((
                        self.fresh_label("pget_rng"),
                        self.fresh_label("pget_live"),
                        self.fresh_label("pget_sd"),
                        self.fresh_label("pget_sl"),
                    ))
                } else {
                    None
                };
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&ha_mem)).unwrap();
                if let Some((ok_rng, ok_live, sd, sl)) = dbg_labels {
                    emit_inst!(self.asm, Cp, b::arg(&(*capacity as u8))).unwrap();
                    emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&ok_rng)).unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&(PanicCode::InvalidHandle as u8))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_rng.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::imm(0)).unwrap();
                    if let Some(&(paddr, is_u)) = self.const_addrs.get(pool_addr) {
                        let bm_imm = self.fmt_addr_imm(paddr.wrapping_add(bm_off), is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&bm_imm)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    } else {
                        let pa_mem = self.fmt_val_mem(*pool_addr);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&pa_mem)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&bm_off)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    emit_inst!(self.asm, And, b::imm(7)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&sd)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&sl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(sd.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, And, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_live))
                        .unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&(PanicCode::InvalidHandle as u8))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_live.to_string()))
                        .unwrap();
                    if dst_used {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                    }
                } else if dst_used {
                    // Release: 0-byte check elimination!
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                }
                if dst_used {
                    let da_mem = self.fmt_dst_mem(*dst);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    emit_mul_hl_const(*elem_size, self.asm);
                    if let Some(&(paddr, is_u)) = self.const_addrs.get(pool_addr) {
                        let p_imm = self.fmt_addr_imm(paddr, is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&p_imm)).unwrap();
                    } else {
                        let pa_mem = self.fmt_val_mem(*pool_addr);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&pa_mem)).unwrap();
                    }
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                }
            }
            IrInst::BankEnter {
                group,
                banks,
                needs_di,
            } => {
                if let Some((sym, dyn_bank_store)) = self
                    .lookup_shared_bank_helper(bb_idx, inst_idx, true, group, banks, *needs_di)
                    .map(|h| (h.sym.clone(), h.dyn_bank_store))
                {
                    emit_inst!(self.asm, Call, b::symbol(sym)).unwrap();
                    self.last_folded_dyn_bank = dyn_bank_store;
                } else {
                    self.last_folded_dyn_bank = None;
                    if *needs_di {
                        emit_inst!(self.asm, Di).unwrap();
                    }
                    emit_bank_switch(self.program, group, banks, self.asm)?;
                }
            }
            IrInst::BankExit {
                group,
                restore_banks,
                restore_ei,
            } => {
                if let Some((sym, dyn_bank_store)) = self
                    .lookup_shared_bank_helper(
                        bb_idx,
                        inst_idx,
                        false,
                        group,
                        restore_banks,
                        *restore_ei,
                    )
                    .map(|h| (h.sym.clone(), h.dyn_bank_store))
                {
                    emit_inst!(self.asm, Call, b::symbol(sym)).unwrap();
                    self.last_folded_dyn_bank = dyn_bank_store;
                } else {
                    self.last_folded_dyn_bank = None;
                    emit_bank_switch(self.program, group, restore_banks, self.asm)?;
                    if *restore_ei {
                        emit_inst!(self.asm, Ei).unwrap();
                    }
                }
            }
            IrInst::CriticalEnter => {
                let asm_str = self
                    .program
                    .target
                    .as_ref()
                    .and_then(|t| t.interrupt_controllers.first())
                    .map(|ic| ic.disable_asm.as_str())
                    .unwrap_or("di");
                for line in asm_str.split(';') {
                    let t = line.trim();
                    if !t.is_empty() {
                        self.asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
                    }
                }
            }
            IrInst::CriticalExit => {
                let asm_str = self
                    .program
                    .target
                    .as_ref()
                    .and_then(|t| t.interrupt_controllers.first())
                    .map(|ic| ic.enable_asm.as_str())
                    .unwrap_or("ei");
                for line in asm_str.split(';') {
                    let t = line.trim();
                    if !t.is_empty() {
                        self.asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
                    }
                }
            }
            IrInst::DelayCycles { cycles } => {
                // Emit the shortest cycle-accurate Z80 wait sequence >= `cycles` T-states (#829),
                // wrapped in `AsmBegin`/`AsmEnd` so peephole passes never strip or fold the wait.
                let mut rem = *cycles;
                if rem > 0 {
                    // #835: Explicitly annotate empty `uses` and empty `clobbers` so peephole
                    // and interprocedural callee summaries preserve live registers (e.g. `E`)
                    // across NOP-only and BC-preserving `delay_cycles` sequences.
                    self.asm
                        .emit_asm_begin(Some(Vec::new()), Some(Vec::new()))
                        .unwrap();
                    // For >= 36 T-states, a `push bc; ld b, k; djnz .; pop bc` loop costs
                    // 11 + 7 + (13*k - 5) + 10 = 13*k + 23 T-states in 7 bytes without clobbering
                    // any registers (max k = 255 -> 3338 T-states per loop).
                    while rem >= 36 {
                        let k = ((rem - 23).div_ceil(13)).min(255) as u8;
                        let covered = 13u32 * u32::from(k) + 23;
                        let lbl = self.fresh_label("delay");
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lbl.clone()))
                            .unwrap();
                        emit_inst!(self.asm, Djnz, b::symbol(lbl)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        rem = rem.saturating_sub(covered);
                    }
                    // Remaining 1..=35 T-states: emit `ceil(rem / 4)` NOPs (4 T-states, 1 byte each).
                    let nops = rem.div_ceil(4);
                    for _ in 0..nops {
                        self.asm
                            .emit_item(crate::lir::LirItem::Inst(crate::lir::LirInst::Nop))
                            .unwrap();
                    }
                    self.asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();
                }
            }
            IrInst::QueuePush {
                dst,
                queue_addr,
                val,
                elem_ty,
                capacity,
            } => {
                let elem_size = self.program.type_size(elem_ty);
                let hd_off = elem_size * *capacity;
                let tl_off = hd_off + 1;
                let mask = (*capacity - 1) as u8;
                let da_mem = self.fmt_dst_mem(*dst);
                let ok_lbl = self.fresh_label("qpush_ok");
                let done_lbl = self.fresh_label("qpush_done");
                let const_q = self.const_addrs.get(queue_addr).copied();

                if let Some((qaddr, is_u)) = const_q {
                    let hd_imm = self.fmt_addr_imm(qaddr.wrapping_add(hd_off), is_u);
                    let tl_mem = self.fmt_addr_mem(qaddr.wrapping_add(tl_off), is_u);
                    let q_imm = self.fmt_addr_imm(qaddr, is_u);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&tl_mem)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, And, b::arg(&mask)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&hd_imm)).unwrap();
                    emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_lbl)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                    if elem_size > 0 {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        if elem_size > 1 {
                            emit_mul_hl_const(elem_size, self.asm);
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&q_imm)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    self.emit_load_ptr_hl(*queue_addr);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    self.emit_add_hl_const(hd_off);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, And, b::arg(&mask)).unwrap();
                    emit_inst!(self.asm, Cp, b::r8(Reg8::D)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_lbl)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    if elem_size > 0 {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        if elem_size > 1 {
                            emit_mul_hl_const(elem_size, self.asm);
                        }
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                }

                if elem_size > 0 {
                    if elem_ty.is_scalar() && elem_size == 1 {
                        self.emit_load_a_from(*val);
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                            .unwrap();
                    } else if elem_ty.is_scalar() && elem_size == 2 {
                        self.emit_load_de_from(*val);
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                            .unwrap();
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                            .unwrap();
                    } else if elem_ty.is_scalar() && elem_size == 4 {
                        if let Some(&c) = self.const_vals.get(val) {
                            let [b0, b1, b2, b3] = (c as u32).to_le_bytes();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&b0))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&b1))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&b2))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&b3))
                                .unwrap();
                        } else {
                            let va_imm = self.fmt_val_addr_imm(*val, 0);
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&va_imm)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::imm(0x0004)).unwrap();
                            emit_inst!(self.asm, Ldir).unwrap();
                            self.val_in_reg
                                .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
                        }
                    } else {
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        if let Some(&disp) = self.ix_addrs.get(val) {
                            if disp != 0 {
                                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            }
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            if disp != 0 {
                                self.emit_add_hl_const(disp as i16 as u16);
                                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            }
                        } else {
                            self.emit_load_hl_from(*val);
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&elem_size)).unwrap();
                        emit_inst!(self.asm, Ldir).unwrap();
                        self.val_in_reg
                            .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
                    }
                }

                if let Some((qaddr, is_u)) = const_q {
                    let tl_mem = self.fmt_addr_mem(qaddr.wrapping_add(tl_off), is_u);
                    emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&tl_mem), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    self.emit_add_hl_const(tl_off);
                    emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
            }
            IrInst::QueuePop {
                dst,
                queue_addr,
                out_addr,
                elem_size,
                capacity,
            } => {
                let hd_off = *elem_size * *capacity;
                let tl_off = hd_off + 1;
                let mask = (*capacity - 1) as u8;
                let da_mem = self.fmt_dst_mem(*dst);
                let ok_lbl = self.fresh_label("qpop_ok");
                let done_lbl = self.fresh_label("qpop_done");
                let const_q = self.const_addrs.get(queue_addr).copied();

                if let Some((qaddr, is_u)) = const_q {
                    let hd_mem = self.fmt_addr_mem(qaddr.wrapping_add(hd_off), is_u);
                    let tl_imm = self.fmt_addr_imm(qaddr.wrapping_add(tl_off), is_u);
                    let q_imm = self.fmt_addr_imm(qaddr, is_u);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&tl_imm)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hd_mem)).unwrap();
                    emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_lbl)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, And, b::arg(&mask)).unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                    if *elem_size > 0 {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        if *elem_size > 1 {
                            emit_mul_hl_const(*elem_size, self.asm);
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&q_imm)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    self.emit_load_ptr_hl(*queue_addr);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    self.emit_add_hl_const(hd_off);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_lbl)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, And, b::arg(&mask)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    if *elem_size > 0 {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        if *elem_size > 1 {
                            emit_mul_hl_const(*elem_size, self.asm);
                        }
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                }

                match *elem_size {
                    0 => {}
                    1 => {
                        if let Some(&disp) = self.ix_addrs.get(out_addr) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,),
                                b::r8(Reg8::A)
                            )
                            .unwrap();
                        } else if let Some(&(oa, o_u)) = self.const_addrs.get(out_addr) {
                            let oa_mem = self.fmt_addr_mem(oa, o_u);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&oa_mem), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            self.emit_load_hl_from(*out_addr);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                .unwrap();
                        }
                    }
                    2 => {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                        if let Some(&disp) = self
                            .ix_addrs
                            .get(out_addr)
                            .filter(|&&d| crate::codegen::index_disp_fits(d, 2))
                        {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,),
                                b::r8(Reg8::E)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,),
                                b::r8(Reg8::D)
                            )
                            .unwrap();
                        } else if let Some(&(oa, o_u)) = self.const_addrs.get(out_addr) {
                            let oa_mem = self.fmt_addr_mem(oa, o_u);
                            emit_inst!(self.asm, Ld, b::arg(&oa_mem), b::r16(Reg16::DE)).unwrap();
                        } else {
                            self.emit_load_hl_from(*out_addr);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                .unwrap();
                        }
                    }
                    sz => {
                        if let Some(&disp) = self.ix_addrs.get(out_addr) {
                            if disp == 0 {
                                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            } else {
                                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                self.emit_add_hl_const(disp as i16 as u16);
                                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL))
                                    .unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            }
                        } else {
                            self.emit_load_de_from(*out_addr);
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&sz)).unwrap();
                        emit_inst!(self.asm, Ldir).unwrap();
                        self.val_in_reg
                            .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
                    }
                }

                if let Some((qaddr, is_u)) = const_q {
                    let hd_mem = self.fmt_addr_mem(qaddr.wrapping_add(hd_off), is_u);
                    emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&hd_mem), b::r8(Reg8::A)).unwrap();
                } else {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    self.emit_add_hl_const(hd_off);
                    emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
            }
            IrInst::QueueIsEmpty {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => {
                let hd_off = *elem_size * *capacity;
                let tl_off = hd_off + 1;
                let da_mem = self.fmt_dst_mem(*dst);
                let done_lbl = self.fresh_label("qempty_done");
                if let Some((qaddr, is_u)) = self.const_addrs.get(queue_addr).copied() {
                    let hd_mem = self.fmt_addr_mem(qaddr.wrapping_add(hd_off), is_u);
                    let tl_imm = self.fmt_addr_imm(qaddr.wrapping_add(tl_off), is_u);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hd_mem)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&tl_imm)).unwrap();
                } else {
                    self.emit_load_ptr_hl(*queue_addr);
                    self.emit_add_hl_const(hd_off);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                }
                emit_inst!(self.asm, Cp, b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl)).unwrap();
                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(done_lbl.to_string()))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
            }
            IrInst::QueueLen {
                dst,
                queue_addr,
                elem_size,
                capacity,
            } => {
                let hd_off = *elem_size * *capacity;
                let tl_off = hd_off + 1;
                let mask = (*capacity - 1) as u8;
                let da_mem = self.fmt_dst_mem(*dst);
                if let Some((qaddr, is_u)) = self.const_addrs.get(queue_addr).copied() {
                    let hd_imm = self.fmt_addr_imm(qaddr.wrapping_add(hd_off), is_u);
                    let tl_mem = self.fmt_addr_mem(qaddr.wrapping_add(tl_off), is_u);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&hd_imm)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&tl_mem)).unwrap();
                    emit_inst!(self.asm, Sub, b::mem(b::r16(Reg16::HL))).unwrap();
                } else {
                    self.emit_load_ptr_hl(*queue_addr);
                    self.emit_add_hl_const(hd_off);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                    emit_inst!(self.asm, Sub, b::r8(Reg8::E)).unwrap();
                }
                emit_inst!(self.asm, And, b::arg(&mask)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
            }
            IrInst::InlineAsm(asm) => {
                let InlineAsmInst {
                    template,
                    inputs,
                    outputs,
                    dst,
                    clobbers,
                } = asm.as_ref();
                // 0. Caller-save live `DE`/`BC` around stack-balanced `InlineAsm` (#578).
                let am = crate::regalloc::inline_asm_clobber_mask(
                    template, inputs, outputs, dst, clobbers,
                );
                let (need_save_bc, need_save_de) =
                    if crate::regalloc::inline_asm_can_caller_save(template) {
                        let live_regs = self.fa.reg_alloc.call_live_mask(bb_idx, inst_idx);
                        (
                            (live_regs.0 & am.0 & RegMask::BC.0) != 0,
                            (live_regs.0 & am.0 & RegMask::DE.0) != 0,
                        )
                    } else {
                        (false, false)
                    };
                if need_save_bc {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                }
                if need_save_de {
                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                }

                // 1. Load register inputs (deferred: HL before A, A last so A can be scratch).
                let mut deferred_a: Option<ValueId> = None;
                let mut deferred_hl: Option<ValueId> = None;
                let mut deferred_hlde: Option<(ValueId, bool)> = None;
                // For block transfers the word/byte inputs are simultaneous.
                // Read HL before overwriting either allocated source pair, and
                // protect a count in DE (or D/E) until the destination has consumed BC/DE.
                let mut saved_count = false;
                let mut saved_count_a = false;
                let mut early_hl = false;
                if let [(de, _, dt), (hl, src, st), (bc, count, ct)] = inputs.as_slice()
                    && de == "de"
                    && hl == "hl"
                    && bc == "bc"
                    && [dt, st, ct].iter().all(|t| self.program.type_size(t) == 2)
                {
                    if self.val_in_reg.contains_key(src) {
                        self.emit_load_hl_from(*src);
                        early_hl = true;
                    }
                    if self.val_in_reg.get(count) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        saved_count = true;
                    }
                } else if let [
                    (de, _, dt),
                    (hl, src, st),
                    (c_reg, count, ct),
                    (b_reg, _, bt),
                ] = inputs.as_slice()
                    && de == "de"
                    && hl == "hl"
                    && c_reg == "c"
                    && b_reg == "b"
                    && self.program.type_size(dt) == 2
                    && self.program.type_size(st) == 2
                    && self.program.type_size(ct) == 1
                    && self.program.type_size(bt) == 1
                {
                    if self.val_in_reg.contains_key(src) {
                        self.emit_load_hl_from(*src);
                        early_hl = true;
                    }
                    if let Some(&vr) = self.val_in_reg.get(count)
                        && matches!(vr, RegLoc::D | RegLoc::E)
                    {
                        let rname = vr.reg8_name();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&rname)).unwrap();
                        saved_count_a = true;
                    }
                }
                for (reg, val, ty) in inputs {
                    let r = reg.to_ascii_lowercase();
                    let sz = self.program.type_size(ty);
                    match (sz, r.as_str()) {
                        (1, "a") => deferred_a = Some(*val),
                        (1, "c") if saved_count_a => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                        }
                        (1, "b" | "c" | "d" | "e" | "h" | "l") => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&((c & 0xFF) as u8)))
                                    .unwrap();
                            } else if let Some(&vr) = self.val_in_reg.get(val) {
                                let src = vr.reg8_name();
                                if src != r {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&src)).unwrap();
                                }
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::arg(&r),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                                )
                                .unwrap();
                            } else {
                                self.emit_load_a_from(*val);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        (2, "hl") if early_hl => {}
                        (2, "hl") => deferred_hl = Some(*val),
                        (2, "de") => self.emit_load_de_from(*val),
                        (2, "bc") if saved_count => {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        }
                        (2, "bc") => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(c as u16)))
                                    .unwrap();
                            } else if let Some(&(addr_c, is_u)) = self.const_addrs.get(val) {
                                let imm = self.fmt_addr_imm(addr_c, is_u);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&imm)).unwrap();
                            } else if self.val_in_reg.get(val) == Some(&RegLoc::BC) {
                                // already in BC
                            } else if self.val_in_reg.get(val) == Some(&RegLoc::DE) {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
                                let d1 = disp.wrapping_add(1);
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::C),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::B),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&d1), false)
                                )
                                .unwrap();
                            } else {
                                let aa_mem = self.fmt_val_addr_mem(*val, 0);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&aa_mem))
                                    .unwrap();
                            }
                        }
                        (2, "ix") => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&(c as u16)))
                                    .unwrap();
                            } else if let Some(&(addr_c, is_u)) = self.const_addrs.get(val) {
                                let imm = self.fmt_addr_imm(addr_c, is_u);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&imm)).unwrap();
                            } else {
                                let aa_mem = self.fmt_val_addr_mem(*val, 0);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&aa_mem))
                                    .unwrap();
                            }
                        }
                        (2, "iy") => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::IY), b::arg(&(c as u16)))
                                    .unwrap();
                            } else if let Some(&(addr_c, is_u)) = self.const_addrs.get(val) {
                                let imm = self.fmt_addr_imm(addr_c, is_u);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::IY), b::arg(&imm)).unwrap();
                            } else {
                                let aa_mem = self.fmt_val_addr_mem(*val, 0);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::IY), b::arg(&aa_mem))
                                    .unwrap();
                            }
                        }
                        (4, "hlde") => deferred_hlde = Some((*val, false)),
                        (4, "dehl") => deferred_hlde = Some((*val, true)),
                        _ => {}
                    }
                }
                if let Some((hv, swap)) = deferred_hlde {
                    self.emit_load_hlde_from(hv);
                    if swap {
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                    }
                }
                if let Some(hv) = deferred_hl {
                    self.emit_load_hl_from(hv);
                }
                if let Some(av) = deferred_a {
                    self.emit_load_a_from(av);
                }

                // 2. Expand `@aun_sym(...)` placeholders and mangle local labels (`1$`, `.Lfoo`).
                let expanded = self.expand_inline_asm_template(template);
                let push_asm_reg8s = |name: &str, out: &mut Vec<Reg8>| -> bool {
                    let add = |r: Reg8, out: &mut Vec<Reg8>| {
                        if !out.contains(&r) {
                            out.push(r);
                        }
                    };
                    match name.to_ascii_lowercase().as_str() {
                        "a" | "af" => add(Reg8::A, out),
                        "b" => add(Reg8::B, out),
                        "c" => add(Reg8::C, out),
                        "d" => add(Reg8::D, out),
                        "e" => add(Reg8::E, out),
                        "h" => add(Reg8::H, out),
                        "l" => add(Reg8::L, out),
                        "bc" => {
                            add(Reg8::B, out);
                            add(Reg8::C, out);
                        }
                        "de" => {
                            add(Reg8::D, out);
                            add(Reg8::E, out);
                        }
                        "hl" => {
                            add(Reg8::H, out);
                            add(Reg8::L, out);
                        }
                        "hlde" | "dehl" => {
                            add(Reg8::H, out);
                            add(Reg8::L, out);
                            add(Reg8::D, out);
                            add(Reg8::E, out);
                        }
                        "ix" | "iy" | "ixh" | "ixl" | "iyh" | "iyl" | "f" => {}
                        "all" => {
                            for r in [
                                Reg8::A,
                                Reg8::B,
                                Reg8::C,
                                Reg8::D,
                                Reg8::E,
                                Reg8::H,
                                Reg8::L,
                            ] {
                                add(r, out);
                            }
                        }
                        _ => return false,
                    }
                    true
                };
                let mut asm_uses_vec = Vec::new();
                let mut asm_uses_ok = true;
                for (reg, _, _) in inputs {
                    if !push_asm_reg8s(reg, &mut asm_uses_vec) {
                        asm_uses_ok = false;
                        break;
                    }
                }
                let asm_uses = asm_uses_ok.then_some(asm_uses_vec);
                let mut asm_clob_vec = Vec::new();
                for (reg, _, _) in outputs {
                    push_asm_reg8s(reg, &mut asm_clob_vec);
                }
                if let Some((reg, _, _)) = dst {
                    push_asm_reg8s(reg, &mut asm_clob_vec);
                }
                if let Some(cs) = clobbers {
                    for reg in cs {
                        push_asm_reg8s(reg, &mut asm_clob_vec);
                    }
                }
                self.asm
                    .emit_asm_begin(asm_uses, Some(asm_clob_vec))
                    .unwrap();
                if expanded.contains('\n') {
                    for line in expanded.lines() {
                        let t = line.trim();
                        if t.is_empty() {
                            continue;
                        }
                        if t.ends_with(':') && !t.starts_with(';') {
                            self.asm.emit_inline_fmt(format_args!("{t}")).unwrap();
                        } else {
                            self.asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
                        }
                    }
                } else {
                    for line in expanded.split(';') {
                        let t = line.trim();
                        if !t.is_empty() {
                            self.asm.emit_inline_fmt(format_args!("    {t}")).unwrap();
                        }
                    }
                }
                self.asm.emit_region(crate::lir::LirRegion::AsmEnd).unwrap();

                // Restore caller-saved `BC`/`DE` before storing `dst` / `outputs` (#578), and
                // retain `val_in_reg` entries for registers that survived (saved or unclobbered).
                if need_save_de {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                } else {
                    let de_clob = RegMask(am.0 & RegMask::DE.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !de_clob.intersects(vr.mask()));
                }
                if need_save_bc {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                } else {
                    let bc_clob = RegMask(am.0 & RegMask::BC.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !bc_clob.intersects(vr.mask()));
                }

                // 3a. Store direct SSA register output if present (#269 Phase 2, #274).
                let mut post_hl_val: Option<ValueId> = None;
                let mut post_a_val: Option<ValueId> = None;
                if let Some((reg, d, ty)) = dst {
                    let r = reg.to_ascii_lowercase();
                    let sz = self.program.type_size(ty);
                    let bb = &self.func.blocks[bb_idx];
                    let is_tail_ret = outputs.is_empty()
                        && inst_idx + 1 == bb.insts.len()
                        && matches!(bb.term, Terminator::Return(Some(rv)) if rv == *d)
                        && !self.fa.direct_reg_dsts.contains_key(d);
                    match sz {
                        1 => {
                            if is_tail_ret {
                                if r != "a" {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                                }
                                post_a_val = Some(*d);
                            } else if let Some(&rl) = self.fa.direct_reg_dsts.get(d) {
                                let dr = rl.reg8_name();
                                if dr != r {
                                    emit_inst!(self.asm, Ld, b::arg(&dr), b::arg(&r)).unwrap();
                                }
                                self.val_in_reg
                                    .retain(|_, &mut vr| !vr.mask().intersects(rl.mask()));
                            } else {
                                let da_mem = self.fmt_dst_mem(*d);
                                if r != "a" {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        2 => {
                            if is_tail_ret {
                                match r.as_str() {
                                    "hl" => {}
                                    "de" => {
                                        emit_inst!(
                                            self.asm,
                                            Ex,
                                            b::r16(Reg16::DE),
                                            b::r16(Reg16::HL)
                                        )
                                        .unwrap();
                                    }
                                    "bc" => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C))
                                            .unwrap();
                                    }
                                    _ => {
                                        let da_mem = self.fmt_dst_mem(*d);
                                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::arg(&r))
                                            .unwrap();
                                    }
                                }
                                if matches!(r.as_str(), "hl" | "de" | "bc") {
                                    post_hl_val = Some(*d);
                                }
                            } else if r == "hl" && self.iy_target_matches(*d) {
                                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                                self.iy_addrs.insert(*d, 0);
                                if self.iy_bb_ptr_target == Some(*d) {
                                    self.iy_bb_ptr_target = None;
                                }
                                if outputs.is_empty() {
                                    post_hl_val = Some(*d);
                                }
                            } else if let Some(&RegLoc::BC) = self.fa.direct_reg_dsts.get(d)
                                && matches!(r.as_str(), "bc" | "hl" | "de")
                            {
                                match r.as_str() {
                                    "bc" => {}
                                    "hl" => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L))
                                            .unwrap();
                                        if outputs.is_empty() {
                                            post_hl_val = Some(*d);
                                        }
                                    }
                                    "de" => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E))
                                            .unwrap();
                                    }
                                    _ => unreachable!(),
                                }
                                self.val_in_reg
                                    .retain(|_, &mut vr| !vr.mask().intersects(RegMask::BC));
                            } else if let Some(&RegLoc::DE) = self.fa.direct_reg_dsts.get(d)
                                && matches!(r.as_str(), "de" | "hl" | "bc")
                            {
                                match r.as_str() {
                                    "de" => {}
                                    "hl" => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L))
                                            .unwrap();
                                        if outputs.is_empty() {
                                            post_hl_val = Some(*d);
                                        }
                                    }
                                    "bc" => {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::B))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C))
                                            .unwrap();
                                    }
                                    _ => unreachable!(),
                                }
                                self.val_in_reg
                                    .retain(|_, &mut vr| !vr.mask().intersects(RegMask::DE));
                            } else {
                                let da_mem = self.fmt_dst_mem(*d);
                                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::arg(&r)).unwrap();
                                if outputs.is_empty() && r == "hl" {
                                    post_hl_val = Some(*d);
                                }
                            }
                        }
                        4 => {
                            if r == "dehl" {
                                emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL))
                                    .unwrap();
                            }
                            let da = self.val_addr(*d);
                            self.emit_store_hlde_to(da, true);
                        }
                        _ => {}
                    }
                }

                // 3b. Store memory-addressed register outputs (`a` first, then 16/32-bit pairs, then 8-bit non-A).
                let mut outs_a = Vec::new();
                let mut outs_pairs = Vec::new();
                let mut outs_other8 = Vec::new();
                for (reg, addr, ty) in outputs {
                    let r = reg.to_ascii_lowercase();
                    match r.as_str() {
                        "a" => outs_a.push((*addr, ty.clone())),
                        "b" | "c" | "d" | "e" | "h" | "l" => {
                            outs_other8.push((r, *addr, ty.clone()))
                        }
                        _ => outs_pairs.push((r, *addr, ty.clone())),
                    }
                }
                for (addr, _ty) in outs_a {
                    if let Some(&(fa, is_u)) = self.const_addrs.get(&addr) {
                        let mem = self.fmt_addr_mem(fa, is_u);
                        emit_inst!(self.asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                        self.emit_load_hl_from(addr);
                        emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                            .unwrap();
                    }
                }
                for (r, addr, _ty) in outs_pairs {
                    if let Some(&(fa, is_u)) = self.const_addrs.get(&addr) {
                        match r.as_str() {
                            "hl" => {
                                let mem = self.fmt_addr_mem(fa, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&mem), b::r16(Reg16::HL)).unwrap();
                            }
                            "de" => {
                                let mem = self.fmt_addr_mem(fa, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&mem), b::r16(Reg16::DE)).unwrap();
                            }
                            "bc" => {
                                let mem = self.fmt_addr_mem(fa, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&mem), b::r16(Reg16::BC)).unwrap();
                            }
                            "ix" => {
                                let mem = self.fmt_addr_mem(fa, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&mem), b::r16(Reg16::IX)).unwrap();
                            }
                            "iy" => {
                                let mem = self.fmt_addr_mem(fa, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&mem), b::r16(Reg16::IY)).unwrap();
                            }
                            "hlde" => {
                                let lo = self.fmt_addr_mem(fa, is_u);
                                let hi = self.fmt_addr_mem(fa.wrapping_add(2), is_u);
                                emit_inst!(self.asm, Ld, b::arg(&lo), b::r16(Reg16::DE)).unwrap();
                                emit_inst!(self.asm, Ld, b::arg(&hi), b::r16(Reg16::HL)).unwrap();
                            }
                            "dehl" => {
                                let lo = self.fmt_addr_mem(fa, is_u);
                                let hi = self.fmt_addr_mem(fa.wrapping_add(2), is_u);
                                emit_inst!(self.asm, Ld, b::arg(&lo), b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::arg(&hi), b::r16(Reg16::DE)).unwrap();
                            }
                            _ => {}
                        }
                    } else {
                        // Indirect address fallback: push value, load addr into HL, pop into DE, store.
                        let pair = match r.as_str() {
                            "hl" => Reg16::HL,
                            "de" => Reg16::DE,
                            "bc" => Reg16::BC,
                            "ix" => Reg16::IX,
                            "iy" => Reg16::IY,
                            _ => Reg16::HL,
                        };
                        emit_inst!(self.asm, Push, b::r16(pair)).unwrap();
                        self.emit_load_hl_from(addr);
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                            .unwrap();
                        emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                            .unwrap();
                    }
                }
                for (r, addr, _ty) in outs_other8 {
                    if let Some(&(fa, is_u)) = self.const_addrs.get(&addr) {
                        let mem = self.fmt_addr_mem(fa, is_u);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
                    } else {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                        self.emit_load_hl_from(addr);
                        emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                            .unwrap();
                    }
                }
                self.clear_hl_tracking();
                self.hl_val = post_hl_val;
                if let Some(av) = post_a_val {
                    self.entry_a_val = Some(av);
                }
            }
            _ => unreachable!("unexpected instruction in emit_inst_state_pool"),
        }
        Ok(())
    }
}
